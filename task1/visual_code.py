import torch
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor
from torch.utils.data import DataLoader
from PIL import Image
import rasterio
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_training_history(checkpoint_dir):
    history_path = Path(checkpoint_dir) / "training_config.json"

    with open(history_path, 'r') as f:
        config = json.load(f)

    checkpoint_files = list(Path(checkpoint_dir).glob("checkpoint_epoch_*.pth"))
    if not checkpoint_files:
        raise FileNotFoundError("未找到检查点文件")

    checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))

    epochs_data = []
    for ckpt_file in checkpoint_files:
        epoch_num = int(ckpt_file.stem.split('_')[-1])
        checkpoint = torch.load(ckpt_file, map_location='cpu', weights_only=False)
        epochs_data.append({
            'epoch': epoch_num,
            'checkpoint': checkpoint
        })

    return config, epochs_data


class RemoteSensingDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, mask_dir, processor, num_classes=13):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.processor = processor
        self.num_classes = num_classes
        self.image_files = list(self.image_dir.glob("*.tif"))
        print(f"找到 {len(self.image_files)} 张图像")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = self.image_files[idx]
        mask_path = self.mask_dir / image_path.name

        with rasterio.open(image_path) as src:
            image_data = src.read().astype(np.float32)

        rgb = image_data[:4]

        if rgb.max() > 10:
            p2, p98 = np.percentile(rgb, (2, 98))
            rgb_normalized = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
        else:
            rgb_normalized = rgb

        mask_img = Image.open(mask_path)
        if mask_img.mode == 'P':
            mask = np.array(mask_img)
        elif mask_img.mode == 'L':
            mask = np.array(mask_img)
        else:
            mask = np.array(mask_img.convert('L'))

        encoding = self.processor(
            images=[rgb_normalized],
            segmentation_maps=[mask],
            return_tensors="pt",
            input_data_format="channels_first",
            do_rescale=False,
            do_normalize=False
        )

        pixel_values = encoding["pixel_values"].squeeze()

        mean_tensor = torch.tensor([0.485, 0.456, 0.406, 0.0]).view(-1, 1, 1)
        std_tensor = torch.tensor([0.229, 0.224, 0.225, 1.0]).view(-1, 1, 1)
        pixel_values = (pixel_values - mean_tensor) / std_tensor

        return {
            "pixel_values": pixel_values,
            "mask": torch.from_numpy(mask).long(),
            "image_path": str(image_path)
        }


def compute_confusion_matrix(model, dataset, device, num_classes=13, class_names=None):
    model.eval()

    all_preds = []
    all_labels = []

    print("计算混淆矩阵...")
    with torch.no_grad():
        for idx in tqdm(range(len(dataset))):
            sample = dataset[idx]
            pixel_values = sample['pixel_values'].unsqueeze(0).to(device)
            true_mask = sample['mask']

            inputs = {
                'pixel_values': pixel_values
            }

            outputs = model(**inputs)

            target_sizes = [(pixel_values.shape[-2], pixel_values.shape[-1])]
            predictions = dataset.processor.post_process_semantic_segmentation(
                outputs,
                target_sizes=target_sizes
            )
            pred_mask = predictions[0].cpu()

            h_true, w_true = true_mask.shape
            h_pred, w_pred = pred_mask.shape

            if h_true != h_pred or w_true != w_pred:
                pred_mask = torch.nn.functional.interpolate(
                    pred_mask.unsqueeze(0).unsqueeze(0).float(),
                    size=(h_true, w_true),
                    mode='nearest'
                ).squeeze().long()

            all_preds.append(pred_mask.flatten())
            all_labels.append(true_mask.flatten())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))

    return cm


def plot_confusion_matrix(cm, class_names, save_path="confusion_matrix.png", normalize=True):
    if normalize:
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_display = cm_normalized
        title = 'Normalized Confusion Matrix'
    else:
        cm_display = cm
        title = 'Confusion Matrix'

    fig, ax = plt.subplots(figsize=(12, 10))

    im = ax.imshow(cm_display, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(title, fontsize=16, pad=20)
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)

    fmt = '.2f' if normalize else 'd'
    thresh = cm_display.max() / 2.
    for i in range(cm_display.shape[0]):
        for j in range(cm_display.shape[1]):
            ax.text(j, i, format(cm_display[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm_display[i, j] > thresh else "black",
                    fontsize=8)

    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"混淆矩阵已保存到: {save_path}")
    plt.show()


def main():
    checkpoint_dir = r"/task1\checkpoints"
    pretrained_model_path = r"C:\Users\MECHREV\.cache\huggingface\hub\models--facebook--mask2former-swin-base-ade-semantic\snapshots\23a817b665ef6eb6943f7e3bfa3355b6e9ee6995"
    num_classes = 13

    class_names = [
        "背景", "类别1", "类别2", "类别3", "类别4", "类别5",
        "类别6", "类别7", "类别8", "类别9", "类别10", "类别11", "类别12"
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}\n")


    print("\n" + "=" * 60)
    print("2. 计算并绘制混淆矩阵")
    print("=" * 60)

    test_image_dir = r"F:\桌面\OpenWUSU512\test\images"
    test_mask_dir = r"F:\桌面\OpenWUSU512\test\labels"

    best_model_path = Path(checkpoint_dir) / "best_model.pth"
    if not best_model_path.exists():
        print(f"错误: 找不到模型文件 {best_model_path}")
        return

    print(f"\n加载模型: {best_model_path}")
    processor = AutoImageProcessor.from_pretrained(pretrained_model_path, local_files_only=True)

    base_model = Mask2FormerForUniversalSegmentation.from_pretrained(
        pretrained_model_path,
        local_files_only=True,
        ignore_mismatched_sizes=True
    )

    base_model.config.num_labels = num_classes

    old_conv = base_model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection
    if old_conv.in_channels == 3:
        new_conv = torch.nn.Conv2d(4, old_conv.out_channels,
                                   kernel_size=old_conv.kernel_size,
                                   stride=old_conv.stride,
                                   padding=old_conv.padding)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3] = old_conv.weight.mean(dim=1)
            new_conv.bias = old_conv.bias
        base_model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection = new_conv

    if isinstance(base_model.class_predictor, torch.nn.Conv2d):
        in_channels = base_model.class_predictor.in_channels
        base_model.class_predictor = torch.nn.Conv2d(in_channels, num_classes, kernel_size=1)
    else:
        in_features = base_model.class_predictor.in_features
        base_model.class_predictor = torch.nn.Linear(in_features, num_classes)

    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    keys_to_remove = [k for k in state_dict.keys() if 'criterion' in k]
    for key in keys_to_remove:
        del state_dict[key]

    base_model.load_state_dict(state_dict, strict=False)
    base_model.to(device)
    base_model.eval()

    print("创建测试数据集...")
    test_dataset = RemoteSensingDataset(test_image_dir, test_mask_dir, processor, num_classes)
    test_dataset.processor = processor

    cm = compute_confusion_matrix(base_model, test_dataset, device, num_classes, class_names)

    print("\n混淆矩阵:")
    print(cm)

    plot_confusion_matrix(cm, class_names, save_path="confusion_matrix.png", normalize=True)

    print("\n" + "=" * 60)
    print("可视化完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
