import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor
from PIL import Image
import rasterio
import matplotlib.patches as mpatches

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 50)
print("Mask2Former 遥感图像分割预测")
print("=" * 50)

image_path = r"F:\桌面\OpenWUSU512\images\HS15_0.tif"
model_path = r"E:\code_python\orbook\mask2former\task1\checkpoints\best_model.pth"
pretrained_model_path = r"C:\Users\MECHREV\.cache\huggingface\hub\models--facebook--mask2former-swin-base-ade-semantic\snapshots\23a817b665ef6eb6943f7e3bfa3355b6e9ee6995"
num_classes = 13

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n1. 使用设备: {device}")

print(f"\n2. 加载图像: {image_path}")
with rasterio.open(image_path) as src:
    image_data = src.read().astype(np.float32)
    print(f"   图像形状: {image_data.shape}")
    print(f"   数据类型: {image_data.dtype}")
    print(f"   值范围: [{image_data.min():.2f}, {image_data.max():.2f}]")

h, w = image_data.shape[1], image_data.shape[2]

rgb = image_data[:4, :, :]

if rgb.max() > 10:
    p2, p98 = np.percentile(rgb, (2, 98))
    rgb_normalized = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
else:
    rgb_normalized = rgb

mean = np.array([0.485, 0.456, 0.406, 0.0])
std = np.array([0.229, 0.224, 0.225, 1.0])
rgb_standardized = (rgb_normalized - mean[:, None, None]) / std[:, None, None]

rgb_display = np.transpose(rgb_normalized[:3], (1, 2, 0))
rgb_display = np.clip(rgb_display * 255, 0, 255).astype(np.uint8)
rgb_img = Image.fromarray(rgb_display)
print(f"   RGB转换完成")

print(f"\n3. 加载处理器和模型...")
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

checkpoint = torch.load(model_path, map_location=device, weights_only=False)

state_dict = checkpoint['model_state_dict']
keys_to_remove = [k for k in state_dict.keys() if 'criterion' in k]
for key in keys_to_remove:
    del state_dict[key]

base_model.load_state_dict(state_dict, strict=False)
base_model.to(device)
base_model.eval()

print(f"   模型加载完成 (epoch: {checkpoint.get('epoch', 'unknown')})")
print(f"   类别数: {num_classes}")

print(f"\n4. 开始推理...")
inputs = processor(
    images=[rgb_normalized],
    return_tensors="pt",
    input_data_format="channels_first",
    do_rescale=False,
    do_normalize=False
)

pixel_values = inputs["pixel_values"]

mean_tensor = torch.tensor([0.485, 0.456, 0.406, 0.0]).view(1, -1, 1, 1)
std_tensor = torch.tensor([0.229, 0.224, 0.225, 1.0]).view(1, -1, 1, 1)
pixel_values = (pixel_values - mean_tensor) / std_tensor

inputs["pixel_values"] = pixel_values.to(device)

with torch.no_grad():
    outputs = base_model(**inputs)

target_sizes = [(h, w)]
predictions = processor.post_process_semantic_segmentation(outputs, target_sizes=target_sizes)
seg = predictions[0].cpu().numpy()

unique_classes = np.unique(seg)
print(f"   检测到 {len(unique_classes)} 个类别: {unique_classes}")

class_names = [
    "背景", "类别1", "类别2", "类别3", "类别4", "类别5",
    "类别6", "类别7", "类别8", "类别9", "类别10", "类别11", "类别12"
]

for class_id in unique_classes:
    if class_id != 0:
        label_name = class_names[class_id] if class_id < len(class_names) else f"Unknown-{class_id}"
        pixel_count = np.sum(seg == class_id)
        percentage = pixel_count / (h * w) * 100
        print(f"   类别 {class_id}: {label_name}, 像素数: {pixel_count}, 占比: {percentage:.2f}%")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))

axes[0].imshow(rgb_img)
axes[0].set_title('原始RGB图像', fontsize=12, fontproperties='SimHei')
axes[0].axis('off')

colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(unique_classes))))
color_map = np.zeros((seg.shape[0], seg.shape[1], 4))
class_colors = {}
for idx, obj_id in enumerate(unique_classes):
    if obj_id != 0:
        mask = seg == obj_id
        color_map[mask] = colors[idx % len(colors)]
        class_colors[obj_id] = colors[idx % len(colors)]

im2 = axes[1].imshow(color_map)
axes[1].set_title(f'分割结果 ({len(unique_classes[unique_classes != 0])}个类别)', fontsize=12, fontproperties='SimHei')
axes[1].axis('off')

axes[2].imshow(rgb_img)
axes[2].imshow(color_map, alpha=0.5)
axes[2].set_title('叠加效果', fontsize=12, fontproperties='SimHei')
axes[2].axis('off')

legend_patches = []
for class_id in sorted(unique_classes):
    if class_id != 0 and class_id in class_colors:
        label_name = class_names[class_id] if class_id < len(class_names) else f"Unknown-{class_id}"
        pixel_count = np.sum(seg == class_id)
        percentage = pixel_count / (h * w) * 100
        patch = mpatches.Patch(
            color=class_colors[class_id],
            label=f'{label_name} ({percentage:.1f}%)'
        )
        legend_patches.append(patch)

if legend_patches:
    axes[2].legend(
        handles=legend_patches,
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        title='类别图例',
        fontsize=8,
        title_fontsize=10,
        prop={'family': 'SimHei'}
    )

plt.suptitle('Mask2Former 微调模型预测结果', fontsize=14, fontproperties='SimHei', y=1.02)
plt.tight_layout()

output_path = 'prediction_result.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n5. 可视化结果已保存为 {output_path}")

plt.show()

np.save('segmentation_map.npy', seg)
print(f"6. 分割掩码已保存为 segmentation_map.npy")

print(f"\n{'=' * 50}")
print(f"预测完成！检测到 {len(unique_classes[unique_classes != 0])} 个有效类别")
print(f"{'=' * 50}")
