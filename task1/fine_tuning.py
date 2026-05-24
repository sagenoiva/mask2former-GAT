import os
import types
import torch.nn.functional as F
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoImageProcessor,
    Mask2FormerForUniversalSegmentation,
    get_scheduler
)
from torch.optim import AdamW
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from pathlib import Path
import rasterio


def collate_fn(batch):
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    mask_labels = [item['mask_labels'] for item in batch]
    class_labels = [item['class_labels'] for item in batch]

    return {
        'pixel_values': pixel_values,
        'mask_labels': mask_labels,
        'class_labels': class_labels
    }


class RemoteSensingDataset(Dataset):
    """遥感图像分割数据集"""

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

        p2, p98 = np.percentile(rgb, (2, 98))
        rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)


        mask_img = Image.open(mask_path)
        mask = np.array(mask_img)

        encoding = self.processor(
            images=[rgb],
            segmentation_maps=[mask],
            return_tensors="pt",
            input_data_format="channels_first",
            do_rescale=False,
            do_normalize=False
        )

        pixel_values = encoding["pixel_values"].squeeze()

        return {
            "pixel_values": pixel_values,
            "mask_labels": encoding['mask_labels'][0],
            "class_labels": encoding['class_labels'][0],
        }


def create_dataloaders(train_image_dir, train_mask_dir, val_image_dir, val_mask_dir,
                       processor, batch_size=4, num_workers=2):
    """创建训练和验证数据加载器"""

    train_dataset = RemoteSensingDataset(train_image_dir, train_mask_dir, processor)
    val_dataset = RemoteSensingDataset(val_image_dir, val_mask_dir, processor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    return train_loader, val_loader

def train_one_epoch(model, train_loader, optimizer, device, epoch,processor):
    """训练一个epoch"""

    model.train()
    total_loss = 0
    metrics_list = []

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]")

    for batch in progress_bar:
        pixel_values = batch["pixel_values"].to(device)
        mask_labels = [m.to(device) for m in batch["mask_labels"]]
        class_labels = [c.to(device) for c in batch["class_labels"]]

        optimizer.zero_grad()

        outputs = model(
            pixel_values=pixel_values,
            mask_labels=mask_labels,
            class_labels=class_labels
        )

        loss = outputs.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        with torch.no_grad():
            target_sizes = [(pixel_values.shape[-2], pixel_values.shape[-1])] * len(pixel_values)
            predictions = processor.post_process_semantic_segmentation(
                outputs,
                target_sizes=target_sizes
            )
            predictions = torch.stack([p.to(device) for p in predictions])

            batch_size = len(mask_labels)
            semantic_labels = []

            for i in range(batch_size):
                # 获取当前样本的实例掩码和类别
                masks = mask_labels[i]  # [num_instances, H, W]
                classes = class_labels[i]  # [num_instances]

                # 创建语义分割图（背景为0）
                h, w = masks.shape[-2], masks.shape[-1]
                semantic_map = torch.zeros((h, w), dtype=torch.long, device=device)

                # 将每个实例的掩码区域赋值为对应类别
                for j, (mask, cls) in enumerate(zip(masks, classes)):
                    # 确保类别索引在有效范围内
                    cls_idx = cls.item() if isinstance(cls, torch.Tensor) else cls
                    if cls_idx >= model.config.num_labels:
                        cls_idx = model.config.num_labels - 1
                    semantic_map[mask > 0.5] = cls_idx

                semantic_labels.append(semantic_map)

            # 堆叠成语义分割批次
            semantic_labels = torch.stack(semantic_labels)  # [B, H, W]

            # 调整预测尺寸以匹配标签（如果需要）
            if predictions.shape[-2:] != semantic_labels.shape[-2:]:
                predictions = torch.nn.functional.interpolate(
                    predictions.unsqueeze(1).float(),
                    size=semantic_labels.shape[-2:],
                    mode='nearest'
                ).squeeze(1).long()

            ious = []
            for class_id in range(model.config.num_labels):
                pred_mask = (predictions == class_id)
                true_mask = (semantic_labels == class_id)
                intersection = torch.logical_and(pred_mask, true_mask).sum().item()
                union = torch.logical_or(pred_mask, true_mask).sum().item()
                if union > 0:
                    ious.append(intersection / union)
            mean_iou = np.mean(ious) if ious else 0.0
            accuracy = (predictions == semantic_labels).float().mean().item()
            metrics_list.append({"mean_iou": mean_iou, "accuracy": accuracy})

        progress_bar.set_postfix({
            "loss": loss.item(),
            "iou": np.mean([m["mean_iou"] for m in metrics_list[-10:]])
        })

    avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
    avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0].keys()} if metrics_list else {}

    torch.cuda.empty_cache()
    return avg_loss, avg_metrics

@torch.no_grad()
def validate(model, val_loader, device,processor):
    """验证模型"""

    model.eval()
    total_loss = 0
    metrics_list = []

    progress_bar = tqdm(val_loader, desc="Validating")

    for batch in progress_bar:
        pixel_values = batch["pixel_values"].to(device)
        mask_labels = [m.to(device) for m in batch["mask_labels"]]
        class_labels = [c.to(device) for c in batch["class_labels"]]

        outputs = model(pixel_values=pixel_values, mask_labels=mask_labels, class_labels=class_labels)

        loss = outputs.loss

        total_loss += loss.item()

        target_sizes = [(pixel_values.shape[-2], pixel_values.shape[-1])] * len(pixel_values)
        predictions = processor.post_process_semantic_segmentation(
            outputs,
            target_sizes=target_sizes
        )
        predictions = torch.stack([p.to(device) for p in predictions])

        batch_size = len(mask_labels)
        semantic_labels = []

        for i in range(batch_size):
            masks = mask_labels[i]
            classes = class_labels[i]

            h, w = masks.shape[-2], masks.shape[-1]
            semantic_map = torch.zeros((h, w), dtype=torch.long, device=device)

            for j, (mask, cls) in enumerate(zip(masks, classes)):
                cls_idx = cls.item() if isinstance(cls, torch.Tensor) else cls
                if cls_idx >= model.config.num_labels:
                    cls_idx = model.config.num_labels - 1
                semantic_map[mask > 0.5] = cls_idx

            semantic_labels.append(semantic_map)

        semantic_labels = torch.stack(semantic_labels)

        if predictions.shape[-2:] != semantic_labels.shape[-2:]:
            predictions = torch.nn.functional.interpolate(
                predictions.unsqueeze(1).float(),
                size=semantic_labels.shape[-2:],
                mode='nearest'
            ).squeeze(1).long()

        ious = []
        for class_id in range(model.config.num_labels):
            pred_mask = (predictions == class_id)
            true_mask = (semantic_labels == class_id)
            intersection = torch.logical_and(pred_mask, true_mask).sum().item()
            union = torch.logical_or(pred_mask, true_mask).sum().item()
            if union > 0:
                ious.append(intersection / union)

        mean_iou = np.mean(ious) if ious else 0.0
        accuracy = (predictions == semantic_labels).float().mean().item()
        metrics_list.append({"mean_iou": mean_iou, "accuracy": accuracy})

        progress_bar.set_postfix({"loss": loss.item()})

    avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0
    avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0].keys()} if metrics_list else {}

    return avg_loss, avg_metrics

def save_checkpoint(model, optimizer, epoch, save_path):
    """保存检查点"""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(checkpoint, save_path)
    print(f"检查点已保存到: {save_path}")

def plot_training_history(history, save_path="training_history.png"):
    """绘制训练历史"""

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["train_iou"], label="Train IoU")
    axes[1].plot(epochs, history["val_iou"], label="Val IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean IoU")
    axes[1].set_title("Mean IoU")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(epochs, history["train_accuracy"], label="Train Accuracy")
    axes[2].plot(epochs, history["val_accuracy"], label="Val Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("Accuracy")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"训练历史图已保存到: {save_path}")
    plt.close()


def finetune_mask2former(
        train_image_dir,
        train_mask_dir,
        val_image_dir,
        val_mask_dir,
        model_path = r"C:\Users\MECHREV\.cache\huggingface\hub\models--facebook--mask2former-swin-base-ade-semantic\snapshots\23a817b665ef6eb6943f7e3bfa3355b6e9ee6995",
        num_classes=13,
        epochs=50,
        batch_size=2,
        learning_rate=1e-4,
        weight_decay=1e-4,
        save_dir="./checkpoints",
        device=None,
        resume_from_checkpoint=None
):
    """
    微调Mask2Former模型用于遥感图像分割

    参数:
        train_image_dir: 训练图像目录
        train_mask_dir: 训练标签目录
        val_image_dir: 验证图像目录
        val_mask_dir: 验证标签目录
        model_path: 预训练模型路径
        num_classes: 分割类别数（包括背景）
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        weight_decay: 权重衰减
        save_dir: 模型保存目录
        device: 设备
        resume_from_checkpoint: 检查点路径，如果提供则从该检查点继续训练
    """

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs(save_dir, exist_ok=True)

    start_epoch = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_iou": [],
        "val_iou": [],
        "train_accuracy": [],
        "val_accuracy": []
    }
    best_val_iou = 0.0
    checkpoint = None

    if resume_from_checkpoint and Path(resume_from_checkpoint).exists():
        print(f"\n从检查点恢复训练: {resume_from_checkpoint}")
        checkpoint = torch.load(resume_from_checkpoint, map_location=device, weights_only=False)
        start_epoch = checkpoint['epoch'] + 1
        
        if 'history' in checkpoint:
            history = checkpoint['history']
            print(f"已加载训练历史，当前已有 {len(history['train_loss'])} 个epoch的数据")
        
        if 'best_val_iou' in checkpoint:
            best_val_iou = checkpoint['best_val_iou']
            print(f"已加载最佳验证IoU: {best_val_iou:.4f}")

    print("\n加载处理器和模型...")
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_path,
        local_files_only=True,
        ignore_mismatched_sizes=True
    )

    model.config.num_labels = num_classes

    from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss
    weight_dict = {
        "loss_ce": model.config.class_weight,  # 交叉熵损失权重
        "loss_dice": model.config.dice_weight,  # Dice损失权重
        "loss_mask": model.config.mask_weight,  # 掩码损失权重
    }


    model.criterion = Mask2FormerLoss(model.config, weight_dict=weight_dict)

    def fixed_loss_labels(self, class_queries_logits, class_labels, indices):
        """修复版本：手动实现索引提取"""

        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        idx = (batch_idx, src_idx)

        target_classes_o = torch.cat([t[J] for t, (_, J) in zip(class_labels, indices)])
        target_classes = torch.full(
            class_queries_logits.shape[:2],
            self.num_labels,
            dtype=torch.int64,
            device=class_queries_logits.device
        )
        target_classes[idx] = target_classes_o

        pred_logits_transposed = class_queries_logits.transpose(1, 2)

        loss_ce = F.cross_entropy(
            pred_logits_transposed,
            target_classes,
            ignore_index=self.num_labels,
            reduction='mean'
        )

        losses = {"loss_ce": loss_ce}
        return losses

    model.criterion.loss_labels = types.MethodType(fixed_loss_labels, model.criterion)


    old_conv = model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection

    if old_conv.in_channels == 3:
        new_conv = torch.nn.Conv2d(4, old_conv.out_channels,
                                   kernel_size=old_conv.kernel_size,
                                   stride=old_conv.stride,
                                   padding=old_conv.padding)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3] = old_conv.weight.mean(dim=1)
            new_conv.bias = old_conv.bias

        model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection = new_conv

    print(f"原class_predictor类型: {type(model.class_predictor)}")
    print(f"原class_predictor: {model.class_predictor}")

    if isinstance(model.class_predictor, torch.nn.Conv2d):
        in_channels = model.class_predictor.in_channels
        model.class_predictor = torch.nn.Conv2d(in_channels, num_classes, kernel_size=1).to(device)
    else:
        in_features = model.class_predictor.in_features
        model.class_predictor = torch.nn.Linear(in_features, num_classes).to(device)

    print(f"新class_predictor: {model.class_predictor}")


    # for name, param in model.named_parameters():
    #     param.requires_grad = False
    #
    #     if 'class_predictor' in name or 'mask_embed' in name or 'query_embed' in name:
    #         param.requires_grad = True
    #     elif 'pixel_level_module' in name:
    #         param.requires_grad = True
    #     elif 'backbone' in name:
    #         if 'layers.3' in name or 'layers.2' in name:
    #             param.requires_grad = True
    #
    # old_conv_name = None
    # for name, _ in model.named_parameters():
    #     if 'pixel_level_module.encoder.embeddings.patch_embeddings.projection' in name:
    #         old_conv_name = name.split('.projection')[0] + '.projection'
    #         break
    #
    # if old_conv_name:
    #     for name, param in model.named_parameters():
    #         if name.startswith(old_conv_name):
    #             param.requires_grad = True
    #             print(f"✓ 确保4通道卷积层可训练: {name}")

    if checkpoint is not None:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print("模型权重已从检查点恢复")

    model.to(device)
    print("模型加载完成！")

    print("创建数据加载器...")
    train_loader, val_loader = create_dataloaders(
        train_image_dir, train_mask_dir,
        val_image_dir, val_mask_dir,
        processor, batch_size=batch_size
    )

    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"验证集: {len(val_loader.dataset)} 样本")

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    if checkpoint is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("优化器状态已恢复")

    num_training_steps = epochs * len(train_loader)
    completed_steps = start_epoch * len(train_loader)
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=max(0, int(0.1 * num_training_steps) - completed_steps),
        num_training_steps=num_training_steps - completed_steps
    )

    print("\n开始训练...")
    print(f"训练轮数: {epochs} (从 epoch {start_epoch + 1} 开始)")
    print(f"学习率: {learning_rate}")
    print(f"批次大小: {batch_size}")
    print("-" * 50)

    for epoch in range(start_epoch, epochs):
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, epoch,processor
        )

        val_loss, val_metrics = validate(model, val_loader, device, processor)

        lr_scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_iou"].append(train_metrics["mean_iou"])
        history["val_iou"].append(val_metrics["mean_iou"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(
            f"  Train Loss: {train_loss:.4f} | IoU: {train_metrics['mean_iou']:.4f} | Acc: {train_metrics['accuracy']:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | IoU: {val_metrics['mean_iou']:.4f} | Acc: {val_metrics['accuracy']:.4f}")

        if val_metrics["mean_iou"] > best_val_iou:
            best_val_iou = val_metrics["mean_iou"]
            checkpoint_with_history = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "best_val_iou": best_val_iou
            }
            torch.save(checkpoint_with_history, os.path.join(save_dir, "best_model.pth"))
            print(f"  ✓ 保存最佳模型 (IoU: {best_val_iou:.4f})")

        if (epoch + 1) % 10 == 0:
            checkpoint_with_history = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "best_val_iou": best_val_iou
            }
            torch.save(
                checkpoint_with_history,
                os.path.join(save_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            )
            print(f"  检查点已保存到: checkpoint_epoch_{epoch + 1}.pth")

    plot_training_history(history, os.path.join(save_dir, "training_history.png"))

    with open(os.path.join(save_dir, "training_config.json"), "w") as f:
        json.dump({
            "num_classes": num_classes,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "best_val_iou": best_val_iou,
            "model_path": model_path
        }, f, indent=2)

    print("\n" + "=" * 50)
    print(f"训练完成！最佳验证IoU: {best_val_iou:.4f}")
    print(f"模型保存在: {save_dir}")
    print("=" * 50)

    return model, processor, history


if __name__ == "__main__":
    train_image_dir = "F:/桌面/OpenWUSU512/train/images"
    train_mask_dir = "F:/桌面/OpenWUSU512/train/labels"
    val_image_dir = "F:/桌面/OpenWUSU512/val/images"
    val_mask_dir = "F:/桌面/OpenWUSU512/val/labels"
    
    resume_checkpoint = "./checkpoints/best_model.pth"
    use_resume = False

    if use_resume and Path(resume_checkpoint).exists():
        print(f"从检查点恢复训练: {resume_checkpoint}\n")
        model, processor, history = finetune_mask2former(
            train_image_dir=train_image_dir,
            train_mask_dir=train_mask_dir,
            val_image_dir=val_image_dir,
            val_mask_dir=val_mask_dir,
            num_classes=13,
            epochs=200,
            batch_size=2,
            learning_rate=5e-5,
            resume_from_checkpoint=resume_checkpoint
        )
    else:
        print("从头开始训练\n")
        model, processor, history = finetune_mask2former(
            train_image_dir=train_image_dir,
            train_mask_dir=train_mask_dir,
            val_image_dir=val_image_dir,
            val_mask_dir=val_mask_dir,
            num_classes=13,
            epochs=200,
            batch_size=2,
            learning_rate=5e-5
        )
