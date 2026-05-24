"""
整合 pipeline：task2 MaskHead (掩码提取) -> model1 FullModule1 (对象分类)

流程：
  1. 加载 task1 微调好的 Mask2Former 权重到 MaskHead
  2. MaskHead 对输入图像提取 100 个掩码提案
  3. 对掩码进行后处理（二值化、过滤空掩码）
  4. 将后处理后的掩码送入 FullModule1 进行对象分类
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import numpy as np
import rasterio
from pathlib import Path
from tqdm import tqdm

from task2.get_pre_model import MaskHead, config as mask2former_config
from model1.model1 import FullModule1


class Mask2FormerToModel1Pipeline(nn.Module):
    """
    端到端 Pipeline: MaskHead 掩码提取 + FullModule1 对象分类
    """

    def __init__(
        self,
        mask2former_checkpoint: str = None,
        model1_checkpoint: str = None,
        num_class: int = 13,
        mask_threshold: float = 0.5,
        min_mask_pixels: int = 100,
        max_masks_per_image: int = 50,
        freeze_mask_head: bool = True,
    ):
        """
        Args:
            mask2former_checkpoint: task1 微调的 Mask2Former 检查点路径
            model1_checkpoint: model1 训练好的检查点路径
            num_class: 分类类别数
            mask_threshold: 掩码二值化阈值
            min_mask_pixels: 最小有效掩码像素数，低于此值的掩码被过滤
            max_masks_per_image: 每张图最大掩码数（过多会影响 GAT 效率）
            freeze_mask_head: 是否冻结 MaskHead 参数
        """
        super().__init__()

        self.mask_threshold = mask_threshold
        self.min_mask_pixels = min_mask_pixels
        self.max_masks_per_image = max_masks_per_image

        # === 1. 构建 MaskHead 并加载权重 ===
        self.mask_head = MaskHead(mask2former_config)

        if mask2former_checkpoint and os.path.exists(mask2former_checkpoint):
            self._load_mask2former_weights(mask2former_checkpoint)
            print(f"已加载 Mask2Former 权重: {mask2former_checkpoint}")
        else:
            print("未加载 Mask2Former 权重，使用随机初始化")

        if freeze_mask_head:
            for param in self.mask_head.parameters():
                param.requires_grad = False
            print("MaskHead 参数已冻结")

        # === 2. 构建 FullModule1 并加载权重 ===
        self.classifier = FullModule1(in_channels=4, num_class=num_class, mask_threshold=mask_threshold)

        if model1_checkpoint and os.path.exists(model1_checkpoint):
            checkpoint = torch.load(model1_checkpoint, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                self.classifier.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.classifier.load_state_dict(checkpoint)
            print(f"已加载 Model1 权重: {model1_checkpoint}")
        else:
            print("未加载 Model1 权重，使用随机初始化")

    def _load_mask2former_weights(self, checkpoint_path: str):
        """
        从 task1 微调的 Mask2Former 检查点加载权重到 MaskHead。
        MaskHead 只使用 pixel_level_module 和 transformer_module，
        因此只提取匹配的键。
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # task1 fine_tuning.py 保存的是整个 Mask2FormerForUniversalSegmentation 模型
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # 构建 MaskHead 的 state_dict
        mask_head_state = self.mask_head.state_dict()

        # 从完整模型中提取 pixel_level_module 和 transformer 的权重
        matched_keys = []
        unmatched_keys = []

        for key in state_dict:
            # task1 保存的模型键名格式: model.pixel_level_module.xxx / model.transformer_module.xxx
            if key.startswith('model.pixel_level_module.'):
                new_key = key.replace('model.pixel_level_module.', 'pixel_level_module.')
                if new_key in mask_head_state:
                    mask_head_state[new_key] = state_dict[key]
                    matched_keys.append(new_key)
            elif key.startswith('model.transformer_module.'):
                new_key = key.replace('model.transformer_module.', 'transformer.')
                if new_key in mask_head_state:
                    mask_head_state[new_key] = state_dict[key]
                    matched_keys.append(new_key)

        # 也尝试不带 model. 前缀的情况
        for key in state_dict:
            if key.startswith('pixel_level_module.') or key.startswith('transformer.'):
                if key in mask_head_state and key not in matched_keys:
                    mask_head_state[key] = state_dict[key]
                    matched_keys.append(key)

        self.mask_head.load_state_dict(mask_head_state, strict=False)
        print(f"MaskHead 权重加载完成，匹配 {len(matched_keys)} 个键")

    def postprocess_masks(
        self, mask_logits: torch.Tensor
    ) -> list:
        """
        对 MaskHead 输出的原始掩码 logits 进行后处理:
          1. Sigmoid 二值化
          2. 过滤面积过小的掩码
          3. 限制每张图最大掩码数

        Args:
            mask_logits: [batch, num_queries, H/4, W/4] MaskHead 原始输出

        Returns:
            masks_list: List[Tensor[num_obj_i, H, W]] - 每个样本的掩码列表
        """
        batch_size = mask_logits.shape[0]
        masks_list = []

        for b in range(batch_size):
            # sigmoid 得到概率
            masks_prob = torch.sigmoid(mask_logits[b])  # [num_queries, H/4, W/4]

            # 二值化
            binary_masks = (masks_prob > self.mask_threshold).float()  # [num_queries, H/4, W/4]

            # 过滤面积过小的掩码
            valid_indices = []
            for i in range(binary_masks.shape[0]):
                pixel_count = binary_masks[i].sum().item()
                if pixel_count >= self.min_mask_pixels:
                    valid_indices.append(i)

            if len(valid_indices) == 0:
                # 如果没有有效掩码，保留置信度最高的一个
                max_area_idx = binary_masks.sum(dim=(1, 2)).argmax().item()
                valid_indices = [max_area_idx]

            # 按面积排序，取最大的 max_masks_per_image 个
            valid_indices = sorted(
                valid_indices,
                key=lambda i: binary_masks[i].sum().item(),
                reverse=True
            )[:self.max_masks_per_image]

            # 提取有效掩码，使用概率值而非二值（保留软掩码信息）
            valid_masks = masks_prob[valid_indices]  # [num_obj, H/4, W/4]

            # 上采样到原始分辨率 (512x512) 以匹配 model1 输入
            # 使用 nearest 保持掩码边界的清晰性
            valid_masks = nn.functional.interpolate(
                valid_masks.unsqueeze(0),  # [1, num_obj, H/4, W/4]
                size=(512, 512),
                mode='nearest'
            ).squeeze(0)  # [num_obj, 512, 512]

            masks_list.append(valid_masks)

        return masks_list

    def forward(self, pixel_values: torch.Tensor):
        """
        端到端前向传播

        Args:
            pixel_values: [batch, 4, 512, 512] 输入图像

        Returns:
            class_predictions: [total_objects, num_class] 分类预测
            masks_list: List[Tensor[num_obj_i, 512, 512]] 掩码列表
        """
        # === Step 1: MaskHead 提取掩码 ===
        with torch.set_grad_enabled(not any(p.requires_grad for p in self.mask_head.parameters())):
            mask_output = self.mask_head(pixel_values)
            mask_logits = mask_output[0] if isinstance(mask_output, tuple) else mask_output

        # === Step 2: 掩码后处理 ===
        masks_list = self.postprocess_masks(mask_logits)

        # === Step 3: FullModule1 分类 ===
        class_predictions = self.classifier(pixel_values, masks_list)  # [total_objects, num_class]

        return class_predictions, masks_list


def load_tif_image(image_path: str) -> torch.Tensor:
    """加载 .tif 遥感图像并进行百分位归一化"""
    with rasterio.open(image_path) as src:
        image = src.read().astype(np.float32)  # [C, H, W]

    # 百分位归一化 (与 task1/fine_tuning.py 一致)
    p2, p98 = np.percentile(image, (2, 98))
    image = np.clip((image - p2) / (p98 - p2 + 1e-6), 0, 1)

    return torch.from_numpy(image)


def custom_collate_fn(batch):
    """处理变长对象数量的 collate 函数"""
    images, masks, class_labels = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, list(masks), list(class_labels)


# ======================== 推理模式 ========================

def inference(
    pipeline: Mask2FormerToModel1Pipeline,
    image_dir: str,
    device: str = 'cuda',
    batch_size: int = 1,
):
    """
    推理模式：对目录下所有 .tif 图像运行端到端 pipeline

    Args:
        pipeline: 端到端模型
        image_dir: 图像目录路径
        device: 计算设备
        batch_size: 批大小
    """
    pipeline.to(device)
    pipeline.eval()

    image_paths = sorted(Path(image_dir).glob('*.tif'))
    print(f"找到 {len(image_paths)} 张图像")

    results = []

    with torch.no_grad():
        pbar = tqdm(total=len(image_paths), desc="推理中")
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []
            for img_path in batch_paths:
                image = load_tif_image(str(img_path))
                batch_images.append(image)
            images = torch.stack(batch_images, dim=0).to(device)  # [B, 4, H, W]

            class_preds, masks_list = pipeline(images)

            # class_preds 是 [total_objects, num_class]，需要按样本切分
            pred_classes_all = torch.argmax(class_preds, dim=1).cpu().numpy()
            offset = 0
            for j, img_path in enumerate(batch_paths):
                num_obj = masks_list[j].shape[0]
                pred_classes = pred_classes_all[offset:offset + num_obj]
                offset += num_obj

                results.append({
                    'image_path': str(img_path),
                    'num_objects': len(pred_classes),
                    'pred_classes': pred_classes,
                    'masks': [masks_list[j].cpu()],
                })
                print(f"  {img_path.name}: 检测到 {len(pred_classes)} 个对象, 类别: {pred_classes}")
                pbar.update(1)
        pbar.close()

    return results


# ======================== 训练模式 ========================

def train(
    pipeline: Mask2FormerToModel1Pipeline,
    root_dir: str,
    num_epochs: int = 50,
    batch_size: int = 2,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    early_stop_patience: int = 20,
    save_dir: str = 'checkpoints/pipeline_train',
    device: str = 'cuda',
):
    """
    训练模式：使用数据集训练端到端 pipeline

    注意：默认 MaskHead 参数冻结，只训练 FullModule1。
         如果需要联合微调，设置 freeze_mask_head=False。

    Args:
        pipeline: 端到端模型
        root_dir: 数据集根目录 (需包含 train/val 子目录)
        其他参数: 训练超参数
    """
    from model1.dataset1 import RemoteSensingDataset, split_data
    from model1.loss_function1 import RemoteSensingLoss

    pipeline.to(device)

    # 只在数据尚未划分时执行分割，避免每次训练覆盖已有划分
    root_path = Path(root_dir)
    if not (root_path / 'train' / 'images').exists() or not any((root_path / 'train' / 'images').iterdir()):
        print("数据尚未划分，执行 train/val/test 分割...")
        split_data(root_dir, random_state=42)
    else:
        print("检测到已有划分数据，跳过 split_data")

    # 构建数据集
    train_dataset = RemoteSensingDataset(root_dir=root_dir, split='train')
    val_dataset = RemoteSensingDataset(root_dir=root_dir, split='val')

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate_fn,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=custom_collate_fn,
    )

    # 优化器（只训练非冻结参数）
    trainable_params = [p for p in pipeline.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    criterion = RemoteSensingLoss().to(device)

    # 训练历史
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_val_loss = float('inf')
    patience_counter = 0

    os.makedirs(save_dir, exist_ok=True)

    print(f"可训练参数量: {sum(p.numel() for p in trainable_params):,}")
    print(f"总参数量: {sum(p.numel() for p in pipeline.parameters()):,}")
    print(f"开始训练，共 {num_epochs} 个 epoch")

    for epoch in range(num_epochs):
        # === 训练 ===
        pipeline.train()
        # 确保 MaskHead 在冻结时保持 eval 模式
        if not any(p.requires_grad for p in pipeline.mask_head.parameters()):
            pipeline.mask_head.eval()

        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, gt_masks, class_labels in pbar:
            images = images.to(device)
            class_labels = [c.to(device) for c in class_labels]
            targets_flat = torch.cat(class_labels, dim=0)

            optimizer.zero_grad()

            # 使用真实掩码进行分类
            outputs = pipeline.classifier(images, gt_masks)

            loss = criterion(outputs, targets_flat)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        if num_batches == 0:
            print("警告: 训练集为空，请检查数据")
            break
        avg_train_loss = total_loss / num_batches
        history['train_loss'].append(avg_train_loss)

        # === 验证 ===
        pipeline.eval()
        val_loss = 0.0
        val_batches = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, gt_masks, class_labels in val_loader:
                images = images.to(device)
                class_labels = [c.to(device) for c in class_labels]
                targets_flat = torch.cat(class_labels, dim=0)

                outputs = pipeline.classifier(images, gt_masks)

                loss = criterion(outputs, targets_flat)
                val_loss += loss.item()
                val_batches += 1

                preds = torch.argmax(outputs, dim=1)
                all_preds.append(preds.cpu())
                all_targets.append(targets_flat.cpu())

        if val_batches == 0:
            print("警告: 验证集为空，跳过验证指标计算")
            avg_val_loss = float('inf')
            val_acc = 0.0
        else:
            avg_val_loss = val_loss / val_batches
            all_preds = torch.cat(all_preds, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
            val_acc = (all_preds == all_targets).float().mean().item()
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, "
              f"Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.4f}")

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'model_state_dict': pipeline.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'history': history,
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"  保存最佳模型 (Val Loss: {best_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # 保存最新检查点
        torch.save({
            'model_state_dict': pipeline.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'history': history,
        }, os.path.join(save_dir, 'latest_model.pth'))

        if patience_counter >= early_stop_patience:
            print(f"早停触发！连续 {early_stop_patience} 个 epoch 验证集未提升")
            break

    print("训练完成！")
    return history


# ======================== 单图推理演示 ========================

def demo_single_image():
    """单张图像推理演示"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    pipeline = Mask2FormerToModel1Pipeline(
        mask2former_checkpoint='task1/checkpoints/best_model.pth',
        num_class=13,
        freeze_mask_head=True,
    ).to(device)

    pipeline.eval()

    # 使用随机数据演示
    dummy_input = torch.randn(1, 4, 512, 512).to(device)

    with torch.no_grad():
        class_preds, masks = pipeline(dummy_input)

    pred_classes = torch.argmax(class_preds, dim=1)

    print(f"输入形状: {dummy_input.shape}")
    print(f"检测到 {len(masks[0])} 个对象")
    print(f"预测类别: {pred_classes.cpu().numpy()}")
    print(f"分类输出形状: {class_preds.shape}")


# ======================== 主入口 ========================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Mask2Former + Model1 端到端 Pipeline')
    parser.add_argument('--mode', type=str, default='demo', choices=['de mo', 'train', 'inference'],
                        help='运行模式: demo(演示), train(训练), inference(推理)')
    parser.add_argument('--mask2former-ckpt', type=str, default='task1/checkpoints/best_model.pth',
                        help='Mask2Former 检查点路径')
    parser.add_argument('--model1-ckpt', type=str, default=None,
                        help='Model1 检查点路径')
    parser.add_argument('--data-dir', type=str, default=r'F:\桌面\test',
                        help='数据集根目录 (train/inference 模式)')
    parser.add_argument('--image-dir', type=str, default=None,
                        help='推理图像目录 (inference 模式)')
    parser.add_argument('--num-epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save-dir', type=str, default='checkpoints/pipeline_train')
    parser.add_argument('--num-class', type=int, default=13)
    parser.add_argument('--freeze-mask-head', action='store_true', default=True,
                        help='冻结 MaskHead 参数')
    parser.add_argument('--no-freeze-mask-head', dest='freeze_mask_head', action='store_false',
                        help='不冻结 MaskHead 参数，联合微调')

    args = parser.parse_args()

    if args.mode == 'demo':
        demo_single_image()

    elif args.mode == 'train':
        pipeline = Mask2FormerToModel1Pipeline(
            mask2former_checkpoint=args.mask2former_ckpt,
            model1_checkpoint=args.model1_ckpt,
            num_class=args.num_class,
            freeze_mask_head=args.freeze_mask_head,
        )
        train(
            pipeline=pipeline,
            root_dir=args.data_dir,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_dir=args.save_dir,
        )

    elif args.mode == 'inference':
        pipeline = Mask2FormerToModel1Pipeline(
            mask2former_checkpoint=args.mask2former_ckpt,
            model1_checkpoint=args.model1_ckpt,
            num_class=args.num_class,
            freeze_mask_head=True,
        )
        image_dir = args.image_dir or os.path.join(args.data_dir, 'test', 'images')
        results = inference(pipeline, image_dir=image_dir)
        print(f"\n推理完成，共处理 {len(results)} 张图像")
