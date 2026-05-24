from typing import Optional, Dict, List
import numpy as np
from torch.utils.data import DataLoader
from model1.model1 import FullModule1
from model1.loss_function1 import RemoteSensingLoss
import torch
import os
from tqdm import tqdm


class Trainer:
    def __init__(self,
                 in_channels: int,
                 num_class: int,
                 lr: float = 1e-4,
                 weight_decay: float = 1e-5,
                 model: str = 'FullModule1',
                 ):
        if model=='FullModule1':
            self.model=FullModule1(in_channels,num_class)

        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        self.num_class=num_class
        self.criterion=RemoteSensingLoss().to(self.device)
        self.optimizer=torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_acc': []
        }

    def train_epoch(self, train_loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        pbar=tqdm(train_loader,desc="Training",leave=True)
        for batch_idx, (images, masks, class_labels) in enumerate(pbar):
            # 移动数据到设备
            images = images.to(self.device)
            masks=[m.to(self.device) for m in masks]
            class_labels = [c.to(self.device) for c in class_labels]
            targets_flat = torch.cat(class_labels, dim=0)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(images, masks)

            # 计算损失 - 使用类别标签作为 target
            loss = self.criterion(outputs, targets_flat)

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # 更新参数
            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            num_batches += 1

            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                print(f"Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / num_batches
        return avg_loss

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        all_preds = []
        all_targets = []

        for images, masks, class_labels in val_loader:
            images = images.to(self.device)
            masks = [m.to(self.device) for m in masks]
            class_labels=[c.to(self.device) for c in class_labels]
            targets_flat = torch.cat(class_labels, dim=0)

            outputs = self.model(images, masks)

            loss = self.criterion(outputs, targets_flat)

            total_loss += loss.item()
            num_batches += 1

            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(targets_flat.cpu())

        avg_loss = total_loss / max(num_batches, 1)

        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        acc = self._calculate_accuracy(all_preds, all_targets)

        return {
            'val_loss': avg_loss,
            'val_acc': acc
        }

    def _calculate_accuracy(self, preds, targets) -> float:
        correct = (preds == targets).sum().item()
        total = targets.numel()
        return correct / total if total > 0 else 0.0

    def train(
            self,
            train_loader: DataLoader,
            val_loader: Optional[DataLoader] = None,
            num_epochs: int = 100,
            save_dir: str = 'checkpoints',
            save_best: bool = True,
            early_stop_patience: int = 20,
            resume: bool = True  # 新增参数：是否自动恢复训练
    ):
        """
        完整训练流程

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器（可选）
            num_epochs: 训练轮数
            save_dir: 模型保存目录
            save_best: 是否只保存最佳模型
            early_stop_patience: 早停耐心值
            resume: 是否自动从 save_dir 恢复训练（默认 True）
        """
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 自动查找断点文件
        resume_from = None
        if resume:
            latest_checkpoint = os.path.join(save_dir, 'latest_model.pth')
            if os.path.exists(latest_checkpoint):
                resume_from = latest_checkpoint
                print(f"发现断点文件：{resume_from}")
            else:
                print(f"在 {save_dir} 中未发现断点文件，将从头开始训练")
        
        # 如果有断点续训路径，加载检查点
        start_epoch = 0
        # 初始化最佳指标
        best_val_loss = float('inf')
        best_val_acc = 0.0
        
        if resume_from is not None:
            print(f"从断点恢复训练：{resume_from}")
            self.load_checkpoint(resume_from)
            
            # 从 history 中获取已经训练的 epoch 数
            if 'train_loss' in self.history and len(self.history['train_loss']) > 0:
                start_epoch = len(self.history['train_loss'])
                print(f"已训练 {start_epoch} 个 epoch，将继续训练")
            
            # 从 history 中更新最佳指标（覆盖默认值）
            if len(self.history.get('val_loss', [])) > 0:
                best_val_loss = min(self.history['val_loss'])
            
            if len(self.history.get('val_acc', [])) > 0:
                best_val_acc = max(self.history['val_acc'])
            
            print(f"加载的最佳验证 loss: {best_val_loss:.4f}")
            print(f"加载的最佳验证准确率：{best_val_acc:.4f}")
            print("-" * 60)

        patience_counter = 0

        print(f"开始训练，共 {num_epochs} 个 epoch")
        print(f"设备：{self.device}")
        print(f"模型参数量：{sum(p.numel() for p in self.model.parameters()):,}")
        print("-" * 60)

        for epoch in range(start_epoch, num_epochs):
            print(f"\nEpoch [{epoch + 1}/{num_epochs}]")

            # 训练
            train_loss = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)

            print(f"Train Loss: {train_loss:.4f}")

            # 验证
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                self.history['val_loss'].append(val_metrics['val_loss'])
                self.history['val_acc'].append(val_metrics['val_acc'])

                print(f"Val Loss: {val_metrics['val_loss']:.4f}, Val Acc: {val_metrics['val_acc']:.4f}")

                # 更新学习率
                self.scheduler.step(val_metrics['val_loss'])

                # 保存最佳模型
                if save_best and val_metrics['val_loss'] < best_val_loss:
                    best_val_loss = val_metrics['val_loss']
                    best_val_acc = val_metrics['val_acc']
                    self.save_checkpoint(os.path.join(save_dir, 'best_model.pth'))
                    print(f"✓ 保存最佳模型 (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.4f})")
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                # 每个 epoch 结束后保存最新的检查点（方便断点续训）
                self.save_checkpoint(os.path.join(save_dir, 'latest_model.pth'))
            else:
                # 没有验证集时，定期保存
                if (epoch + 1) % 10 == 0:
                    self.save_checkpoint(os.path.join(save_dir, f'model_epoch_{epoch + 1}.pth'))
                
                # 同样保存最新检查点
                self.save_checkpoint(os.path.join(save_dir, 'latest_model.pth'))

            # 早停判断
            if patience_counter >= early_stop_patience:
                print(f"\n早停触发！连续 {early_stop_patience} 个 epoch 验证集未提升")
                break

        print("\n" + "=" * 60)
        print("训练完成！")
        print(f"最佳验证 loss: {best_val_loss:.4f}")
        print(f"最佳验证准确率：{best_val_acc:.4f}")
        print(f"模型已保存到：{save_dir}")

    def save_checkpoint(self, path: str):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history
        }
        torch.save(checkpoint, path)
        print(f"模型已保存至：{path}")

    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint.get('history', {})
        print(f"模型已从 {path} 加载")
        return checkpoint
