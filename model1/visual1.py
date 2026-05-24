import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader
from pathlib import Path
from model1.dataset1 import RemoteSensingDataset
from model1.model1 import FullModule1
import warnings
from model1.train1 import custom_collate_fn
warnings.filterwarnings('ignore')


class Visualizer:
    """训练结果可视化工具"""

    def __init__(self, checkpoint_path: str, num_class: int = 13):
        """
        Args:
            checkpoint_path: 模型检查点路径
            num_class: 类别数量
        """
        self.checkpoint_path = checkpoint_path
        self.num_class = num_class
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        print(f"正在加载检查点：{checkpoint_path}")
        self.checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.history = self.checkpoint['history']

        print("正在加载模型...")
        self.model = FullModule1(
            in_channels=4,
            num_class=num_class,
        )
        self.model.load_state_dict(self.checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        print(f"✓ 模型加载完成，设备：{self.device}")
        print(f"✓ 已训练 epoch 数：{len(self.history['train_loss'])}")
        print(f"✓ 最佳验证 acc: {max(self.history['val_acc']):.4f}")
        print("-" * 60)

    def plot_loss_curves(self, save_path: str = None, show: bool = True):
        """绘制 Loss 和 acc 曲线"""
        print("\n正在绘制 Loss 曲线...")

        epochs = range(1, len(self.history['train_loss']) + 1)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        ax1 = axes[0]
        ax1.plot(epochs, self.history['train_loss'], 'b-o', label='Train Loss', linewidth=2, markersize=4)
        ax1.plot(epochs, self.history['val_loss'], 'r-s', label='Val Loss', linewidth=2, markersize=4)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle='--')

        min_val_loss_idx = np.argmin(self.history['val_loss'])
        min_val_loss = self.history['val_loss'][min_val_loss_idx]
        ax1.annotate(f'Min: {min_val_loss:.4f}\n@ Epoch {min_val_loss_idx + 1}',
                     xy=(min_val_loss_idx + 1, min_val_loss),
                     xytext=(min_val_loss_idx + 1 - 3, min_val_loss + 0.1),
                     arrowprops=dict(arrowstyle='->', color='red'),
                     fontsize=9, bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

        ax2 = axes[1]
        ax2.plot(epochs, self.history['val_acc'], 'g-o', label='Val acc', linewidth=2, markersize=4)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('acc', fontsize=12)
        ax2.set_title('Validation acc', fontsize=14, fontweight='bold')
        ax2.legend(loc='lower right', fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle='--')

        max_acc_idx = np.argmax(self.history['val_acc'])
        max_acc = self.history['val_acc'][max_acc_idx]
        ax2.annotate(f'Max: {max_acc:.4f}\n@ Epoch {max_acc_idx + 1}',
                     xy=(max_acc_idx + 1, max_acc),
                     xytext=(max_acc_idx + 1 - 3, max_acc - 0.05),
                     arrowprops=dict(arrowstyle='->', color='blue'),
                     fontsize=9, bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))

        ax3 = axes[2]
        gap = [v - t for v, t in zip(self.history['val_loss'], self.history['train_loss'])]
        ax3.bar(epochs, gap, color='orange', alpha=0.6, label='Generalization Gap')
        ax3.axhline(y=np.mean(gap), color='red', linestyle='--', linewidth=2, label=f'Mean Gap: {np.mean(gap):.4f}')
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Loss Gap (Val - Train)', fontsize=12)
        ax3.set_title('Generalization Gap Analysis', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Loss 曲线已保存到：{save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_confusion_matrix(self, data_loader: DataLoader, save_dir: str = None, show: bool = True):
        """绘制混淆矩阵"""
        print("\n正在计算预测结果...")
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, masks, class_labels in data_loader:
                images = images.to(self.device)
                masks = [m.to(self.device) for m in masks]
                class_labels=[c.to(self.device) for c in class_labels]
                targets_flat = torch.cat(class_labels, dim=0)

                outputs = self.model(images,masks)
                preds = torch.argmax(outputs, dim=1).cpu()

                all_preds.append(preds)
                all_targets.append(targets_flat.cpu())

        all_preds = torch.cat(all_preds, dim=0).flatten()
        all_targets = torch.cat(all_targets, dim=0).flatten()

        print(f"✓ 共处理 {len(all_targets)} 个样本")

        cm = confusion_matrix(all_targets, all_preds, labels=list(range(self.num_class)))

        print("\n正在绘制绝对数量版混淆矩阵...")
        plt.figure(figsize=(16, 14))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='YlGnBu',
            xticklabels=[f'C{i}' for i in range(self.num_class)],
            yticklabels=[f'C{i}' for i in range(self.num_class)],
            linewidths=0.5,
            linecolor='gray',
            cbar_kws={'label': 'Number of Samples'}
        )
        plt.title('Confusion Matrix (Absolute Counts)', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=14, labelpad=10)
        plt.ylabel('True Label', fontsize=14, labelpad=10)
        plt.xticks(rotation=45, ha='right', fontsize=10)
        plt.yticks(rotation=0, fontsize=10)
        plt.tight_layout()

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            path1 = save_dir / 'confusion_matrix_absolute.png'
            plt.savefig(path1, dpi=300, bbox_inches='tight')
            print(f"✓ 绝对数量版已保存到：{path1}")

        if show:
            plt.show()
        else:
            plt.close()

        print("\n正在绘制归一化百分比版混淆矩阵...")
        cm_sum = cm.sum(axis=1, keepdims=True)
        cm_percent = cm / (cm_sum + 1e-6) * 100

        plt.figure(figsize=(16, 14))
        sns.heatmap(
            cm_percent,
            annot=True,
            fmt='.1f',
            cmap='RdYlGn_r',
            xticklabels=[f'Class {i}' for i in range(self.num_class)],
            yticklabels=[f'Class {i}' for i in range(self.num_class)],
            linewidths=0.5,
            linecolor='gray',
            cbar_kws={'label': 'Percentage (%)'},
            vmin=0,
            vmax=100
        )
        plt.title('Normalized Confusion Matrix (Row Percentage)', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=14, labelpad=10)
        plt.ylabel('True Label', fontsize=14, labelpad=10)
        plt.xticks(rotation=45, ha='right', fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()

        if save_dir:
            save_dir = Path(save_dir)
            path2 = save_dir / 'confusion_matrix_normalized.png'
            plt.savefig(path2, dpi=300, bbox_inches='tight')
            print(f"✓ 归一化版已保存到：{path2}")

        if show:
            plt.show()
        else:
            plt.close()

        self._print_detailed_stats(cm)

        print("\n=== 分类报告 ===")
        unique_labels = torch.unique(all_targets).cpu().numpy()
        print(classification_report(
            all_targets,
            all_preds,
            labels=unique_labels,
            target_names=[f'Class {i}' for i in unique_labels],
            digits=4
        ))

    def _print_detailed_stats(self, cm):
        """打印各类别详细统计"""
        print("\n=== 各类别详细统计 ===")
        print(f"{'类别':<8} {'总数':<8} {'正确':<8} {'准确率':<10} {'主要误判':<20}")
        print("-" * 60)

        for i in range(self.num_class):
            total = cm[i].sum()
            correct = cm[i, i]
            accuracy = correct / (total + 1e-6) * 100

            row_errors = cm[i].copy()
            row_errors[i] = 0
            most_confused = row_errors.argmax()
            confused_count = row_errors.max()

            if total > 0:
                print(f"Class {i:<5d} {total:<8d} {correct:<8d} {accuracy:>7.2f}%    "
                      f"→ Class {most_confused:2d} ({confused_count}次)")
            else:
                print(f"Class {i:<5d} {'N/A':<8s} {'N/A':<8s} {'N/A':>7s}    {'无样本':<20s}")


def main():
    """主函数"""
    config = {
        'checkpoint_path': r'checkpoints\fullmodule1_train\latest_model.pth',
        'data_dir': r'F:\桌面\test',
        'num_class': 13,
        'batch_size': 2,
        'num_workers': 4,
        'save_dir': r'checkpoints\fullmodule1_train\visualization',
    }

    print("=" * 60)
    print("遥感图像分割训练结果可视化工具")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备：{device}")

    print("\n1. 加载模型和训练历史...")
    visualizer = Visualizer(
        checkpoint_path=config['checkpoint_path'],
        num_class=config['num_class']
    )

    print("\n2. 加载测试数据集...")
    test_dataset = RemoteSensingDataset(
        root_dir=config['data_dir'],
        split='test'
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True,
        collate_fn=custom_collate_fn
    )

    print(f"✓ 测试集大小：{len(test_dataset)}")

    print("\n3. 绘制 Loss 曲线...")
    loss_save_path = Path(config['save_dir']) / 'loss_curves_detailed.png'
    visualizer.plot_loss_curves(save_path=loss_save_path, show=True)

    print("\n4. 绘制混淆矩阵...")
    visualizer.plot_confusion_matrix(
        data_loader=test_loader,
        save_dir=config['save_dir'],
        show=True
    )

    print("\n" + "=" * 60)
    print("可视化完成！所有结果已保存到:", config['save_dir'])
    print("=" * 60)


if __name__ == '__main__':
    main()
