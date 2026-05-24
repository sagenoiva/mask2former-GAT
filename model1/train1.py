import torch
from torch.utils.data import DataLoader
from model1.dataset1 import RemoteSensingDataset
from model1.trainer1 import Trainer
import warnings
from rasterio.errors import NotGeoreferencedWarning
from model1.dataset1 import split_data
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)



def main():
    """主训练函数"""
    config = {
        'root_dir': r'F:\桌面\test',
        'in_channels': 4,
        'num_class': 13,
        'batch_size': 2,
        'num_epochs': 50,
        'lr': 1e-4,
        'weight_decay': 1e-5,
        'num_workers': 4,
        'early_stop_patience': 20,
        'save_dir': 'checkpoints/fullmodule1_train',
        'random_state':42
    }

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备：{device}")

    split_data(config['root_dir'],config['random_state'])

    print("\n正在加载训练数据集...")
    train_dataset = RemoteSensingDataset(
        root_dir=config['root_dir'],
        split='train',
    )

    print("\n正在加载测试数据集...")
    val_dataset = RemoteSensingDataset(
        root_dir=config['root_dir'],
        split='val',
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate_fn  # 添加自定义 collate 函数
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True,
        collate_fn=custom_collate_fn  # 自定义 collate 函数
    )

    trainer = Trainer(
        in_channels=config['in_channels'],
        num_class=config['num_class'],
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        model='FullModule1'
    )

    print("开始训练")

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['num_epochs'],
        save_dir=config['save_dir'],
        save_best=True,
        early_stop_patience=config['early_stop_patience'],
        resume=True
    )

    print("\n训练完成！")

# TODO
def custom_collate_fn(batch):
    """
    自定义 collate 函数处理变长对象数量
    返回包含列表的字典，而不是尝试堆叠
    """
    images, masks, class_labels = zip(*batch)
    
    # 图像可以堆叠（假设大小相同）
    images = torch.stack(images, dim=0)  # [batch, C, H, W]
    
    # masks 和 class_labels 保持为列表，因为每个样本的对象数不同
    # masks: List[Tensor[num_obj_i, H, W]]
    # class_labels: List[Tensor[num_obj_i]]
    return images, list(masks), list(class_labels)


if __name__ == '__main__':
    main()
