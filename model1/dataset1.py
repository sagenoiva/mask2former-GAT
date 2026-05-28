import torch
from torch.utils.data import Dataset, DataLoader
import rasterio
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import warnings
from rasterio.errors import NotGeoreferencedWarning
import shutil
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def split_data(root_dir,random_state):
    root_path = Path(root_dir)
    images_dir = root_path / 'images'
    labels_dir = root_path / 'labels'
    
    # 创建输出目录
    train_img_dir = root_path / 'train' / 'images'
    train_lbl_dir = root_path / 'train' / 'labels'
    val_img_dir = root_path / 'val' / 'images'
    val_lbl_dir = root_path / 'val' / 'labels'
    test_img_dir = root_path / 'test' / 'images'
    test_lbl_dir = root_path / 'test' / 'labels'
    
    # 创建目录结构
    for dir_path in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir, test_img_dir, test_lbl_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    img_files = {img.name for img in images_dir.glob('*.tif')}
    lbl_files = {lbl.name for lbl in labels_dir.glob('*.tif')}
    # 求交集
    valid_files = img_files & lbl_files
    
    if not valid_files:
        raise ValueError("没有找到有效的图像 - 标签对")
    
    # 构建配对列表
    valid_pairs = []
    for filename in sorted(valid_files):
        valid_pairs.append((images_dir / filename, labels_dir / filename))
    
    all_imgs, all_lbls = zip(*valid_pairs)
    all_imgs, all_lbls = list(all_imgs), list(all_lbls)

    train_val_imgs, test_imgs, train_val_lbls, test_lbls = train_test_split(
        all_imgs, all_lbls,
        test_size=0.1,
        random_state=random_state,
        shuffle=True
    )

    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        train_val_imgs, train_val_lbls,
        test_size=1/9,
        random_state=random_state,
        shuffle=True
    )

    def copy_files(img_paths, lbl_paths, img_dest_dir, lbl_dest_dir):
        if img_dest_dir.exists():
            for file in img_dest_dir.iterdir():
                if file.is_file():
                    file.unlink()
        if lbl_dest_dir.exists():
            for file in lbl_dest_dir.iterdir():
                if file.is_file():
                    file.unlink()
        for img_path, lbl_path in zip(img_paths, lbl_paths):
            shutil.copy2(img_path, img_dest_dir / img_path.name)
            shutil.copy2(lbl_path, lbl_dest_dir / lbl_path.name)

    copy_files(train_imgs, train_lbls, train_img_dir, train_lbl_dir)
    copy_files(val_imgs, val_lbls, val_img_dir, val_lbl_dir)
    copy_files(test_imgs, test_lbls, test_img_dir, test_lbl_dir)



class RemoteSensingDataset(Dataset):
    def __init__(self, root_dir: str, split='train'):
        """
        Args:
            root_dir: 数据集根目录，包含 images 和 labels 子目录
            split: 数据集类型 ('train', 'val', 'test')
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_paths = []
        self.label_paths = []

        images_dir = self.root_dir / split/'images'
        labels_dir = self.root_dir / split/'labels'

        image_files={img.name for img in images_dir.glob("*.tif")}
        for file_name in image_files:
            self.image_paths.append(images_dir/file_name)
            self.label_paths.append(labels_dir/file_name)


    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 读取图像
        with rasterio.open(self.image_paths[idx]) as src:
            image = src.read().astype(np.float32)

        # 读取标签
        with rasterio.open(self.label_paths[idx]) as src:
            label = src.read().astype(np.int64)

        # 转换为 tensor
        image = torch.from_numpy(image)

        # 拿到图像的通道数，即对象数
        num_objects=label.shape[0]

        # 创建对象掩码 [num_objects, H, W] 与类别 [num_objects]
        masks = np.zeros((num_objects, label.shape[1], label.shape[2]), dtype=np.float32)
        class_labels = np.zeros(num_objects, dtype=np.int64)
        for i in range(num_objects):
            unique_vals = np.unique(label[i])
            non_zero_vals = unique_vals[unique_vals != 0]
            if len(non_zero_vals) > 0:
                class_labels[i] = non_zero_vals[0]
                masks[i] = (label[i] == non_zero_vals[0]).astype(np.float32)
        # 二值 mask (0/1) 转为伪 logits: 1→10, 0→-10
        # 通过 get_object 的 sigmoid+threshold(0.5) 后可还原为二值
        masks = masks * 20 - 10
        mask_tensor = torch.from_numpy(masks)
        class_tensor = torch.from_numpy(class_labels)
        return image, mask_tensor, class_tensor
