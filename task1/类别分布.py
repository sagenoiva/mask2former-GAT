import numpy as np
from pathlib import Path
from PIL import Image

mask_dir = Path("F:/桌面/OpenWUSU512/val/labels")
class_12_count = 0
total_pixels_class_12 = 0
total_images = 0
all_class_counts = {}

for mask_file in mask_dir.glob("*"):
    if not (mask_file.suffix.lower() in ['.png', '.tif', '.tiff']):
        continue

    total_images += 1
    try:
        mask_img = Image.open(mask_file)

        if mask_img.mode == 'P':
            mask = np.array(mask_img)
        elif mask_img.mode == 'L':
            mask = np.array(mask_img)
        else:
            mask = np.array(mask_img.convert('L'))

        unique_classes = np.unique(mask)

        for cls in unique_classes:
            if cls not in all_class_counts:
                all_class_counts[cls] = {'image_count': 0, 'pixel_count': 0}
            all_class_counts[cls]['image_count'] += 1
            all_class_counts[cls]['pixel_count'] += np.sum(mask == cls)

        if 12 in unique_classes:
            class_12_count += 1
            total_pixels_class_12 += np.sum(mask == 12)

    except Exception as e:
        print(f"处理 {mask_file.name} 时出错: {e}")

print(f"总图像数: {total_images}")
print(f"\n包含第12类的图像: {class_12_count}")
print(f"第12类总像素数: {total_pixels_class_12}")

if class_12_count > 0:
    print(f"第12类平均每张图像像素数: {total_pixels_class_12 / class_12_count:.0f}")

print(f"\n所有类别分布:")
for cls_id in sorted(all_class_counts.keys()):
    info = all_class_counts[cls_id]
    print(f"  类别 {cls_id}: {info['image_count']} 张图像, {info['pixel_count']} 像素")
