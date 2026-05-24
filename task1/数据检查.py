import numpy as np
from pathlib import Path
from PIL import Image
import rasterio

image_dir = Path("F:/桌面/OpenWUSU512/train/images")
mask_dir = Path("F:/桌面/OpenWUSU512/train/labels")

class_12_images = []
total_images = 0

print("开始扫描包含第12类的图像...")
print("=" * 80)

for mask_file in mask_dir.glob("*"):
    if not (mask_file.suffix.lower() in ['.png', '.tif', '.tiff', '.jpg', '.jpeg']):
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

        if 12 in np.unique(mask):
            class_12_pixel_count = np.sum(mask == 12)

            image_file = image_dir / mask_file.name
            if not image_file.exists():
                image_file = image_dir / mask_file.with_suffix('.tif').name

            class_12_images.append({
                'image_name': mask_file.name,
                'image_path': str(image_file) if image_file.exists() else 'Not Found',
                'class_12_pixels': int(class_12_pixel_count),
                'mask_shape': mask.shape
            })

    except Exception as e:
        print(f"处理 {mask_file.name} 时出错: {e}")

print(f"\n总共扫描了 {total_images} 张图像")
print(f"包含第12类的图像: {len(class_12_images)} 张")
print("\n" + "=" * 80)
print(f"{'序号':<6}{'文件名':<30}{'第12类像素数':<15}{'图像尺寸':<15}{'状态':<15}")
print("=" * 80)

for idx, info in enumerate(class_12_images, 1):
    status = "✓ 存在" if info['image_path'] != 'Not Found' else "✗ 缺失"
    print(f"{idx:<6}{info['image_name']:<30}{info['class_12_pixels']:<15,}{str(info['mask_shape']):<15}{status:<15}")

print("=" * 80)

if class_12_images:
    total_class_12_pixels = sum(info['class_12_pixels'] for info in class_12_images)
    avg_pixels = total_class_12_pixels / len(class_12_images)

    print(f"\n统计信息:")
    print(f"  总像素数: {total_class_12_pixels:,}")
    print(f"  平均每张图像: {avg_pixels:,.0f} 像素")
    print(f"  最少像素: {min(info['class_12_pixels'] for info in class_12_images):,}")
    print(f"  最多像素: {max(info['class_12_pixels'] for info in class_12_images):,}")

    sorted_by_pixels = sorted(class_12_images, key=lambda x: x['class_12_pixels'], reverse=True)
    print(f"\n第12类像素最多的前5张图像:")
    for idx, info in enumerate(sorted_by_pixels[:5], 1):
        print(f"  {idx}. {info['image_name']} - {info['class_12_pixels']:,} 像素")

    print(f"\n第12类像素最少的前5张图像:")
    for idx, info in enumerate(sorted_by_pixels[-5:], 1):
        print(f"  {idx}. {info['image_name']} - {info['class_12_pixels']:,} 像素")

    output_file = Path("/task1/class_12_images.txt")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"包含第12类的图像列表 (共{len(class_12_images)}张)\n")
        f.write("=" * 80 + "\n\n")
        for idx, info in enumerate(class_12_images, 1):
            f.write(f"{idx}. {info['image_name']}\n")
            f.write(f"   路径: {info['image_path']}\n")
            f.write(f"   第12类像素数: {info['class_12_pixels']:,}\n")
            f.write(f"   图像尺寸: {info['mask_shape']}\n\n")

    print(f"\n详细列表已保存到: {output_file}")
else:
    print("\n⚠️  警告: 没有找到任何包含第12类的图像！")
    print("   这说明训练数据中根本没有第12类的样本。")
