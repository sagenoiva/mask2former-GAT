import numpy as np
from pathlib import Path
from PIL import Image
import rasterio

image_dir = Path("F:/桌面/OpenWUSU512/train/images")
mask_dir = Path("F:/桌面/OpenWUSU512/train/labels")

print("=" * 80)
print("检查1: 验证数据中的实际类别分布")
print("=" * 80)

all_classes_in_data = set()
class_pixel_counts = {}

for mask_file in mask_dir.glob("*"):
    if not (mask_file.suffix.lower() in ['.png', '.tif', '.tiff']):
        continue

    try:
        mask_img = Image.open(mask_file)
        if mask_img.mode == 'P':
            mask = np.array(mask_img)
        elif mask_img.mode == 'L':
            mask = np.array(mask_img)
        else:
            mask = np.array(mask_img.convert('L'))

        unique = np.unique(mask)
        all_classes_in_data.update(unique.tolist())

        for cls in unique:
            if cls not in class_pixel_counts:
                class_pixel_counts[cls] = 0
            class_pixel_counts[cls] += np.sum(mask == cls)

    except Exception as e:
        pass

print(f"\n数据中存在的类别ID: {sorted(all_classes_in_data)}")
print(f"类别数量: {len(all_classes_in_data)}")
print(f"\n各类别像素统计:")
for cls in sorted(class_pixel_counts.keys()):
    print(f"  类别 {cls}: {class_pixel_counts[cls]:,} 像素")

missing = set(range(13)) - all_classes_in_data
if missing:
    print(f"\n⚠️  缺失的类别: {sorted(missing)}")

print("\n" + "=" * 80)
print("检查2: 查看原始图像的像素值范围")
print("=" * 80)

sample_images = list(image_dir.glob("*.tif"))[:5]
for img_file in sample_images:
    with rasterio.open(img_file) as src:
        data = src.read().astype(np.float32)

    print(f"\n{img_file.name}:")
    for ch in range(4):
        print(
            f"  通道{ch}: min={data[ch].min():.2f}, max={data[ch].max():.2f}, mean={data[ch].mean():.2f}, std={data[ch].std():.2f}")

print("\n" + "=" * 80)
print("检查3: 随机抽取一个类别，查看其原始光谱值")
print("=" * 80)

test_class = 12 if 12 in all_classes_in_data else list(all_classes_in_data)[-1]
print(f"\n分析类别 {test_class} 的光谱特征:\n")

channel_stats = {ch: [] for ch in range(4)}
count = 0

for i, mask_file in enumerate(mask_dir.glob("*")):
    if count >= 50:
        break

    if not (mask_file.suffix.lower() in ['.png', '.tif', '.tiff']):
        continue

    image_file = image_dir / mask_file.name
    if not image_file.exists():
        continue

    try:
        mask_img = Image.open(mask_file)
        if mask_img.mode == 'P':
            mask = np.array(mask_img)
        elif mask_img.mode == 'L':
            mask = np.array(mask_img)
        else:
            mask = np.array(mask_img.convert('L'))

        if test_class not in np.unique(mask):
            continue

        with rasterio.open(image_file) as src:
            image_data = src.read().astype(np.float32)

        class_mask = (mask == test_class)

        for ch in range(4):
            pixels = image_data[ch][class_mask]
            if len(pixels) > 0:
                indices = np.random.choice(len(pixels), min(100, len(pixels)), replace=False)
                channel_stats[ch].extend(pixels[indices].tolist())

        count += 1

    except:
        pass

print(f"{'通道':<8}{'均值':<15}{'标准差':<15}{'最小值':<15}{'最大值':<15}")
print("-" * 70)
for ch in range(4):
    if channel_stats[ch]:
        values = np.array(channel_stats[ch])
        print(f"通道{ch:<6}{values.mean():<15.4f}{values.std():<15.4f}{values.min():<15.4f}{values.max():<15.4f}")

print("\n" + "=" * 80)
print("结论建议:")
print("=" * 80)

if len(all_classes_in_data) < 13:
    print(f"\n⚠️  问题1: 训练数据中只有 {len(all_classes_in_data)} 个类别，但模型设置为13类")
    print(f"   缺失的类别ID: {sorted(missing)}")
    print(f"   这会导致模型无法学习这些类别的特征！")

print(f"\n⚠️  问题2: 光谱相似度过高的可能原因:")
print(f"   1. 所有图像使用了动态归一化 (percentile clipping)")
print(f"      → 每张图独立归一化会消除类别间的光谱差异")
print(f"   2. 应该使用全局统计量进行归一化")
print(f"   3. 或者直接使用原始DN值，让模型自己学习")

print(f"\n建议修改 fine_tuning.py 中的数据预处理:")
print(f"   - 移除单图像的动态归一化")
print(f"   - 使用固定的全局均值和标准差")
print(f"   - 参考代码已在之前的对话中提供")
