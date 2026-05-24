import numpy as np
from pathlib import Path
from PIL import Image
import rasterio
from collections import defaultdict

image_dir = Path("F:/桌面/OpenWUSU512/val/images")
mask_dir = Path("F:/桌面/OpenWUSU512/val/labels")

class_stats = defaultdict(lambda: {'pixels': [], 'count': 0})

print("开始统计每个类别的像素分布...")
print("=" * 60)

processed_count = 0
for image_file in image_dir.glob("*.tif"):
    mask_file = mask_dir / image_file.name

    if not mask_file.exists():
        continue

    try:
        with rasterio.open(image_file) as src:
            image_data = src.read().astype(np.float32)

        mask_img = Image.open(mask_file)
        if mask_img.mode == 'P':
            mask = np.array(mask_img)
        elif mask_img.mode == 'L':
            mask = np.array(mask_img)
        else:
            mask = np.array(mask_img.convert('L'))

        unique_classes = np.unique(mask)

        for cls in unique_classes:
            if cls == 0:
                continue

            class_mask = (mask == cls)

            for channel in range(4):
                channel_pixels = image_data[channel][class_mask]

                if len(channel_pixels) > 0:
                    class_stats[cls][f'ch{channel}_sum'] = class_stats[cls].get(f'ch{channel}_sum', 0) + np.sum(
                        channel_pixels)
                    class_stats[cls][f'ch{channel}_sum_sq'] = class_stats[cls].get(f'ch{channel}_sum_sq', 0) + np.sum(
                        channel_pixels ** 2)
                    class_stats[cls]['count'] += len(channel_pixels)

        processed_count += 1
        if processed_count % 50 == 0:
            print(f"已处理 {processed_count} 张图像...")

    except Exception as e:
        print(f"处理 {image_file.name} 时出错: {e}")

print(f"\n总共处理了 {processed_count} 张图像")
print("\n" + "=" * 80)
print(f"{'类别':<8}", end="")
for ch in range(4):
    print(f"{'通道' + str(ch) + ' 均值':<15}{'通道' + str(ch) + ' 标准差':<15}", end="")
print(f"{'像素总数':<12}")
print("=" * 80)

for cls_id in sorted(class_stats.keys()):
    stats = class_stats[cls_id]
    total_pixels = stats['count']

    if total_pixels == 0:
        continue

    print(f"{cls_id:<8}", end="")

    for channel in range(4):
        sum_key = f'ch{channel}_sum'
        sum_sq_key = f'ch{channel}_sum_sq'

        if sum_key in stats and sum_sq_key in stats:
            mean = stats[sum_key] / total_pixels
            variance = (stats[sum_sq_key] / total_pixels) - (mean ** 2)
            std = np.sqrt(max(0, variance))

            print(f"{mean:<15.4f}{std:<15.4f}", end="")
        else:
            print(f"{'N/A':<15}{'N/A':<15}", end="")

    print(f"{total_pixels:<12}")

print("=" * 80)

output_file = "类别图谱.py"
with open(output_file.replace('.py', '_statistics.txt'), 'w', encoding='utf-8') as f:
    f.write("遥感图像各类别4通道像素统计\n")
    f.write("=" * 80 + "\n\n")

    for cls_id in sorted(class_stats.keys()):
        stats = class_stats[cls_id]
        total_pixels = stats['count']

        if total_pixels == 0:
            continue

        f.write(f"类别 {cls_id}:\n")
        f.write(f"  总像素数: {total_pixels}\n")

        for channel in range(4):
            sum_key = f'ch{channel}_sum'
            sum_sq_key = f'ch{channel}_sum_sq'

            if sum_key in stats and sum_sq_key in stats:
                mean = stats[sum_key] / total_pixels
                variance = (stats[sum_sq_key] / total_pixels) - (mean ** 2)
                std = np.sqrt(max(0, variance))

                f.write(f"  通道 {channel}: 均值={mean:.4f}, 标准差={std:.4f}\n")

        f.write("\n")

print(f"\n详细统计结果已保存到: {output_file.replace('.py', '_statistics.txt')}")
