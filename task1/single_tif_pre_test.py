import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor
from PIL import Image
import rasterio
import matplotlib.patches as mpatches

print("=" * 50)
print("开始处理4通道遥感图像")
print("=" * 50)

image_path = r"F:\桌面\OpenWUSU512\images\HS15_0.tif"
print(f"\n1. 加载图像: {image_path}")
with rasterio.open(image_path) as src:
    image = src.read().astype(np.float32)
    print(f"   图像形状: {image.shape}")
    print(f"   数据类型: {image.dtype}")
    print(f"   值范围: [{image.min():.2f}, {image.max():.2f}]")

h, w = image.shape[1], image.shape[2]

rgb = image[:3, :, :]

if rgb.max() > 10:
    p2, p98 = np.percentile(rgb, (2, 98))
    rgb_normalized = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
else:
    rgb_normalized = rgb

rgb_img = Image.fromarray((np.transpose(rgb_normalized, (1, 2, 0)) * 255).astype(np.uint8))
print(f"   RGB转换完成，值范围: [0, 255]")

print(f"\n2. 加载Mask2Former模型...")
local_model_path = r"C:\Users\MECHREV\.cache\huggingface\hub\models--facebook--mask2former-swin-base-ade-semantic\snapshots\23a817b665ef6eb6943f7e3bfa3355b6e9ee6995"
processor = AutoImageProcessor.from_pretrained(local_model_path, local_files_only=True)
model = Mask2FormerForUniversalSegmentation.from_pretrained(local_model_path, local_files_only=True)
model.eval()
print("   模型加载完成 (ADE20K 语义分割)")

print(f"\n3. 开始推理...")
inputs = processor(images=rgb_img, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
print("   推理完成")

print(f"\n4. 后处理分割结果...")
seg = processor.post_process_semantic_segmentation(outputs, target_sizes=[(h, w)])[0].cpu().numpy()

unique_classes = np.unique(seg)
print(f"   检测到 {len(unique_classes)} 个类别: {unique_classes}")

id_to_label = model.config.id2label
for class_id in unique_classes:
    if class_id != 0:
        label_name = id_to_label.get(class_id, f"Unknown-{class_id}")
        pixel_count = np.sum(seg == class_id)
        percentage = pixel_count / (h * w) * 100
        print(f"   类别 {class_id}: {label_name}, 像素数: {pixel_count}, 占比: {percentage:.2f}%")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))

ax1.imshow(rgb_img)
ax1.set_title('原始RGB图像', fontsize=12, fontproperties='SimHei')
ax1.axis('off')

colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(unique_classes))))
color_map = np.zeros((seg.shape[0], seg.shape[1], 4))
class_colors = {}
for idx, obj_id in enumerate(unique_classes):
    if obj_id != 0:
        mask = seg == obj_id
        color_map[mask] = colors[idx % len(colors)]
        class_colors[obj_id] = colors[idx % len(colors)]

im2 = ax2.imshow(color_map)
ax2.set_title(f'分割结果 ({len(unique_classes[unique_classes != 0])}个类别)', fontsize=12, fontproperties='SimHei')
ax2.axis('off')

ax3.imshow(rgb_img)
ax3.imshow(color_map, alpha=0.5)
ax3.set_title('叠加效果', fontsize=12, fontproperties='SimHei')
ax3.axis('off')

legend_patches = []
for class_id in sorted(unique_classes):
    if class_id != 0 and class_id in class_colors:
        label_name = id_to_label.get(class_id, f"Unknown-{class_id}")
        pixel_count = np.sum(seg == class_id)
        percentage = pixel_count / (h * w) * 100
        patch = mpatches.Patch(
            color=class_colors[class_id],
            label=f'{label_name} ({percentage:.1f}%)'
        )
        legend_patches.append(patch)

if legend_patches:
    ax3.legend(
        handles=legend_patches,
        loc='upper left',
        bbox_to_anchor=(1.02, 1),
        title='类别图例',
        fontsize=8,
        title_fontsize=10,
        prop={'family': 'SimHei'}
    )

plt.suptitle('Mask2Former ADE20K 遥感图像分割结果', fontsize=14, fontproperties='SimHei', y=1.02)
plt.tight_layout()
plt.savefig('segmentation_result.png', dpi=150, bbox_inches='tight')
print("\n5. 可视化结果已保存为 segmentation_result.png")

plt.show()

print(f"\n{'=' * 50}")
print(f"处理完成！检测到 {len(unique_classes[unique_classes != 0])} 个有效类别")
print(f"{'=' * 50}")
