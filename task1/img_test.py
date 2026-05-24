import torch
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

print("正在加载模型...")

local_model_path = r"C:\Users\MECHREV\.cache\huggingface\hub\models--facebook--mask2former-swin-tiny-coco-panoptic\snapshots\df6b1142ff50c3276559d9d78f35f6a579c75a77"
processor = AutoImageProcessor.from_pretrained(local_model_path)
model = Mask2FormerForUniversalSegmentation.from_pretrained(local_model_path)
print("模型加载完成！")

image = Image.open("test.jpg")
print(f"图像尺寸: {image.size}")

inputs = processor(images=image, return_tensors="pt")
print("开始推理...")

with torch.no_grad():
    outputs = model(**inputs)

result = processor.post_process_panoptic_segmentation(
    outputs, target_sizes=[image.size[::-1]]
)[0]

segmentation_map = result["segmentation"]
segments_info = result["segments_info"]

print(f"推理完成！")
print(f"检测到 {len(segments_info)} 个物体")

for i, segment in enumerate(segments_info):
    obj_id = segment.get('id', segment.get('label_id', segment.get('category_id', 'N/A')))
    obj_area = segment.get('area', segment.get('pixel_count', 'N/A'))
    print(f"  物体 {i+1}: ID={obj_id}, 面积={obj_area} 像素")

seg_np = segmentation_map.numpy()
np.save("../segmentation_map.npy", seg_np)
print("分割结果已保存为 segmentation_map.npy")

unique_ids = np.unique(seg_np)
unique_ids = unique_ids[unique_ids != 0]

num_objects = len(unique_ids)
colors = plt.cm.tab20(np.linspace(0, 1, max(20, num_objects)))

color_map = np.zeros((seg_np.shape[0], seg_np.shape[1], 4))
for idx, obj_id in enumerate(unique_ids):
    mask = seg_np == obj_id
    color_map[mask] = colors[idx % len(colors)]

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

axes[0].imshow(image)
axes[0].set_title('Original Image', fontsize=14)
axes[0].axis('off')

axes[1].imshow(image)
axes[1].imshow(color_map, alpha=0.5)
axes[1].set_title(f'Segmentation Result ({num_objects} objects)', fontsize=14)
axes[1].axis('off')

legend_patches = []
for idx, obj_id in enumerate(unique_ids[:15]):
    patch = mpatches.Patch(color=colors[idx % len(colors)], label=f'ID: {obj_id}')
    legend_patches.append(patch)

if num_objects > 15:
    legend_patches.append(mpatches.Patch(color='gray', label=f'... and {num_objects - 15} more'))

axes[1].legend(handles=legend_patches, loc='upper left', bbox_to_anchor=(1.05, 1), 
               title='Objects', fontsize=8, title_fontsize=10)

plt.tight_layout()
plt.savefig('../segmentation_result.png', dpi=150, bbox_inches='tight')
print("可视化结果已保存为 segmentation_result.png")

plt.show()
