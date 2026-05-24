import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

print("=" * 50)
print("开始下载 ADE20K 模型（使用国内镜像）")
print("=" * 50)

model_name = "facebook/mask2former-swin-base-ade-semantic"
print(f"\n模型名称: {model_name}")
print("正在下载 image processor...")
processor = AutoImageProcessor.from_pretrained(model_name)
print("✓ Image processor 下载完成")

print("\n正在下载模型...")
model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name)
print("✓ 模型下载完成")

print(f"\n{'=' * 50}")
print("下载完成！")
print(f"{'=' * 50}")
