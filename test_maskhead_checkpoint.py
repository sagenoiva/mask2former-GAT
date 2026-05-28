import sys
import os
sys.path.append(os.path.dirname(__file__))

import torch
from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation, SwinConfig
from task2.get_pre_model import MaskHead

backbone_config = SwinConfig(
    image_size=512,
    num_channels=4,
    patch_size=4,
    embed_dim=128,
    depths=[2, 2, 18, 2],
    num_heads=[4, 8, 16, 32],
    window_size=12,
    drop_path_rate=0.3,
    out_features=["stage1", "stage2", "stage3", "stage4"],
)

config = Mask2FormerConfig(
    backbone_config=backbone_config,
    num_queries=100,
    num_labels=13,
    ignore_value=255,
    class_weight=2.0,
    mask_weight=5.0,
    dice_weight=5.0,
    hidden_dim=256,
    dimensionality=2,
    no_object_weight=0.1,
    use_pretrained_weights=False,
)

CHECKPOINT_PATH = "task1/checkpoints/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_maskhead_weights(mask_head: MaskHead, checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    mask_head_state = mask_head.state_dict()
    matched_keys = []
    unmatched = []

    for key, value in state_dict.items():
        if key.startswith("model.pixel_level_module."):
            new_key = key.replace("model.pixel_level_module.", "pixel_level_module.")
            if new_key in mask_head_state:
                mask_head_state[new_key] = value
                matched_keys.append(new_key)
        elif key.startswith("model.transformer_module."):
            new_key = key.replace("model.transformer_module.", "transformer.")
            if new_key in mask_head_state:
                mask_head_state[new_key] = value
                matched_keys.append(new_key)

    for key, value in state_dict.items():
        if (key.startswith("pixel_level_module.") or key.startswith("transformer.")):
            if key in mask_head_state and key not in matched_keys:
                mask_head_state[key] = value
                matched_keys.append(key)

    for k in mask_head_state:
        if k not in matched_keys:
            unmatched.append(k)

    mask_head.load_state_dict(mask_head_state, strict=False)

    print(f"已加载检查点: {checkpoint_path}")
    print(f"  epoch: {checkpoint.get('epoch', '?')}")
    print(f"  best_val_iou: {checkpoint.get('best_val_iou', '?'):.4f}" if 'best_val_iou' in checkpoint else "")
    print(f"  matched keys: {len(matched_keys)}")
    print(f"  unmatched keys in MaskHead: {len(unmatched)}")
    if unmatched:
        print(f"    (unmatched: {unmatched[0]}, ...)")


def main():
    print(f"使用设备: {DEVICE}")
    print()

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"检查点不存在: {CHECKPOINT_PATH}")
        return

    mask_head = MaskHead(config)
    load_maskhead_weights(mask_head, CHECKPOINT_PATH)
    mask_head.to(DEVICE)
    mask_head.eval()

    total_params = sum(p.numel() for p in mask_head.parameters())
    trainable_params = sum(p.numel() for p in mask_head.parameters() if p.requires_grad)
    print(f"\nMaskHead 参数量: {total_params:,} (可训练: {trainable_params:,})")
    print()

    dummy_input = torch.randn(1, 4, 512, 512).to(DEVICE)

    print("开始前向传播 (输入: [1, 4, 512, 512])...")
    with torch.no_grad():
        output = mask_head(dummy_input)

    print(f"\n输出类型: {type(output)}")
    print(f"输出层数: {len(output)}")
    for i, t in enumerate(output):
        print(f"  layer {i}: shape={t.shape}, dtype={t.dtype}, min={t.min().item():.4f}, max={t.max().item():.4f}, mean={t.mean().item():.4f}")

    _verify_weights(mask_head)


def _verify_weights(mask_head: MaskHead):
    print("\n" + "=" * 60)
    print("参数加载验证")
    print("=" * 60)

    random_head = MaskHead(config)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    ckpt_state = checkpoint["model_state_dict"]

    sample_keys = [
        "pixel_level_module.encoder.encoder.layers.0.blocks.0.attention.output.dense.weight",
        "pixel_level_module.decoder.mask_projection.weight",
        "transformer.decoder.layers.0.self_attn.out_proj.weight",
        "transformer.decoder.layers.0.cross_attn.out_proj.weight",
    ]

    ckpt_to_local = {}
    for ckpt_k in ckpt_state:
        local_k = ckpt_k
        if ckpt_k.startswith("model.pixel_level_module."):
            local_k = ckpt_k.replace("model.pixel_level_module.", "pixel_level_module.")
        elif ckpt_k.startswith("model.transformer_module."):
            local_k = ckpt_k.replace("model.transformer_module.", "transformer.")
        ckpt_to_local[local_k] = ckpt_k

    all_ok = True
    for sample_key in sample_keys:
        ckpt_key = ckpt_to_local.get(sample_key, sample_key)
        ckpt_val = ckpt_state.get(ckpt_key)
        random_val = random_head.state_dict().get(sample_key)
        loaded_val = mask_head.state_dict().get(sample_key)

        if ckpt_val is None or random_val is None or loaded_val is None:
            print(f"  SKIP: {sample_key} (key not found in checkpoint/local)")
            continue

        random_match = torch.allclose(random_val, ckpt_val)
        loaded_match = torch.allclose(loaded_val.cpu(), ckpt_val)

        status = "OK" if (loaded_match and not random_match) else "FAIL"
        if status == "FAIL":
            all_ok = False

        print(f"  [{status}] {sample_key}")
        print(f"         随机初始化 == 检查点: {random_match}")
        print(f"         加载后参数  == 检查点: {loaded_match}")

    print()
    if all_ok:
        print("结论: 所有抽样参数已成功从检查点加载到 MaskHead")
    else:
        print("结论: 存在参数加载异常，请检查")


def run_real_image(image_path: str):
    import numpy as np
    import rasterio
    import matplotlib.pyplot as plt

    print(f"使用设备: {DEVICE}")
    print(f"输入图像: {image_path}")

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"检查点不存在: {CHECKPOINT_PATH}")
        return
    if not os.path.exists(image_path):
        print(f"图像不存在: {image_path}")
        return

    mask_head = MaskHead(config)
    load_maskhead_weights(mask_head, CHECKPOINT_PATH)
    mask_head.to(DEVICE)
    mask_head.eval()

    with rasterio.open(image_path) as src:
        image_data = src.read().astype(np.float32)  # [C, H, W]
    print(f"图像形状: {image_data.shape}")

    p2, p98 = np.percentile(image_data, (2, 98))
    image_norm = np.clip((image_data - p2) / (p98 - p2 + 1e-6), 0, 1)

    input_tensor = torch.from_numpy(image_norm).float().unsqueeze(0).to(DEVICE)  # [1, C, H, W]
    print(f"输入 tensor: {input_tensor.shape}")

    print("开始前向传播...")
    with torch.no_grad():
        output = mask_head(input_tensor)

    masks_logits = output[-1]  # [1, 100, 128, 128] last decoder layer
    masks_prob = masks_logits.sigmoid().squeeze(0).cpu().numpy()  # [100, 128, 128]

    print(f"掩码概率范围: [{masks_prob.min():.4f}, {masks_prob.max():.4f}]")

    activations = masks_prob.sum(axis=(1, 2))
    active_count = (activations > 1.0).sum()
    print(f"激活 > 1.0 的 query 数: {active_count} / 100")

    flat_masks = masks_prob.reshape(100, -1)  # [100, 128*128]
    corr = np.corrcoef(flat_masks)  # [100, 100] 两两相关系数
    np.fill_diagonal(corr, 0)
    max_corr = corr.max(axis=1)  # 每个 query 与其他 query 的最大相关性
    mean_pairwise_corr = corr[np.triu_indices(100, 1)].mean()
    print(f"两两掩码相关系数均值: {mean_pairwise_corr:.4f}")
    print(f"最高相关系数: {corr.max():.4f}")
    distinct_count = (max_corr < 0.99).sum()
    print(f"独立 query 数 (与其他最大相关 < 0.99): {distinct_count}")

    unique_patterns = {}
    for i in range(100):
        key = tuple((flat_masks[i] > 0.5).astype(np.int8))
        if key not in unique_patterns:
            unique_patterns[key] = []
        unique_patterns[key].append(i)
    print(f"唯一二值模式数 (threshold=0.5): {len(unique_patterns)}")

    top_n = 25
    top_indices = np.argsort(activations)[::-1][:top_n]

    fig, axes = plt.subplots(6, 5, figsize=(15, 18))

    rgb = image_norm[:3].transpose(1, 2, 0)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Input RGB (ch0-2)", fontsize=8)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(image_norm[3], cmap="gray")
    axes[0, 1].set_title("Channel 4 (NIR)", fontsize=8)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(activations.reshape(10, 10), cmap="hot", aspect="auto")
    axes[0, 2].set_title("Query activations\n(reshaped 10x10)", fontsize=8)
    axes[0, 2].axis("off")

    axes[0, 3].text(0.1, 0.7, f"mean corr: {mean_pairwise_corr:.4f}", fontsize=9, transform=axes[0, 3].transAxes)
    axes[0, 3].text(0.1, 0.5, f"max corr: {corr.max():.4f}", fontsize=9, transform=axes[0, 3].transAxes)
    axes[0, 3].text(0.1, 0.3, f"unique patterns: {len(unique_patterns)}", fontsize=9, transform=axes[0, 3].transAxes)
    axes[0, 3].text(0.1, 0.1, f"distinct queries: {distinct_count}", fontsize=9, transform=axes[0, 3].transAxes)
    axes[0, 3].axis("off")

    axes[0, 4].axis("off")

    for idx, qi in enumerate(top_indices[:25]):
        r, c = divmod(idx + 5, 5)
        ax = axes[r, c]
        mask_display = masks_prob[qi]
        vmax_val = max(mask_display.max(), 0.01)
        ax.imshow(mask_display, cmap="jet", vmin=0, vmax=vmax_val)
        ax.set_title(f"Q{qi} act={activations[qi]:.0f}\nmax_corr={max_corr[qi]:.3f}", fontsize=6)
        ax.axis("off")

    plt.suptitle(f"MaskHead output (last layer, top {top_n} queries) - {os.path.basename(image_path)}", fontsize=11)
    plt.tight_layout()
    save_path = "mask_output.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"可视化结果已保存: {save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None, help="TIFF 图像路径")
    args = parser.parse_args()

    if args.image:
        run_real_image(args.image)
    else:
        main()
