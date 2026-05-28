from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
from transformers import SwinConfig
import torch
from torch import nn

backbone_configs = {
            "swin_tiny": {
                "embed_dim": 96,
                "depths": [2, 2, 6, 2],
                "num_heads": [3, 6, 12, 24],
            },
            "swin_small": {
                "embed_dim": 96,
                "depths": [2, 2, 18, 2],
                "num_heads": [3, 6, 12, 24],
            },
            "swin_base": {
                "embed_dim": 128,
                "depths": [2, 2, 18, 2],
                "num_heads": [4, 8, 16, 32],
            }
        }

backbone_cfg=backbone_configs["swin_base"]

backbone_config = SwinConfig(
            image_size=512,
            num_channels=4,
            patch_size=4,
            embed_dim=backbone_cfg["embed_dim"],
            depths=backbone_cfg["depths"],
            num_heads=backbone_cfg["num_heads"],
            window_size=7,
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


class MaskHead(nn.Module):
    def __init__(self, config: Mask2FormerConfig):
        super().__init__()
        model=Mask2FormerForUniversalSegmentation(config)

        self.pixel_level_module = model.model.pixel_level_module
        self.transformer = model.model.transformer_module


    def forward(self, pixel_values):
        # Backbone 提取特征
        # feature_maps 已经是对应 out_features (stage1-4) 的 [B, C, H, W] 列表
        backbone_outputs = self.pixel_level_module.encoder(pixel_values)
        features = backbone_outputs.feature_maps
        print(f"Backbone 输出特征数量: {len(features)}")
        for i, f in enumerate(features):
            print(f"Stage {i + 1} 形状: {f.shape}")

        # Pixel Decoder 处理特征
        # 输出包含 mask_features (用于生成掩膜) 和 multi_scale_features (用于 attention)
        pixel_decoder_out = self.pixel_level_module.decoder(features)
        mask_features = pixel_decoder_out['mask_features'] # [batch, C, H, W]
        multi_scale_features = pixel_decoder_out['multi_scale_features'] # list([batch, C, H, W])

        # 准备 Transformer Decoder 的输入
        # 扩展 queries 的 batch 维度 [100, 256] -> [Batch, 100, 256]
        decoder_output=self.transformer(multi_scale_features=multi_scale_features,mask_features=mask_features)

        mask_queries_logits=decoder_output['masks_queries_logits']
        print(type(mask_queries_logits),len(mask_queries_logits))

        return mask_queries_logits


if __name__ == '__main__':
    mask_head = MaskHead(config)

    # 构造随机输入 (Batch=2, 通道=4, 512x512)
    dummy_input = torch.randn(2,4, 512, 512)

    # 前向传播
    output_masks = mask_head(dummy_input)

    print(f"输入形状: {dummy_input.shape}")
    print(f"输出掩膜形状: {len(output_masks)}")
    print(f"输出掩膜形状: {output_masks[0].shape}")

