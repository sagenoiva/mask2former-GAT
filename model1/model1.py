import torch
from torch_geometric.nn import GATConv
from torch import nn


class GATLayer(nn.Module):
    def __init__(self,in_channels,out_channels=1024,num_heads=4):
        super().__init__()
        self.gat1=GATConv(in_channels,out_channels,heads=num_heads,dropout=0.1)
        self.gat2=GATConv(out_channels*num_heads,out_channels,heads=num_heads,dropout=0.1)
        self.gat3=GATConv(out_channels*num_heads,out_channels,heads=1,dropout=0.1)
        self.norm = nn.LayerNorm(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self,x,edge_index):
        x = self.gat1(x, edge_index)
        x = self.gat2(x, edge_index)
        x = self.gat3(x, edge_index)
        x = self.norm(x)
        out = self.relu(x)
        return out

class FullModule1(nn.Module):
    def __init__(self, in_channels,num_class=13,mask_threshold=0.5,):
        super().__init__()
        self.mask_threshold = mask_threshold
        self.gat_layer=GATLayer(in_channels)
        hidden_dim = 1024
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_class)
        )


    def get_object(self, x: torch.Tensor, masks: tuple[torch.FloatTensor]):
        """
        从每个样本中提取对象特征
        Args:
            x: 特征图 [batch_size, C, H, W]
            masks: len(tuple)=9(transformer decoder层数),每个torch张量为(batch_size, num_queries, height, width)
        Returns:
            node_features: [B, num_queries , channels] - 所有样本的所有对象特征
        """
        masks_last = masks[-1]  # (B, Q, H, W) 原始 logits

        # sigmoid + threshold → 0/1 二值掩码
        masks_sigmoid= masks_last.sigmoid()
        masks_binary = (masks_sigmoid > self.mask_threshold).float()
        masks= masks_binary * masks_sigmoid

        # 若 mask 和特征图空间尺寸不一致则插值
        if masks.shape[2:] != x.shape[2:]:
            masks = nn.functional.interpolate(
                masks, size=x.shape[2:], mode='bilinear', align_corners=False
            )

        # 广播相乘求和，除以每个 mask 的像素数得到均值
        # x: (B,C,H,W) → (B,1,C,H,W); mask: (B,Q,H,W) → (B,Q,1,H,W)
        masked_sum = (x.unsqueeze(1) * masks.unsqueeze(2)).sum(dim=[3, 4]) # (B, Q, C, H, W)
        mask_count = masks_binary.sum(dim=[2, 3]).unsqueeze(2)
        node_features = masked_sum / (mask_count + 1e-8)


        return node_features,masks_binary

    def forward(self, x: torch.Tensor, masks: tuple[torch.FloatTensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 输入图像 [batch_size, C_in, H, W]
            masks: Tuple[torch.Tensor, ...] - 每个样本的对象掩码列表
        Returns:
            outputs: [B, num_class] - 所有对象的类别预测
        """

        # 提取对象特征
        node, mask = self.get_object(x, masks)  # [B, num_queries, C]
        B, Q, C = node.shape

        # 构建全连接图 edge_index，每个 batch 独立建图并加偏移
        base_edges = torch.arange(Q, device=node.device, dtype=torch.long)
        edge_src = base_edges.repeat_interleave(Q)     # [Q*Q]
        edge_dst = base_edges.repeat(Q)                 # [Q*Q]
        base_edge_index = torch.stack([edge_src, edge_dst], dim=0)  # [2, Q*Q]

        edge_list = []
        for b in range(B):
            edge_list.append(base_edge_index + b * Q)
        batch_edge_index = torch.cat(edge_list, dim=1)  # [2, B*Q*Q]

        # GAT 图推理
        x_flat = node.reshape(B * Q, C)                 # [B*Q, C]
        x_gat = self.gat_layer(x_flat, batch_edge_index)  # [B*Q, 1024]

        # 分类头
        cls_out = self.cls_head(x_gat)                  # [B*Q, num_class]
        out = cls_out.reshape(B, Q, -1)                 # [B, num_queries, num_class]

        return out, mask
