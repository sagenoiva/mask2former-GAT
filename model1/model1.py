from typing import List,Tuple
import torch
from torch.nn import MaxPool2d
from torch_geometric.nn import GATConv
from torch import nn


class DoubleConv(nn.Module):
     def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv = nn.Sequential(
            self.conv1, self.bn1, self.relu,
            self.conv2, self.bn2, self.relu
        )
     def forward(self, x):
        return self.conv(x)

class GATLayer(nn.Module):
    def __init__(self,in_channels,out_channels,num_heads=4):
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
    def __init__(self, in_channels, num_class, mask_threshold=0.5):
        super().__init__()
        self.conv1=DoubleConv(in_channels,64)
        self.conv2=DoubleConv(64,128)
        self.conv3=DoubleConv(128,256)
        self.conv4=DoubleConv(256,512)
        self.conv5=DoubleConv(512,1020)
        self.max_pool=MaxPool2d(2,2)
        self.gat=GATLayer(1024,1024)
        self.mask_threshold = mask_threshold

        self.cls_head=nn.Linear(1024,num_class)

    def get_object(self, x: torch.Tensor, masks: Tuple[torch.Tensor]) -> torch.Tensor:
        """
        从每个样本中提取对象特征
        Args:
            x: 特征图 [batch_size, C, H, W]
            masks: List[Tensor[num_obj_i, H, W]] - 每个样本的对象掩码列表
        Returns:
            node_features: [total_nodes, channels] - 所有样本的所有对象特征
        """
        batch_size = len(masks)
        node_features_list = []

        for b in range(batch_size):
            mask_b = masks[b]  # [num_obj_b, H, W]
            num_objects = mask_b.shape[0]

            # 获取当前样本的特征图
            x_b = x[b:b+1]  # [1, C, H_x, W_x]

            # 如果 mask 和特征图大小不一致，需要插值
            if mask_b.shape[1:] != x_b.shape[2:]:
                mask_b_interp = nn.functional.interpolate(
                    mask_b.unsqueeze(0),  # [1, num_obj, H, W]
                    size=x_b.shape[2:],
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)  # [num_obj, H_x, W_x]
            else:
                mask_b_interp = mask_b

            H, W = mask_b_interp.shape[1], mask_b_interp.shape[2]

            sample_features = []
            for obj_idx in range(num_objects):
                obj_mask = mask_b_interp[obj_idx:obj_idx+1, :, :]  # [1, H_x, W_x]
                obj_mask_binary = (obj_mask > self.mask_threshold).float()

                # 计算外接矩形
                row_sum = torch.sum(obj_mask_binary, dim=2)  # [1, H]
                col_sum = torch.sum(obj_mask_binary, dim=1)  # [1, W]
                rows_with_obj = torch.where(row_sum > 0)[1]
                cols_with_obj = torch.where(col_sum > 0)[1]

                if len(rows_with_obj) > 0 and len(cols_with_obj) > 0:
                    y_min = rows_with_obj.min().float() / H
                    y_max = rows_with_obj.max().float() / H
                    x_min = cols_with_obj.min().float() / W
                    x_max = cols_with_obj.max().float() / W
                else:
                    y_min, y_max, x_min, x_max = 0.0, 0.0, 0.0, 0.0

                # 提取对象特征（加权平均）
                weighted_sum = torch.sum(x_b * obj_mask.unsqueeze(1), dim=[2, 3])
                mask_sum = torch.sum(obj_mask) + 1e-8
                obj_feature = weighted_sum / mask_sum  # [C]

                # 拼接位置信息
                rect_coords = torch.stack([y_min, y_max, x_min, x_max], dim=-1).unsqueeze(0)
                enhanced_feature = torch.cat([obj_feature, rect_coords], dim=1)  # [1, C+4]

                sample_features.append(enhanced_feature)

            if sample_features:
                sample_features_stacked = torch.cat(sample_features, dim=0)  # [num_obj_b, C+4]
                node_features_list.append(sample_features_stacked)

        # 连接所有样本的对象特征
        node_features = torch.cat(node_features_list, dim=0)  # [total_nodes, C+4]

        return node_features

    def forward(self, x: torch.Tensor, masks: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: 输入图像 [batch_size, C_in, H, W]
            masks: List[Tensor[num_obj_i, H, W]] - 每个样本的对象掩码列表
        Returns:
            outputs: [total_nodes, num_class] - 所有对象的类别预测
        """
        # Encoder
        x1 = self.conv1(x)
        x2 = self.max_pool(x1)
        x2 = self.conv2(x2)
        x3 = self.max_pool(x2)
        x3 = self.conv3(x3)
        x4 = self.max_pool(x3)
        x4 = self.conv4(x4)
        x5 = self.max_pool(x4)
        x5 = self.conv5(x5)

        # 提取对象特征
        node = self.get_object(x5, masks)  # [total_nodes, 1024]

        # 按样本分组处理
        x_list = []
        current_idx = 0

        # 需要从 masks 中获取每个样本的对象数量
        num_objects_per_sample = [m.shape[0] for m in masks]

        for num_nodes in num_objects_per_sample:
            if num_nodes == 0:
                continue

            node_i = node[current_idx:current_idx+num_nodes]  # [num_nodes, 1024]
            current_idx += num_nodes

            if num_nodes == 1:
                x_list.append(node_i)
                continue
            # 构建完全图的边
            edge_index = torch.arange(num_nodes, device=node.device, dtype=torch.long).repeat_interleave(num_nodes)
            edge_target = torch.arange(num_nodes, device=node.device, dtype=torch.long).repeat(num_nodes)
            edge_index = torch.stack([edge_index, edge_target], dim=0)

            # GAT 处理
            xi = self.gat(node_i, edge_index)  # [num_nodes, 1024]
            x_list.append(xi)
        x_out = torch.cat(x_list, dim=0)  # [total_nodes, 1024]

        # 分类头
        out = self.cls_head(x_out)  # [total_nodes, num_class]

        return out
