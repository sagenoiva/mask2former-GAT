import torch
import torch.nn as nn
import torch.nn.functional as F


class RemoteSensingLoss(nn.Module):
    """
    CrossEntropy with ignore_index=-100 忽略 padding 节点
    pred 支持 [B, Q, num_class] 或 [N, num_class]
    """

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, pred, target):
        if pred.dim() == 3:
            pred = pred.reshape(-1, pred.shape[-1])
        return self.ce(pred, target)



