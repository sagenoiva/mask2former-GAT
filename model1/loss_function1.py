import torch
import torch.nn as nn
import torch.nn.functional as F


class RemoteSensingLoss(nn.Module):
    """
    CrossEntropy
    """

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, pred, target):
        return self.ce(pred, target)



