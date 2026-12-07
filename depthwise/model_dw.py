"""Depthwise-separable counterpart of SmallCNN for the second-architecture gate.

stem 3x3 conv 3->24, then three blocks of depthwise 3x3 + pointwise 1x1 (24->48, 48->96, 96->128), each conv
followed by BatchNorm and ReLU, max-pool after blocks 1 and 2 (as SmallCNN after conv2 and conv3), global average
pool, linear head. 21,488 weights (stem 648, depthwise 1,512, pointwise 18,048, fc 1,280).
"""
import torch
import torch.nn as nn

STEM, WIDTHS = 24, (48, 96, 128)
LAYERS = ("stem", "dw1", "pw1", "dw2", "pw2", "dw3", "pw3", "fc")
DW, PW = ("dw1", "dw2", "dw3"), ("pw1", "pw2", "pw3")
POOL_AFTER = ("pw1", "pw2")


class DWSepCNN(nn.Module):
    def __init__(self, num_classes: int = 10, stem: int = STEM, widths: tuple = WIDTHS):
        super().__init__()
        self.stem = nn.Conv2d(3, stem, 3, padding=1, bias=False)
        self.bn_stem = nn.BatchNorm2d(stem)
        c = stem
        for i, o in enumerate(widths, start=1):
            setattr(self, f"dw{i}", nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False))
            setattr(self, f"bn_dw{i}", nn.BatchNorm2d(c))
            setattr(self, f"pw{i}", nn.Conv2d(c, o, 1, bias=False))
            setattr(self, f"bn_pw{i}", nn.BatchNorm2d(o))
            c = o
        self.fc = nn.Linear(c, num_classes)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = torch.relu(self.bn_stem(self.stem(x)))
        for i in (1, 2, 3):
            x = torch.relu(getattr(self, f"bn_dw{i}")(getattr(self, f"dw{i}")(x)))
            x = torch.relu(getattr(self, f"bn_pw{i}")(getattr(self, f"pw{i}")(x)))
            if i < 3:
                x = self.pool(x)
        return self.fc(x.mean((2, 3)))
