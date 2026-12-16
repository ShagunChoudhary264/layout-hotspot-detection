import torch.nn as nn


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class HotspotCNN(nn.Module):
    """Small CNN: 12x12 -> 6x6 -> 3x3, then one hotspot score per clip."""

    def __init__(self, channels=32):
        super().__init__()
        self.net = nn.Sequential(
            block(channels, 32), block(32, 32), nn.MaxPool2d(2),
            block(32, 64), block(64, 64), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.5), nn.Linear(64 * 9, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)
