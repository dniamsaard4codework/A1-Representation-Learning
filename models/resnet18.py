"""ResNet-18 from scratch (He et al., 2015), adapted for CIFAR-10.

Exercise 1.6 asks us to implement the residual block and ResNet-18 ourselves. The
``ResidualBlock`` lives in its own file (``residual_block.py``); this module
assembles them into ResNet-18.

This is the standard CIFAR variant: a 3x3 stride-1 stem (instead of ImageNet's
7x7/2 + maxpool, which would throw away too much of a 32x32 image), then four
stages of two basic blocks each.
"""

import torch.nn as nn

from .residual_block import ResidualBlock


class ResNet18(nn.Module):
    """ResNet-18 for CIFAR-10 (32x32 inputs), built from ``ResidualBlock``s."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # 4 stages; the first block of stages 2-4 downsamples with stride 2.
        self.layer1 = self._make_layer(64,  64,  2, stride=1)
        self.layer2 = self._make_layer(64,  128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, in_ch, out_ch, n_blocks, stride):
        # First block handles the (possible) channel/stride change; the rest are
        # plain identity-shortcut blocks.
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(n_blocks - 1):
            layers.append(ResidualBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)
