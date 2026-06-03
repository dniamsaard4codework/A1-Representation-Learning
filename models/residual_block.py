"""The ResNet basic block (He et al., 2015) — the unit ResNet-18 is built from.

Exercise 1.6 asks for the residual block with a skip connection. Each block learns
a residual ``F(x)`` and adds the input back, so the gradient has a direct path to
earlier layers and the block can fall back to the identity if the extra depth is
not useful. Kept in its own file (one class per file).
"""

import torch.nn as nn


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions plus a skip connection.

    When the spatial size or channel count changes (``stride != 1`` or
    ``in_ch != out_ch``), the shortcut uses a 1x1 conv (+BN) to match shapes;
    otherwise it is a parameter-free identity.
    """

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # The defining line: add the (possibly projected) input back in. ReLU is
        # applied *after* the addition so the skip path stays linear.
        out = out + self.shortcut(x)
        return self.relu(out)
