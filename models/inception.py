"""The Inception block — the core building unit of GoogLeNet (Szegedy et al., 2014).

Instead of committing to a single kernel size, an Inception block runs a 1x1, a
3x3, and a 5x5 convolution plus a pooling branch in parallel and concatenates
their outputs along the channel dimension. The 1x1 "reduction" convolutions in
front of the 3x3 and 5x5 branches are the cheap-but-clever trick that keeps the
parameter count low. This implementation is the one from the lab notebook
(adapted from kuangliu's pytorch-cifar).
"""

import torch
import torch.nn as nn


class Inception(nn.Module):
    """A single Inception block with four parallel branches.

    Parameters
    ----------
    in_planes : int
        Number of input channels.
    n1x1 : int
        Output channels of the direct 1x1 branch.
    n3x3red, n3x3 : int
        Reduction (1x1) and output channels of the 3x3 branch.
    n5x5red, n5x5 : int
        Reduction (1x1) and output channels of the 5x5 branch (implemented as two
        stacked 3x3 convs, which has the same receptive field as a 5x5 but fewer
        parameters).
    pool_planes : int
        Output channels of the pooling branch's 1x1 projection.
    """

    def __init__(self, in_planes, n1x1, n3x3red, n3x3, n5x5red, n5x5, pool_planes):
        super().__init__()

        # Branch 1: direct 1x1 conv (captures point-wise features).
        self.b1 = nn.Sequential(
            nn.Conv2d(in_planes, n1x1, kernel_size=1),
            nn.BatchNorm2d(n1x1),
            nn.ReLU(True),
        )

        # Branch 2: 1x1 reduction -> 3x3 conv (local patterns).
        self.b2 = nn.Sequential(
            nn.Conv2d(in_planes, n3x3red, kernel_size=1),
            nn.BatchNorm2d(n3x3red),
            nn.ReLU(True),
            nn.Conv2d(n3x3red, n3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n3x3),
            nn.ReLU(True),
        )

        # Branch 3: 1x1 reduction -> two 3x3 convs (≈ a 5x5 receptive field).
        self.b3 = nn.Sequential(
            nn.Conv2d(in_planes, n5x5red, kernel_size=1),
            nn.BatchNorm2d(n5x5red),
            nn.ReLU(True),
            nn.Conv2d(n5x5red, n5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(n5x5),
            nn.ReLU(True),
            nn.Conv2d(n5x5, n5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(n5x5),
            nn.ReLU(True),
        )

        # Branch 4: 3x3 max-pool -> 1x1 projection (spatial hierarchy).
        self.b4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(in_planes, pool_planes, kernel_size=1),
            nn.BatchNorm2d(pool_planes),
            nn.ReLU(True),
        )

    def forward(self, x):
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        y4 = self.b4(x)
        # Concatenate along the channel axis: the block's output depth is the sum
        # of the four branch depths.
        return torch.cat([y1, y2, y3, y4], 1)
