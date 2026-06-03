"""The auxiliary (side) classifier used by GoogLeNet.

Exercise 1.3 asks us to add the two side classifiers from the original paper. The
authors attached these small heads partway through the network to inject gradient
signal into the middle layers (fighting the vanishing-gradient problem before
ResNet existed) and to act as a mild regularizer. Their losses are added to the
main loss with a weight of 0.3 each during training, and the heads are discarded
at inference time.
"""

import torch.nn as nn
import torch.nn.functional as F


class InceptionAux(nn.Module):
    """A GoogLeNet auxiliary classifier head.

    Structure follows Section 5 of the paper: 5x5 average pool (stride 3) -> 1x1
    conv to 128 channels -> FC(2048->1024) -> dropout(0.7) -> FC(1024->classes).

    Parameters
    ----------
    in_channels : int
        Channels of the feature map this head is attached to.
    num_classes : int
        Number of output classes.
    """

    def __init__(self, in_channels: int, num_classes: int = 10) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
        )
        # After the adaptive 4x4 pool below, the feature map is 128 x 4 x 4.
        self.fc1 = nn.Linear(128 * 4 * 4, 1024)
        self.dropout = nn.Dropout(0.7)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        # AdaptiveAvgPool to 4x4 keeps this head valid for any spatial size that
        # reaches it (the 224-input backbone produces 14x14 here).
        x = F.adaptive_avg_pool2d(x, (4, 4))
        x = self.conv(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x), inplace=True)
        x = self.dropout(x)
        x = self.fc2(x)
        return x
