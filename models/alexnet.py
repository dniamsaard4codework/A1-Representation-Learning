"""AlexNet (Krizhevsky et al., 2012) with an optional Local Response Normalization.

The classroom notebook used a plain AlexNet without LRN. Exercise 1.2 asks us to
add the Local Response Normalization described in the original paper and compare
the test-set results with and without it, so the ``use_lrn`` flag below toggles
exactly that. Everything else follows the lab's Module-API AlexNet.
"""

import torch
import torch.nn as nn


class AlexNet(nn.Module):
    """An AlexNet-style CNN for 3x224x224 inputs.

    Parameters
    ----------
    num_classes : int
        Number of output classes (10 for CIFAR-10).
    use_lrn : bool
        If True, insert ``nn.LocalResponseNorm`` after the first two
        convolutional stages, as in the 2012 paper. If False, the model is the
        plain version from the lab notebook (no LRN).

    Notes
    -----
    The LRN hyper-parameters ``size=5, alpha=1e-4, beta=0.75, k=2.0`` are the
    values reported in Section 3.3 of the AlexNet paper. Modern networks replace
    LRN with BatchNorm, so this is mostly an instructive comparison.
    """

    def __init__(self, num_classes: int = 10, use_lrn: bool = False) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_lrn = use_lrn

        # Local Response Normalization is applied right after the ReLU of the
        # first two conv layers in the paper; nn.Identity() makes it a no-op when
        # LRN is disabled so the forward pass stays identical in both branches.
        lrn1 = nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0) if use_lrn else nn.Identity()
        lrn2 = nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0) if use_lrn else nn.Identity()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            lrn1,
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            lrn2,
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        # Adaptive pool makes the feature map a fixed 6x6 regardless of input
        # size, so the classifier's first Linear layer always sees 256*6*6.
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
