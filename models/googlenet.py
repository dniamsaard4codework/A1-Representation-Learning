"""GoogLeNet / Inception-v1 (Szegedy et al., 2014), faithful to the paper.

The lab notebook shipped a CIFAR-sized GoogLeNet (32x32 input, a single 3x3 stem,
and no side classifiers). Exercise 1.3 asks for two fixes:

  1. Use the real ImageNet-style backbone (224x224 input, the 7x7/2 stem,
     1x1 + 3x3 convolutions, and the early max-pools) before the first Inception
     module.
  2. Add the two auxiliary side classifiers.

Both are implemented here. ``forward`` returns the three logits
``(main, aux1, aux2)`` during training so the engine can sum their losses, and
returns just the main logits at inference time.
"""

import torch
import torch.nn as nn

from .inception import Inception
from .aux_classifier import InceptionAux


class GoogLeNet(nn.Module):
    """GoogLeNet with the paper's 224x224 backbone and two auxiliary heads.

    Parameters
    ----------
    num_classes : int
        Number of output classes (10 for CIFAR-10).
    aux_logits : bool
        If True (default), build and use the two side classifiers during
        training. They are always ignored during evaluation.
    """

    def __init__(self, num_classes: int = 10, aux_logits: bool = True) -> None:
        super().__init__()
        self.aux_logits = aux_logits

        # --- ImageNet-style stem (224 -> 28 spatial) -------------------------
        # Conv 7x7/2 (224->112) -> MaxPool (112->56) -> 1x1 -> 3x3 (->192) ->
        # MaxPool (56->28). BatchNorm is used throughout, matching the lab's
        # Inception blocks (the original paper used LRN here).
        self.pre_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        # --- Inception stack -------------------------------------------------
        self.a3 = Inception(192,  64,  96, 128, 16, 32, 32)   # -> 256
        self.b3 = Inception(256, 128, 128, 192, 32, 96, 64)   # -> 480
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)    # 28 -> 14

        self.a4 = Inception(480, 192,  96, 208, 16,  48,  64)  # -> 512
        self.b4 = Inception(512, 160, 112, 224, 24,  64,  64)  # -> 512
        self.c4 = Inception(512, 128, 128, 256, 24,  64,  64)  # -> 512
        self.d4 = Inception(512, 112, 144, 288, 32,  64,  64)  # -> 528
        self.e4 = Inception(528, 256, 160, 320, 32, 128, 128)  # -> 832
        # second maxpool reuses self.maxpool: 14 -> 7

        self.a5 = Inception(832, 256, 160, 320, 32, 128, 128)  # -> 832
        self.b5 = Inception(832, 384, 192, 384, 48, 128, 128)  # -> 1024

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.4)
        self.linear = nn.Linear(1024, num_classes)

        # Two side classifiers: aux1 reads the 4a output (512ch), aux2 the 4d
        # output (528ch). Built only when aux_logits is on.
        if aux_logits:
            self.aux1 = InceptionAux(512, num_classes)
            self.aux2 = InceptionAux(528, num_classes)
        else:
            self.aux1 = None
            self.aux2 = None

    def forward(self, x):
        out = self.pre_layers(x)
        out = self.a3(out)
        out = self.b3(out)
        out = self.maxpool(out)

        out = self.a4(out)
        # Auxiliary classifier 1 taps the network right after inception 4a.
        aux1 = self.aux1(out) if (self.aux_logits and self.training) else None

        out = self.b4(out)
        out = self.c4(out)
        out = self.d4(out)
        # Auxiliary classifier 2 taps right after inception 4d.
        aux2 = self.aux2(out) if (self.aux_logits and self.training) else None

        out = self.e4(out)
        out = self.maxpool(out)
        out = self.a5(out)
        out = self.b5(out)

        out = self.avgpool(out)
        out = out.flatten(1)
        out = self.dropout(out)
        out = self.linear(out)

        # During training with aux heads on, hand back all three sets of logits
        # so the engine can compute the weighted auxiliary loss.
        if self.aux_logits and self.training:
            return out, aux1, aux2
        return out
