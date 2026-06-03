"""Builders for the torchvision pretrained models we fine-tune on CIFAR-10.

These cover Exercise 1.5 (pretrained AlexNet & GoogLeNet — what they tell us about
capacity and generalization), Exercise 1.6c (pretrained ResNet-18, two-stage
fine-tune), and Exercise 2 (pretrained ViT-B/16, two-stage fine-tune).

Each builder loads ImageNet weights and swaps the classification head for a
10-class CIFAR-10 head. The two-stage freeze/unfreeze schedule itself lives in
``utils.engine.finetune_two_stage`` and is driven by the registry's ``finetune``
entry, so these functions only need to construct the model. The attribute name of
the head (used by the engine to decide what to keep trainable in stage 1) is
recorded in ``models/__init__.py``.
"""

import torch.nn as nn
import torchvision


def build_resnet18_pretrained(num_classes: int = 10) -> nn.Module:
    """ImageNet-pretrained ResNet-18 with a fresh ``fc`` head (Ex 1.6c)."""
    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(512, num_classes)
    return model


def build_vit_b16_pretrained(num_classes: int = 10) -> nn.Module:
    """ImageNet-pretrained ViT-B/16 with a fresh ``heads`` head (Ex 2)."""
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    model.heads = nn.Linear(768, num_classes)
    return model


def build_alexnet_pretrained(num_classes: int = 10) -> nn.Module:
    """ImageNet-pretrained AlexNet with a fresh final classifier layer (Ex 1.5)."""
    model = torchvision.models.alexnet(weights="IMAGENET1K_V1")
    # torchvision AlexNet's head is classifier[6]: Linear(4096 -> 1000).
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model


def build_googlenet_pretrained(num_classes: int = 10) -> nn.Module:
    """ImageNet-pretrained GoogLeNet with a fresh ``fc`` head (Ex 1.5).

    The pretrained weights include the auxiliary classifiers, so we must build
    with ``aux_logits=True`` to load them, then turn the aux heads off so the
    model's ``forward`` returns a single tensor — keeping the training loop
    uniform with the other models.
    """
    model = torchvision.models.googlenet(weights="IMAGENET1K_V1", aux_logits=True)
    model.fc = nn.Linear(1024, num_classes)
    model.aux_logits = False  # single-output forward during our fine-tuning
    return model
