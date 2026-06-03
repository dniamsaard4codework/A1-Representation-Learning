"""Model registry — the single place that maps a ``--model`` name to everything
``run.py`` needs to build and train it.

Each entry is a :class:`ModelSpec` describing:

* ``builder``       – a zero-arg callable returning the (untrained) model.
* ``input_size``    – the square input resolution the model expects (32 for the
                      from-scratch CIFAR models, 224 for AlexNet/GoogLeNet and
                      every pretrained ImageNet model).
* ``arch_type``     – the human-readable architecture label used in the tables.
* ``optimizer``     – default optimizer config (overridable from the CLI ``--lr``).
* ``is_inception``  – True only for our from-scratch GoogLeNet, whose ``forward``
                      returns ``(main, aux1, aux2)`` during training.
* ``finetune``      – None for from-scratch models, otherwise a dict with
                      ``freeze_epochs`` and ``head_attr`` driving the two-stage
                      freeze/unfreeze schedule in :mod:`utils.engine`.
* ``display_name``  – the name shown in the README/notebook results tables.

Keeping this table in one file means ``run.py`` stays a thin dispatcher and the
README commands map 1:1 to keys here.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch.nn as nn

from .alexnet import AlexNet
from .googlenet import GoogLeNet
from .resnet18 import ResNet18
from .vit import ViTSmall
from .pretrained import (
    build_resnet18_pretrained,
    build_vit_b16_pretrained,
    build_alexnet_pretrained,
    build_googlenet_pretrained,
)


@dataclass
class ModelSpec:
    builder: Callable[[], nn.Module]
    input_size: int
    arch_type: str
    display_name: str
    optimizer: dict = field(default_factory=lambda: {"name": "sgd", "lr": 0.001, "momentum": 0.9})
    is_inception: bool = False
    finetune: Optional[dict] = None
    # True for ImageNet-pretrained models: the data pipeline then normalizes
    # inputs with ImageNet (not CIFAR) statistics, matching the backbone.
    pretrained: bool = False


# Standard fine-tuning schedule shared by the pretrained models: 5 frozen-backbone
# epochs (head only), then unfreeze everything for the remaining epochs.
def _finetune(head_attr: str, freeze_epochs: int = 5) -> dict:
    return {"freeze_epochs": freeze_epochs, "head_attr": head_attr}


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # ---- From scratch -------------------------------------------------------
    "alexnet": ModelSpec(
        builder=lambda: AlexNet(num_classes=10, use_lrn=False),
        input_size=224,
        arch_type="CNN",
        display_name="AlexNet (from scratch)",
        optimizer={"name": "sgd", "lr": 0.01, "momentum": 0.9, "weight_decay": 5e-4},
    ),
    "alexnet_lrn": ModelSpec(
        builder=lambda: AlexNet(num_classes=10, use_lrn=True),
        input_size=224,
        arch_type="CNN",
        display_name="AlexNet + LRN (from scratch)",
        optimizer={"name": "sgd", "lr": 0.01, "momentum": 0.9, "weight_decay": 5e-4},
    ),
    "googlenet": ModelSpec(
        builder=lambda: GoogLeNet(num_classes=10, aux_logits=True),
        input_size=224,
        arch_type="CNN + Inception",
        display_name="GoogLeNet + 2 Aux Losses (from scratch)",
        optimizer={"name": "adam", "lr": 0.001},
        is_inception=True,
    ),
    "resnet18": ModelSpec(
        builder=lambda: ResNet18(num_classes=10),
        input_size=32,
        arch_type="CNN + Skip connections",
        display_name="ResNet-18 (from scratch)",
        optimizer={"name": "sgd", "lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4},
    ),
    "vit_small": ModelSpec(
        builder=lambda: ViTSmall(num_classes=10),
        input_size=32,
        arch_type="Transformer",
        display_name="ViT-Small (from scratch)",
        optimizer={"name": "adamw", "lr": 1e-3, "weight_decay": 0.05},
    ),
    # ---- Pretrained (two-stage fine-tune) -----------------------------------
    "resnet18_pretrained": ModelSpec(
        builder=lambda: build_resnet18_pretrained(10),
        input_size=224,
        arch_type="CNN + Skip connections",
        display_name="ResNet-18 (pretrained)",
        optimizer={"name": "adam", "lr": 1e-3},
        finetune=_finetune("fc"),
        pretrained=True,
    ),
    "vit_b16_pretrained": ModelSpec(
        builder=lambda: build_vit_b16_pretrained(10),
        input_size=224,
        arch_type="Transformer",
        display_name="ViT-B/16 (pretrained, fine-tuned)",
        optimizer={"name": "adam", "lr": 1e-3},
        finetune=_finetune("heads"),
        pretrained=True,
    ),
    "alexnet_pretrained": ModelSpec(
        builder=lambda: build_alexnet_pretrained(10),
        input_size=224,
        arch_type="CNN",
        display_name="AlexNet (pretrained)",
        optimizer={"name": "adam", "lr": 1e-3},
        # torchvision AlexNet's head is classifier[6]; freeze everything else in
        # stage 1 (matching ResNet/ViT/GoogLeNet which train only their new head).
        finetune=_finetune("classifier.6"),
        pretrained=True,
    ),
    "googlenet_pretrained": ModelSpec(
        builder=lambda: build_googlenet_pretrained(10),
        input_size=224,
        arch_type="CNN + Inception",
        display_name="GoogLeNet (pretrained)",
        optimizer={"name": "adam", "lr": 1e-3},
        finetune=_finetune("fc"),
        pretrained=True,
    ),
}


def build_model(name: str) -> nn.Module:
    """Instantiate a model by registry key (raises a helpful error if unknown)."""
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Available: {', '.join(sorted(MODEL_REGISTRY))}"
        )
    return MODEL_REGISTRY[name].builder()


def get_spec(name: str) -> ModelSpec:
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Available: {', '.join(sorted(MODEL_REGISTRY))}"
        )
    return MODEL_REGISTRY[name]


__all__ = ["MODEL_REGISTRY", "ModelSpec", "build_model", "get_spec"]
