"""CIFAR-10 data pipeline.

A single ``get_dataloaders`` returns train / val / test loaders for a given input
resolution. Models trained from scratch on CIFAR keep the native 32x32 size;
AlexNet, GoogLeNet and every ImageNet-pretrained model ask for 224x224, so we
resize. The 40k/10k train/val split and the CIFAR normalization constants follow
the lab notebook; the split and all shuffling are seeded for reproducibility.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

from .seed import seed_worker, make_generator

# Per-channel mean/std of CIFAR-10 (the "magic numbers" from the lab).
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# ImageNet statistics — used for the ImageNet-pretrained models so the inputs
# match the distribution their backbones were trained on (best practice for
# transfer learning). The from-scratch models keep CIFAR's own statistics.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_transforms(input_size: int, imagenet_norm: bool = False):
    """Return (train, eval) transform pipelines for the requested resolution.

    Training uses light augmentation (pad+crop and horizontal flip) for better
    generalization; evaluation is deterministic. ``imagenet_norm`` selects the
    ImageNet mean/std (for pretrained backbones) instead of CIFAR's.
    """
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if imagenet_norm else (CIFAR_MEAN, CIFAR_STD)
    if input_size == 32:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        eval_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        # Upscale CIFAR to `input_size` (e.g. 224) for the ImageNet-style models.
        train_tf = transforms.Compose([
            transforms.Resize(input_size),
            transforms.RandomCrop(input_size, padding=int(input_size * 0.125)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        eval_tf = transforms.Compose([
            transforms.Resize(input_size),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return train_tf, eval_tf


def get_dataloaders(dataset: str = "cifar10", input_size: int = 32, batch_size: int = 64,
                    data_root: str = "./data", num_workers: int = 4, seed: int = 42,
                    imagenet_norm: bool = False):
    """Build train/val/test DataLoaders.

    Returns
    -------
    dict
        ``{"train": ..., "val": ..., "test": ...}`` of DataLoaders.

    Notes
    -----
    Only CIFAR-10 is implemented (the assignment's dataset); the ``dataset``
    argument exists so the CLI signature matches the spec and is easy to extend.
    """
    if dataset != "cifar10":
        raise ValueError(f"Only 'cifar10' is supported, got '{dataset}'.")

    train_tf, eval_tf = _build_transforms(input_size, imagenet_norm=imagenet_norm)
    generator = make_generator(seed)

    # The train and val splits come from the same 50k training set but need
    # different transforms, so we load it twice and index each split into the
    # copy with the right pipeline.
    full_train = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_tf)
    full_train_eval = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=eval_tf)
    test_set = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True, transform=eval_tf)

    n_total = len(full_train)            # 50,000
    n_val = 10000
    n_train = n_total - n_val            # 40,000
    train_subset, _ = random_split(full_train, [n_train, n_val], generator=make_generator(seed))
    # Re-run the same split on the eval-transform copy to get the matching val
    # indices (identical generator seed -> identical partition).
    _, val_subset = random_split(full_train_eval, [n_train, n_val], generator=make_generator(seed))

    common = dict(num_workers=num_workers, pin_memory=True, worker_init_fn=seed_worker)
    loaders = {
        "train": DataLoader(train_subset, batch_size=batch_size, shuffle=True, generator=generator, **common),
        "val": DataLoader(val_subset, batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False, **common),
    }
    return loaders
