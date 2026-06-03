"""run.py — the main entry point for training and testing every model.

This is the "main module" Exercise 1.1 asks for: it constructs the requested
model, runs the training (or testing) process, evaluates on the held-out test
set, and saves both the weights and the metrics needed for the comparison table.

Examples
--------
Train from scratch::

    python run.py --model alexnet      --dataset cifar10 --epochs 10 --batch_size 64 --train
    python run.py --model googlenet    --dataset cifar10 --epochs 25 --batch_size 64 --train
    python run.py --model resnet18     --dataset cifar10 --epochs 20 --batch_size 64 --train
    python run.py --model vit_small    --dataset cifar10 --epochs 20 --batch_size 64 --train

Fine-tune pretrained models::

    python run.py --model resnet18_pretrained --dataset cifar10 --epochs 15 --batch_size 64 --train
    python run.py --model vit_b16_pretrained  --dataset cifar10 --epochs 15 --batch_size 64 --train

Test saved weights::

    python run.py --model resnet18 --dataset cifar10 --test --weights checkpoints/resnet18_cifar10.pth
"""

import argparse
import os
import sys

import torch
import torch.nn as nn

from models import get_spec, build_model
from utils import (
    set_seed, get_dataloaders, train_model, finetune_two_stage, evaluate,
    count_params, log_result, make_optimizer,
)

CHECKPOINT_DIR = "checkpoints"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train/test CNN & Transformer models on CIFAR-10.")
    p.add_argument("--model", required=True, help="Model key (see models/__init__.py MODEL_REGISTRY).")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="Override the model's default learning rate.")
    p.add_argument("--weights", default=None, help="Checkpoint path (for --test, or a custom save path).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    p.add_argument("--label_smoothing", type=float, default=0.1,
                   help="Cross-entropy label smoothing (0 disables it).")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--cpu", action="store_true", help="Force CPU (otherwise CUDA is required).")
    p.add_argument("--no_amp", action="store_true", help="Disable mixed-precision training.")
    p.add_argument("--train", action="store_true", help="Run training.")
    # Accept both the correct flag and the assignment's '--teset' typo.
    p.add_argument("--test", "--teset", dest="test", action="store_true", help="Evaluate on the test set.")
    return p.parse_args(argv)


def select_device(force_cpu: bool) -> torch.device:
    """Pick the device, refusing to silently fall back to CPU on this machine."""
    if force_cpu:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        sys.exit(
            "ERROR: CUDA is not available but --cpu was not passed.\n"
            "This project targets the local RTX 5060 Ti GPU. Install the cu128 "
            "PyTorch build (see README) or pass --cpu to run on CPU anyway."
        )
    return torch.device("cuda")


def main(argv=None):
    args = parse_args(argv)
    if not args.train and not args.test:
        sys.exit("Nothing to do: pass --train and/or --test.")

    set_seed(args.seed)
    device = select_device(args.cpu)
    try:
        spec = get_spec(args.model)
    except KeyError as e:
        sys.exit(f"ERROR: {e}")

    if device.type == "cuda":
        print(f"Device: cuda ({torch.cuda.get_device_name(0)}) | torch {torch.__version__}")
    else:
        print(f"Device: cpu | torch {torch.__version__}")
    print(f"Model: {args.model} -> {spec.display_name} | input {spec.input_size}x{spec.input_size} | seed {args.seed}")

    model = build_model(args.model).to(device)
    n_params = count_params(model)
    print(f"Parameters: {n_params:,}")

    loaders = get_dataloaders(args.dataset, spec.input_size, args.batch_size,
                              data_root=args.data_root, num_workers=args.num_workers, seed=args.seed,
                              imagenet_norm=spec.pretrained)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    weights_path = args.weights or os.path.join(CHECKPOINT_DIR, f"{args.model}_{args.dataset}.pth")
    use_amp = not args.no_amp

    if args.train:
        if spec.finetune is not None:
            history, best_val = finetune_two_stage(
                model, loaders, criterion, device,
                total_epochs=args.epochs, freeze_epochs=spec.finetune["freeze_epochs"],
                head_attr=spec.finetune["head_attr"], opt_cfg=spec.optimizer,
                weights_path=weights_path, use_amp=use_amp, lr_override=args.lr,
            )
        else:
            optimizer = make_optimizer(model.parameters(), spec.optimizer, args.lr)
            history, best_val = train_model(
                model, loaders, criterion, optimizer, args.epochs, device,
                weights_path, is_inception=spec.is_inception, use_amp=use_amp,
            )

        # Reload the best checkpoint and report the final test-set accuracy.
        model.load_state_dict(torch.load(weights_path, map_location=device))
        test_loss, test_acc = evaluate(model, loaders["test"], criterion, device)
        time_per_epoch = sum(history["epoch_time"]) / len(history["epoch_time"])

        print(f"\n=== {spec.display_name} ===")
        print(f"Best val acc: {best_val:.4f} | Test acc: {test_acc:.4f} | "
              f"Params: {n_params:,} | Time/epoch: {time_per_epoch:.1f}s")

        log_result(
            model_name=args.model, display_name=spec.display_name, params=n_params,
            test_acc=round(test_acc, 4), time_per_epoch=round(time_per_epoch, 1),
            arch_type=spec.arch_type, history=history,
            config={"epochs": args.epochs, "batch_size": args.batch_size,
                    "lr": args.lr or spec.optimizer.get("lr"), "seed": args.seed,
                    "weights": weights_path},
        )
        print(f"Logged results to results/results.json")

    elif args.test:
        if not os.path.exists(weights_path):
            sys.exit(f"ERROR: weights not found at '{weights_path}'. Train first or pass --weights.")
        model.load_state_dict(torch.load(weights_path, map_location=device))
        test_loss, test_acc = evaluate(model, loaders["test"], criterion, device)
        print(f"\n=== {spec.display_name} (test only) ===")
        print(f"Test loss: {test_loss:.4f} | Test acc: {test_acc:.4f} | Params: {n_params:,}")


if __name__ == "__main__":
    main()
