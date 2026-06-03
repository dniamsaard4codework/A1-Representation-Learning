"""Training / evaluation engine shared by every model.

This generalizes the lab's ``train_model`` loop with the pieces the assignment
needs:

* **Auxiliary losses** — for the from-scratch GoogLeNet, whose ``forward`` returns
  ``(main, aux1, aux2)`` during training, the loss is
  ``L_main + 0.3 * (L_aux1 + L_aux2)`` (the paper's weighting).
* **Mixed precision (AMP)** — autocast + GradScaler on CUDA for speed/memory.
* **Full per-epoch history** — train/val loss and accuracy every epoch, so the
  plotting script can draw train-vs-val analysis curves.
* **Two-stage fine-tuning** — freeze the backbone and train only the head, then
  unfreeze everything at a lower learning rate (Ex 1.6c and Ex 2).
"""

import time

import torch
import torch.optim as optim
from tqdm.auto import tqdm


def make_optimizer(params, cfg: dict, lr_override: float | None = None):
    """Build an SGD or Adam optimizer from a registry optimizer config."""
    name = cfg.get("name", "sgd").lower()
    lr = lr_override if lr_override is not None else cfg["lr"]
    if name == "sgd":
        return optim.SGD(params, lr=lr, momentum=cfg.get("momentum", 0.9),
                         weight_decay=cfg.get("weight_decay", 0.0))
    if name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=cfg.get("weight_decay", 0.0))
    if name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=cfg.get("weight_decay", 0.0))
    raise ValueError(f"Unknown optimizer '{name}'.")


def _run_epoch(model, loader, criterion, device, optimizer=None,
               is_inception=False, scaler=None, desc="epoch"):
    """Run one pass over ``loader``. If ``optimizer`` is given, it's a train pass.

    Returns ``(mean_loss, accuracy)``.
    """
    train = optimizer is not None
    model.train() if train else model.eval()

    running_loss, running_correct, n = 0.0, 0, 0
    amp_enabled = scaler is not None

    for inputs, labels in tqdm(loader, desc=desc, leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                if is_inception and train:
                    # GoogLeNet training path: weight the two side-classifier
                    # losses by 0.3 each, as in the paper.
                    main, aux1, aux2 = model(inputs)
                    loss = criterion(main, labels) + 0.3 * (criterion(aux1, labels) + criterion(aux2, labels))
                    outputs = main
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        running_correct += (outputs.argmax(1) == labels).sum().item()
        n += inputs.size(0)

    return running_loss / n, running_correct / n


def _empty_history() -> dict:
    return {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_time": []}


def fit(model, loaders, criterion, optimizer, num_epochs, device, weights_path,
        is_inception=False, use_amp=True, history=None, best=None,
        stage_label="", total_epochs=None, epoch_offset=0, cosine=True):
    """Train for ``num_epochs``, validating each epoch and saving the best model.

    ``history`` and ``best`` may be passed in to accumulate across multiple calls
    (used by two-stage fine-tuning). The best checkpoint (highest val accuracy)
    is written to ``weights_path``. When ``cosine`` is True a per-call
    ``CosineAnnealingLR`` schedule anneals the learning rate from its initial
    value down to ~0 over ``num_epochs`` — this is the single biggest lever for
    the from-scratch models (it stabilizes the high-LR SGD runs).
    """
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    scheduler = (optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_epochs))
                 if cosine else None)
    history = history if history is not None else _empty_history()
    best = best if best is not None else {"acc": 0.0, "epoch": -1}
    total_epochs = total_epochs or num_epochs

    for e in range(num_epochs):
        global_e = epoch_offset + e
        t0 = time.time()
        tag = f"{stage_label} " if stage_label else ""
        tr_loss, tr_acc = _run_epoch(model, loaders["train"], criterion, device, optimizer,
                                     is_inception, scaler, desc=f"{tag}train {global_e + 1}/{total_epochs}")
        va_loss, va_acc = _run_epoch(model, loaders["val"], criterion, device, None,
                                     False, None, desc=f"{tag}val   {global_e + 1}/{total_epochs}")
        dt = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["epoch_time"].append(dt)

        tqdm.write(
            f"[{tag}epoch {global_e + 1:2d}/{total_epochs}] "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} | {dt:.1f}s"
        )

        if va_acc > best["acc"]:
            best["acc"] = va_acc
            best["epoch"] = global_e
            torch.save(model.state_dict(), weights_path)

        if scheduler is not None:
            scheduler.step()

    return history, best


def train_model(model, loaders, criterion, optimizer, num_epochs, device, weights_path,
                is_inception=False, use_amp=True):
    """Standard single-stage training. Returns ``(history, best_val_acc)``."""
    history, best = fit(model, loaders, criterion, optimizer, num_epochs, device,
                        weights_path, is_inception=is_inception, use_amp=use_amp)
    print(f"Best val accuracy: {best['acc']:.4f} (epoch {best['epoch'] + 1})")
    return history, best["acc"]


def _resolve_module(model, path):
    """Resolve a (possibly dotted/indexed) attribute path to a submodule.

    Supports plain attributes (``"fc"``, ``"heads"``) and indexing into
    ``nn.Sequential`` containers (``"classifier.6"`` -> ``model.classifier[6]``),
    so the head we keep trainable in stage 1 can be the *new* layer only — exactly
    the single ``nn.Linear`` head, matching the other pretrained models.
    """
    obj = model
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def finetune_two_stage(model, loaders, criterion, device, total_epochs, freeze_epochs,
                       head_attr, opt_cfg, weights_path, use_amp=True, lr_override=None):
    """Two-stage transfer learning (Ex 1.6c / Ex 2).

    Stage 1: freeze the whole backbone, train only the new head (``head_attr``,
    e.g. ``"fc"``, ``"heads"`` or ``"classifier.6"``) so the randomly-initialized
    head converges without corrupting the pretrained features. Stage 2: unfreeze
    everything and continue at 1/10th the learning rate so the backbone adapts
    gently. History/best are shared across stages.
    """
    base_lr = lr_override if lr_override is not None else opt_cfg["lr"]
    history = _empty_history()
    best = {"acc": 0.0, "epoch": -1}

    # ---- Stage 1: frozen backbone, head only --------------------------------
    for p in model.parameters():
        p.requires_grad = False
    head = _resolve_module(model, head_attr)
    for p in head.parameters():
        p.requires_grad = True
    opt1 = make_optimizer(filter(lambda p: p.requires_grad, model.parameters()), opt_cfg, base_lr)
    print(f"Stage 1: training only '{head_attr}' for {freeze_epochs} epochs (backbone frozen)")
    fit(model, loaders, criterion, opt1, freeze_epochs, device, weights_path,
        is_inception=False, use_amp=use_amp, history=history, best=best,
        stage_label="S1", total_epochs=total_epochs, epoch_offset=0)

    # ---- Stage 2: unfreeze all, lower LR ------------------------------------
    for p in model.parameters():
        p.requires_grad = True
    opt2 = make_optimizer(model.parameters(), opt_cfg, base_lr * 0.1)
    remaining = total_epochs - freeze_epochs
    print(f"Stage 2: unfreezing all layers for {remaining} epochs at lr={base_lr * 0.1:g}")
    fit(model, loaders, criterion, opt2, remaining, device, weights_path,
        is_inception=False, use_amp=use_amp, history=history, best=best,
        stage_label="S2", total_epochs=total_epochs, epoch_offset=freeze_epochs)

    print(f"Best val accuracy: {best['acc']:.4f} (epoch {best['epoch'] + 1})")
    return history, best["acc"]


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate on a loader (e.g. the test set). Returns ``(loss, accuracy)``."""
    return _run_epoch(model, loader, criterion, device, optimizer=None,
                      is_inception=False, scaler=None, desc="test")
