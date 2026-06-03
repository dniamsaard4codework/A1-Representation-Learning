# A1: Representation Learning — CNNs vs. Transformers on CIFAR-10

**DL-AIT Assignment 1** &nbsp;|&nbsp; **Student:** Dechathon Niamsa-ard [st126235]

This repository implements **AlexNet, GoogLeNet, ResNet-18 and a Vision
Transformer** from scratch, fine-tunes their **ImageNet-pretrained** counterparts
(plus **ViT-B/16**), and compares all of them on **CIFAR-10** — tracing ten years
of computer-vision architecture history from 2012 to 2020.

Everything is driven by a single training script (`run.py`), with one
architecture class per file, full reproducibility (fixed seeds), automatic
results logging, and a plotting script that turns the logged metrics into
comparison and per-epoch analysis graphs.

---

## Repository structure

```text
run.py                 main entry point — build a model, train/test it, log metrics
train.py               alias for run.py (the assignment uses both names)
models/                one class per file + a model registry
  alexnet.py             AlexNet (optional Local Response Normalization)
  inception.py           Inception block
  aux_classifier.py      GoogLeNet auxiliary (side) classifier
  googlenet.py           GoogLeNet: ImageNet 224 backbone + 2 aux classifiers
  residual_block.py      ResidualBlock (the skip-connection unit)
  resnet18.py            ResNet18 (built from ResidualBlock)
  patch_embedding.py     ViT patch embedding
  transformer_block.py   ViT pre-norm encoder block
  vit.py                 ViTSmall (built from the two ViT blocks)
  pretrained.py          torchvision pretrained builders (ResNet-18, ViT-B/16, AlexNet, GoogLeNet)
  __init__.py            MODEL_REGISTRY: --model name -> build config
utils/
  data.py                CIFAR-10 loaders, per-model resolution, reproducible split
  engine.py              training loop (aux loss, AMP, two-stage fine-tune, history)
  results.py             logs metrics + per-epoch history to results/results.json
  seed.py                set_seed / deterministic DataLoaders
plots/
  plot_results.py        results.json -> comparison + train/val analysis figures
notebooks/
  A1-Solution.ipynb      narrative notebook: notes per exercise, graphs, written answers
results/
  results.json           logged metrics + per-epoch history (one row per model)
  figures/               generated comparison/analysis PNGs
```

---

## Setup

This project was built and run on a local **NVIDIA RTX 5060 Ti** (Blackwell,
compute capability **sm_120**), which requires the **CUDA 12.8 (cu128)** build of
**PyTorch ≥ 2.7**. PyTorch also has no wheels for Python 3.14, so we pin Python
3.12.

### Recommended: [uv](https://docs.astral.sh/uv/)

```bash
# 1. Create an isolated environment with a torch-compatible Python
uv venv --python 3.12

# 2. Install the CUDA 12.8 PyTorch build (required for the RTX 5060 Ti)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install the remaining dependencies
uv pip install -r requirements.txt
```

Activate with `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate`
(Linux/macOS), or simply prefix commands with `uv run` /
`.venv\Scripts\python.exe`.

### Verify the GPU is used

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# -> 2.11.0+cu128 True NVIDIA GeForce RTX 5060 Ti
```

`run.py` refuses to silently run on CPU on this machine: if CUDA is unavailable it
errors out unless you explicitly pass `--cpu`.

### Plain pip fallback

```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## Usage

`run.py` takes a `--model` key plus `--train` / `--test` flags. Training
automatically evaluates the best checkpoint on the test set and appends the
metrics (and full per-epoch history) to `results/results.json`.

```bash
python run.py --model <key> --dataset cifar10 --epochs N --batch_size 64 --train [--test]
```

`--seed` (default 42) makes every run reproducible; `--lr` overrides the model's
default learning rate; `--no_amp` disables mixed precision; `--cpu` forces CPU.

### Commands used to train each model

> **On epoch counts.** Exercise 1.6b asks to train ResNet-18 *"for the same number
> of epochs as AlexNet and GoogLeNet."* We honour that literally: **all four
> from-scratch models train for the same 25 epochs**, which also makes the Ex 1.4
> comparison fair (identical budget → params/speed/accuracy are directly
> comparable). The differing epoch counts in the assignment's *Submission* section
> are illustrative example usage, not a fixed requirement. Pretrained models keep
> **15** epochs (= 5 frozen + 10 unfrozen), exactly the two-stage snippet the
> assignment prescribes.

```bash
# ---- From scratch (same 25 epochs for a fair comparison, per Ex 1.6b) ----
python run.py --model alexnet      --dataset cifar10 --epochs 25 --batch_size 64 --train   # no LRN (Ex 1.2 baseline)
python run.py --model alexnet_lrn  --dataset cifar10 --epochs 25 --batch_size 64 --train   # + LRN (Ex 1.2)
python run.py --model googlenet    --dataset cifar10 --epochs 25 --batch_size 64 --train   # 224 backbone + 2 aux heads
python run.py --model resnet18     --dataset cifar10 --epochs 25 --batch_size 64 --train
python run.py --model vit_small    --dataset cifar10 --epochs 25 --batch_size 64 --train

# ---- Pretrained (two-stage fine-tune: 5 frozen epochs, then unfreeze) ----
python run.py --model resnet18_pretrained   --dataset cifar10 --epochs 15 --batch_size 64 --train
python run.py --model vit_b16_pretrained    --dataset cifar10 --epochs 15 --batch_size 64 --train
python run.py --model alexnet_pretrained    --dataset cifar10 --epochs 15 --batch_size 64 --train   # Ex 1.5
python run.py --model googlenet_pretrained  --dataset cifar10 --epochs 15 --batch_size 64 --train   # Ex 1.5

# ---- Test saved weights -------------------------------------------------
# Trained weights are NOT committed (they are large, regenerable artifacts and
# exceed GitHub's 100 MB/file limit). Training writes the checkpoint, then --test
# reads it back, so the two-step flow below reproduces a test-set number from scratch:
python run.py --model resnet18 --dataset cifar10 --epochs 25 --batch_size 64 --train  # creates checkpoints/resnet18_cifar10.pth
python run.py --model resnet18 --dataset cifar10 --test --weights checkpoints/resnet18_cifar10.pth

# ---- Regenerate the comparison / analysis graphs ------------------------
python plots/plot_results.py
```

`train.py` is an alias, so `python train.py --model resnet18 ... --train` works
identically.

### Reproduce everything in one go

To run the whole experiment end to end (train all 9 models with the exact settings
above, evaluate each on the test set, log to `results/results.json`, and regenerate
all figures), use the bundled scripts. Both are safe to re-run: each model overwrites
only its own result row.

```bash
# Linux / macOS
bash script.sh                      # full pipeline (all models)
bash script.sh --quick              # 1-epoch smoke run of every model (sanity check)
bash script.sh resnet18 vit_small   # only the named models
```

```powershell
# Windows (PowerShell) — equivalent to script.sh
.\script.ps1                        # full pipeline (all models)
.\script.ps1 -Quick                 # 1-epoch smoke run of every model (sanity check)
.\script.ps1 resnet18 vit_small     # only the named models
```

Both pick up the project's `.venv` interpreter automatically and end by calling
`plots/plot_results.py`. If PowerShell blocks the script with an execution-policy
error, run `powershell -ExecutionPolicy Bypass -File script.ps1`.

---

## Results

Actual results from our runs on the local **RTX 5060 Ti** (seed 42, batch size 64;
the exact `--epochs` per the commands above). Numbers come straight from
`results/results.json`; rerun any command to overwrite that model's row and
`python plots/plot_results.py` to refresh the figures.

| Model | # Params | Test Accuracy | Time/epoch | Architecture Type |
|---|---|---|---|---|
| AlexNet (from scratch, no LRN) | 57.0 M | 87.7 % | 54 s | CNN |
| AlexNet + LRN (from scratch) | 57.0 M | 87.3 % | 63 s | CNN |
| GoogLeNet + 2 Aux Losses (from scratch) | 10.6 M | 90.8 % | 83 s | CNN + Inception |
| ResNet-18 (from scratch) | 11.2 M | **92.5 %** | 46 s | CNN + Skip connections |
| ViT-Small (from scratch) | 1.2 M | 73.5 % | 44 s | Transformer |
| AlexNet (pretrained) | 57.0 M | 93.1 % | 59 s | CNN |
| GoogLeNet (pretrained) | 12.0 M | 96.3 % | 69 s | CNN + Inception |
| ResNet-18 (pretrained) | 11.2 M | 96.4 % | 61 s | CNN + Skip connections |
| ViT-B/16 (pretrained, fine-tuned) | 85.8 M | **97.9 %** | 215 s | Transformer |

**Training recipe (applied uniformly).** SGD/Adam/AdamW per model (see
`models/__init__.py`) with a **cosine learning-rate schedule** and
**label smoothing 0.1**; mixed-precision (AMP); standard CIFAR augmentation
(pad-crop + horizontal flip). **Normalization** matches the backbone: from-scratch
models use CIFAR-10 mean/std, while the ImageNet-pretrained models use **ImageNet
mean/std** so inputs match the distribution their weights were trained on (set
automatically from `ModelSpec.pretrained`, see `utils/data.py`). The pretrained
models use the assignment's **two-stage** schedule (freeze backbone 5 epochs →
unfreeze all). All from-scratch models share the **same 25-epoch budget** (Ex 1.6b)
and pretrained models use **15** (5+10); only the (unconstrained)
optimizer/LR/scheduler/loss were tuned.

**Faithfulness notes (deliberate, documented choices).** Two places follow modern
practice rather than the 2014 paper verbatim, and both are intentional: (1) the
GoogLeNet **stem uses BatchNorm instead of the paper's LRN** — BN is the standard
post-2015 replacement and keeps the stem consistent with the lab's Inception
blocks; (2) each **auxiliary classifier uses an adaptive 4×4 average pool** rather
than the paper's fixed 5×5/stride-3 pool — it is functionally equivalent for our
224-input backbone and keeps the head valid for any spatial size that reaches it.

### Comparison graphs

All figures below are committed under [`results/figures/`](results/figures/) and
regenerated by `python plots/plot_results.py`.

**Model size, test accuracy, and training speed side by side:**

![Model comparison bars](results/figures/comparison_bars.png)

**Accuracy vs. model size** — the pretrained models (orange) sit high regardless
of size, and among the from-scratch models (blue) parameter count clearly does
*not* predict accuracy: the 11.2 M ResNet-18 (92.5 %) and 10.6 M GoogLeNet (90.8 %)
both beat the 57 M AlexNet (87.7 %):

![Accuracy vs. model size](results/figures/acc_vs_size.png)

**Validation accuracy per epoch** (all models on shared axes — note the sharp jump
at epoch 5→6 where the pretrained models unfreeze their backbones):

![Validation accuracy per epoch](results/figures/comparison_val_acc.png)

**Validation loss per epoch** (same models, shared axes):

![Validation loss per epoch](results/figures/comparison_val_loss.png)

### Per-model training curves

Each model's **train-vs-validation** loss and accuracy per epoch — useful for
spotting over/under-fitting (a widening train↔val gap = overfitting).

**From scratch**

AlexNet (no LRN) — our 1.2 baseline:

![AlexNet (no LRN) curves](results/figures/alexnet_curves.png)

AlexNet + LRN — converges a touch slower and ends slightly lower (1.2):

![AlexNet + LRN curves](results/figures/alexnet_lrn_curves.png)

GoogLeNet + 2 aux losses:

![GoogLeNet curves](results/figures/googlenet_curves.png)

ResNet-18 — our best from-scratch model (92.5 %):

![ResNet-18 curves](results/figures/resnet18_curves.png)

ViT-Small — weakest from scratch (no inductive bias, data-hungry):

![ViT-Small curves](results/figures/vit_small_curves.png)

**Pretrained (two-stage fine-tune — the epoch-5→6 jump is the backbone unfreeze)**

AlexNet (pretrained):

![AlexNet pretrained curves](results/figures/alexnet_pretrained_curves.png)

GoogLeNet (pretrained):

![GoogLeNet pretrained curves](results/figures/googlenet_pretrained_curves.png)

ResNet-18 (pretrained):

![ResNet-18 pretrained curves](results/figures/resnet18_pretrained_curves.png)

ViT-B/16 (pretrained, fine-tuned) — best overall (97.9 %):

![ViT-B/16 pretrained curves](results/figures/vit_b16_pretrained_curves.png)

---

## Discussion

The best model overall was the pretrained ViT-B/16 at 97.9 %, but it only just edged
out the pretrained ResNet-18 (96.4 %) and GoogLeNet (96.3 %) while costing far more to
train, so the real takeaway is that every pretrained model landed around 92–98 %
regardless of architecture because they start from rich ImageNet features and only
need to adapt to CIFAR-10. Among the from-scratch models ResNet-18 won at 92.5 %,
ahead of GoogLeNet (90.8 %) and AlexNet (87.7 %), with ViT-Small trailing badly at
73.5 % despite ViT-B/16 being the top model once pretrained. That gap is the whole
CNN versus Transformer story on a small dataset: CNNs have built-in inductive biases
like locality and translation equivariance that make them data-efficient, so they
learn well from only 40 k images, whereas a Transformer has none of that and stays
data-hungry until it gets large-scale pretraining. The practical lesson is to reach
for a CNN (or any pretrained model) on small data, and to expect a Transformer to pull
ahead only when far more data or pretraining is available.

### Conceptual answers

- **Ex 1.2 — LRN with vs. without.** Local Response Normalization adds no learnable
  parameters and, at an equal 25-epoch budget, made **essentially no difference**
  (87.3 % with LRN vs 87.7 % without — a 0.4-point gap, within run-to-run noise)
  while costing ~17 % more compute per epoch (63 s vs 54 s). No accuracy benefit for
  the extra cost — exactly why BatchNorm replaced it entirely after 2015.
- **Ex 1.6d — Why ResNet trains deeper networks.** Backprop multiplies a long chain
  of per-layer derivatives; if they are < 1 the gradient vanishes exponentially and
  early layers stop learning. A residual block outputs `H(x) = F(x) + x`, so
  `∂H/∂x = ∂F/∂x + 1` — the `+1` is a gradient highway that never vanishes, and the
  block can fall back to the identity (`F(x)=0`) if extra depth is unhelpful. This
  is what makes 50–150-layer networks trainable — and it shows in our numbers:
  ResNet-18 is the strongest from-scratch model (92.5 %).
- **Ex 2 — CNN vs. Transformer trade-offs.** CNN: strong inductive bias →
  data-efficient, great from scratch on small data, cheaper (ResNet-18 is our best
  from-scratch model; GoogLeNet is the cheapest-to-fine-tune pretrained one).
  Transformer: global attention from layer 1 → flexible and scales superbly with
  data/compute, but data-hungry and heavier (ViT-Small worst from scratch; ViT-B/16
  best but slowest once pretrained). Pretraining closes the gap and lets the Transformer
  edge ahead, at a higher compute cost.

A full cell-by-cell walkthrough with the architecture details and every written
answer is in [`notebooks/A1-Solution.ipynb`](notebooks/A1-Solution.ipynb).

---

## Reproducibility

Every run is seeded (`--seed`, default 42): Python/NumPy/PyTorch RNGs, the 40k/10k
train/val split, DataLoader shuffling and worker seeds are all fixed, and cuDNN is
put in deterministic mode (`utils/seed.py`). The seed and the full run config
(epochs, batch size, lr) are stored in `results/results.json` alongside each
result, so every number is traceable to the exact command that produced it.
Re-running the same command on the same GPU reproduces the numbers.

## References

- Krizhevsky, Sutskever, Hinton (2012). *ImageNet Classification with Deep CNNs* (AlexNet).
- Szegedy et al. (2014). *Going Deeper with Convolutions* (GoogLeNet/Inception). arXiv:1409.4842
- He, Zhang, Ren, Sun (2015). *Deep Residual Learning for Image Recognition* (ResNet). arXiv:1512.03385
- Dosovitskiy et al. (2020). *An Image is Worth 16×16 Words* (ViT). arXiv:2010.11929
- GoogLeNet/CIFAR implementation adapted from kuangliu's `pytorch-cifar`.
