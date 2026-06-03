#!/usr/bin/env bash
#
# script.sh — reproduce the entire A1 experiment from scratch.
#
# Trains every model on CIFAR-10 with the exact settings from the assignment,
# evaluates each on the test set, logs metrics to results/results.json, and
# regenerates the comparison/analysis figures. Running models are independent,
# so the script is safe to re-run: each model overwrites its own result row.
#
# Usage:
#   bash script.sh              # run the full pipeline (all models)
#   bash script.sh --quick      # 1-epoch smoke run of every model (sanity check)
#   bash script.sh resnet18 vit_small   # run only the named models
#
# Requirements: the uv venv must exist (see README). On the RTX 5060 Ti this
# needs the cu128 PyTorch build.

set -euo pipefail

# --- Help (handled first, before any setup) ----------------------------------
for arg in "$@"; do
    case "$arg" in
        -h|--help) sed -n '3,21p' "$0"; exit 0 ;;
    esac
done

# --- Locate the project's Python interpreter (prefer the uv venv) ------------
if [[ -x ".venv/Scripts/python.exe" ]]; then
    PY=".venv/Scripts/python.exe"      # Windows venv layout
elif [[ -x ".venv/bin/python" ]]; then
    PY=".venv/bin/python"              # Linux/macOS venv layout
else
    PY="python"                        # fall back to whatever is on PATH
    echo "WARNING: .venv not found, using system '$PY'." >&2
fi
echo "Using interpreter: $PY"

# --- Common settings ---------------------------------------------------------
DATASET="cifar10"
BATCH=64
SEED=42
QUICK=0

# Ex 1.6b asks to train ResNet-18 "for the same number of epochs as AlexNet and
# GoogLeNet", so all four FROM-SCRATCH models use the SAME 25 epochs (a fair
# comparison for Ex 1.4). The example commands in the assignment's Submission
# section are just illustrative usage. Pretrained models keep 15 (= 5 frozen + 10
# unfrozen), exactly the two-stage snippet the assignment prescribes.
# Each entry: "model_key epochs".
RUNS=(
    "alexnet 25"               # AlexNet, no LRN          (Ex 1.2 baseline)
    "alexnet_lrn 25"           # AlexNet + LRN            (Ex 1.2)
    "googlenet 25"             # GoogLeNet 224 + 2 aux    (Ex 1.3)
    "resnet18 25"              # ResNet-18 from scratch   (Ex 1.6b)
    "vit_small 25"             # ViT-Small from scratch   (Ex 2)
    "resnet18_pretrained 15"   # ResNet-18 fine-tuned     (Ex 1.6c)
    "vit_b16_pretrained 15"    # ViT-B/16 fine-tuned      (Ex 2)
    "alexnet_pretrained 15"    # AlexNet pretrained       (Ex 1.5)
    "googlenet_pretrained 15"  # GoogLeNet pretrained     (Ex 1.5)
)

# --- Parse arguments ---------------------------------------------------------
SELECTED=()
for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=1 ;;
        -h|--help) ;;   # already handled above
        *) SELECTED+=("$arg") ;;   # treat as a model key filter
    esac
done

# --- Run training ------------------------------------------------------------
START=$(date +%s)
echo "============================================================"
echo " A1 Representation Learning — full experiment"
echo " dataset=$DATASET batch_size=$BATCH seed=$SEED quick=$QUICK"
echo "============================================================"

for entry in "${RUNS[@]}"; do
    model="${entry%% *}"
    epochs="${entry##* }"

    # If specific models were named on the CLI, skip the others.
    if [[ ${#SELECTED[@]} -gt 0 ]]; then
        keep=0
        for s in "${SELECTED[@]}"; do [[ "$s" == "$model" ]] && keep=1; done
        [[ $keep -eq 0 ]] && continue
    fi

    [[ $QUICK -eq 1 ]] && epochs=1

    echo ""
    echo ">>> Training $model for $epochs epoch(s) ..."
    "$PY" run.py --model "$model" --dataset "$DATASET" \
        --epochs "$epochs" --batch_size "$BATCH" --seed "$SEED" --train
done

# --- Regenerate figures ------------------------------------------------------
echo ""
echo ">>> Generating comparison & analysis figures ..."
"$PY" plots/plot_results.py

END=$(date +%s)
echo ""
echo "============================================================"
echo " Done in $(( (END - START) / 60 ))m $(( (END - START) % 60 ))s."
echo " Metrics : results/results.json"
echo " Figures : results/figures/"
echo "============================================================"
