"""Generate the comparison and analysis figures from results/results.json.

Run after training one or more models::

    python plots/plot_results.py

It produces, under ``results/figures/``:

* ``<model>_curves.png``      – per model, train vs. val loss and accuracy per
                                epoch (for spotting over/under-fitting).
* ``comparison_val_acc.png``  – all models' validation accuracy vs. epoch.
* ``comparison_val_loss.png`` – all models' validation loss vs. epoch.
* ``comparison_bars.png``     – grouped bars: #params, test accuracy, time/epoch.

The script reads whatever has been logged so far, so the figures grow as you
train more models. It depends only on matplotlib + the standard library.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")  # headless: write PNGs without needing a display
import matplotlib.pyplot as plt

# Allow running as `python plots/plot_results.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS_PATH = os.path.join("results", "results.json")
FIG_DIR = os.path.join("results", "figures")

# A fixed display order so figures are consistent run to run.
ORDER = [
    "alexnet", "alexnet_lrn", "googlenet", "resnet18",
    "resnet18_pretrained", "vit_small", "vit_b16_pretrained",
    "alexnet_pretrained", "googlenet_pretrained",
]


def load_records(path: str = RESULTS_PATH) -> list[dict]:
    if not os.path.exists(path):
        sys.exit(f"No results found at {path}. Train a model first (see README).")
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    # Sort by our preferred order, unknown models appended at the end.
    records.sort(key=lambda r: ORDER.index(r["model"]) if r["model"] in ORDER else len(ORDER))
    return records


def plot_per_model_curves(records: list[dict]) -> None:
    """One 1x2 figure per model: loss curves and accuracy curves (train vs val)."""
    for r in records:
        h = r.get("history") or {}
        if not h.get("train_loss"):
            continue
        epochs = range(1, len(h["train_loss"]) + 1)

        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
        ax_loss.plot(epochs, h["train_loss"], "o-", label="train")
        ax_loss.plot(epochs, h["val_loss"], "s-", label="val")
        ax_loss.set(title=f"{r['display_name']} — Loss", xlabel="epoch", ylabel="loss")
        ax_loss.legend(); ax_loss.grid(alpha=0.3)

        ax_acc.plot(epochs, [a * 100 for a in h["train_acc"]], "o-", label="train")
        ax_acc.plot(epochs, [a * 100 for a in h["val_acc"]], "s-", label="val")
        ax_acc.set(title=f"{r['display_name']} — Accuracy", xlabel="epoch", ylabel="accuracy (%)")
        ax_acc.legend(); ax_acc.grid(alpha=0.3)

        fig.tight_layout()
        out = os.path.join(FIG_DIR, f"{r['model']}_curves.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"wrote {out}")


def plot_comparison_curves(records: list[dict]) -> None:
    """Overlay every model's validation accuracy and loss on shared axes."""
    for metric, fname, ylabel, scale in [
        ("val_acc", "comparison_val_acc.png", "validation accuracy (%)", 100.0),
        ("val_loss", "comparison_val_loss.png", "validation loss", 1.0),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        any_data = False
        for r in records:
            h = r.get("history") or {}
            series = h.get(metric)
            if not series:
                continue
            any_data = True
            ax.plot(range(1, len(series) + 1), [v * scale for v in series],
                    "o-", markersize=3, label=r["display_name"])
        if not any_data:
            plt.close(fig)
            continue
        ax.set(title=f"All models — {ylabel}", xlabel="epoch", ylabel=ylabel)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout()
        out = os.path.join(FIG_DIR, fname)
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"wrote {out}")


def plot_acc_vs_size(records: list[dict]) -> None:
    """Scatter of test accuracy vs. model size (parameters), log-x.

    Points are coloured by whether the model was trained from scratch or
    fine-tuned from ImageNet weights — this makes the key story visible at a
    glance: the pretrained models sit high regardless of size, while among the
    from-scratch models parameter count does *not* predict accuracy.
    """
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9, 6))
    for r in records:
        params_m = r["params"] / 1e6
        acc = r["test_acc"] * 100
        pretrained = r["model"].endswith("_pretrained")
        color = "#DD8452" if pretrained else "#4C72B0"
        ax.scatter(params_m, acc, s=110, color=color, zorder=3,
                   edgecolor="black", linewidth=0.6)
        ax.annotate(r["display_name"], (params_m, acc),
                    textcoords="offset points", xytext=(7, 4), fontsize=8)

    ax.set_xscale("log")
    ax.set_xlabel("# parameters (millions, log scale)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Accuracy vs. model size on CIFAR-10")
    ax.grid(alpha=0.3, which="both")
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C72B0",
               markeredgecolor="black", markersize=10, label="from scratch"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DD8452",
               markeredgecolor="black", markersize=10, label="pretrained"),
    ]
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "acc_vs_size.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def plot_summary_bars(records: list[dict]) -> None:
    """Grouped bar charts comparing #params, test accuracy, and time/epoch."""
    names = [r["display_name"] for r in records]
    params_m = [r["params"] / 1e6 for r in records]
    test_acc = [(r["test_acc"] or 0) * 100 for r in records]
    time_ep = [r["time_per_epoch"] or 0 for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, values, title, ylabel in [
        (axes[0], params_m, "Model size", "# parameters (millions)"),
        (axes[1], test_acc, "Test accuracy", "accuracy (%)"),
        (axes[2], time_ep, "Training speed", "time per epoch (s)"),
    ]:
        bars = ax.bar(range(len(names)), values, color="#4C72B0")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7)

    fig.suptitle("CIFAR-10 model comparison", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "comparison_bars.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    records = load_records()
    print(f"Loaded {len(records)} result record(s).")
    plot_per_model_curves(records)
    plot_comparison_curves(records)
    plot_summary_bars(records)
    plot_acc_vs_size(records)
    print("Done. Figures are in results/figures/.")


if __name__ == "__main__":
    main()
