"""Results logging.

Every training/test run appends one JSON record to ``results/results.json``. The
record holds the headline metrics for the comparison table (#params, test
accuracy, time/epoch, architecture type) *and* the full per-epoch history
(train/val loss and accuracy) so ``plots/plot_results.py`` can draw the analysis
curves. The run configuration (seed, epochs, batch size, lr) is stored alongside
so every number is traceable to the exact command that produced it.
"""

import json
import os
from datetime import datetime

RESULTS_PATH = os.path.join("results", "results.json")


def count_params(model) -> int:
    """Total number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def load_results(path: str = RESULTS_PATH) -> list[dict]:
    """Load all logged result records (empty list if none yet)."""
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def log_result(model_name: str, display_name: str, params: int, test_acc,
               time_per_epoch: float, arch_type: str, history: dict, config: dict,
               path: str = RESULTS_PATH) -> None:
    """Append a result record, replacing any previous record for the same model.

    Keeping one record per model means re-running a model overwrites its old
    numbers instead of duplicating the table row.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    records = load_results(path)
    records = [r for r in records if r.get("model") != model_name]

    records.append({
        "model": model_name,
        "display_name": display_name,
        "params": params,
        "test_acc": test_acc,
        "time_per_epoch": time_per_epoch,
        "arch_type": arch_type,
        "history": history,
        "config": config,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })

    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
