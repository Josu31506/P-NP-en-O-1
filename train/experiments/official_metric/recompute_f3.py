"""Recalcula el score oficial (constantes fijas) desde los metrics.json de F3.

El score local de `run_train` divide por la climatología del fold. Kaggle usa
constantes del test completo. Este script recalcula la escala del leaderboard
para todas las corridas que guardaron `rmse_3h`, sin reentrenar nada.

Uso:
    python -m train.experiments.official_metric.recompute_f3
    python -m train.experiments.official_metric.recompute_f3 --history train/history
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train.utils.data import VARS
from train.utils.metrics import OFFICIAL_CLIM_RMSE


def official_score(rmse_by_var: dict) -> float:
    return float(1.0 - np.mean([rmse_by_var[v] / OFFICIAL_CLIM_RMSE[v] for v in VARS]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="train/history", help="raíz del historial")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.history).glob("*/*/*/F3/metrics.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rmse_3h = doc.get("rmse_3h")
        if not rmse_3h or any(v not in rmse_3h for v in VARS):
            continue
        run = path.parent.parent.parent.relative_to(args.history)
        rows.append((official_score(rmse_3h), doc.get("score_3h"), str(run), rmse_3h))

    rows.sort(key=lambda row: row[0], reverse=True)
    print(f"corridas F3 con rmse_3h: {len(rows)}")
    print(f"{'oficial':>8} {'fold':>8}  run")
    for off, fold, run, rmse_3h in rows:
        detail = " ".join(f"{v}:{rmse_3h[v]:.3f}" for v in VARS)
        print(f"{off:8.4f} {float(fold):8.4f}  {run}  {detail}")


if __name__ == "__main__":
    main()
