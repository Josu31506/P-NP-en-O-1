"""Low-cost causal validation-pipeline pilot using train-only hourly climatology."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train.experiments.final_hybrid.metrics import evaluate_pooled
from train.experiments.final_hybrid.validation import plan_nested_expanding_folds
from train.utils.data import climatology, hour_of_day


def _score_block(y_train: np.ndarray, train_times: np.ndarray, y_valid: np.ndarray, valid_times: np.ndarray) -> dict[str, object]:
    fit_times = np.asarray(train_times, dtype=str)
    val_times = np.asarray(valid_times, dtype=str)
    fit_y, val_y = np.asarray(y_train), np.asarray(y_valid)
    if not len(fit_times):
        raise ValueError("no training targets precede validation block")
    if fit_times[-1] >= val_times[0]:
        raise ValueError(f"fuga temporal: train hasta {fit_times[-1]}, val inicia {val_times[0]}")
    climate = climatology(fit_y, fit_times)
    prediction = climate[hour_of_day(val_times)]
    result = evaluate_pooled([(prediction, val_y, prediction, val_times)])
    return {
        **result,
        "train_start": str(fit_times[0]), "train_end": str(fit_times[-1]),
        "validation_start": str(val_times[0]), "validation_end": str(val_times[-1]),
        "assertion_train_before_validation": bool(fit_times[-1] < val_times[0]),
    }


def run_temporal_pilot(data_dir: Path, output: Path) -> dict[str, object]:
    with np.load(data_dir / "train.npz", allow_pickle=False) as archive:
        y = np.asarray(archive["Y"], dtype=np.float32)
        times = archive["times"].astype(str)
    if len(y) != len(times):
        raise ValueError("train Y/timestamps no coinciden")
    folds = plan_nested_expanding_folds(
        times,
        [("2024040100", "2024050100"), ("2024050100", "2024060100")],
        inner_days=7,
        n_inner=3,
        min_inner_train_days=21,
    )
    result: dict[str, object] = {
        "purpose": "pilot económico de particionado y métricas; climatología horaria, no selección de modelos",
        "baseline": "hourly climatology fitted only on rows preceding each validation block",
        "all_historical_blocks_potentially_exposed": True,
        "fifteen_oof_available": False,
        "folds": {},
    }
    for name, nested in zip(("F1", "F2"), folds):
        outer = nested.outer
        outer_eval = outer.validation_idx
        outer_train = times < times[outer_eval[0]]
        inner_docs = []
        for inner in nested.inner:
            val_idx = inner.validation_idx
            train_mask = times < times[val_idx[0]]
            inner_docs.append(_score_block(y[train_mask], times[train_mask], y[val_idx], times[val_idx]))
        outer_doc = _score_block(y[outer_train], times[outer_train], y[outer_eval], times[outer_eval])
        result["folds"][name] = {"outer": outer_doc, "inner": inner_docs}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_temporal_pilot(args.data_dir, args.output)
    print(f"pilot complete; folds={len(result['folds'])}; output={args.output}", flush=True)


if __name__ == "__main__":
    main()
