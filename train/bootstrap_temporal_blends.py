"""Paired moving-block bootstrap on F3, strictly as a used-fold diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.analyze_temporal_blends import (
    ENSEMBLE, OUT, _base_prediction, _temporal_prediction,
)
from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

REPLICATES = 2000
BLOCK_DAYS = (1, 2, 4)
RNG_SEED = 61031


def _daily_squared_errors(prediction, truth, clim, times):
    from train.utils.data import hour_of_day
    mask = np.isin(hour_of_day(times), list(range(0, 24, 3)))
    p, y, h, t = prediction[mask], truth[mask], hour_of_day(times)[mask], times[mask]
    base = clim[h]
    # Competition timestamps are YYYYMMDDHH strings, not ISO dates.
    days = np.asarray([f"{value[:4]}-{value[4:6]}-{value[6:8]}" for value in t], dtype="datetime64[D]")
    unique_days = np.unique(days)
    candidate_ss, baseline_ss = [], []
    for day in unique_days:
        ix = days == day
        candidate_ss.append(((p[ix] - y[ix]) ** 2).sum(axis=(0, 1, 2)))
        baseline_ss.append(((base[ix] - y[ix]) ** 2).sum(axis=(0, 1, 2)))
    return unique_days, np.asarray(candidate_ss), np.asarray(baseline_ss)


def _moving_block_sample(days: np.ndarray, block_days: int, rng: np.random.Generator) -> np.ndarray:
    n_days = len(days)
    valid_starts = [start for start in range(n_days - block_days + 1)
                    if np.all(np.diff(days[start:start + block_days]).astype("timedelta64[D]") == np.timedelta64(1, "D"))]
    if not valid_starts:
        raise ValueError(f"no contiguous {block_days}-day blocks in evaluation timestamps")
    needed = int(np.ceil(n_days / block_days))
    starts = rng.choice(valid_starts, size=needed, replace=True)
    parts = [start + np.arange(block_days) for start in starts]
    return np.concatenate(parts)[:n_days]


def run() -> list[dict]:
    configs = json.loads((ENSEMBLE / "frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    weights = np.asarray(configs["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"], dtype=np.float64)
    train, _ = load_data()
    fold = next(split for name, split in make_folds(train, ["F3"]) if name == "F3")
    clim = climatology(fold.Y_train, fold.times_train)
    preds = {}
    for base in ("E05", "S05", "S06"):
        pred, truth, times = _base_prediction(base, "F3", weights)
        preds[base] = (pred, truth, times)
    grid = __import__("pandas").read_csv(OUT / "temporal_blend_grid.csv", dtype={"alpha": str})
    for temporal in ("T01", "ST01"):
        selected = grid[(grid.base == "S06") & (grid.temporal == temporal) &
                        (grid.direction == "temporal_transfer") &
                        (grid.selection == "grid_candidate")]
        averages = selected.groupby("alpha", sort=False).score_3h.mean()
        alpha = float(averages.idxmax())
        base, _, _ = preds["S06"]
        temporal_pred, truth, times = _temporal_prediction(temporal, "F3")
        preds[f"S06+{temporal}"] = ((1-alpha)*base + alpha*temporal_pred, truth, times)

    reference = preds["E05"]
    reference_days, reference_daily, reference_clim_daily = _daily_squared_errors(
        reference[0], reference[1], clim, reference[2]
    )
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for block in BLOCK_DAYS:
        for model_id, (prediction, truth, times) in preds.items():
            days, daily, baseline = _daily_squared_errors(prediction, truth, clim, times)
            if not np.array_equal(days, reference_days) or not np.array_equal(baseline, reference_clim_daily):
                raise ValueError(f"day blocks or climatology do not align for {model_id}")
            diffs = np.empty(REPLICATES, dtype=np.float64)
            for replicate in range(REPLICATES):
                sample = _moving_block_sample(days, block, rng)
                clim_rmse = np.sqrt(reference_clim_daily[sample].sum(axis=0))
                candidate_rmse = np.sqrt(daily[sample].sum(axis=0))
                reference_rmse = np.sqrt(reference_daily[sample].sum(axis=0))
                diffs[replicate] = np.mean((reference_rmse - candidate_rmse) / clim_rmse)
            observed = evaluate(prediction, truth, times, clim, hours=range(0, 24, 3))["score"] - evaluate(
                reference[0], reference[1], reference[2], clim, hours=range(0, 24, 3)
            )["score"]
            rows.append({"model": model_id, "block_days": block, "replicates": REPLICATES,
                         "seed": RNG_SEED, "observed_delta_vs_E05": float(observed),
                         "ci95_low": float(np.quantile(diffs, .025)),
                         "ci95_high": float(np.quantile(diffs, .975)),
                         "interpretation": "F3 diagnostic only; this fold has been used during experimentation"})
    out = OUT / "temporal_block_bootstrap.json"
    out.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    print(f"Wrote {len(run())} private paired block-bootstrap intervals")
