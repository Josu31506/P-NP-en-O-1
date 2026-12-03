"""Correlaciones descriptivas entre errores OOF de U/V y GFS actual."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.experiments.postprocessing.run_correctors import CACHE, FOLDS, load_folds
from train.utils.data import VARS, hour_of_day


HOURS_3H = tuple(range(0, 24, 3))
GFS_START = 2 * len(VARS)
RESULTS = Path(__file__).parent / "results" / "2026-12-02"


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    a = left.reshape(-1).astype(np.float64)
    b = right.reshape(-1).astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def _remove_cell_hour_mean(values: np.ndarray, hours: np.ndarray) -> np.ndarray:
    centered = np.empty_like(values)
    for hour in HOURS_3H:
        mask = hours == hour
        if mask.any():
            subset = values[mask]
            centered[mask] = subset - subset.mean(axis=0, keepdims=True)
    return centered


def main() -> None:
    folds = load_folds()
    result = {
        "cache": str(CACHE),
        "target": "OOF residual = WRF truth - hybrid_ens prediction",
        "input": "current bilinearly upsampled GFS U/V",
        "scored_hours_utc": list(HOURS_3H),
        "per_fold": {},
        "note": (
            "Cell/hour demeaning uses each validation fold's own means. It is "
            "descriptive only, not a deployable or leakage-free correction."
        ),
    }

    for fold_name in FOLDS:
        fold = folds[fold_name]
        selected = np.isin(hour_of_day(fold["times"]), HOURS_3H)
        hours = hour_of_day(fold["times"][selected])
        residual = fold["residual"][selected]
        gfs = fold["features"][selected, ..., GFS_START:GFS_START + len(VARS)]
        centered_residual = _remove_cell_hour_mean(residual, hours)
        centered_gfs = _remove_cell_hour_mean(gfs, hours)

        correlations = {"raw": {}, "demeaned_by_cell_hour": {}}
        for target in ("U", "V"):
            target_index = VARS.index(target)
            for input_variable in ("U", "V"):
                input_index = VARS.index(input_variable)
                name = f"{target}_residual_vs_GFS_{input_variable}"
                correlations["raw"][name] = _pearson(
                    residual[..., target_index], gfs[..., input_index]
                )
                correlations["demeaned_by_cell_hour"][name] = _pearson(
                    centered_residual[..., target_index],
                    centered_gfs[..., input_index],
                )
        result["per_fold"][fold_name] = {
            "n_hours": int(selected.sum()),
            "n_hour_cells": int(selected.sum() * np.prod(residual.shape[1:3])),
            **correlations,
        }

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "wind_residual_correlations.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["per_fold"], indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
