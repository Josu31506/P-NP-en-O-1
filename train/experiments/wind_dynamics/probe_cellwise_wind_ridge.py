"""Prueba Ridge local por celda para transferir anomalías GFS a viento WRF."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.experiments.postprocessing.run_correctors import upsample_gfs_inputs
from train.utils.data import (
    VARS,
    climatology,
    hour_of_day,
    load_data,
    make_folds,
    make_windows,
)
from train.utils.metrics import evaluate


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "train" / "experiments" / "wind_dynamics" / "results"
HOURS_3H = tuple(range(0, 24, 3))
WIND_INDICES = (VARS.index("U"), VARS.index("V"))


def _per_cell_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Ajusta una regresión estandarizada independiente para cada celda."""
    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    x_std = np.maximum(x_std, np.float32(1e-5))
    y_mean = y_train.mean(axis=0)

    z = ((x_train - x_mean) / x_std).astype(np.float32, copy=False)
    target = (y_train - y_mean).astype(np.float32, copy=False)
    gram = np.einsum("tnp,tnq->npq", z, z, optimize=True)
    cross = np.einsum("tnp,tnc->npc", z, target, optimize=True)
    gram += np.eye(gram.shape[-1], dtype=np.float32)[None] * np.float32(alpha)
    coefficients = np.linalg.solve(gram, cross)

    z_eval = ((x_eval - x_mean) / x_std).astype(np.float32, copy=False)
    return (
        np.einsum("tnp,npc->tnc", z_eval, coefficients, optimize=True) + y_mean
    ).astype(np.float32)


def _features(split, fit_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fit_times = split.times[fit_indices]
    gfs_clim = climatology(split.X[fit_indices], fit_times)
    gfs_anomaly = (
        split.X - gfs_clim[hour_of_day(split.times)]
    ).astype(np.float32)
    windows = make_windows(gfs_anomaly, split.times, n_lags=3)
    selected = windows[..., list(WIND_INDICES)]
    features = np.concatenate(
        [selected[:, lag] for lag in range(selected.shape[1])],
        axis=-1,
    )
    return upsample_gfs_inputs(features, split.static), gfs_clim


def main() -> None:
    train, _ = load_data()
    result = {
        "target": "WRF wind anomaly relative to train-only hourly/cell climatology",
        "features": "per-cell Ridge on current and two lagged GFS U/V anomalies",
        "fit": "each outer fold's training period only",
        "folds": {},
        "alpha": 1.0,
    }

    for name, split in make_folds(train, ["F1", "F2", "F3"]):
        fit_indices = split.train_indices
        eval_indices = split.eval_indices
        features, _ = _features(split, fit_indices)
        feature_matrix = features.reshape(len(split), -1, features.shape[-1])

        y_clim = climatology(split.Y[fit_indices], split.times[fit_indices])
        target_anomaly = (
            split.Y - y_clim[hour_of_day(split.times)]
        )[..., list(WIND_INDICES)]
        target_matrix = target_anomaly.reshape(len(split), -1, len(WIND_INDICES))

        predicted_anomaly = _per_cell_ridge(
            feature_matrix[fit_indices],
            target_matrix[fit_indices],
            feature_matrix[eval_indices],
            alpha=1.0,
        )
        prediction = y_clim[hour_of_day(split.times[eval_indices])].copy()
        prediction[..., list(WIND_INDICES)] += predicted_anomaly.reshape(
            len(eval_indices), *split.Y.shape[1:3], len(WIND_INDICES)
        )
        truth = split.Y[eval_indices]
        times = split.times[eval_indices]
        metrics = evaluate(prediction, truth, times, y_clim, hours=HOURS_3H)
        result["folds"][name] = {
            "score_3h": metrics["score"],
            "score_3h_by_variable": metrics["score_by_variable"],
            "rmse_3h": metrics["rmse"],
            "rmse_clim_3h": metrics["rmse_clim"],
            "n_train_hours": len(fit_indices),
            "n_eval_hours": len(eval_indices),
        }
        print(
            f"{name}: score={metrics['score']:.5f}; "
            f"U={metrics['score_by_variable']['U']:.5f}; "
            f"V={metrics['score_by_variable']['V']:.5f}",
            flush=True,
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "cellwise_wind_ridge.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
