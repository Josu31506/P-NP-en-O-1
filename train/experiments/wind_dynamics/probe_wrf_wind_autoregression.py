"""Evalúa si la persistencia WRF ayuda en un rollout causal de viento U/V."""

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
)
from train.utils.metrics import evaluate


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "train" / "experiments" / "wind_dynamics" / "results"
HOURS_3H = tuple(range(0, 24, 3))
WIND = (VARS.index("U"), VARS.index("V"))


def _previous_index(times: np.ndarray) -> dict[int, int]:
    positions = {str(timestamp): i for i, timestamp in enumerate(times)}
    previous = {}
    for i, timestamp in enumerate(times):
        value = np.datetime64(
            f"{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}T"
            f"{timestamp[8:10]}:00"
        ) - np.timedelta64(1, "h")
        key = value.astype("datetime64[h]").astype(str).replace("-", "").replace("T", "")
        if key in positions:
            previous[i] = positions[key]
    return previous


def _fit_local_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    x_mean = x.mean(axis=0)
    x_std = np.maximum(x.std(axis=0), np.float32(1e-5))
    y_mean = y.mean(axis=0)
    z = ((x - x_mean) / x_std).astype(np.float32, copy=False)
    centered_y = (y - y_mean).astype(np.float32, copy=False)
    gram = np.einsum("tnp,tnq->npq", z, z, optimize=True)
    cross = np.einsum("tnp,tnc->npc", z, centered_y, optimize=True)
    gram += np.eye(z.shape[-1], dtype=np.float32)[None] * np.float32(alpha)
    return x_mean, x_std, y_mean, np.linalg.solve(gram, cross)


def _predict_local_ridge(x, state):
    x_mean, x_std, y_mean, coefficients = state
    z = ((x - x_mean) / x_std).astype(np.float32, copy=False)
    return (
        np.einsum("tnp,npc->tnc", z, coefficients, optimize=True) + y_mean
    ).astype(np.float32)


def main() -> None:
    train, _ = load_data()
    result = {
        "target": "WRF U/V anomalies with a causal previous-WRF state",
        "features": "previous-hour WRF anomaly U/V + current GFS anomaly U/V",
        "rollout": (
            "teacher forcing only in outer train; validation uses prior "
            "predictions, and resets the state to zero across missing hours"
        ),
        "ridge_alpha": 1.0,
        "folds": {},
    }

    for name, split in make_folds(train, ["F1", "F2", "F3"]):
        fit_indices = split.train_indices
        eval_indices = split.eval_indices
        times = split.times
        h = hour_of_day(times)
        y_clim = climatology(
            split.Y[fit_indices], times[fit_indices]
        )
        gfs_clim = climatology(
            split.X[fit_indices], times[fit_indices]
        )
        y_anomaly = (
            split.Y - y_clim[h]
        )[..., list(WIND)]
        gfs_anomaly = (
            split.X - gfs_clim[h]
        )[..., list(WIND)]
        gfs_wrf = upsample_gfs_inputs(gfs_anomaly, split.static)
        previous = _previous_index(times)

        fit_set = set(fit_indices.tolist())
        train_rows = [
            i for i in fit_indices
            if i in previous and previous[i] in fit_set
        ]
        previous_state = np.stack(
            [y_anomaly[previous[i]] for i in train_rows]
        )
        train_features = np.concatenate(
            [previous_state, gfs_wrf[train_rows]], axis=-1
        ).reshape(len(train_rows), -1, 4)
        train_target = y_anomaly[train_rows].reshape(
            len(train_rows), -1, 2
        )
        model = _fit_local_ridge(train_features, train_target)

        rollout = {}
        predictions = np.empty(
            (len(eval_indices), *split.Y.shape[1:3], 2),
            dtype=np.float32,
        )
        for row, i in enumerate(eval_indices):
            p = previous.get(int(i))
            if p is not None and p in rollout:
                state_input = rollout[p]
            elif p is not None and p in fit_set:
                state_input = y_anomaly[p]
            else:
                state_input = np.zeros_like(y_anomaly[int(i)])
            features = np.concatenate(
                [state_input, gfs_wrf[int(i)]], axis=-1
            )[None].reshape(1, -1, 4)
            predicted = _predict_local_ridge(features, model)[0].reshape(
                *split.Y.shape[1:3], 2
            )
            rollout[int(i)] = predicted
            predictions[row] = predicted

        pred = y_clim[h[eval_indices]].copy()
        pred[..., list(WIND)] += predictions
        metrics = evaluate(
            pred,
            split.Y[eval_indices],
            times[eval_indices],
            y_clim,
            hours=HOURS_3H,
        )
        result["folds"][name] = {
            "score_3h": metrics["score"],
            "score_3h_by_variable": metrics["score_by_variable"],
            "rmse_3h": metrics["rmse"],
            "rmse_clim_3h": metrics["rmse_clim"],
            "train_transitions": len(train_rows),
        }
        print(
            f"{name}: score={metrics['score']:.5f}; "
            f"U={metrics['score_by_variable']['U']:.5f}; "
            f"V={metrics['score_by_variable']['V']:.5f}",
            flush=True,
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "wrf_wind_autoregression.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
