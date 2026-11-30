"""Métrica oficial y diagnósticos por variable."""

from __future__ import annotations

import numpy as np

from train.utils.data import VARS, climatology, hour_of_day

__all__ = ["climatology", "rmse", "evaluate"]


def rmse(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))


def evaluate(pred: np.ndarray, true: np.ndarray, times: np.ndarray, clim: np.ndarray, hours=None) -> dict:
    """Score oficial + RMSE, ratio y sesgo por variable.

    `clim` debe venir del train del fold (nunca del período evaluado).
    `hours` filtra horas UTC (por ejemplo, (0, 3, ..., 21) para el test de Kaggle).
    """
    h = hour_of_day(times)
    if hours is not None:
        mask = np.isin(h, list(hours))
        pred, true, h = pred[mask], true[mask], h[mask]

    clim_pred = clim[h]
    r = rmse(pred, true)
    rc = rmse(clim_pred, true)
    ratio = r / rc
    bias = (pred - true).mean(axis=(0, 1, 2))
    return {
        "n": int(len(pred)),
        "score": float(1.0 - ratio.mean()),
        "rmse": dict(zip(VARS, (float(x) for x in r))),
        "rmse_clim": dict(zip(VARS, (float(x) for x in rc))),
        "ratio": dict(zip(VARS, (float(x) for x in ratio))),
        "bias": dict(zip(VARS, (float(x) for x in bias))),
    }
