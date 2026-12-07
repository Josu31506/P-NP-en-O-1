"""Métricas pooled para evaluar bloques temporales sin promediar RMSE."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

# Keep the pooled evaluator independent of a particular train.utils checkout.
# This lets audits consume predictions produced by an isolated model worktree.
VARS = ("RH", "T", "U", "V")
OFFICIAL_CLIM_RMSE = {"RH": 25.360, "T": 2.0652, "U": 2.6776, "V": 2.0876}
OFFICIAL_HOURS = (0, 3, 6, 9, 12, 15, 18, 21)


def evaluate_pooled(
    blocks: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, object]:
    """Compute official and fold-climatology scores from pooled squared errors.

    Each block is ``(prediction, truth, fold_climatology_prediction, times)``
    with arrays shaped ``(time, row, col, 4)``. Only official 3-hour UTC
    timestamps are scored. SSE and element counts are pooled first; RMSE
    values are not averaged across folds.
    """
    sums = np.zeros(4, dtype=np.float64)
    climatology_sums = np.zeros(4, dtype=np.float64)
    count = 0
    block_count = 0
    for prediction, truth, climatology, timestamps in blocks:
        pred = np.asarray(prediction, dtype=np.float64)
        true = np.asarray(truth, dtype=np.float64)
        clim = np.asarray(climatology, dtype=np.float64)
        times = np.asarray(timestamps, dtype=str)
        if pred.shape != true.shape or pred.shape != clim.shape:
            raise ValueError(f"shapes incompatibles: pred={pred.shape}, truth={true.shape}, clim={clim.shape}")
        if pred.ndim != 4 or pred.shape[-1] != 4 or pred.size == 0 or times.shape != (len(pred),):
            raise ValueError(f"se esperaba shape (time,row,col,4), recibido {pred.shape}")
        mask = np.isin(np.array([int(t[-2:]) for t in times]), OFFICIAL_HOURS)
        pred, true, clim = pred[mask], true[mask], clim[mask]
        if not len(pred):
            continue
        if not (np.isfinite(pred).all() and np.isfinite(true).all() and np.isfinite(clim).all()):
            raise ValueError("hay valores no finitos en un bloque")
        sums += np.square(pred - true).sum(axis=(0, 1, 2))
        climatology_sums += np.square(clim - true).sum(axis=(0, 1, 2))
        count += int(np.prod(pred.shape[:-1]))
        block_count += 1
    if not count:
        raise ValueError("se requiere al menos un bloque de evaluación")

    rmse = np.sqrt(sums / count)
    clim_rmse = np.sqrt(climatology_sums / count)
    if np.any(clim_rmse <= 0):
        raise ValueError("la climatología de un canal tiene RMSE cero; score relativo indefinido")
    denominators = np.asarray([OFFICIAL_CLIM_RMSE[v] for v in VARS], dtype=np.float64)
    relative = rmse / clim_rmse
    return {
        "n_spatiotemporal": count,
        "blocks": block_count,
        "rmse": dict(zip(VARS, rmse.tolist())),
        "fold_climatology_rmse": dict(zip(VARS, clim_rmse.tolist())),
        "official_denominators": dict(zip(VARS, denominators.tolist())),
        "score_official": float(1.0 - np.mean(rmse / denominators)),
        "score_fold_climatology_pooled": float(1.0 - np.mean(relative)),
    }


def validate_chronology(train_times: np.ndarray, validation_times: np.ndarray) -> None:
    """Reject unsorted, duplicated, overlapping or future-leaking time blocks."""
    train = np.asarray(train_times, dtype=str)
    validation = np.asarray(validation_times, dtype=str)
    for label, values in (("train", train), ("validation", validation)):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"timestamps {label} vacíos o no unidimensionales")
        if len(np.unique(values)) != len(values) or np.any(values[:-1] >= values[1:]):
            raise ValueError(f"timestamps {label} duplicados o no estrictamente cronológicos")
    if train[-1] >= validation[0]:
        raise ValueError(f"fuga temporal: train termina {train[-1]}, validation inicia {validation[0]}")
