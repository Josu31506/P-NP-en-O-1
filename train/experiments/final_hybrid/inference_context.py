"""Validate GFS history and build F15-compatible temporal input windows.

This is the input adapter only. It does not load checkpoints or claim parity
with a deployed/submitted model; callers must provide the matching F15 models.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

MAX_F15_CONTEXT_HOURS = 24
GRID_SHAPE = (17, 13)
VARIABLES = ("RH", "T", "U", "V")


def prepare_f15_context(
    X: np.ndarray,
    times: np.ndarray,
    n_lags: int,
    variables: tuple[str, ...] = VARIABLES,
) -> dict:
    """Build one ``(1, n_lags, 17, 13, 4)`` input for the latest timestamp.

    `X` must contain 1–24 consecutive hourly GFS grids in chronological order.
    Missing prehistory is filled with the current sample, matching
    `train.utils.data.make_windows`; gaps inside supplied history are rejected.
    """
    values = np.asarray(X, dtype=np.float32)
    stamps = np.asarray(times, dtype=str)
    n_lags = int(n_lags)
    if tuple(variables) != VARIABLES:
        raise ValueError("variables must be ordered as RH,T,U,V")
    if not 1 <= n_lags <= MAX_F15_CONTEXT_HOURS:
        raise ValueError("n_lags must be between 1 and 24")
    if values.ndim != 4 or values.shape[1:] != (*GRID_SHAPE, len(VARIABLES)):
        raise ValueError("X must have shape (hours, 17, 13, 4) in RH,T,U,V order")
    if not 1 <= len(values) <= MAX_F15_CONTEXT_HOURS:
        raise ValueError("history must contain between 1 and 24 hourly samples")
    if stamps.shape != (len(values),):
        raise ValueError("times must contain one YYYYMMDDHH timestamp per input sample")
    if not np.isfinite(values).all():
        raise ValueError("X contains NaN or infinite values")

    try:
        parsed = [datetime.strptime(str(stamp), "%Y%m%d%H") for stamp in stamps]
    except ValueError as exc:
        raise ValueError("timestamps must use YYYYMMDDHH UTC format") from exc
    if any(b - a != timedelta(hours=1) for a, b in zip(parsed, parsed[1:])):
        raise ValueError("timestamps must be unique, increasing, and exactly hourly")

    positions = {stamp: index for index, stamp in enumerate(parsed)}
    target = parsed[-1]
    window = np.empty((1, n_lags, *values.shape[1:]), dtype=np.float32)
    missing = 0
    for column, lag in enumerate(range(n_lags - 1, -1, -1)):
        source_time = target - timedelta(hours=lag)
        source_index = positions.get(source_time)
        if source_index is None:
            source_index = len(values) - 1
            missing += 1
        window[0, column] = values[source_index]

    return {
        "window": window,
        "target_time": stamps[-1],
        "input_times": tuple(stamps.tolist()),
        "variables": VARIABLES,
        "n_lags": n_lags,
        "padded_lags": missing,
        "padding_rule": "repeat current sample for unavailable prehistory, matching make_windows",
    }
