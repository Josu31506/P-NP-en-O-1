"""Timestamp-indexed causal GFS windows with explicit availability masks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalWindowBatch:
    values: np.ndarray
    available: np.ndarray
    source_indices: np.ndarray
    window_times: np.ndarray


def _timestamps(values: np.ndarray, name: str) -> pd.DatetimeIndex:
    result = pd.to_datetime(np.asarray(values).astype(str), format="%Y%m%d%H", errors="raise")
    if result.has_duplicates:
        raise ValueError(f"{name} contains duplicate timestamps")
    if not result.is_monotonic_increasing:
        raise ValueError(f"{name} timestamps must be strictly ordered")
    return result


def build_temporal_windows(
    X: np.ndarray,
    times: np.ndarray,
    length: int,
    *,
    history_X: np.ndarray | None = None,
    history_times: np.ndarray | None = None,
) -> TemporalWindowBatch:
    """Build exact hourly lags ending at each target time; missing hours are zero-masked.

    Outputs have shape (N,L,17,13,4), with axis 1 ordered oldest-to-current.
    A missing timestamp is represented by a zero placeholder and ``available=False``;
    the function never copies a future field or interpolates an unknown weather state.
    ``history_*`` may provide earlier raw GFS inputs across a train/evaluation boundary.
    """
    x = np.asarray(X, dtype=np.float32)
    target_times = _timestamps(times, "target")
    if x.ndim != 4 or x.shape[0] != len(target_times) or x.shape[1:] != (17, 13, 4):
        raise ValueError(f"X must be (N,17,13,4) matching times, got {x.shape}")
    if length < 1 or length > 24:
        raise ValueError("window length must be between 1 and 24 hours")
    if not np.isfinite(x).all():
        raise ValueError("X contains non-finite values")
    if history_X is None and history_times is not None or history_X is not None and history_times is None:
        raise ValueError("history_X and history_times must be provided together")
    if history_X is None:
        context_x, context_times = x, target_times
    else:
        hx = np.asarray(history_X, dtype=np.float32)
        ht = _timestamps(history_times, "history")
        if hx.ndim != 4 or hx.shape[0] != len(ht) or hx.shape[1:] != x.shape[1:]:
            raise ValueError(f"history_X must be (N,17,13,4) matching history_times, got {hx.shape}")
        if not np.isfinite(hx).all():
            raise ValueError("history_X contains non-finite values")
        if len(ht) and len(target_times) and ht[-1] >= target_times[0]:
            raise ValueError("history timestamps must precede target timestamps")
        context_x = np.concatenate((hx, x), axis=0)
        context_times = ht.append(target_times)

    positions = {timestamp: i for i, timestamp in enumerate(context_times)}
    values = np.zeros((len(x), length) + x.shape[1:], dtype=np.float32)
    available = np.zeros((len(x), length), dtype=bool)
    source_indices = np.full((len(x), length), -1, dtype=np.int64)
    window_times = np.empty((len(x), length), dtype="datetime64[ns]")
    for row, timestamp in enumerate(target_times):
        for col, lag in enumerate(range(length - 1, -1, -1)):
            requested = timestamp - pd.Timedelta(hours=lag)
            window_times[row, col] = requested.to_datetime64()
            index = positions.get(requested)
            if index is not None:
                values[row, col] = context_x[index]
                available[row, col] = True
                source_indices[row, col] = index
                if lag == 0 and not np.array_equal(values[row, col], x[row]):
                    raise ValueError("current timestamp was not aligned with current GFS input")
    return TemporalWindowBatch(values, available, source_indices, window_times)
