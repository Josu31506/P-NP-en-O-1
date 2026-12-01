"""Causal hourly feature differences for three-time model windows."""
from __future__ import annotations

import numpy as np


def causal_differences(windows: np.ndarray, times: np.ndarray,
                       availability_times: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return current-minus-previous and previous-minus-two-hours arrays.

    Missing-hour windows are flagged; their values are still computed from the
    repository's existing nearest-hour window policy and must not be confused
    with observed temporal tendencies.
    """
    x = np.asarray(windows, dtype=np.float32)
    t = np.asarray(times).astype(str)
    if x.ndim != 5 or x.shape[1] != 3 or len(t) != len(x):
        raise ValueError("windows must have shape (N,3,H,W,C) matching times")
    from datetime import datetime, timedelta
    available = set(t if availability_times is None else np.asarray(availability_times).astype(str))
    valid = np.ones((len(t), 2), dtype=np.float32)
    for i, value in enumerate(t):
        now = datetime.strptime(value, "%Y%m%d%H")
        valid[i, 0] = float((now - timedelta(hours=1)).strftime("%Y%m%d%H") in available)
        valid[i, 1] = float((now - timedelta(hours=2)).strftime("%Y%m%d%H") in available)
    return x[:, 2] - x[:, 1], x[:, 1] - x[:, 0], valid
