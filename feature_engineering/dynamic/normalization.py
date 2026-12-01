"""Training-index-only feature normalization statistics."""
from __future__ import annotations

import numpy as np


def fit_normalization(values: np.ndarray, train_indices: np.ndarray, axis=(0, 1, 2, 3)) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=np.float32)
    idx = np.asarray(train_indices, dtype=np.int64)
    if x.shape[0] == 0 or idx.size == 0 or np.any(idx < 0) or np.any(idx >= x.shape[0]):
        raise ValueError("train_indices must select at least one valid sample")
    if x.shape[-1] == 0:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty.copy()
    selected = x[idx]
    if not np.isfinite(selected).all():
        raise ValueError("training features contain non-finite values")
    mean = selected.mean(axis=axis, dtype=np.float64).astype(np.float32)
    std = selected.std(axis=axis, dtype=np.float64).astype(np.float32)
    scale = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    return mean, scale


def apply_normalization(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    if np.any(np.asarray(scale) <= 0) or not np.isfinite(scale).all():
        raise ValueError("normalization scales must be finite and strictly positive")
    return ((np.asarray(values, dtype=np.float32) - mean) / scale).astype(np.float32)
