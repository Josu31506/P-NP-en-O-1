"""Sanity checks for dynamic feature tensors and temporal provenance."""
from __future__ import annotations

import numpy as np


def validate_dynamic_tensor(values: np.ndarray, names: list[str], expected_prefix: tuple[int, ...]) -> None:
    x = np.asarray(values)
    if x.shape[:-1] != expected_prefix or x.shape[-1] != len(names):
        raise ValueError(f"dynamic feature shape mismatch: {x.shape}, names={len(names)}")
    if len(names) != len(set(names)):
        raise ValueError("dynamic feature names must be unique")
    if not np.isfinite(x).all():
        raise ValueError("dynamic features contain NaN or Inf")
