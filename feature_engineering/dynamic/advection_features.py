"""First-order horizontal advection proxies at GFS resolution."""
from __future__ import annotations

import numpy as np
from .spatial_gradients import physical_gradient


def scalar_advection(field: np.ndarray, u: np.ndarray, v: np.ndarray,
                     lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    fx, fy = physical_gradient(field, lats, lons)
    return (-(u * fx + v * fy)).astype(np.float32)
