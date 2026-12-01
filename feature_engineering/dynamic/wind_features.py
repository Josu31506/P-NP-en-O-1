"""Wind-derived GFS features in physical units."""
from __future__ import annotations

import numpy as np
from .spatial_gradients import physical_gradient


def compute_wind_features(u: np.ndarray, v: np.ndarray, lats: np.ndarray,
                          lons: np.ndarray, calm_threshold: float = 1e-6) -> dict[str, np.ndarray]:
    u, v = np.asarray(u, np.float32), np.asarray(v, np.float32)
    speed = np.hypot(u, v)
    safe = np.maximum(speed, calm_threshold)
    east_unit = np.divide(u, safe, out=np.zeros_like(u), where=speed > calm_threshold)
    north_unit = np.divide(v, safe, out=np.zeros_like(v), where=speed > calm_threshold)
    du_dx, du_dy = physical_gradient(u, lats, lons)
    dv_dx, dv_dy = physical_gradient(v, lats, lons)
    return {
        "wind_speed": speed,
        "wind_direction_east_unit": east_unit,
        "wind_direction_north_unit": north_unit,
        "wind_divergence": du_dx + dv_dy,
        "wind_vorticity": dv_dx - du_dy,
        "wind_stretching_deformation": du_dx - dv_dy,
        "wind_shear_deformation": dv_dx + du_dy,
    }
