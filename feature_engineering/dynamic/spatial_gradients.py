"""Spatial derivatives on the coarse GFS grid using geographic coordinates."""
from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def physical_gradient(field: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return eastward and northward derivatives (per physical metre).

    `field` ends in (lat, lon); nonuniform and descending coordinate vectors
    are supported by explicit coordinate derivatives. This is a regional
    tangent-plane approximation, suitable for this small domain.
    """
    values = np.asarray(field, dtype=np.float64)
    lat = np.asarray(lats, dtype=np.float64)
    lon = np.asarray(lons, dtype=np.float64)
    if values.shape[-2:] != (lat.size, lon.size) or lat.size < 2 or lon.size < 2:
        raise ValueError("field and coordinate dimensions do not match")
    if not np.isfinite(values).all() or not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("gradient inputs must be finite")
    latr = np.deg2rad(lat)
    lonr = np.deg2rad(lon)
    lat0 = float(np.mean(latr))
    x = EARTH_RADIUS_M * np.cos(lat0) * lonr
    y = EARTH_RADIUS_M * latr
    # np.gradient accepts coordinates monotonic in either direction. The
    # physical edges use the standard second-order one-sided stencil.
    dy = np.gradient(values, y, axis=-2, edge_order=1)
    dx = np.gradient(values, x, axis=-1, edge_order=1)
    return dx.astype(np.float32), dy.astype(np.float32)
