"""Low-resolution wind/terrain interaction helpers."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .spatial_gradients import physical_gradient


def interpolate_gfs_to_wrf(field: np.ndarray, gfs_lats: np.ndarray, gfs_lons: np.ndarray,
                           wrf_lats: np.ndarray, wrf_lons: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a GFS field to WRF coordinates, no extrapolation."""
    lat, lon = np.asarray(gfs_lats), np.asarray(gfs_lons)
    vals = np.asarray(field)
    if lat[0] > lat[-1]:
        lat, vals = lat[::-1], vals[..., ::-1, :]
    if lon[0] > lon[-1]:
        lon, vals = lon[::-1], vals[..., :, ::-1]
    interp = RegularGridInterpolator((lat, lon), vals, method="linear", bounds_error=True)
    yy, xx = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
    return interp(np.stack((yy, xx), axis=-1)).astype(np.float32)


def orographic_wind_interaction(u: np.ndarray, v: np.ndarray, dh_dx: np.ndarray,
                                dh_dy: np.ndarray, threshold: float = 1e-8) -> dict[str, np.ndarray]:
    speed = np.hypot(u, v)
    ascent = u * dh_dx + v * dh_dy
    slope = np.hypot(dh_dx, dh_dy)
    normal = np.divide(ascent, slope, out=np.zeros_like(ascent,dtype=np.float32),where=slope>threshold)
    tangent = np.divide(-u*dh_dy+v*dh_dx, slope, out=np.zeros_like(ascent,dtype=np.float32),where=slope>threshold)
    denom = speed * slope
    alignment = np.divide(ascent, denom, out=np.zeros_like(ascent, dtype=np.float32), where=denom > threshold)
    return {"wind_terrain_ascent_proxy": ascent.astype(np.float32),
            "wind_terrain_normal_component":normal.astype(np.float32),
            "wind_terrain_tangent_component":tangent.astype(np.float32),
            "windward_exposure":np.maximum(normal,0).astype(np.float32),
            "wind_terrain_alignment_cosine": np.clip(alignment, -1, 1).astype(np.float32)}


def compute_orographic_features(windows: np.ndarray, static, dem: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Interpolate input winds to WRF and combine with raw physical DEM slopes.

    Returns (N,3,70,35,5). The ascent quantity is a horizontal wind/slope
    projection in m s-1 and is a proxy, not measured vertical velocity.
    """
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 5 or x.shape[1:] != (3,17,13,4):
        raise ValueError(f"windows expected (N,3,17,13,4), received {x.shape}")
    dh_dx, dh_dy = physical_gradient(np.asarray(dem, dtype=np.float32),
                                     static.wrf_lats, static.wrf_lons)
    result=[]
    for sample in range(len(x)):
        history=[]
        for lag in range(3):
            u=interpolate_gfs_to_wrf(x[sample,lag,...,2],static.gfs_lats,static.gfs_lons,
                                     static.wrf_lats,static.wrf_lons)
            v=interpolate_gfs_to_wrf(x[sample,lag,...,3],static.gfs_lats,static.gfs_lons,
                                     static.wrf_lats,static.wrf_lons)
            interaction=orographic_wind_interaction(u,v,dh_dx,dh_dy)
            history.append(np.stack([interaction[name] for name in (
                "wind_terrain_ascent_proxy","wind_terrain_normal_component",
                "wind_terrain_tangent_component","windward_exposure",
                "wind_terrain_alignment_cosine")],axis=-1))
        result.append(history)
    return np.asarray(result,dtype=np.float32), ["wind_terrain_ascent_proxy",
        "wind_terrain_normal_component","wind_terrain_tangent_component",
        "windward_exposure","wind_terrain_alignment_cosine"]
