"""SI-consistent experimental weather and terrain interaction features.

The upstream ``cnn_uv_v2`` implementation is deliberately left intact so its
checkpoint and prediction contract remain loadable. This module computes a
separate, explicitly versioned feature variant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from train.utils.data import hour_of_day

EARTH_RADIUS_M = 6_371_008.8
TERRAIN_GEOMETRY_NAMES = (
    "elevation", "dh_dx", "dh_dy", "slope_degrees", "aspect_sin", "aspect_cos", "aspect_flat_mask"
)


@dataclass(frozen=True)
class DynamicFeatures:
    values: np.ndarray
    names: tuple[str, ...]
    units: tuple[str, ...]
    metadata: dict[str, object]


def _validate_axes(lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat, lon = np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)
    if lat.ndim != 1 or lon.ndim != 1 or min(lat.size, lon.size) < 3:
        raise ValueError("latitudes/longitudes deben ser ejes unidimensionales con >=3 puntos")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("coordenadas no finitas")
    if not (np.all(np.diff(lat) > 0) or np.all(np.diff(lat) < 0)):
        raise ValueError("las latitudes deben ser estrictamente monótonas")
    if not np.all(np.diff(lon) > 0):
        raise ValueError("las longitudes deben ser estrictamente crecientes")
    if np.any(np.abs(lat) >= 90) or np.any(np.abs(lon) > 180):
        raise ValueError("coordenadas fuera de rango geográfico")
    phi = np.deg2rad(lat)
    y_m = EARTH_RADIUS_M * phi  # norte positivo, aunque el eje esté en orden descendente
    x_equator_m = EARTH_RADIUS_M * np.deg2rad(lon)
    return lat, y_m, x_equator_m


def _physical_gradients(
    field: np.ndarray, lat: np.ndarray, y_m: np.ndarray, x_equator_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (east, north) derivatives per physical metre on the lat/lon grid."""
    phi = np.deg2rad(lat)
    df_dy = np.gradient(field, y_m, axis=1, edge_order=2)
    df_dx_equator = np.gradient(field, x_equator_m, axis=2, edge_order=2)
    df_dx = df_dx_equator / np.cos(phi)[None, :, None]
    return df_dx, df_dy


def physical_wind_diagnostics(
    u: np.ndarray, v: np.ndarray, gfs_lats: np.ndarray, gfs_lons: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute divergence, vorticity and horizontal advection in SI coordinates.

    Assumes U is eastward-positive and V northward-positive, both in m/s.
    GFS latitude may be descending; coordinate-aware gradients preserve the
    north-positive derivative convention.
    """
    uu, vv = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    if uu.shape != vv.shape or uu.ndim != 3:
        raise ValueError("u y v deben compartir shape (time, lat, lon)")
    lat, y_m, x_m = _validate_axes(gfs_lats, gfs_lons)
    if uu.shape[1:] != (lat.size, len(gfs_lons)):
        raise ValueError(f"shape de viento {uu.shape} no corresponde a ejes {(lat.size, len(gfs_lons))}")
    if not np.isfinite(uu).all() or not np.isfinite(vv).all():
        raise ValueError("viento contiene NaN o infinitos")
    du_dx, du_dy = _physical_gradients(uu, lat, y_m, x_m)
    dv_dx, dv_dy = _physical_gradients(vv, lat, y_m, x_m)
    return {
        "divergence_s-1": du_dx + dv_dy,
        "vorticity_s-1": dv_dx - du_dy,
        "advection_u_m_s-2": uu * du_dx + vv * du_dy,
        "advection_v_m_s-2": uu * dv_dx + vv * dv_dy,
    }


def compute_dynamic_features(
    X: np.ndarray,
    times: np.ndarray,
    hourly_gfs_climatology: np.ndarray,
    gfs_lats: np.ndarray,
    gfs_lons: np.ndarray,
) -> DynamicFeatures:
    """Build dynamic channels using physical distances and a train-only hourly climatology."""
    x = np.asarray(X, dtype=np.float64)
    times = np.asarray(times, dtype=str)
    clim = np.asarray(hourly_gfs_climatology, dtype=np.float64)
    lat, _, _ = _validate_axes(gfs_lats, gfs_lons)
    if x.ndim != 4 or x.shape[1:] != (len(lat), len(gfs_lons), 4) or len(times) != len(x):
        raise ValueError(f"X debe tener shape (n,{len(lat)},{len(gfs_lons)},4), recibido {x.shape}")
    if clim.shape != (24, len(lat), len(gfs_lons), 4):
        raise ValueError(f"climatología horaria con shape inválido: {clim.shape}")
    if not np.isfinite(x).all() or not np.isfinite(clim).all():
        raise ValueError("X o climatología con NaN/inf")
    hours = hour_of_day(times)
    anomaly = x - clim[hours]
    u, v = x[..., 2], x[..., 3]
    speed = np.hypot(u, v)
    denom = np.maximum(speed, 1e-6)
    diagnostics = physical_wind_diagnostics(u, v, gfs_lats, gfs_lons)
    fields = [x, anomaly, speed[..., None], (u/denom)[..., None], (v/denom)[..., None]]
    names = ["raw_RH", "raw_T", "raw_U", "raw_V", "anomaly_RH", "anomaly_T", "anomaly_U", "anomaly_V",
             "wind_speed", "wind_unit_u", "wind_unit_v"]
    units = ["%", "K", "m/s", "m/s", "%", "K", "m/s", "m/s", "m/s", "1", "1"]
    for name in ("divergence_s-1", "vorticity_s-1", "advection_u_m_s-2", "advection_v_m_s-2"):
        fields.append(diagnostics[name][..., None])
        names.append(name)
        units.append("s^-1" if name.endswith("s-1") else "m s^-2")
    values = np.concatenate(fields, axis=-1).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("features dinámicas físicas no finitas")
    return DynamicFeatures(values, tuple(names), tuple(units), {
        "variant": "physical_dynamic_v1",
        "coordinate_convention": "east-positive x, north-positive y; spherical local metric",
        "gfs_latitude_order": "preserved from source; gradients use coordinate values, not row direction",
        "wind_sign_assumption": "U eastward-positive and V northward-positive; confirm with source data dictionary",
        "derivative_units": "per metre; advection units m/s^2",
        "climatology": "hourly, must be fitted exclusively from the training subset of each fold",
    })


def compute_terrain_geometry(dem: np.ndarray, wrf_lats: np.ndarray, wrf_lons: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, np.ndarray]]:
    """Return the seven terrain_geometry channels and raw physical gradients."""
    z = np.asarray(dem, dtype=np.float64)
    lat, lon = np.asarray(wrf_lats, dtype=np.float64), np.asarray(wrf_lons, dtype=np.float64)
    if z.shape != (len(lat), len(lon)) or z.ndim != 2 or min(z.shape) < 3:
        raise ValueError("DEM debe tener shape (len(wrf_lats), len(wrf_lons)) con >=3 filas/columnas")
    if not np.isfinite(z).all() or not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("DEM o coordenadas WRF contienen NaN/inf")
    if not np.all(np.diff(lat) > 0) or not np.all(np.diff(lon) > 0):
        raise ValueError("ejes WRF deben ser estrictamente crecientes")
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    y_m = EARTH_RADIUS_M * (phi - phi[0])
    x_equator_m = EARTH_RADIUS_M * (lam - lam[0])
    dh_dx = np.gradient(z, x_equator_m, axis=1, edge_order=2) / np.cos(phi)[:, None]
    dh_dy = np.gradient(z, y_m, axis=0, edge_order=2)
    slope = np.rad2deg(np.arctan(np.hypot(dh_dx, dh_dy)))
    flat = np.hypot(dh_dx, dh_dy) <= 1e-8
    aspect = np.mod(np.rad2deg(np.arctan2(-dh_dx, -dh_dy)), 360.0)
    aspect[flat] = 0.0
    raw = np.stack([z, dh_dx, dh_dy, slope, np.where(flat, 0.0, np.sin(np.deg2rad(aspect))),
                    np.where(flat, 0.0, np.cos(np.deg2rad(aspect))), flat.astype(np.float64)], axis=-1)
    mean = raw.mean(axis=(0, 1), keepdims=True)
    scale = raw.std(axis=(0, 1), keepdims=True)
    scale[scale < 1e-12] = 1.0
    normalized = ((raw - mean) / scale).astype(np.float32)
    return normalized, TERRAIN_GEOMETRY_NAMES, {"dh_dx": dh_dx, "dh_dy": dh_dy}


def compute_wind_relief_interactions(
    u: np.ndarray,
    v: np.ndarray,
    gfs_lats: np.ndarray,
    gfs_lons: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
    dh_dx_wrf: np.ndarray,
    dh_dy_wrf: np.ndarray,
) -> DynamicFeatures:
    """Project terrain gradients to the GFS grid without extrapolating outside WRF.

    Interactions are along-gradient and cross-gradient wind components, plus a
    validity channel. Off-domain coarse cells receive zero interaction and a
    zero validity mask, so zero cannot be mistaken for an observed flat slope.
    """
    uu, vv = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    wrf_lat, wrf_lon = np.asarray(wrf_lats, dtype=np.float64), np.asarray(wrf_lons, dtype=np.float64)
    dx, dy = np.asarray(dh_dx_wrf, dtype=np.float64), np.asarray(dh_dy_wrf, dtype=np.float64)
    if dx.shape != (len(wrf_lat), len(wrf_lon)) or dy.shape != dx.shape:
        raise ValueError("gradientes WRF no coinciden con las coordenadas")
    if not np.all(np.diff(wrf_lat) > 0) or not np.all(np.diff(wrf_lon) > 0):
        raise ValueError("ejes WRF deben ser estrictamente crecientes")
    lat, _, _ = _validate_axes(gfs_lats, gfs_lons)
    if uu.shape != vv.shape or uu.ndim != 3 or uu.shape[1:] != (len(lat), len(gfs_lons)):
        raise ValueError("u/v no corresponden a la grilla GFS")
    points = np.stack(np.meshgrid(lat, np.asarray(gfs_lons, dtype=np.float64), indexing="ij"), axis=-1)
    ix = RegularGridInterpolator((wrf_lat, wrf_lon), dx, bounds_error=False, fill_value=np.nan)(points)
    iy = RegularGridInterpolator((wrf_lat, wrf_lon), dy, bounds_error=False, fill_value=np.nan)(points)
    valid = np.isfinite(ix) & np.isfinite(iy)
    ix = np.where(valid, ix, 0.0)
    iy = np.where(valid, iy, 0.0)
    along = uu * ix[None] + vv * iy[None]
    cross = -uu * iy[None] + vv * ix[None]
    result = np.stack([along, cross, np.broadcast_to(valid, along.shape)], axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("interacciones viento-relieve no finitas")
    return DynamicFeatures(result, ("wind_along_terrain_gradient", "wind_cross_terrain_gradient", "terrain_gradient_valid"),
                           ("m/s", "m/s", "1"), {
                               "variant": "wind_relief_interaction_v1",
                               "interpolation": "bilinear from WRF terrain gradients to in-domain GFS coordinates",
                               "off_domain": "no extrapolation; interactions zero with validity=0",
                               "wind_sign_assumption": "U eastward-positive and V northward-positive",
                           })
