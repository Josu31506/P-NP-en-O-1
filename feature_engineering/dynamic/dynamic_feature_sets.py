"""Named dynamic feature sets computed from causal, physical GFS inputs."""
from __future__ import annotations

import numpy as np
from .advection_features import scalar_advection
from .spatial_gradients import physical_gradient
from .thermodynamic_features import compute_thermodynamic_features
from .wind_features import compute_wind_features
from .temporal_features import causal_differences
from .validation import validate_dynamic_tensor

BASE_NAMES = ("wind_speed", "wind_direction_east_unit", "wind_direction_north_unit",
              "wind_divergence", "wind_vorticity", "wind_stretching_deformation",
              "wind_shear_deformation", "saturation_vapor_pressure_hpa",
              "actual_vapor_pressure_hpa", "vapor_pressure_deficit_hpa", "dewpoint_k",
              "temperature_gradient_east", "temperature_gradient_north",
              "rh_advection_proxy", "temperature_advection_k_s",
              "rh_tendency_1h", "temperature_tendency_1h", "u_tendency_1h", "v_tendency_1h",
              "rh_tendency_2h", "temperature_tendency_2h", "u_tendency_2h", "v_tendency_2h",
              "temporal_gap_1h", "temporal_gap_2h")


def feature_names(feature_set: str = "full") -> list[str]:
    if feature_set == "none": return []
    if feature_set in ("orographic", "full_orographic"):
        return list(BASE_NAMES) if feature_set == "full_orographic" else []
    groups = {"wind": BASE_NAMES[:7], "thermodynamic": BASE_NAMES[7:11],
              "gradients_advection": BASE_NAMES[11:15], "temporal": BASE_NAMES[15:]}
    sets = {**groups,
            "wind_thermodynamic": groups["wind"] + groups["thermodynamic"],
            "wind_gradients": groups["wind"] + groups["gradients_advection"],
            "thermodynamic_gradients": groups["thermodynamic"] + groups["gradients_advection"],
            "wind_thermodynamic_gradients": groups["wind"] + groups["thermodynamic"] + groups["gradients_advection"],
            "full": BASE_NAMES}
    if feature_set not in sets: raise ValueError(f"unknown dynamic feature set {feature_set!r}")
    return list(sets[feature_set])


def compute_dynamic_features(windows: np.ndarray, times: np.ndarray, static,
                             feature_set: str = "full",
                             availability_times: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """Compute features on (N,3,17,13,4) windows, before normalization."""
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 5 or x.shape[1:] != (3, 17, 13, 4):
        raise ValueError(f"windows expected (N,3,17,13,4), received {x.shape}")
    if feature_set == "none": return np.empty(x.shape[:-1] + (0,), np.float32), []
    # Values are produced for all three input times. Tendency channels are
    # repeated along the three-position axis to keep channel shapes uniform.
    fields: dict[str, np.ndarray] = {}
    for ti in range(3):
        rh, temp, u, v = (x[:, ti, ..., c] for c in range(4))
        wind = compute_wind_features(u, v, static.gfs_lats, static.gfs_lons)
        thermo = compute_thermodynamic_features(temp, rh)
        tx, ty = physical_gradient(temp, static.gfs_lats, static.gfs_lons)
        rh_adv = scalar_advection(rh, u, v, static.gfs_lats, static.gfs_lons)
        t_adv = scalar_advection(temp, u, v, static.gfs_lats, static.gfs_lons)
        current = {**wind, **thermo, "temperature_gradient_east": tx,
                   "temperature_gradient_north": ty, "rh_advection_proxy": rh_adv,
                   "temperature_advection_k_s": t_adv}
        for name, value in current.items(): fields.setdefault(name, []).append(value)
    stacked = {name: np.stack(value, axis=1) for name, value in fields.items()}
    d1, d2, gap = causal_differences(x, times, availability_times)
    for c, name in enumerate(("rh_tendency_1h", "temperature_tendency_1h", "u_tendency_1h", "v_tendency_1h")):
        stacked[name] = np.repeat(d1[..., c][:, None], 3, axis=1)
    for c, name in enumerate(("rh_tendency_2h", "temperature_tendency_2h", "u_tendency_2h", "v_tendency_2h")):
        stacked[name] = np.repeat((d1[..., c] + d2[..., c])[:, None], 3, axis=1)
    for i, name in enumerate(("temporal_gap_1h", "temporal_gap_2h")):
        stacked[name] = np.broadcast_to((1.0-gap[:, i])[:, None, None, None], x.shape[:4]).astype(np.float32)
    names = feature_names(feature_set)
    result = np.stack([stacked[name] for name in names], axis=-1).astype(np.float32)
    validate_dynamic_tensor(result, names, x.shape[:4])
    return result, names
