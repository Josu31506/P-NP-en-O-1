"""Thermodynamic proxies; input temperature K and relative humidity percent."""
from __future__ import annotations

import numpy as np


def saturation_vapor_pressure_hpa(temperature_k: np.ndarray) -> np.ndarray:
    # Magnus form over liquid water; temperature is converted to Celsius.
    tc = np.asarray(temperature_k, dtype=np.float64) - 273.15
    return (6.112 * np.exp((17.67 * tc) / (tc + 243.5))).astype(np.float32)


def compute_thermodynamic_features(temperature_k: np.ndarray, relative_humidity_pct: np.ndarray) -> dict[str, np.ndarray]:
    t = np.asarray(temperature_k, dtype=np.float64)
    rh = np.clip(np.asarray(relative_humidity_pct, dtype=np.float64), 0.0, 100.0)
    if not np.isfinite(t).all() or not np.isfinite(rh).all():
        raise ValueError("thermodynamic inputs must be finite")
    es = saturation_vapor_pressure_hpa(t)
    ea = np.maximum(es * rh / 100.0, 1e-8)
    # Inverse Magnus; lower clipping makes RH=0 numerically defined.
    ln_ratio = np.log(ea / 6.112)
    dew_c = 243.5 * ln_ratio / (17.67 - ln_ratio)
    return {"saturation_vapor_pressure_hpa": es,
            "actual_vapor_pressure_hpa": ea.astype(np.float32),
            "vapor_pressure_deficit_hpa": np.maximum(es - ea, 0).astype(np.float32),
            "dewpoint_k": (dew_c + 273.15).astype(np.float32)}
