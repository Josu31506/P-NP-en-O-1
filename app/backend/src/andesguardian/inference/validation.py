"""Validación física y dimensional de predicciones WRF sin recortes correctivos."""

from __future__ import annotations

import numpy as np


def validate_predictions(predictions: np.ndarray, expected_hours: int) -> np.ndarray:
    values = np.asarray(predictions, dtype=np.float32)
    expected = (expected_hours, 70, 35, 4)
    if values.shape != expected:
        raise ValueError(f"Model output shape {values.shape}; expected {expected}")
    if not np.isfinite(values).all():
        raise ValueError("Model output contains NaN or infinite values")
    rh, temperature, u, v = (values[..., index] for index in range(4))
    if np.any((rh < 0) | (rh > 100)):
        raise ValueError("Predicted RH is outside [0,100]%; values are not clipped")
    if np.any((temperature < 173.15) | (temperature > 338.15)):
        raise ValueError("Predicted T is outside the documented physical validation range in K; values are not clipped")
    if np.any(np.abs(u) > 150) or np.any(np.abs(v) > 150):
        raise ValueError("Predicted wind components exceed ±150 m/s; values are not clipped")
    return values
