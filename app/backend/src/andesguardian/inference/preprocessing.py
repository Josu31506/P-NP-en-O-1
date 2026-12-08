"""Lectura del artefacto GFS y ventanas UTC completas, sin relleno implícito."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GfsInput:
    forecast_id: str
    emission_time: str | None
    downloaded_at: str
    times: tuple[str, ...]
    values: np.ndarray  # H × 17 × 13 × 4, RH,T,U,V


def _utc_hour(raw: str) -> datetime:
    value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError(f"Forecast timestamp lacks a UTC offset: {raw}")
    value = value.astimezone(timezone.utc)
    if value.minute or value.second or value.microsecond:
        raise ValueError(f"Forecast timestamp is not on an exact UTC hour: {raw}")
    return value


def _utc_timestamp(raw: str, field: str) -> str:
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"GFS {field} must be an ISO timestamp with UTC offset") from exc
    if value.tzinfo is None:
        raise ValueError(f"GFS {field} must include an explicit UTC offset")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_gfs_input(path: str | Path) -> GfsInput:
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    meta = data.get("metadata", {})
    if meta.get("resolution") != "gfs" or meta.get("simulated") is not False:
        raise ValueError("Inference requires a real GFS forecast artifact")
    if meta.get("dimensions") != {"rows": 17, "columns": 13}:
        raise ValueError("GFS input dimensions must be 17 × 13")
    if meta.get("variableOrder") != ["temperature", "humidity", "u", "v"]:
        raise ValueError("GFS frontend channel order is incompatible")
    if meta.get("units") != {"temperature": "K", "humidity": "%", "u": "m/s", "v": "m/s"}:
        raise ValueError("GFS input units are incompatible")
    times = tuple(meta.get("validTimes", ()))
    if not times:
        raise ValueError("GFS input has no valid UTC timestamps")
    parsed = tuple(_utc_hour(item) for item in times)
    if any(right <= left for left, right in zip(parsed, parsed[1:])):
        raise ValueError("GFS valid timestamps must be strictly increasing")
    values = np.asarray(data.get("values"), dtype=np.float32)
    if values.shape != (len(times), 221, 4):
        raise ValueError(f"GFS values have shape {values.shape}; expected ({len(times)},221,4)")
    if not np.isfinite(values).all():
        raise ValueError("GFS input contains missing or non-finite values")
    emission_raw = meta.get("sourceForecastEmissionAt")
    emission_time = _utc_timestamp(emission_raw, "sourceForecastEmissionAt") if emission_raw else None
    downloaded_at = _utc_timestamp(meta.get("downloadedAt"), "downloadedAt")
    # Frontend product order T,RH,U,V → official model input order RH,T,U,V.
    values = values[..., [1, 0, 2, 3]].reshape(len(times), 17, 13, 4)
    humidity, temperature, u, v = (values[..., index] for index in range(4))
    if np.any((humidity < 0) | (humidity > 100)) or np.any((temperature < 173.15) | (temperature > 338.15)):
        raise ValueError("GFS input failed RH or temperature physical validation")
    if np.any(np.abs(u) > 150) or np.any(np.abs(v) > 150):
        raise ValueError("GFS input failed wind-component physical validation")
    return GfsInput(str(meta.get("forecastId", "")), emission_time, downloaded_at, times, values)


def build_windows(values: np.ndarray, times: tuple[str, ...], window_hours: int):
    """Crea sólo ventanas consecutivas; las incompletas se omiten explícitamente."""
    if window_hours < 1 or values.shape[0] != len(times):
        raise ValueError("Invalid temporal window request")
    parsed = tuple(_utc_hour(item) for item in times)
    windows, valid_times = [], []
    for end in range(window_hours - 1, len(times)):
        start = end - window_hours + 1
        segment = parsed[start : end + 1]
        if any(right - left != timedelta(hours=1) for left, right in zip(segment, segment[1:])):
            continue
        windows.append(values[start : end + 1])
        valid_times.append(parsed[end].isoformat(timespec="seconds").replace("+00:00", "Z"))
    if not windows:
        return np.empty((0, window_hours) + values.shape[1:], dtype=np.float32), tuple()
    return np.stack(windows).astype(np.float32, copy=False), tuple(valid_times)
