from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np


def saturation_vapor_pressure_kpa(temperature_c: np.ndarray) -> np.ndarray:
    """Tetens saturation vapor pressure over liquid water, in kPa."""
    temperature_c = np.asarray(temperature_c, dtype=np.float64)
    if not np.isfinite(temperature_c).all() or np.any((temperature_c < -80) | (temperature_c > 60)):
        raise ValueError("Temperature is outside Tetens' documented operational range [-80, 60] °C")
    return 0.6108 * np.exp(17.27 * temperature_c / (temperature_c + 237.3))


def derive_fire_weather(forecast: dict) -> dict:
    """Derive hourly atmospheric indicators from validated T,RH,U,V weather.

    FMI and F are the Sharples short-term indices. They are not locally
    calibrated danger classes, fuel moisture observations, or fire forecasts.
    """
    metadata = forecast["metadata"]
    if metadata["simulated"] or metadata["resolution"] not in {"gfs", "ai"}:
        raise ValueError("Fire-weather indicators require a real GFS or AI forecast")
    if metadata["resolution"] == "ai" and (metadata.get("modelStatus") not in {"provisional", "final"} or not all(metadata.get(k) for k in ("modelVersion", "inferenceAt", "inferenceRunId", "sourceForecastId", "modelCheckpointSha256"))):
        raise ValueError("AI-derived indicators require a provenance-validated WRF forecast and checkpoint")
    dimensions = metadata["dimensions"]
    expected_dimensions = {"gfs": (17, 13), "ai": (70, 35)}[metadata["resolution"]]
    cell_count = expected_dimensions[0] * expected_dimensions[1]
    if (dimensions.get("rows"), dimensions.get("columns")) != expected_dimensions or len(forecast.get("grid", {}).get("cells", [])) != cell_count:
        raise ValueError(f"Fire-weather indicators require the official {expected_dimensions[0]}×{expected_dimensions[1]} {metadata['resolution']} grid")
    values = np.asarray(forecast["values"], dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (cell_count, 4) or not np.isfinite(values).all():
        raise ValueError(f"Expected complete real {metadata['resolution']} values with shape H×{cell_count}×4")
    parsed = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in metadata["validTimes"]]
    if len(parsed) != len(values) or any(t.tzinfo is None or t.utcoffset() != timedelta(0) for t in parsed) or any((b - a).total_seconds() != 3600 for a, b in zip(parsed, parsed[1:])):
        raise ValueError("GFS validTimes must match all frames and be consecutive hourly UTC")
    if metadata["units"] != {"temperature": "K", "humidity": "%", "u": "m/s", "v": "m/s"}:
        raise ValueError("Unexpected GFS units")

    temp_c = values[..., 0] - 273.15
    rh = values[..., 1]
    u, v = values[..., 2], values[..., 3]
    if np.any((rh < 0) | (rh > 100)):
        raise ValueError("RH must be in [0,100]%")
    es = saturation_vapor_pressure_kpa(temp_c)
    vpd = es * (1.0 - rh / 100.0)
    fmi = 10.0 - 0.25 * (temp_c - rh)
    wind_ms = np.hypot(u, v)
    wind_kmh = wind_ms * 3.6
    # FMI <= 0 is outside the defined denominator domain; preserve it as missing.
    fire_index = np.divide(
        np.maximum(1.0, wind_kmh), fmi,
        out=np.full_like(fmi, np.nan), where=fmi > 0,
    )
    wind_from = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    wind_from = np.where(wind_ms < 1e-9, np.nan, wind_from)

    frame_values = []
    for index in range(len(values)):
        frame_values.append([
            {
                "vpdKpa": float(vpd[index, cell]),
                "fmi": float(fmi[index, cell]),
                "sharplesF": None if not np.isfinite(fire_index[index, cell]) else float(fire_index[index, cell]),
                "windSpeedMs": float(wind_ms[index, cell]),
                "windDirectionFromDeg": None if not np.isfinite(wind_from[index, cell]) else float(wind_from[index, cell]),
            }
        for cell in range(cell_count)
        ])
    # Daily extrema are derived only from complete hourly observations. Wind
    # direction is circular: report the direction at peak speed and a vector
    # mean, never an arithmetic mean of degree values.
    local_zone = ZoneInfo("America/Lima")
    by_day: dict[str, list[int]] = {}
    for index, instant in enumerate(parsed):
        by_day.setdefault(instant.astimezone(local_zone).date().isoformat(), []).append(index)
    daily = []
    for day, indices in by_day.items():
        local_date = datetime.fromisoformat(day).date()
        local_start = datetime.combine(local_date, datetime.min.time(), tzinfo=local_zone).astimezone(timezone.utc)
        local_end = datetime.combine(local_date + timedelta(days=1), datetime.min.time(), tzinfo=local_zone).astimezone(timezone.utc)
        expected_hours = int((local_end - local_start).total_seconds() // 3600)
        complete_day = len(indices) == expected_hours
        cells = []
        for cell in range(cell_count):
            entry = {"cellIndex": cell, "hoursAvailable": len(indices), "expectedHours": expected_hours, "completeLocalDay": complete_day}
            daily_temperature_c = [(i, float(temp_c[i, cell])) for i in indices]
            peak_temp_i, peak_temp = max(daily_temperature_c, key=lambda pair: pair[1])
            entry["maxTemperatureC"] = peak_temp
            entry["maxTemperatureCAt"] = metadata["validTimes"][peak_temp_i]
            entry["hotDayAbove20C"] = peak_temp > 20.0 if complete_day else None
            for metric in ("vpdKpa", "fmi", "sharplesF", "windSpeedMs"):
                valid = [(i, frame_values[i][cell][metric]) for i in indices if frame_values[i][cell][metric] is not None]
                if valid:
                    peak_i, peak = max(valid, key=lambda pair: pair[1])
                    entry[f"max{metric[0].upper()}{metric[1:]}"] = peak
                    entry[f"max{metric[0].upper()}{metric[1:]}At"] = metadata["validTimes"][peak_i]
                else:
                    entry[f"max{metric[0].upper()}{metric[1:]}"] = None
                    entry[f"max{metric[0].upper()}{metric[1:]}At"] = None
            peak_speed = entry["maxWindSpeedMsAt"]
            peak_index = next((i for i in indices if metadata["validTimes"][i] == peak_speed), None)
            entry["windDirectionAtMaxSpeedDeg"] = None if peak_index is None else frame_values[peak_index][cell]["windDirectionFromDeg"]
            directions = [(i, frame_values[i][cell]["windDirectionFromDeg"]) for i in indices if frame_values[i][cell]["windDirectionFromDeg"] is not None]
            if directions:
                # Equal weighting is an explicitly descriptive hourly vector mean.
                sin_sum = sum(np.sin(np.radians(deg)) for _, deg in directions)
                cos_sum = sum(np.cos(np.radians(deg)) for _, deg in directions)
                entry["windDirectionCircularMeanDeg"] = float(np.degrees(np.arctan2(sin_sum, cos_sum)) % 360.0)
            else:
                entry["windDirectionCircularMeanDeg"] = None
            cells.append(entry)
        daily.append({"dateLocal": day, "timezone": "America/Lima", "hoursAvailable": len(indices), "expectedHours": expected_hours, "complete": complete_day, "cells": cells})

    return {
        "metadata": {
            "schemaVersion": "1",
            "indicatorSet": "andesguardian-fire-weather-v1",
            "computedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "sourceForecastId": metadata["forecastId"],
            "source": (
                "Open-Meteo GFS global forecast"
                if metadata["resolution"] == "gfs"
                else "F15 downscaled forecast from Open-Meteo GFS global input"
            ),
            **({
                "modelVersion": metadata["modelVersion"],
                "modelStatus": metadata["modelStatus"],
                "inputForecastId": metadata["sourceForecastId"],
            } if metadata["resolution"] == "ai" else {}),
            "dimensions": metadata["dimensions"],
            "validTimes": metadata["validTimes"],
            "aggregation": "daily America/Lima groups over available hourly forecast frames; timestamps remain UTC; partial local days are not classified as hot or cold",
            "forecastHotDaysOver20C": "count of complete local forecast dates whose daily maximum exceeds 20 °C; partial dates are excluded and this short-horizon forecast statistic is not historical HDF",
            "simulated": False,
            "modelIndependent": True,
            "units": {
                "vpdKpa": "kPa", "fmi": "dimensionless proxy",
                "sharplesF": "km h-1 divided by dimensionless FMI (empirical index scale)",
                "windSpeedMs": "m/s", "windDirectionFromDeg": "degree_from_true_north",
            },
            "methodology": {
                "saturationVaporPressure": "Tetens: 0.6108 * exp(17.27*T/(T+237.3)); T in °C; es in kPa",
                "vpd": "es * (1 - RH/100)",
                "fmi": "Sharples et al. (2009): 10 - 0.25*(T_C - RH_percent)",
                "sharplesF": "max(1 km/h, windSpeed_kmh) / FMI; null when FMI <= 0",
                "windDirection": "meteorological direction FROM true north clockwise; null for calm wind",
            },
            "limitations": [
                "Atmospheric indicators only; no fuel, precipitation history, live vegetation, ignition, or fire occurrence data.",
                "Sharples F and FMI were developed for Australian eucalypt-forest context and are uncalibrated proxies here.",
                "No local danger classes or warning thresholds are assigned.",
                "GFS cells are about 27 km and cannot resolve local valley or slope winds.",
            ],
        },
        "grid": forecast["grid"],
        "values": frame_values,
        "dailySummaries": daily,
        "forecastHotDaysOver20C": [
            (sum(1 for day in daily if day["cells"][cell]["hotDayAbove20C"] is True)
             if any(day["cells"][cell]["completeLocalDay"] for day in daily) else None)
            for cell in range(cell_count)
        ],
    }
