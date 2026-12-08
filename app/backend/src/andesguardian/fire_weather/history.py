from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def _utc(value: str | datetime) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("Historical timestamps must be timezone-aware UTC")
    return parsed.astimezone(timezone.utc)


def calculate_hot_day_frequency(
    timestamps: list[str | datetime],
    temperatures_c: np.ndarray,
    *,
    threshold_c: float = 20.0,
    timezone_name: str = "America/Lima",
    period_start_utc: str | datetime | None = None,
    period_end_utc: str | datetime | None = None,
) -> dict:
    """Calculate historical HDF independently of its storage format.

    Only complete local days contribute to the frequency. Partial days retain
    their observed maximum but ``hotDay`` is null and they are not counted as
    cold. Supplying a period includes wholly missing days in the coverage audit.
    """
    if not timestamps:
        raise ValueError("At least one UTC timestamp is required")
    instants = [_utc(item) for item in timestamps]
    if any(b <= a for a, b in zip(instants, instants[1:])):
        raise ValueError("Historical timestamps must be strictly increasing and unique")
    if any((b - a).total_seconds() % 3600 != 0 for a, b in zip(instants, instants[1:])):
        raise ValueError("Historical observations must lie on an hourly timeline")
    values = np.asarray(temperatures_c, dtype=np.float64)
    if values.ndim < 1 or values.shape[0] != len(instants) or np.isinf(values).any():
        raise ValueError("Temperature shape must begin with timestamp count; infinities are invalid")
    if not np.isfinite(threshold_c):
        raise ValueError("Hot-day threshold must be finite")
    local_zone = ZoneInfo(timezone_name)
    start = _utc(period_start_utc) if period_start_utc is not None else instants[0]
    end = _utc(period_end_utc) if period_end_utc is not None else instants[-1] + timedelta(hours=1)
    if end <= start:
        raise ValueError("Coverage period end must be later than start")
    first_day = start.astimezone(local_zone).date()
    last_day = (end - timedelta(microseconds=1)).astimezone(local_zone).date()
    dates: list[date] = []
    cursor = first_day
    while cursor <= last_day:
        dates.append(cursor)
        cursor += timedelta(days=1)

    # Restrict observations to the requested half-open period; boundary days
    # remain partial even if the supplied array also contains outside values.
    index_by_time = {instant: index for index, instant in enumerate(instants) if start <= instant < end}
    flattened = values.reshape((len(instants), -1))
    per_cell = [{"cellIndex": i, "hotDayCount": 0, "completeDays": 0, "partialDays": 0} for i in range(flattened.shape[1])]
    daily = []
    observed_hours_total = expected_hours_total = 0
    for local_date in dates:
        local_start = datetime.combine(local_date, time.min, tzinfo=local_zone).astimezone(timezone.utc)
        next_start = datetime.combine(local_date + timedelta(days=1), time.min, tzinfo=local_zone).astimezone(timezone.utc)
        expected = int((next_start - local_start).total_seconds() // 3600)
        expected_instants = [local_start + timedelta(hours=i) for i in range(expected)]
        present_indices = [index_by_time.get(instant) for instant in expected_instants]
        expected_hours_total += expected * flattened.shape[1]
        day_cells = []
        for cell in range(flattened.shape[1]):
            observed = [flattened[idx, cell] for idx in present_indices if idx is not None and np.isfinite(flattened[idx, cell])]
            valid_hours = len(observed)
            observed_hours_total += valid_hours
            complete = valid_hours == expected
            maximum = float(np.max(observed)) if observed else None
            hot_day = bool(maximum > threshold_c) if complete and maximum is not None else None
            item = per_cell[cell]
            if complete:
                item["completeDays"] += 1
                item["hotDayCount"] += int(hot_day is True)
            else:
                item["partialDays"] += 1
            day_cells.append({"cellIndex": cell, "validHours": valid_hours, "expectedHours": expected, "complete": complete, "observedMaximumC": maximum, "hotDay": hot_day})
        daily.append({"dateLocal": local_date.isoformat(), "expectedHours": expected, "cells": day_cells})

    for cell in per_cell:
        cell["hotDayCount"] = cell["hotDayCount"] if cell["completeDays"] else None
    coverage = observed_hours_total / expected_hours_total if expected_hours_total else 0.0
    has_complete_day = any(cell["completeDays"] for cell in per_cell)
    return {
        "metadata": {
            "indicator": "HDF (historical Hot-Day Frequency)",
            "status": "available" if has_complete_day else "unavailable",
            "reason": None if has_complete_day else "No complete local-day observations for any cell",
            "thresholdC": float(threshold_c), "comparison": ">", "timezone": timezone_name,
            "startUtc": start.isoformat().replace("+00:00", "Z"),
            "endUtcExclusive": end.isoformat().replace("+00:00", "Z"),
            "coverageFraction": coverage,
            "completeDaysByCell": [cell["completeDays"] for cell in per_cell],
            "partialDaysByCell": [cell["partialDays"] for cell in per_cell],
            "frequencyUnit": "complete hot days over requested coverage period",
        },
        "cells": per_cell,
        "days": daily,
    }


def inspect_hdf_availability(path: str | Path | None) -> dict:
    """Inspect HDF5 readability without claiming meteorological HDF availability."""
    if path is None or not str(path).strip():
        return {"status": "unavailable", "containerReadable": False, "reason": "No historical HDF5 source configured", "recordsAvailable": False}
    target = Path(path)
    if not target.is_file():
        return {"status": "unavailable", "containerReadable": False, "reason": "Configured historical source is missing", "recordsAvailable": False}
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError:
        return {"status": "unavailable", "containerReadable": False, "reason": "Optional h5py reader is not installed", "recordsAvailable": False}
    try:
        with h5py.File(target, "r") as source:
            return {
                "status": "unavailable",
                "containerReadable": True,
                "reason": "Readable HDF5 container is not a verified historical meteorological dataset",
                "recordsAvailable": False,
                "topLevelDatasets": sorted(source.keys()),
            }
    except (OSError, ValueError):
        return {"status": "invalid", "containerReadable": False, "reason": "Configured file is not a readable HDF5 file", "recordsAvailable": False}
