from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

from andesguardian.geography.official_grid import load_static

API = "https://api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
# The official query grid is 0.25 degrees (~27 km). Its largest half-diagonal
# in this domain is about 19.6 km. A 21 km cap allows coordinate rounding and
# the documented terrain-aware `land` selection, while rejecting a response
# displaced by an entire official input cell. It is deliberately tied to the
# requested grid's support, not a generic permissive tolerance.
MAX_RESPONSE_DISTANCE_KM = 21.0


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def geodesic_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371.0088
    p1, p2 = np.radians([lat1, lat2])
    dp, dl = np.radians([lat2 - lat1, lon2 - lon1])
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * radius * np.arcsin(np.sqrt(h)))


def associate_responses(points: list[tuple[float, float]], responses: list[dict], max_distance_km: float = MAX_RESPONSE_DISTANCE_KM):
    """Validate positional multi-coordinate response mapping from Open-Meteo.

    The endpoint returns multi-coordinate locations in request order. The
    weather-cell centers are *not* suitable for remapping: terrain-aware land
    selection can make a response closer to an adjacent official grid center.
    Coordinates are diagnostics only; requested centers remain canonical.
    """
    if len(points) != len(responses):
        raise ValueError(f"Open-Meteo returned {len(responses)} locations for {len(points)} requests")
    returned = []
    for item in responses:
        try:
            returned.append((float(item["latitude"]), float(item["longitude"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Open-Meteo response is missing valid coordinates") from exc
    if len(set(returned)) != len(returned):
        raise ValueError("Duplicate returned coordinates make point association ambiguous")

    ordered = []
    for index, (item, (r_lat, r_lon)) in enumerate(zip(responses, returned, strict=True)):
        q_lat, q_lon = points[index]
        distance = geodesic_distance_km(q_lat, q_lon, r_lat, r_lon)
        if distance > max_distance_km:
            raise ValueError(
                f"Open-Meteo response order/position mismatch at index {index}: "
                f"requested {q_lat:.5f},{q_lon:.5f}; returned {r_lat:.5f},{r_lon:.5f} "
                f"({distance:.2f} km, limit {max_distance_km:g} km)"
            )
        item = dict(item)
        item["_association"] = {
            "requested": list(points[index]),
            "returned": [r_lat, r_lon],
            "distanceKm": distance,
        }
        ordered.append(item)
    return ordered


def _cache_key(points, params):
    signature = json.dumps({**params, "coordinates": points}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(signature.encode()).hexdigest()


def fetch_gfs(
    static_path,
    cache_dir,
    forecast_hours=24,
    past_hours=2,
    ttl=3600,
    session=requests,
    now=None,
    cell_selection=None,
    elevation=None,
):
    if forecast_hours < 1 or past_hours < 0:
        raise ValueError("forecast_hours must be positive and past_hours non-negative")
    # Open-Meteo rejects the literal "auto" for multi-coordinate requests;
    # omitting elevation delegates the supported default to the provider.
    if elevation == "auto":
        elevation = None
    static = load_static(static_path)
    # The official 17x13 centers and their row/column order are never replaced
    # by Open-Meteo's snapped weather-cell centers.
    points = [(float(lat), float(lon)) for lat in static["gfs_lats"] for lon in static["gfs_lons"]]
    params = {
        "hourly": HOURLY,
        "models": "gfs_global",
        "wind_speed_unit": "ms",
        "timezone": "GMT",
        "forecast_hours": forecast_hours,
        "past_hours": past_hours,
    }
    if cell_selection is not None:
        params["cell_selection"] = cell_selection
    if elevation is not None:
        params["elevation"] = elevation
    key = _cache_key(points, params)
    cache = Path(cache_dir) / f"{key}.json"
    epoch = time.time() if now is None else now
    if cache.exists():
        entry = json.loads(cache.read_text(encoding="utf-8"))
        if 0 <= epoch - entry["downloadEpoch"] < ttl:
            return entry["payload"], {"cache": "hit", "key": key, "requests": 0}

    all_responses = []
    request_count = 0
    for offset in range(0, len(points), 50):
        batch = points[offset : offset + 50]
        query = {
            **params,
            "latitude": ",".join(f"{lat:.2f}" for lat, _ in batch),
            "longitude": ",".join(f"{lon:.2f}" for _, lon in batch),
        }
        # For multi-location requests Open-Meteo requires one elevation value
        # per coordinate. Explicit nan is used only when the caller requests it.
        if elevation == "nan":
            query["elevation"] = ",".join("nan" for _ in batch)
        for retry in range(4):
            response = session.get(API, params=query, timeout=(10, 60))
            request_count += 1
            if response.status_code == 429 and retry < 3:
                time.sleep(2**retry)
                continue
            response.raise_for_status()
            break
        decoded = response.json()
        batch_responses = decoded if isinstance(decoded, list) else [decoded]
        all_responses.extend(associate_responses(batch, batch_responses))
    returned_points = [tuple(item["_association"]["returned"]) for item in all_responses]
    if len(set(returned_points)) != len(returned_points):
        raise ValueError("Duplicate returned weather-cell coordinates across request batches")

    # Associate per batch above; preserve batch order, which is the official
    # flattened row-major order of the grid.
    valid_times = None
    cells = []
    diagnostics = []
    for item in all_responses:
        hourly = item.get("hourly")
        if not isinstance(hourly, dict) or "time" not in hourly:
            raise ValueError("Open-Meteo response has no hourly time series")
        times = hourly["time"]
        if valid_times is None:
            valid_times = times
        elif times != valid_times:
            raise ValueError("Timestamps differ across GFS locations")
        units = item.get("hourly_units")
        if units is not None:
            expected_units = {"temperature_2m": "°C", "relative_humidity_2m": "%", "wind_speed_10m": "m/s", "wind_direction_10m": "°"}
            if any(units.get(name) != unit for name, unit in expected_units.items()):
                raise ValueError(f"Unexpected Open-Meteo hourly units: {units}")
        try:
            temp, humidity, ws, wd = [np.asarray(hourly[name], dtype=float) for name in ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m")]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Open-Meteo hourly variables are incomplete or invalid") from exc
        if not times or any(len(array) != len(times) for array in (temp, humidity, ws, wd)):
            raise ValueError("Hourly variable length mismatch")
        if np.any((ws < 0) | (ws > 150)) or np.any((wd < 0) | (wd > 360) & np.isfinite(wd)):
            raise ValueError("Wind speed/direction outside physical range")
        if np.any(np.isnan(wd) & (ws != 0)):
            raise ValueError("Wind direction missing while wind speed is non-zero")
        radians = np.deg2rad(np.where(np.isnan(wd) & (ws == 0), 0, wd))
        # Return official input channel order RH,T,U,V. The JSON exporter maps
        # this explicitly to the frontend's canonical T,RH,U,V contract.
        cells.append(np.stack([humidity, temp + 273.15, -ws * np.sin(radians), -ws * np.cos(radians)], axis=-1))
        diagnostics.append(item["_association"])
    matrix = np.stack(cells, axis=1).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("GFS contains missing/NaN/Inf; no values are imputed")
    if np.any((matrix[:, :, 1] < 173.15) | (matrix[:, :, 1] > 338.15)) or np.any((matrix[:, :, 0] < 0) | (matrix[:, :, 0] > 100)):
        raise ValueError("GFS physical range validation failed")
    parsed = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) if datetime.fromisoformat(t).tzinfo is None else datetime.fromisoformat(t).astimezone(timezone.utc) for t in valid_times]
    if any((b - a).total_seconds() != 3600 for a, b in zip(parsed, parsed[1:])):
        raise ValueError("GFS valid times are not consecutive hourly UTC")
    downloaded = datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    payload = {
        "times": valid_times,
        "values": matrix.reshape(len(valid_times), 17, 13, 4).tolist(),
        "model": "gfs_global",
        "source": API,
        "units": {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"},
        "downloadedAt": downloaded,
        "requested": {"forecastHours": forecast_hours, "pastHours": past_hours, "cellSelection": cell_selection or "land", "elevation": elevation if elevation is not None else "provider_default"},
        "spatialDiagnostics": {
            "requestedCount": len(points),
            "responseCount": len(diagnostics),
            "minDistanceKm": min(d["distanceKm"] for d in diagnostics),
            "medianDistanceKm": float(np.median([d["distanceKm"] for d in diagnostics])),
            "p95DistanceKm": float(np.percentile([d["distanceKm"] for d in diagnostics], 95)),
            "maxDistanceKm": max(d["distanceKm"] for d in diagnostics),
            "maxAllowedDistanceKm": MAX_RESPONSE_DISTANCE_KM,
            "duplicateReturnedCoordinates": False,
            "associations": diagnostics,
        },
    }
    atomic_json(cache, {"downloadEpoch": epoch, "payload": payload})
    return payload, {"cache": "miss", "key": key, "requests": request_count}
