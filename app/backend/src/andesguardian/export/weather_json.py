from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from andesguardian.geography.official_grid import export_geography, grid_geojson, load_static
from andesguardian.geography.terrain_context import terrain_slope_product
from andesguardian.fire_weather.history import inspect_hdf_availability
from andesguardian.fire_weather.indicators import derive_fire_weather
from andesguardian.weather.gfs_client import atomic_json, fetch_gfs


def validate_forecast(forecast: dict) -> None:
    """Validate a GFS or AI product against the shared browser contract."""
    metadata = forecast.get("metadata", {})
    resolution = metadata.get("resolution")
    dimensions = metadata.get("dimensions", {})
    expected_cells = dimensions.get("rows", 0) * dimensions.get("columns", 0)
    if resolution not in {"gfs", "ai"} or metadata.get("simulated") is not False:
        raise ValueError("Only non-simulated GFS/AI forecasts can be exported as live data")
    if not metadata.get("forecastId") or not metadata.get("validTimes"):
        raise ValueError("Forecast ID and valid times are required")
    if metadata.get("variableOrder") != ["temperature", "humidity", "u", "v"]:
        raise ValueError("Forecast variables must follow the frontend T,RH,U,V contract")
    expected_units = {"temperature": "K", "humidity": "%", "u": "m/s", "v": "m/s"}
    if metadata.get("units") != expected_units:
        raise ValueError(f"Forecast units must be {expected_units}")
    if metadata.get("schemaVersion") != "1" or metadata.get("geometry") != "verified" or metadata.get("crs") != "EPSG:4326":
        raise ValueError("Forecast schema/geography metadata is incompatible")
    expected_shape = (17, 13) if resolution == "gfs" else (70, 35)
    if (dimensions.get("rows"), dimensions.get("columns")) != expected_shape:
        raise ValueError(f"{resolution} dimensions must be {expected_shape}")
    cells = forecast.get("grid", {}).get("cells", [])
    values = forecast.get("values", [])
    times = metadata["validTimes"]
    if len(cells) != expected_cells or len(values) != len(times):
        raise ValueError("Forecast cells, frames, and validTimes have inconsistent dimensions")
    if len({cell.get("id") for cell in cells}) != expected_cells:
        raise ValueError("Forecast cell IDs must be unique")
    for cell in cells:
        ring = cell.get("boundary", [])
        if len(ring) < 4 or ring[0] != ring[-1]:
            raise ValueError(f"Forecast cell {cell.get('id')} has an open/invalid polygon ring")
    if any(not isinstance(frame, list) or len(frame) != expected_cells for frame in values):
        raise ValueError("Forecast frame has an incorrect cell count")
    parsed = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in times]
    if any(t.tzinfo is None or t.utcoffset().total_seconds() != 0 for t in parsed):
        raise ValueError("Forecast validTimes must be timezone-aware UTC timestamps")
    if any((b - a).total_seconds() != 3600 for a, b in zip(parsed, parsed[1:])):
        raise ValueError("Forecast validTimes must be consecutive hourly UTC timestamps")
    numeric = np.asarray(values, dtype=float)
    if numeric.shape != (len(times), expected_cells, 4) or not np.isfinite(numeric).all():
        raise ValueError("Forecast contains missing, non-finite, or incorrectly shaped values")
    temp_c = numeric[..., 0] - (273.15 if metadata.get("units", {}).get("temperature") == "K" else 0)
    if np.any((temp_c < -100) | (temp_c > 65)):
        raise ValueError("Forecast temperature is outside the product physical validation range")
    if np.any((numeric[..., 1] < 0) | (numeric[..., 1] > 100)):
        raise ValueError("Forecast humidity is outside [0,100]%")
    if np.any(np.abs(numeric[..., 2:]) > 150):
        raise ValueError("Forecast wind component exceeds ±150 m/s")
    if resolution == "ai" and not all(metadata.get(key) for key in (
        "modelVersion", "inferenceAt", "inferenceRunId", "sourceForecastId", "modelCheckpointSha256"
    )):
        raise ValueError("AI forecast is missing model/checkpoint/run provenance")
    if resolution == "ai" and metadata.get("modelStatus") not in {"provisional", "final"}:
        raise ValueError("AI forecast modelStatus must be provisional or final")


def export_live(static_path, output, cache_dir, forecast_hours=24, past_hours=2, ttl=3600, session=None, cell_selection=None, elevation=None, history_hdf=None):
    output = Path(output)
    geography_dir = output / "geography"
    report = export_geography(static_path, geography_dir)
    arrays = load_static(static_path)
    gfs_grid = grid_geojson(arrays["gfs_lats"], arrays["gfs_lons"], "gfs", "north")
    atomic_json(geography_dir / "gfs-grid.json", gfs_grid)
    weather, cache_info = fetch_gfs(static_path, cache_dir, forecast_hours, past_hours, ttl, session=session or __import__("requests"), cell_selection=cell_selection, elevation=elevation)
    valid_times = []
    for raw_time in weather["times"]:
        parsed_time = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
        if parsed_time.tzinfo is None:
            # Open-Meteo returns naive ISO strings when timezone=GMT; do not
            # let astimezone() reinterpret them using the host's local zone.
            parsed_time = parsed_time.replace(tzinfo=timezone.utc)
        valid_times.append(parsed_time.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"))
    cells = [{"id": f"gfs-{i:02d}-{j:02d}", "center": [float(arrays["gfs_lons"][j]), float(arrays["gfs_lats"][i])], "boundary": feature["geometry"]["coordinates"][0]} for i in range(17) for j, feature in enumerate(gfs_grid["features"][i*13:(i+1)*13])]
    # Open-Meteo preserves official RH,T,U,V order in its acquisition payload;
    # the browser contract is T,RH,U,V.
    values = []
    for frame in weather["values"]:
        flat = np.asarray(frame, dtype=float).reshape(221, 4)
        values.append([[float(cell[1]), float(cell[0]), float(cell[2]), float(cell[3])] for cell in flat])
    forecast = {"metadata": {"schemaVersion":"1","forecastId":f"open-meteo-gfs-{weather['times'][0]}","source":weather["source"],"resolution":"gfs","nominalResolutionKm":27,"dimensions":{"rows":17,"columns":13},"axisOrder":["time","cell","variable"],"variableOrder":["temperature","humidity","u","v"],"units":{"temperature":"K","humidity":"%","u":"m/s","v":"m/s"},"generatedAt":weather["downloadedAt"],"downloadedAt":weather["downloadedAt"],"sourceForecastEmissionAt":None,"validTimes":valid_times,"simulated":False,"modelVersion":None,"geometry":"verified","crs":"EPSG:4326"},"grid":{"cells":cells},"values":values}
    validate_forecast(forecast)
    atomic_json(output / "gfs.json", forecast)
    fire_weather = derive_fire_weather(forecast)
    atomic_json(output / "fire-weather.json", fire_weather)
    terrain = terrain_slope_product(arrays)
    atomic_json(output / "terrain.json", terrain)
    def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    manifest = {"datasetId":forecast["metadata"]["forecastId"],"source":weather["source"],"model":"gfs_global","downloadedAt":weather["downloadedAt"],"validFrom":valid_times[0],"validTo":valid_times[-1],"dimensions":{"gfs":{"rows":17,"columns":13,"channels":["RH","T","U","V"]},"wrf":{"rows":70,"columns":35,"channels":["RH","T","U","V"]}},"geography":{"validated":report["gfsCells"]==221 and report["wrfCells"]==2450,"coordinateSource":"P-NP-en-O-1 data/static.npz","staticSha256":report["staticSha256"],"boundaries":"derived from official centers; midpoint/extrapolation"},"spatialDiagnostics":weather["spatialDiagnostics"],"files":{"gfs.json":digest(output/"gfs.json"),"fire-weather.json":digest(output/"fire-weather.json"),"terrain.json":digest(output/"terrain.json"),"geography/gfs-grid.json":digest(geography_dir/"gfs-grid.json"),"geography/wrf-grid.json":digest(geography_dir/"wrf-grid.json")},"availability":{"gfs":True,"ai":False,"fireWeather":True,"terrainContext":True,"historical":inspect_hdf_availability(history_hdf),"biodiversityExposure":{"status":"unavailable","reason":"No verified occurrence records or species-specific exposure model configured."}},"fireWeather":{"sourceForecastId":forecast["metadata"]["forecastId"],"indicatorSet":fire_weather["metadata"]["indicatorSet"],"modelIndependent":True},"aiModel":{"available":False,"reason":"No verified model manifest and checkpoint are configured."},"cache":cache_info}
    atomic_json(output / "manifest.json", manifest)
    return manifest
