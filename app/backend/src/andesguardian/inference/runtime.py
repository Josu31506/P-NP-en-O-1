"""Orquestación reproducible de ventanas, adaptador, validación y exportación."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from andesguardian.export.weather_json import atomic_json
from andesguardian.geography.official_grid import grid_geojson, load_static
from andesguardian.inference.metadata import ModelManifest, load_model_manifest
from andesguardian.inference.preprocessing import build_windows, load_gfs_input
from andesguardian.inference.registry import AdapterRegistry
from andesguardian.inference.validation import validate_predictions


def resolve_device(requested: str) -> str:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    try:
        import torch
    except ImportError:
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but PyTorch is not installed")
        return "cpu"
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_static(path: str | Path, model: ModelManifest) -> dict[str, np.ndarray]:
    names = model.data["staticVariables"]
    if not names:
        return {}
    source = load_static(path)
    available = {
        "DEM": source["dem"],
        "gfs_lats": source["gfs_lats"],
        "gfs_lons": source["gfs_lons"],
        "wrf_lats": source["wrf_lats"],
        "wrf_lons": source["wrf_lons"],
    }
    for artifact in model.data.get("staticArtifacts", []):
        artifact_path = (model.path.parent / artifact["path"]).resolve()
        with np.load(artifact_path, allow_pickle=False) as archive:
            for variable, key in artifact["arrays"].items():
                if variable in names:
                    if key not in archive.files:
                        raise ValueError(f"Static artifact {artifact_path} does not contain {key!r}")
                    available[variable] = np.array(archive[key])
    missing = sorted(set(names) - available.keys())
    if missing:
        raise ValueError(f"static.npz does not provide required variables: {missing}")
    return {name: np.asarray(available[name]).copy() for name in names}


def _verify_gfs_manifest(gfs_path: Path, manifest_path: Path, gfs: dict) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(gfs_path.read_bytes()).hexdigest()
    expected = manifest.get("files", {}).get("gfs.json")
    if expected and digest != expected:
        raise ValueError("gfs.json hash does not match the current live manifest")
    if manifest.get("datasetId") and manifest["datasetId"] != gfs.get("metadata", {}).get("forecastId"):
        raise ValueError("gfs.json forecastId does not match the live manifest datasetId")
    return manifest


def run_inference(
    manifest_path: str | Path,
    gfs_path: str | Path,
    static_path: str | Path,
    output_dir: str | Path,
    *,
    device: str = "auto",
    batch_size: int = 8,
    registry: AdapterRegistry | None = None,
    now: datetime | None = None,
) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model = load_model_manifest(manifest_path)
    gfs_file = Path(gfs_path)
    output = Path(output_dir)
    live_manifest_path = output / "manifest.json"
    live = json.loads(live_manifest_path.read_text(encoding="utf-8"))
    gfs_json = json.loads(gfs_file.read_text(encoding="utf-8"))
    live = _verify_gfs_manifest(gfs_file, live_manifest_path, gfs_json)
    gfs = load_gfs_input(gfs_file)
    if not gfs.forecast_id:
        raise ValueError("GFS forecastId is required for provenance")
    if model.data["input"].get("gapPolicy", "omit") == "repeat_current":
        windows, valid_times = None, gfs.times
    else:
        windows, valid_times = build_windows(gfs.values, gfs.times, model.window_hours)
        if not len(windows):
            raise ValueError(f"GFS has no complete {model.window_hours}-hour windows; no prediction was exported")
    static = _load_static(static_path, model)
    selected_device = resolve_device(device)
    active_registry = registry or AdapterRegistry()
    adapter = active_registry.create(model)
    checkpoint_state = active_registry.load_checkpoint(model)
    adapter.load(model, checkpoint_state, selected_device)
    adapter.eval()
    predictions = []
    started = time.perf_counter()
    try:
        import torch
    except ImportError:
        torch = None
    context = torch.inference_mode() if torch is not None else __import__("contextlib").nullcontext()
    with context:
        if windows is None:
            predict_series = getattr(adapter, "predict_series", None)
            if not callable(predict_series):
                raise ValueError("repeat_current models require an adapter implementing predict_series()")
            values, returned_times = predict_series(gfs.values, tuple(gfs.times), static, device=selected_device)
            valid_times = tuple(returned_times)
            predictions.append(np.asarray(values))
        else:
            for start in range(0, len(windows), batch_size):
                end = min(start + batch_size, len(windows))
                batch = np.asarray(adapter.predict_batch(
                    windows[start:end], valid_times[start:end], static, device=selected_device
                ))
                if batch.shape != (end - start, 70, 35, 4):
                    raise ValueError(f"Adapter batch returned invalid shape {batch.shape}")
                predictions.append(batch)
    duration = time.perf_counter() - started
    output_values = validate_predictions(np.concatenate(predictions, axis=0), len(valid_times))
    generated = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    inferred_at = generated.isoformat(timespec="seconds").replace("+00:00", "Z")
    run_id = str(uuid.uuid4())
    static_arrays = load_static(static_path)
    wrf = grid_geojson(static_arrays["wrf_lats"], static_arrays["wrf_lons"], "wrf", "south")
    cells = [{
        "id": f"wrf-{feature['properties']['row']:02d}-{feature['properties']['column']:02d}",
        "center": feature["properties"]["center"],
        "boundary": feature["geometry"]["coordinates"][0],
    } for feature in wrf["features"]]
    values = output_values.reshape(len(valid_times), 2450, 4)
    product_values = [[
        [float(value[1]), float(value[0]), float(value[2]), float(value[3])]
        for value in frame
    ] for frame in values]
    checkpoint_hash = model.data["checkpoint"]["sha256"]
    model_version = f"{model.name}@{model.version}"
    context_diagnostic = getattr(adapter, "context", None)
    forecast = {
        "metadata": {
            "schemaVersion": "1",
            "forecastId": f"ai-{run_id}",
            "source": f"AndesGuardian inference adapter: {model.adapter}",
            "resolution": "ai",
            "nominalResolutionKm": 3,
            "dimensions": {"rows": 70, "columns": 35},
            "axisOrder": ["time", "cell", "variable"],
            "variableOrder": ["temperature", "humidity", "u", "v"],
            "units": {"temperature": "K", "humidity": "%", "u": "m/s", "v": "m/s"},
            "generatedAt": inferred_at,
            "downloadedAt": gfs.downloaded_at,
            "sourceForecastEmissionAt": gfs.emission_time,
            "sourceForecastDownloadedAt": gfs.downloaded_at,
            "inferenceAt": inferred_at,
            "validTimes": list(valid_times),
            "simulated": False,
            "modelVersion": model_version,
            "modelStatus": model.status,
            "modelArchitecture": model.architecture,
            "modelCheckpointSha256": checkpoint_hash,
            "trainingRevision": model.data["trainingRevision"],
            "inferenceRunId": run_id,
            "sourceForecastId": gfs.forecast_id,
            "inferenceContext": context_diagnostic,
            "geometry": "verified",
            "crs": "EPSG:4326",
        },
        "grid": {"cells": cells},
        "values": product_values,
    }
    # Fail closed on invalid shapes, timestamps, or physical output before either
    # artifact is made available through the manifest.
    from andesguardian.export.weather_json import validate_forecast

    validate_forecast(forecast)
    ai_path = output / "ai.json"
    atomic_json(ai_path, forecast)
    ai_hash = hashlib.sha256(ai_path.read_bytes()).hexdigest()
    from andesguardian.fire_weather.indicators import derive_fire_weather

    fire_weather_path = output / "fire-weather-ai.json"
    atomic_json(fire_weather_path, derive_fire_weather(forecast))
    fire_weather_hash = hashlib.sha256(fire_weather_path.read_bytes()).hexdigest()
    live["availability"] = {**live.get("availability", {}), "ai": True}
    live["availability"]["fireWeatherAi"] = True
    live["aiModel"] = {"available": True, "reason": None}
    live["ai"] = {
        "forecastId": forecast["metadata"]["forecastId"],
        "sourceForecastId": gfs.forecast_id,
        "model": model.name,
        "version": model.version,
        "architecture": model.architecture,
        "status": model.status,
        "inferenceAt": inferred_at,
        "runId": run_id,
        "trainingRevision": model.data["trainingRevision"],
        "checkpointSha256": checkpoint_hash,
        "sha256": ai_hash,
        "durationSeconds": round(duration, 6),
        "device": selected_device,
        "windowHours": model.window_hours,
        "gapPolicy": model.data["input"].get("gapPolicy", "omit"),
        "context": context_diagnostic,
        "validTimes": list(valid_times),
    }
    live.setdefault("files", {})["ai.json"] = ai_hash
    live["files"]["fire-weather-ai.json"] = fire_weather_hash
    # Manifest is the final atomic publication marker: consumers only expose AI
    # after the complete artifact and its checksum are on disk.
    atomic_json(live_manifest_path, live)
    return {"available": True, "aiFile": str(ai_path), "runId": run_id, "model": model_version,
            "status": model.status, "inferenceAt": inferred_at, "hours": len(valid_times),
            "durationSeconds": round(duration, 6), "device": selected_device, "sha256": ai_hash}
