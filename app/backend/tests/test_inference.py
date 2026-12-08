from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from andesguardian.inference.metadata import ModelManifestError, load_model_manifest
from andesguardian.inference.checkpoint import load_checkpoint_state
from andesguardian.inference.preprocessing import build_windows, load_gfs_input
from andesguardian.inference.registry import AdapterRegistry
from andesguardian.inference.runtime import run_inference
from andesguardian.inference.validation import validate_predictions


def _times(count: int) -> list[str]:
    start = datetime(2026, 12, 5, tzinfo=timezone.utc)
    return [start.replace(hour=i).isoformat(timespec="seconds").replace("+00:00", "Z") for i in range(count)]


def _manifest(checkpoint_hash: str) -> dict:
    return {
        "schemaVersion": "1",
        "name": "test-model",
        "version": "0.1.0",
        "architecture": "test-double-only",
        "status": "provisional",
        "trainingRevision": "debaf72",
        "adapter": "test-double",
        "checkpoint": {"path": "weights.safetensors", "sha256": checkpoint_hash, "format": "safetensors"},
        "config": {"width": 8},
        "input": {"variables": ["RH", "T", "U", "V"], "units": {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}, "gridShape": [17, 13], "latitudeOrder": "north_to_south", "temporalWindowHours": 3, "gapPolicy": "omit"},
        "staticVariables": ["DEM"],
        "preprocessing": {"id": "test-double/no-training-preprocessing"},
        "normalization": {"source": "test-double/no-normalization"},
        "output": {"variables": ["RH", "T", "U", "V"], "units": {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}, "gridShape": [70, 35], "latitudeOrder": "south_to_north"},
        "kaggleSubmission": {"available": False},
    }


def test_manifest_requires_checkpoint_hash_and_safe_relative_path(tmp_path):
    ckpt = tmp_path / "weights.safetensors"
    ckpt.write_bytes(b"test-only dummy bytes; never a model checkpoint")
    manifest = _manifest(hashlib.sha256(ckpt.read_bytes()).hexdigest())
    path = tmp_path / "model.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_model_manifest(path)
    assert loaded.window_hours == 3
    assert loaded.checkpoint == ckpt.resolve()

    manifest["checkpoint"]["path"] = "../outside.safetensors"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ModelManifestError, match="inside the manifest directory"):
        load_model_manifest(path)


def test_manifest_rejects_missing_or_changed_checkpoint(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(_manifest("0" * 64)), encoding="utf-8")
    with pytest.raises(ModelManifestError, match="Checkpoint is missing"):
        load_model_manifest(path)
    ckpt = tmp_path / "weights.safetensors"
    ckpt.write_bytes(b"different bytes")
    with pytest.raises(ModelManifestError, match="SHA-256 mismatch"):
        load_model_manifest(path)


def test_manifest_accepts_explicit_historical_repeat_current_policy(tmp_path):
    ckpt = tmp_path / "bundle.json"
    ckpt.write_text(json.dumps({"schema_version": 1, "checkpoint_sha256": {}}), encoding="utf-8")
    manifest = _manifest(hashlib.sha256(ckpt.read_bytes()).hexdigest())
    manifest["checkpoint"]["path"] = "bundle.json"
    manifest["checkpoint"]["format"] = "json_bundle_manifest"
    manifest["input"]["gapPolicy"] = "repeat_current"
    manifest["input"]["temporalWindowHours"] = 24
    path = tmp_path / "model.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_model_manifest(path)
    assert loaded.data["input"]["gapPolicy"] == "repeat_current"
    assert loaded.window_hours == 24


def test_model_manifest_rejects_untrusted_checkpoint_format():
    with pytest.raises(ModelManifestError, match="Unsafe or unsupported"):
        from andesguardian.inference.metadata import validate_manifest_data
        validate_manifest_data(_manifest("0" * 64) | {"checkpoint": {"path": "x.pt", "sha256": "0" * 64, "format": "pickle"}})


def test_torch_checkpoint_loader_always_uses_weights_only(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"opaque test bytes")
    calls = {}

    def safe_load(checkpoint, **kwargs):
        calls.update(kwargs)
        return {"weight": object()}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=safe_load))
    assert "weight" in load_checkpoint_state(path, "torch_state_dict_weights_only")
    assert calls == {"map_location": "cpu", "weights_only": True}

    def unsupported(checkpoint, **kwargs):
        raise TypeError("old loader")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=unsupported))
    with pytest.raises(RuntimeError, match="unsafe fallback is disabled"):
        load_checkpoint_state(path, "torch_state_dict_weights_only")


def test_json_bundle_manifest_loader_is_safe_and_schema_checked(tmp_path):
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps({"schema_version": 1, "checkpoint_sha256": {"a": "0" * 64}}), encoding="utf-8")
    assert load_checkpoint_state(path, "json_bundle_manifest")["schema_version"] == 1
    path.write_text(json.dumps({"schema_version": 2, "checkpoint_sha256": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version 1"):
        load_checkpoint_state(path, "json_bundle_manifest")


def test_windows_preserve_channels_omit_incomplete_or_broken_windows():
    times = _times(5)
    values = np.zeros((5, 17, 13, 4), dtype=np.float32)
    values[..., 0] = 60
    values[..., 1] = 280
    windows, valid = build_windows(values, tuple(times), 3)
    assert windows.shape == (3, 3, 17, 13, 4)
    assert valid == tuple(times[2:])
    assert windows[0, 0, 0, 0].tolist() == [60, 280, 0, 0]

    broken = (times[0], times[1], times[3], times[4], _times(6)[5])
    windows, valid = build_windows(values, broken, 3)
    assert windows.shape[0] == 1
    assert valid == (broken[4],)


def test_gfs_loader_reorders_product_channels_to_official_order(tmp_path):
    times = _times(3)
    payload = {
        "metadata": {"resolution": "gfs", "simulated": False, "forecastId": "gfs-1", "dimensions": {"rows": 17, "columns": 13}, "variableOrder": ["temperature", "humidity", "u", "v"], "units": {"temperature": "K", "humidity": "%", "u": "m/s", "v": "m/s"}, "generatedAt": times[0], "downloadedAt": times[0], "validTimes": times},
        "values": [[[280.0, 55.0, 3.0, -2.0] for _ in range(221)] for _ in times],
    }
    path = tmp_path / "gfs.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    data = load_gfs_input(path)
    assert data.values.shape == (3, 17, 13, 4)
    assert data.values[0, 0, 0].tolist() == [55.0, 280.0, 3.0, -2.0]
    assert data.emission_time is None  # generatedAt is not mistaken for a GFS cycle time
    assert data.downloaded_at == times[0]
    payload["metadata"]["sourceForecastEmissionAt"] = times[1]
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_gfs_input(path).emission_time == times[1]


def test_output_validation_rejects_wrong_shape_nonfinite_and_physical_errors():
    good = np.zeros((1, 70, 35, 4), dtype=np.float32)
    good[..., 0], good[..., 1] = 60, 280
    assert validate_predictions(good, 1).shape == good.shape
    with pytest.raises(ValueError, match="shape"):
        validate_predictions(good[:, :69], 1)
    bad = good.copy(); bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_predictions(bad, 1)
    bad = good.copy(); bad[0, 0, 0, 0] = 120
    with pytest.raises(ValueError, match="not clipped"):
        validate_predictions(bad, 1)


class _TestAdapter:
    """Deterministic test double; output stays in pytest temp storage only."""

    def __init__(self, invalid=False):
        self.invalid = invalid
        self.loaded = False

    def load(self, manifest, checkpoint_state, device):
        assert np.array_equal(checkpoint_state["test_weight"], np.array([1.0], dtype=np.float32))
        assert device == "cpu"
        self.loaded = True

    def eval(self):
        assert self.loaded

    def predict_batch(self, windows, valid_times, static, *, device):
        assert self.loaded
        assert windows.shape[1:] == (3, 17, 13, 4)
        assert len(valid_times) == len(windows)
        assert static["DEM"].shape == (70, 35)
        result = np.zeros((len(windows), 70, 35, 4), dtype=np.float32)
        result[..., 0], result[..., 1], result[..., 2], result[..., 3] = 60, 285, 3, -2
        if self.invalid:
            result[0, 0, 0, 0] = np.nan
        return result


class _SeriesTestAdapter(_TestAdapter):
    def __init__(self):
        super().__init__()
        self.series_seen = None

    def predict_series(self, values, valid_times, static, *, device):
        self.series_seen = (values.shape[0], tuple(valid_times))
        result = np.zeros((len(values), 70, 35, 4), dtype=np.float32)
        result[..., 0], result[..., 1] = 60, 285
        return result, tuple(valid_times)


def _integration_inputs(tmp_path):
    static_path = tmp_path / "static.npz"
    np.savez(static_path, dem=np.full((70, 35), 1000, np.float32), wrf_lats=np.linspace(-10.2, -8.4, 70), wrf_lons=np.linspace(-78, -77, 35), gfs_lats=np.linspace(-7.25, -11.25, 17), gfs_lons=np.linspace(-79, -76, 13), vars=np.array(["RH", "T", "U", "V"]))
    times = _times(4)
    gfs = {"metadata": {"schemaVersion": "1", "forecastId": "gfs-run-1", "resolution": "gfs", "simulated": False, "dimensions": {"rows": 17, "columns": 13}, "variableOrder": ["temperature", "humidity", "u", "v"], "units": {"temperature": "K", "humidity": "%", "u": "m/s", "v": "m/s"}, "generatedAt": times[0], "downloadedAt": times[0], "validTimes": times}, "grid": {"cells": []}, "values": [[[280, 60, 1, -1] for _ in range(221)] for _ in times]}
    gfs_path = tmp_path / "gfs.json"
    gfs_path.write_text(json.dumps(gfs), encoding="utf-8")
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    digest = hashlib.sha256(gfs_path.read_bytes()).hexdigest()
    (live_dir / "manifest.json").write_text(json.dumps({"datasetId": "gfs-run-1", "files": {"gfs.json": digest}, "availability": {"gfs": True, "ai": False}}), encoding="utf-8")
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"test-only dummy bytes; never model weights")
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(_manifest(hashlib.sha256(checkpoint.read_bytes()).hexdigest())), encoding="utf-8")
    return static_path, gfs_path, live_dir, model_path


def test_inference_test_double_exports_consistent_ai_and_manifest(tmp_path):
    static_path, gfs_path, live_dir, model_path = _integration_inputs(tmp_path)
    adapter = _TestAdapter()
    result = run_inference(model_path, gfs_path, static_path, live_dir, device="cpu", batch_size=1,
                           # Test-only loader for the explicit test double; never a product checkpoint.
                           registry=AdapterRegistry({"test-double": adapter}, checkpoint_loaders={"test-double": lambda *_: {"test_weight": np.array([1.0], dtype=np.float32)}}),
                           now=datetime(2026, 12, 5, 8, tzinfo=timezone.utc))
    ai = json.loads((live_dir / "ai.json").read_text(encoding="utf-8"))
    live = json.loads((live_dir / "manifest.json").read_text(encoding="utf-8"))
    assert result["available"] is True
    assert ai["metadata"]["simulated"] is False
    assert ai["metadata"]["validTimes"] == _times(4)[2:]
    assert ai["metadata"]["sourceForecastId"] == "gfs-run-1"
    assert ai["metadata"]["dimensions"] == {"rows": 70, "columns": 35}
    assert len(ai["grid"]["cells"]) == 2450
    assert ai["values"][0][0] == [285.0, 60.0, 3.0, -2.0]
    assert live["availability"]["ai"] is True
    assert hashlib.sha256((live_dir / "ai.json").read_bytes()).hexdigest() == live["files"]["ai.json"]
    assert live["availability"]["fireWeatherAi"] is True
    ai_fire = json.loads((live_dir / "fire-weather-ai.json").read_text(encoding="utf-8"))
    assert ai_fire["metadata"]["sourceForecastId"] == ai["metadata"]["forecastId"]
    assert ai_fire["metadata"]["dimensions"] == {"rows": 70, "columns": 35}
    assert hashlib.sha256((live_dir / "fire-weather-ai.json").read_bytes()).hexdigest() == live["files"]["fire-weather-ai.json"]
    assert live["ai"]["sourceForecastId"] == live["datasetId"]


def test_repeat_current_uses_full_series_adapter_and_records_policy(tmp_path):
    static_path, gfs_path, live_dir, model_path = _integration_inputs(tmp_path)
    manifest = json.loads(model_path.read_text(encoding="utf-8"))
    manifest["input"]["gapPolicy"] = "repeat_current"
    manifest["input"]["temporalWindowHours"] = 24
    model_path.write_text(json.dumps(manifest), encoding="utf-8")
    adapter = _SeriesTestAdapter()
    result = run_inference(model_path, gfs_path, static_path, live_dir, device="cpu",
                           registry=AdapterRegistry({"test-double": adapter}, checkpoint_loaders={"test-double": lambda *_: {"test_weight": np.array([1.0], dtype=np.float32)}}),
                           now=datetime(2026, 12, 5, 8, tzinfo=timezone.utc))
    ai = json.loads((live_dir / "ai.json").read_text(encoding="utf-8"))
    live = json.loads((live_dir / "manifest.json").read_text(encoding="utf-8"))
    assert result["hours"] == 4
    assert adapter.series_seen == (4, tuple(_times(4)))
    assert ai["metadata"]["validTimes"] == _times(4)
    assert live["ai"]["gapPolicy"] == "repeat_current"


def test_failed_inference_never_marks_ai_available(tmp_path):
    static_path, gfs_path, live_dir, model_path = _integration_inputs(tmp_path)
    adapter = _TestAdapter(invalid=True)
    with pytest.raises(ValueError, match="NaN"):
        run_inference(model_path, gfs_path, static_path, live_dir, device="cpu",
                      registry=AdapterRegistry({"test-double": adapter}, checkpoint_loaders={"test-double": lambda *_: {"test_weight": np.array([1.0], dtype=np.float32)} }))
    live = json.loads((live_dir / "manifest.json").read_text(encoding="utf-8"))
    assert live["availability"]["ai"] is False
    assert live["availability"].get("fireWeatherAi") is not True
    assert not (live_dir / "ai.json").exists()


def test_inference_rejects_stale_gfs_hash(tmp_path):
    static_path, gfs_path, live_dir, model_path = _integration_inputs(tmp_path)
    gfs_path.write_text(gfs_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="hash does not match"):
        run_inference(model_path, gfs_path, static_path, live_dir, device="cpu",
                      registry=AdapterRegistry({"test-double": _TestAdapter()}, checkpoint_loaders={"test-double": lambda *_: {"test_weight": np.array([1.0], dtype=np.float32)} }))
