"""Reusable, target-free inference for the frozen F15 model bundle.

This module delegates preprocessing and prediction to the original model
implementations. It never opens ``train.npz`` or needs WRF targets.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from train.models import MODELS
from train.utils.data import Split, Static, VARS

ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "models" / "base"
EXPERT_DIR = ROOT / "models" / "experts"
BASE_WEIGHTS_PATH = ROOT / "train/experiments/final_ensemble/base_weights_holdout.json"
SEEDS = (0, 1, 2)
COMPONENT_MODELS = {
    "spec": "cnn_specialists", "uv": "cnn_uv_v2", "rt": "cnn_rt_anomaly",
    "convlstm": "convlstm", "unet": "unet", "vae": "vae_per_var",
}
MODEL_MODULES = {
    "cnn_specialists": "train/models/cnn_specialists.py",
    "cnn_uv_v2": "train/models/cnn_uv_v2.py",
    "cnn_rt_anomaly": "train/models/cnn_rt_anomaly.py",
    "convlstm": "train/models/convlstm.py",
    "unet": "train/models/unet.py",
    "vae_per_var": "train/models/vae_per_var.py",
    "cnn": "train/models/cnn.py",
    "data": "train/utils/data.py",
    "f15_runner": "train/experiments/final_ensemble/f15_inference.py",
}
EXPERT_WEIGHTS = {
    "RH": {6: 0.25, 12: 0.30}, "T": {6: 0.25, 12: 0.30},
    "U": {6: 0.20, 12: 0.25, 24: 0.10},
    "V": {6: 0.20, 12: 0.25, 24: 0.10},
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _utc_times(times) -> np.ndarray:
    values = np.asarray(times)
    if values.ndim != 1 or not len(values):
        raise ValueError("times must be a non-empty one-dimensional sequence")
    normalized = []
    for raw in values:
        value = str(raw)
        if len(value) == 10 and value.isdigit():
            parsed = datetime.strptime(value, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        else:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError(f"timestamp must carry an explicit UTC offset: {value}")
            parsed = parsed.astimezone(timezone.utc)
        if parsed.minute or parsed.second or parsed.microsecond:
            raise ValueError("F15 timestamps must be hourly UTC valid times")
        normalized.append(parsed.strftime("%Y%m%d%H"))
    return np.asarray(normalized, dtype=str)


def _validate_static(static: Static) -> None:
    if tuple(static.vars) != VARS:
        raise ValueError(f"static variable order must be {VARS}, got {static.vars}")
    expected = {
        "dem": (70, 35), "wrf_lats": (70,), "wrf_lons": (35,),
        "gfs_lats": (17,), "gfs_lons": (13,),
    }
    for name, shape in expected.items():
        value = np.asarray(getattr(static, name))
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"static.{name} must be finite with shape {shape}; got {value.shape}")
    if not (static.gfs_lats[0] > static.gfs_lats[-1]
            and static.gfs_lons[0] < static.gfs_lons[-1]
            and static.wrf_lats[0] < static.wrf_lats[-1]
            and static.wrf_lons[0] < static.wrf_lons[-1]):
        raise ValueError("static coordinates do not match official GFS/WRF spatial orientation")


@dataclass(frozen=True)
class InferenceResult:
    predictions: np.ndarray
    times: tuple[str, ...]
    variables: tuple[str, ...]
    model_id: str
    provenance: Mapping[str, object]
    context: Mapping[str, object]


class F15Inference:
    """Load F15's 18 base and 30 expert checkpoints once, then predict."""

    def __init__(self, *, device: str = "auto", base_weights_path: Path = BASE_WEIGHTS_PATH,
                 base_dir: Path = BASE_DIR, expert_dir: Path = EXPERT_DIR):
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        import torch
        cuda_available = torch.cuda.is_available()
        if device == "cuda" and not cuda_available:
            raise RuntimeError("CUDA requested but unavailable")
        if device == "auto" and not cuda_available:
            raise RuntimeError(
                "Automatic device selection requires CUDA for the validated F15 path; "
                "select device='cpu' explicitly for diagnostic use"
            )
        self.device = "cuda" if device == "auto" else device
        self.base_weights_path = Path(base_weights_path)
        self.base_dir = Path(base_dir)
        self.expert_dir = Path(expert_dir)
        self.base_weights = json.loads(self.base_weights_path.read_text(encoding="utf-8"))
        self.models = {}
        self.checkpoints: dict[str, str] = {}
        self._load_bundle()
        self.model_id = self._bundle_id()

    def _load_one(self, name: str, model_name: str, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f"required F15 checkpoint missing: {path}")
        # Original save() checkpoints contain NumPy preprocessing arrays as well
        # as tensors; their original load() methods use trusted pickle loading.
        # Hashes are recorded before loading and the files are local bundle assets.
        digest = _sha256(path)
        model = MODELS[model_name].load(path)
        if self.device == "cpu":
            model.device = "cpu"
            for child in getattr(model, "experts_", []):
                child.device = "cpu"
            for child in getattr(model, "models_", []):
                child.device = "cpu"
                for nested in getattr(child, "models_", []):
                    nested.device = "cpu"
            if hasattr(model, "net_"):
                model.net_.cpu()
            for child in getattr(model, "experts_", []):
                if hasattr(child, "net_"):
                    child.net_.cpu()
            for child in getattr(model, "models_", []):
                if hasattr(child, "net_"):
                    child.net_.cpu()
                for nested in getattr(child, "models_", []):
                    if hasattr(nested, "net_"):
                        nested.net_.cpu()
        self.checkpoints[name] = digest
        return model

    def _load_bundle(self) -> None:
        # Reject incomplete seeds and missing model/scale directories up front.
        for component, model_name in COMPONENT_MODELS.items():
            paths = []
            for seed in SEEDS:
                safe_path = self.base_dir / component / f"seed{seed}.safe.pt"
                paths.append(safe_path if safe_path.is_file()
                             else self.base_dir / component / f"seed{seed}.pt")
            self.models["base", component] = [
                self._load_one(f"base/{component}/seed{s}", model_name, p)
                for s, p in zip(SEEDS, paths)
            ]
        for variable in VARS:
            for lag in sorted(EXPERT_WEIGHTS[variable]):
                matches = sorted((self.expert_dir / variable.lower()).glob(f"l{lag}_*"))
                if len(matches) != 1:
                    raise FileNotFoundError(
                        f"expected one {variable} l{lag} expert directory; found {len(matches)}"
                    )
                directory = matches[0]
                paths = []
                for seed in SEEDS:
                    safe_path = directory / f"seed{seed}.safe.pt"
                    paths.append(safe_path if safe_path.is_file() else directory / f"seed{seed}.pt")
                self.models["expert", variable, lag] = [
                    self._load_one(f"expert/{variable}/l{lag}/seed{s}", "cnn_uv_v2", p)
                    for s, p in zip(SEEDS, paths)
                ]

    def _bundle_id(self) -> str:
        code = {name: _sha256(ROOT / path) for name, path in MODEL_MODULES.items()}
        payload = {
            "algorithm": "f15-inference-v1",
            "checkpoints": dict(sorted(self.checkpoints.items())),
            "base_weights": self.base_weights,
            "expert_weights": EXPERT_WEIGHTS,
            "variables": VARS,
            "code_sha256": code,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return "f15-" + hashlib.sha256(encoded).hexdigest()[:16]

    @staticmethod
    def _check_prediction(name: str, prediction: np.ndarray, n: int) -> np.ndarray:
        value = np.asarray(prediction)
        if value.shape != (n, 70, 35, 4):
            raise ValueError(f"{name} returned shape {value.shape}, expected {(n,70,35,4)}")
        if not np.isfinite(value).all():
            raise ValueError(f"{name} returned NaN or infinite values")
        return value.astype(np.float64, copy=False)

    @staticmethod
    def _save_prediction(path: Path, prediction: np.ndarray, times: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, prediction=np.asarray(prediction),
                            times=np.asarray(times, dtype=str), variables=np.asarray(VARS, dtype=str))

    def predict(self, X: np.ndarray, times, static: Static, *, variables: tuple[str, ...] = VARS,
                prediction_dir: str | Path | None = None) -> InferenceResult:
        if tuple(variables) != VARS:
            raise ValueError(f"input variables must be ordered {VARS}, got {tuple(variables)}")
        x = np.asarray(X, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != (17, 13, 4) or not len(x):
            raise ValueError(f"X must have shape (N,17,13,4), got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("X contains non-finite values")
        ts = _utc_times(times)
        if len(ts) != len(x) or len(set(ts)) != len(ts):
            raise ValueError("times must be unique and have one UTC timestamp per X row")
        if tuple(ts) != tuple(sorted(ts)):
            raise ValueError("times must be chronological")
        _validate_static(static)
        split = Split(X=x, times=ts, static=static, Y=None)
        context = {"policy": "original make_windows: fill each missing lag with current X",
                   "time_basis": "UTC valid time", "hours_available": len(ts),
                   "filled_lag_count_by_model": {}}
        available = set(datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=timezone.utc) for t in ts)
        for label, models in [(f"base/{name}", self.models["base", name])
                              for name in COMPONENT_MODELS]:
            n_lags = int(getattr(models[0], "n_lags", 3))
            missing = sum(1 for t in available for lag in range(1, n_lags)
                          if t - pd.Timedelta(hours=lag).to_pytimedelta() not in available)
            context["filled_lag_count_by_model"][label] = int(missing)
        for variable in VARS:
            for lag in sorted(EXPERT_WEIGHTS[variable]):
                label = f"expert/{variable}/l{lag}"
                missing = sum(1 for t in available for hours in range(1, lag)
                              if t - pd.Timedelta(hours=hours).to_pytimedelta() not in available)
                context["filled_lag_count_by_model"][label] = int(missing)
        component_means = {}
        expert_means = {}
        pred_root = Path(prediction_dir) if prediction_dir is not None else None
        started = time.perf_counter()
        import torch
        with torch.inference_mode():
            for component, models in ((name, self.models["base", name]) for name in COMPONENT_MODELS):
                seeds = []
                for seed, model in zip(SEEDS, models):
                    raw_value = model.predict(split)
                    value = self._check_prediction(f"base/{component}/seed{seed}", raw_value, len(x))
                    seeds.append(value)
                    if pred_root is not None:
                        self._save_prediction(pred_root / "base" / component / f"seed{seed}.npz", raw_value, ts)
                component_means[component] = np.mean(seeds, axis=0, dtype=np.float64)
                if pred_root is not None:
                    self._save_prediction(pred_root / "base" / component / "architecture_mean.npz", component_means[component], ts)
            for variable in VARS:
                for lag in sorted(EXPERT_WEIGHTS[variable]):
                    models = self.models["expert", variable, lag]
                    seeds = []
                    for seed, model in zip(SEEDS, models):
                        raw_value = model.predict(split)
                        value = self._check_prediction(f"expert/{variable}/l{lag}/seed{seed}", raw_value, len(x))
                        seeds.append(value)
                        if pred_root is not None:
                            directory = next((self.expert_dir / variable.lower()).glob(f"l{lag}_*"))
                            self._save_prediction(pred_root / "experts" / variable.lower() / directory.name / f"seed{seed}.npz", raw_value, ts)
                    expert_means[variable, lag] = np.mean(seeds, axis=0, dtype=np.float64)
                    if pred_root is not None:
                        directory = next((self.expert_dir / variable.lower()).glob(f"l{lag}_*"))
                        self._save_prediction(pred_root / "experts" / variable.lower() / directory.name / "architecture_mean.npz", expert_means[variable, lag], ts)

        base = np.zeros_like(next(iter(component_means.values())), dtype=np.float64)
        for k, variable in enumerate(VARS):
            weights = self.base_weights[variable]
            total = sum(float(w) for w in weights.values())
            if total <= 0:
                raise ValueError(f"empty base weights for {variable}")
            for component, weight in weights.items():
                if float(weight) and component not in component_means:
                    raise ValueError(f"missing base component {component}")
                base[..., k] += (float(weight) / total) * component_means[component][..., k]
            if variable == "RH":
                base[..., k] = np.clip(base[..., k], 0, 100)

        output = base.copy()
        for k, variable in enumerate(VARS):
            weights = EXPERT_WEIGHTS[variable]
            total = sum(weights.values())
            output[..., k] = (1.0 - total) * base[..., k]
            for lag, weight in weights.items():
                output[..., k] += weight * expert_means[variable, lag][..., k]
            if variable == "RH":
                output[..., k] = np.clip(output[..., k], 0, 100)
        if not np.isfinite(output).all():
            raise ValueError("F15 output contains non-finite values")
        if pred_root is not None:
            self._save_prediction(pred_root / "base_f15.npz", base, ts)
            self._save_prediction(pred_root / "final_f15.npz", output, ts)
        duration = time.perf_counter() - started
        provenance = {
            "algorithm": "f15-inference-v1",
            "checkpoint_sha256": dict(self.checkpoints),
            "base_weights_sha256": _sha256(self.base_weights_path),
            "variables": list(VARS), "device": self.device,
            "duration_seconds": duration,
            "dataset_y_loaded": False,
        }
        return InferenceResult(output.astype(np.float32), tuple(ts.tolist()), VARS,
                               self.model_id, provenance, context)


def load_static_npz(path: str | Path) -> Static:
    """Load only static geometry, not any dynamic or WRF target dataset."""
    with np.load(path, allow_pickle=False) as data:
        static = Static(
            dem=np.asarray(data["dem"], dtype=np.float32),
            gfs_lats=np.asarray(data["gfs_lats"], dtype=np.float32),
            gfs_lons=np.asarray(data["gfs_lons"], dtype=np.float32),
            wrf_lats=np.asarray(data["wrf_lats"], dtype=np.float32),
            wrf_lons=np.asarray(data["wrf_lons"], dtype=np.float32),
            vars=tuple(str(v) for v in data["vars"]),
        )
    _validate_static(static)
    return static


def private_bundle_manifest(output: str | Path, runner: F15Inference) -> Path:
    """Write a local-only manifest; hashes and recipe are private metadata."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    doc = {
        "schema_version": 1, "model_id": runner.model_id, "recipe": "F15",
        "kaggle_historical_score": 0.49318,
        "historical_submission_identity": "unverified: original F15 CSV/reference unavailable",
        "source_revision": revision, "python": platform.python_version(),
        "checkpoint_sha256": runner.checkpoints,
            "generator_code_sha256": {name: _sha256(ROOT / rel) for name, rel in MODEL_MODULES.items()},
        "base_weights": runner.base_weights,
        "expert_weights": EXPERT_WEIGHTS,
        "variables": list(VARS), "base_components": list(COMPONENT_MODELS),
        "seeds": list(SEEDS), "base_checkpoint_count": 18, "expert_checkpoint_count": 30,
        "preprocessing": "original train.models predict() methods; historical UTC lag fill repeats current sample",
        "targets_required": False,
    }
    path = out / "f15_bundle_manifest.private.json"
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", help="NPZ containing X and times only (Y is not read)")
    parser.add_argument("static_npz")
    parser.add_argument("output_dir")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    with np.load(args.input_npz, allow_pickle=False) as archive:
        if not {"X", "times"}.issubset(archive.files):
            raise ValueError("input NPZ must contain X and times")
        X, times = np.asarray(archive["X"]), np.asarray(archive["times"])
    runner = F15Inference(device=args.device)
    output = Path(args.output_dir)
    result = runner.predict(X, times, load_static_npz(args.static_npz), prediction_dir=output / "predictions")
    np.savez_compressed(output / "f15_inference_result.npz", prediction=result.predictions,
                        times=np.asarray(result.times), variables=np.asarray(result.variables))
    manifest_path = private_bundle_manifest(output, runner)
    summary = {"model_id": result.model_id, "prediction_shape": list(result.predictions.shape),
               "times": [result.times[0], result.times[-1]], "device": result.provenance["device"],
               "duration_seconds": result.provenance["duration_seconds"],
               "manifest": str(manifest_path), "dataset_y_loaded": False,
               "context": result.context}
    (output / "inference_run.private.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
