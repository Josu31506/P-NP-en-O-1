"""Adapter for the bundled F15 runtime and a locally supplied weights archive.

The runtime ships under the repository train/ tree. Checkpoints remain external
and are installed under train/outputs/phase_10/safe_bundle/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Mapping

import numpy as np


class F15Adapter:
    def __init__(self) -> None:
        self.runner = None
        self.static_type = None
        self.context = None

    def load(self, manifest, checkpoint_state: Mapping[str, object], device: str) -> None:
        default_root = Path(__file__).resolve().parents[6]
        root = Path(os.environ.get("ANDES_MODEL_ROOT", str(default_root))).expanduser().resolve()
        if not root.is_dir() or not (root / "train/experiments/final_ensemble/f15_inference.py").is_file():
            raise RuntimeError("F15 runtime is missing from the repository; set ANDES_MODEL_ROOT to its root")
        sys.path.insert(0, str(root))
        try:
            from train.experiments.final_ensemble.f15_inference import F15Inference
            from train.utils.data import Static
        except Exception as exc:
            raise RuntimeError(f"Could not import the P-NP F15 inference runtime: {exc}") from exc
        checkpoint_root = checkpoint_state.get("checkpoint_root")
        base_weights_rel = checkpoint_state.get("base_weights_path")
        runner_options = {}
        if checkpoint_root is not None:
            relative_root = Path(str(checkpoint_root))
            if relative_root.is_absolute() or ".." in relative_root.parts:
                raise ValueError("F15 checkpoint_root must be relative to ANDES_MODEL_ROOT")
            safe_root = (root / relative_root).resolve()
            if not safe_root.is_relative_to(root):
                raise ValueError("F15 checkpoint_root resolves outside ANDES_MODEL_ROOT")
            runner_options["base_dir"] = safe_root / "base"
            runner_options["expert_dir"] = safe_root / "experts"
        if base_weights_rel is not None:
            relative_weights = Path(str(base_weights_rel))
            if relative_weights.is_absolute() or ".." in relative_weights.parts:
                raise ValueError("F15 base_weights_path must be relative to ANDES_MODEL_ROOT")
            weights_path = (root / relative_weights).resolve()
            if not weights_path.is_relative_to(root):
                raise ValueError("F15 base_weights_path resolves outside ANDES_MODEL_ROOT")
            runner_options["base_weights_path"] = weights_path
        self.runner = F15Inference(device=device, **runner_options)
        self.static_type = Static
        expected = checkpoint_state["checkpoint_sha256"]
        if dict(self.runner.checkpoints) != dict(expected):
            raise ValueError("Loaded F15 checkpoints do not match the authorized bundle manifest")
        expected_model_id = checkpoint_state.get("model_id")
        if expected_model_id and self.runner.model_id != expected_model_id:
            raise ValueError("F15 model identity does not match the bundle manifest")

    def eval(self) -> None:
        if self.runner is None:
            raise RuntimeError("F15 adapter has not been loaded")

    def predict_batch(self, windows, valid_times, static, *, device: str) -> np.ndarray:
        raise RuntimeError("F15 requires full-series predict_series() to preserve its native lag policy")

    def predict_series(self, values, valid_times, static, *, device: str):
        if self.runner is None:
            raise RuntimeError("F15 adapter has not been loaded")
        required = {"DEM", "gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"}
        missing = sorted(required - static.keys())
        if missing:
            raise ValueError(f"F15 needs static coordinates/DEM: missing {missing}")
        bundle_static = self.static_type(
            dem=np.asarray(static["DEM"], dtype=np.float32),
            gfs_lats=np.asarray(static["gfs_lats"], dtype=np.float32),
            gfs_lons=np.asarray(static["gfs_lons"], dtype=np.float32),
            wrf_lats=np.asarray(static["wrf_lats"], dtype=np.float32),
            wrf_lons=np.asarray(static["wrf_lons"], dtype=np.float32),
            vars=("RH", "T", "U", "V"),
        )
        result = self.runner.predict(values, valid_times, bundle_static, variables=("RH", "T", "U", "V"))
        self.context = dict(result.context)
        iso_times = tuple(
            datetime.strptime(item, "%Y%m%d%H").replace(tzinfo=timezone.utc)
            .isoformat(timespec="seconds").replace("+00:00", "Z")
            for item in result.times
        )
        return result.predictions, iso_times
