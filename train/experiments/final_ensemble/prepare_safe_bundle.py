"""Convert the frozen F15 weights into a weights_only-loadable local bundle.

Original trusted checkpoints are read but never changed. Outputs are private
under train/outputs/phase_10/safe_bundle/.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from train.experiments.final_ensemble.f15_inference import (
    BASE_DIR, BASE_WEIGHTS_PATH, COMPONENT_MODELS, EXPERT_DIR, EXPERT_WEIGHTS, F15Inference, SEEDS,
)
from train.models.checkpoint_io import convert_checkpoint_to_safe

ROOT = Path(__file__).resolve().parents[3]
# The checkpoint recipe was frozen from this exact experiment revision. The
# current checkout revision is recorded separately as runtimeRevision below.
TRAINING_REVISION = "a39cea9ffee1cf3fa80b2fec204986aea01fbb63"
SOURCE_BASE_DIR = Path(os.environ.get("F15_BASE_DIR", BASE_DIR))
SOURCE_EXPERT_DIR = Path(os.environ.get("F15_EXPERT_DIR", EXPERT_DIR))
OUTPUT = Path(os.environ.get("F15_SAFE_OUTPUT", ROOT / "train/outputs/phase_10/safe_bundle"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_andesguardian_manifests(output: Path, bundle: dict, runner: F15Inference) -> None:
    root = ROOT.resolve()
    out = output.resolve()
    if not out.is_relative_to(root):
        raise ValueError("F15_SAFE_OUTPUT must stay inside the repository for portable relative paths")
    checkpoint_root = (out / "models").relative_to(root).as_posix()
    base_weights_path = BASE_WEIGHTS_PATH.resolve().relative_to(root).as_posix()
    files = {
        relative: detail["safe_sha256"]
        for relative, detail in bundle["files"].items()
    }
    product_bundle = {
        "schema_version": 1,
        "kind": "private_f15_weights_only_bundle",
        "model_id": runner.model_id,
        "checkpoint_root": checkpoint_root,
        "base_weights_path": base_weights_path,
        "checkpoint_sha256": dict(runner.checkpoints),
        "files": files,
    }
    bundle_path = output / "bundle_safe.json"
    bundle_path.write_text(json.dumps(product_bundle, indent=2) + "\n", encoding="utf-8")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    if revision == "unknown":
        raise RuntimeError("Could not resolve the training Git revision for model provenance")
    model = {
        "schemaVersion": "1",
        "name": "F15 frozen hybrid downscaling",
        "version": runner.model_id,
        "architecture": "six base model families with ten variable-lag specialist configurations; three seeds each",
        "status": "provisional",
        "trainingRevision": TRAINING_REVISION,
        "runtimeRevision": revision,
        "adapter": "f15",
        "checkpoint": {
            "path": "bundle_safe.json",
            "sha256": _sha256(bundle_path),
            "format": "json_bundle_manifest",
        },
        "config": {
            "modelId": runner.model_id,
            "baseWeights": runner.base_weights,
            "expertWeights": EXPERT_WEIGHTS,
            "seeds": list(SEEDS),
        },
        "input": {
            "variables": ["RH", "T", "U", "V"],
            "units": {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"},
            "gridShape": [17, 13],
            "latitudeOrder": "north_to_south",
            "temporalWindowHours": 24,
            "gapPolicy": "repeat_current",
        },
        "staticVariables": ["DEM", "gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"],
        "preprocessing": {
            "id": "original F15 model predict methods; missing UTC lags repeat current GFS sample",
        },
        "normalization": {
            "source": "original per-checkpoint saved normalization/climatology; never refit on operational GFS",
        },
        "output": {
            "variables": ["RH", "T", "U", "V"],
            "units": {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"},
            "gridShape": [70, 35],
            "latitudeOrder": "south_to_north",
        },
    }
    (output / "model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


def prepare() -> dict:
    if not OUTPUT.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("F15_SAFE_OUTPUT must stay inside the repository for portable relative paths")
    outputs = {}
    for component in COMPONENT_MODELS:
        for seed in SEEDS:
            source = SOURCE_BASE_DIR / component / f"seed{seed}.pt"
            destination = OUTPUT / "models/base" / component / f"seed{seed}.safe.pt"
            info = convert_checkpoint_to_safe(source, destination)
            outputs[destination.relative_to(OUTPUT).as_posix()] = {
                "source": f"base/{component}/seed{seed}.pt",
                "source_bytes": source.stat().st_size,
                "source_sha256": _sha256(source),
                "safe_bytes": info["safe_bytes"],
                "safe_sha256": _sha256(destination),
                "numpy_arrays_restored": info["arrays_restored"],
            }
    for variable in EXPERT_WEIGHTS:
        for lag in sorted(EXPERT_WEIGHTS[variable]):
            matches = sorted((SOURCE_EXPERT_DIR / variable.lower()).glob(f"l{lag}_*"))
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected exactly one {variable} l{lag} folder; found {len(matches)}")
            directory = matches[0]
            for seed in SEEDS:
                source = directory / f"seed{seed}.pt"
                destination = OUTPUT / "models/experts" / variable.lower() / directory.name / f"seed{seed}.safe.pt"
                info = convert_checkpoint_to_safe(source, destination)
                outputs[destination.relative_to(OUTPUT).as_posix()] = {
                    "source": f"experts/{variable.lower()}/{directory.name}/seed{seed}.pt",
                    "source_bytes": source.stat().st_size,
                    "source_sha256": _sha256(source),
                    "safe_bytes": info["safe_bytes"],
                    "safe_sha256": _sha256(destination),
                    "numpy_arrays_restored": info["arrays_restored"],
                }
    total = sum(item["safe_bytes"] for item in outputs.values())
    manifest = {
        "schema_version": 1,
        "kind": "private_f15_weights_only_bundle",
        "algorithm": "safe_numpy_tensors_v1",
        "source_files": 48,
        "converted_files": len(outputs),
        "total_safe_bytes": total,
        "private_weights": True,
        "source_files_modified": False,
        "files": outputs,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "safe_bundle_manifest.private.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    runner = F15Inference(
        device="cpu",
        base_weights_path=BASE_WEIGHTS_PATH,
        base_dir=OUTPUT / "models/base",
        expert_dir=OUTPUT / "models/experts",
    )
    _write_andesguardian_manifests(OUTPUT, manifest, runner)
    return manifest


if __name__ == "__main__":
    result = prepare()
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))
