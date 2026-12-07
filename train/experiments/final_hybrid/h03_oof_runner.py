"""Causal H03 runner pinned to Fabricio's isolated source checkout."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "train" / "outputs" / "phase_9_2" / "h03" / "oof"
FABRICIO_COMMIT = "2b18508af7b2be66af3e738651b134638cf4cdaa"
CONFIG = {
    "head_id": "H03",
    "width": 128,
    "epochs": 100,
    "batch_size": 64,
    "lr": 0.0003049543880269472,
    "weight_decay": 0.0014291961380649045,
    "terrain_set": "terrain_geometry",
    "val_frac": 0.0,
    "device": "cuda",
}
SEEDS = (0, 1, 2)
FOLDS = ("F1", "F2", "F3")
LEGACY_FILES = {
    ("F1", 0): ("phase_6_1/terrain_heads/H03_F1_seed0.npz",),
    ("F2", 0): ("phase_6_1/terrain_heads/H03_F2_seed0.npz",),
    ("F3", 0): ("phase_6_1/terrain_heads/H03_F3_seed0.npz",),
    ("F1", 1): ("phase_8/h03_predictions/H03_F1_seed1.npz",),
    ("F1", 2): ("phase_8/h03_predictions/H03_F1_seed2.npz",),
    ("F2", 1): ("phase_8/h03_predictions/H03_F2_seed1.npz",),
    ("F2", 2): ("phase_8/h03_predictions/H03_F2_seed2.npz",),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def git_blob_sha(repo: Path, commit: str, relative: str) -> str:
    result = subprocess.run(["git", "show", f"{commit}:{relative}"], cwd=repo,
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"missing source blob {commit}:{relative}: {result.stderr.decode(errors='replace')}")
    return hashlib.sha256(result.stdout).hexdigest()


def revision(repo: Path, commit: str, relative: str) -> dict[str, str]:
    return {"commit": commit, "sha256": git_blob_sha(repo, commit, relative)}


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def audit_historical_configuration(legacy_root: Path, output: Path) -> dict:
    expected = {**CONFIG, "seed": None}
    checked, unavailable = [], []
    for (fold, seed), relative_paths in LEGACY_FILES.items():
        for relative in relative_paths:
            path = legacy_root / relative
            if not path.is_file():
                unavailable.append(relative)
                continue
            with np.load(path, allow_pickle=False) as archive:
                raw = archive["config_json"].item() if "config_json" in archive else None
            if raw is None:
                unavailable.append(f"{relative}:config_json absent")
                continue
            actual = json.loads(str(raw))
            want = {**expected, "seed": seed}
            mismatches = {k: (want[k], actual.get(k)) for k in want if actual.get(k) != want[k]}
            if mismatches:
                raise ValueError(f"historical configuration mismatch for {relative}: {mismatches}")
            checked.append({"file": relative, "fold": fold, "seed": seed,
                            "config_sha256": canonical_sha(actual), "exact_match": True})
    report = {"requested_configuration": {**CONFIG, "seeds": list(SEEDS)},
              "checked": checked, "config_absent_or_unavailable": unavailable,
              "discrepancies": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[historical-config] exact_matches={len(checked)} missing_config={len(unavailable)} discrepancies=0", flush=True)
    return report


def _load_fabricio_modules(source_root: Path, data_dir: Path):
    if _git(source_root, "rev-parse", "HEAD") != FABRICIO_COMMIT:
        raise RuntimeError(f"H03 source checkout must be pinned to {FABRICIO_COMMIT}")
    if _git(source_root, "status", "--porcelain"):
        raise RuntimeError("H03 source worktree must be clean; preserving its original modules is required")
    os.environ["DATA_DIR"] = str(data_dir.resolve())
    for name in list(sys.modules):
        if name == "train" or name.startswith("train.") or name == "feature_engineering" or name.startswith("feature_engineering."):
            del sys.modules[name]
    src = str(source_root.resolve())
    sys.path[:] = [src, *[p for p in sys.path if str(Path(p or ".").resolve()) != src]]
    from train.utils.data import VARS, Split, load_data, make_folds
    from train.models.cnn_terrain import CNNTerrain, prepare_terrain_cache
    return VARS, Split, load_data, make_folds, CNNTerrain, prepare_terrain_cache


def _load_evaluator():
    metrics_path = ROOT / "train" / "experiments" / "final_hybrid" / "metrics.py"
    spec = importlib.util.spec_from_file_location("phase92_metrics", metrics_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pooled evaluator: {metrics_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_inventory(source_root: Path, source_commit: str, runner_commit: str) -> dict:
    paths = {
        "train/models/cnn_terrain.py", "train/models/base.py",
        "train/utils/data.py", "train/utils/metrics.py", "train/run_h03_terrain_head.py",
    }
    paths.update(p.relative_to(source_root).as_posix() for p in (source_root / "feature_engineering").rglob("*.py"))
    revisions = {p: revision(source_root, source_commit, p) for p in sorted(paths)}
    for p in ("train/experiments/final_hybrid/h03_oof_runner.py",
              "train/experiments/final_hybrid/metrics.py"):
        revisions[p] = revision(ROOT, runner_commit, p)
    return revisions


def _dependency_manifest(*, revisions: dict, config: dict, config_sha: str,
                         dataset_hashes: dict) -> dict:
    return {
        "schema_version": 1,
        "model_identity": "Fabricio CNNTerrain head H03",
        "model_source_commit": FABRICIO_COMMIT,
        "frozen_config": config,
        "frozen_config_sha256": config_sha,
        "source_revisions": revisions,
        "source_dataset_sha256": dataset_hashes,
        "data_directory_identity": "official local competition data; path intentionally not recorded",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
    }


def _write_dependency_manifest(folder: Path, doc: dict) -> dict:
    path = folder / "dependency_manifest.json"
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return {"path": path.name, "sha256": sha256(path)}


def _training_only_split(split, Split):
    idx = np.asarray(split.train_indices, dtype=np.int64)
    times = np.asarray(split.times[idx], dtype=str)
    if not len(times) or np.any(times[:-1] >= times[1:]):
        raise ValueError("training timestamps must be non-empty and strictly ordered")
    train_split = Split(X=split.X[idx], times=times, static=split.static, Y=split.Y[idx])
    if train_split.Y is None or len(train_split.Y) != len(times):
        raise ValueError("isolated H03 fit split invalid")
    return train_split, times


def train_one(*, split, fold: str, seed: int, Split, CNNTerrain, dataset_hashes: dict,
              revisions: dict, runner_commit: str, out_root: Path, evaluator):
    if not torch.cuda.is_available():
        raise RuntimeError("H03 requires CUDA; no CPU fallback")
    config = {**CONFIG, "seed": int(seed)}
    config_hash = canonical_sha({**CONFIG, "seeds": list(SEEDS)})
    model_sha = revisions["train/models/cnn_terrain.py"]["sha256"]
    runner_sha = revisions["train/experiments/final_hybrid/h03_oof_runner.py"]["sha256"]
    metric_sha = revisions["train/experiments/final_hybrid/metrics.py"]["sha256"]
    dependency_doc = _dependency_manifest(revisions=revisions,
        config={**CONFIG, "seeds": list(SEEDS)}, config_sha=config_hash,
        dataset_hashes=dataset_hashes)
    dependency_bytes = (json.dumps(dependency_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    dependency_sha = hashlib.sha256(dependency_bytes).hexdigest()
    identity = {
        "proxy": "H03-ORIGINAL-CAUSAL",
        "component": "h03:terrain_geometry",
        "fold": fold,
        "seed": int(seed),
        "config": config,
        "dataset_sha256": dataset_hashes,
        "model_manifest_sha256": dependency_sha,
        "template_checkpoint_config_source_sha256": config_hash,
        "model_source_sha256": model_sha,
        "runner_source_sha256": runner_sha,
        "metrics_source_sha256": metric_sha,
        "git_commit": runner_commit,
        "model_source_commit": FABRICIO_COMMIT,
    }
    experiment_id = canonical_sha(identity)
    folder = out_root / experiment_id
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path, prediction_path, checkpoint_path = (folder / "manifest.json", folder / "prediction.npz", folder / "model.pt")
    if manifest_path.exists() or prediction_path.exists() or checkpoint_path.exists():
        if not (manifest_path.is_file() and prediction_path.is_file() and checkpoint_path.is_file()):
            raise RuntimeError(f"partial H03 artifact; refusing overwrite: {folder}")
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("identity_sha256") != experiment_id or sha256(prediction_path) != old["prediction"]["sha256"] or sha256(checkpoint_path) != old["checkpoint"]["sha256"]:
            raise RuntimeError(f"H03 artifact identity/hash mismatch; refusing overwrite: {folder}")
        print(f"[resume] H03 fold={fold} seed={seed} verified={experiment_id[:12]}", flush=True)
        return old

    train_times = np.asarray(split.times[split.train_indices], dtype=str)
    valid_times = np.asarray(split.times[split.eval_indices], dtype=str)
    if train_times[-1] >= valid_times[0]:
        raise ValueError(f"causal cutoff violated: {train_times[-1]} >= {valid_times[0]}")
    fit_split, isolated_times = _training_only_split(split, Split)
    if not np.array_equal(train_times, isolated_times):
        raise RuntimeError("training-only split timestamp mismatch")
    truth = np.asarray(split.Y_eval, dtype=np.float32).copy()
    if truth.shape != (len(valid_times), 70, 35, 4) or not np.isfinite(truth).all():
        raise ValueError(f"invalid held-back truth dimensions/values: {truth.shape}")
    print(f"[start] model=H03 seed={seed} fold={fold}/3 config={json.dumps(config,sort_keys=True)}", flush=True)
    print(f"[device] CUDA={torch.cuda.is_available()} device={torch.cuda.get_device_name(0)} train={train_times[0]}..{train_times[-1]} valid={valid_times[0]}..{valid_times[-1]} train_n={len(train_times)} val_n={len(valid_times)}", flush=True)
    from train.models.cnn_terrain import prepare_terrain_cache as _cache
    _cache(split, ("terrain_geometry",))
    model = CNNTerrain(**config)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    wall_start = time.time()
    model.fit(fit_split)
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    prediction = np.asarray(model.predict(split), dtype=np.float32)
    torch.cuda.synchronize()
    predict_seconds = time.perf_counter() - started
    peak_vram = int(torch.cuda.max_memory_allocated())
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError(f"invalid H03 predictions: {prediction.shape}")
    # CNNTerrain's climatology is fitted inside fit() from fit_split only.
    hours = np.asarray([int(t[-2:]) for t in valid_times], dtype=np.int64)
    baseline = model.clim_[hours].astype(np.float32, copy=False)
    metrics = evaluator.evaluate_pooled([(prediction, truth, baseline, valid_times)])
    temp_prediction = folder / "prediction.partial.npz"
    np.savez_compressed(temp_prediction, prediction=prediction, truth=truth, times=valid_times,
                        variables=np.asarray(("RH", "T", "U", "V")), climatology=baseline,
                        experiment_id=np.asarray(experiment_id), config_json=np.asarray(json.dumps(config, sort_keys=True)))
    os.replace(temp_prediction, prediction_path)
    temp_checkpoint = folder / "model.partial.pt"
    model.save(temp_checkpoint)
    os.replace(temp_checkpoint, checkpoint_path)
    dependency_manifest = _write_dependency_manifest(folder, dependency_doc)
    if dependency_manifest["sha256"] != dependency_sha:
        raise RuntimeError("dependency manifest hash changed between identity and persistence")
    manifest = {
        "schema_version": 1, "kind": "causal_oof_training", "proxy": "H03-ORIGINAL-CAUSAL",
        "identity": identity, "identity_sha256": experiment_id,
        "source_dataset_sha256": dataset_hashes, "model_manifest_sha256": dependency_sha,
        "model_manifest": dependency_manifest, "source_commit": runner_commit,
        "source_revisions": revisions, "model_source_sha256": model_sha,
        "runner_source_sha256": runner_sha, "metric_source_sha256": metric_sha,
        "configuration": config, "model_registry_name": "cnn_terrain_h03", "model_source_path": "train/models/cnn_terrain.py",
        "fold": fold, "seed": int(seed), "train_time_count": len(train_times),
        "train_time_start": train_times[0], "train_time_end": train_times[-1],
        "train_times_sha256": canonical_sha(train_times.tolist()),
        "validation_times": valid_times.tolist(), "validation_truth_sha256": hashlib.sha256(truth.tobytes()).hexdigest(),
        "validation_start": valid_times[0], "validation_end": valid_times[-1],
        "official_variable_order": ["RH", "T", "U", "V"], "prediction_shape": list(prediction.shape),
        "prediction": {"path": prediction_path.name, "sha256": sha256(prediction_path), "bytes": prediction_path.stat().st_size},
        "checkpoint": {"path": checkpoint_path.name, "sha256": sha256(checkpoint_path), "bytes": checkpoint_path.stat().st_size},
        "metrics": metrics, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "wall_start_epoch": wall_start, "wall_end_epoch": time.time(), "peak_vram_bytes": peak_vram,
        "device": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "torch": torch.__version__, "numpy": np.__version__,
        "cutoff_protocol": "model.fit received an X/Y/times Split sliced strictly before fold start; validation truth was not reachable from the fit object",
        "terrain_orientation_check": "CNNTerrain._compute_terrain_bundle validates feature WRF latitudes/longitudes against source static coordinates",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[saved] H03 fold={fold} seed={seed} score={metrics['score_official']:.8f} fit={fit_seconds:.1f}s infer={predict_seconds:.1f}s peak_vram={peak_vram} prediction={prediction_path} checkpoint={checkpoint_path}", flush=True)
    del model
    torch.cuda.empty_cache()
    return manifest


def run(*, source_root: Path, data_dir: Path, legacy_root: Path, folds: list[str], seeds: list[int],
        budget_minutes: float, out_root: Path = OUTPUT) -> dict:
    if not set(folds).issubset(FOLDS) or not set(seeds).issubset(SEEDS):
        raise ValueError("unsupported H03 fold or seed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for H03")
    audit_historical_configuration(legacy_root, ROOT / "train" / "outputs" / "phase_9_2" / "historical_config_audit_private.json")
    vars_order, Split, load_data, make_folds, CNNTerrain, prepare_terrain_cache = _load_fabricio_modules(source_root, data_dir)
    if tuple(vars_order) != ("RH", "T", "U", "V"):
        raise ValueError(f"H03 source variable order incompatible: {vars_order}")
    train, _ = load_data()
    fold_map = dict(make_folds(train, folds))
    dataset_hashes = {name: sha256(data_dir / name) for name in ("static.npz", "train.npz")}
    run_commit = _git(ROOT, "rev-parse", "HEAD")
    revisions = _source_inventory(source_root.resolve(), FABRICIO_COMMIT, run_commit)
    evaluator = _load_evaluator()
    torch.backends.cudnn.benchmark = False
    print(f"[cuda] available=True device={torch.cuda.get_device_name(0)} budget_minutes={budget_minutes} tasks={len(folds)*len(seeds)}", flush=True)
    started = time.monotonic()
    results = []
    stopped = False
    for fold in folds:
        for seed in seeds:
            if time.monotonic() - started >= budget_minutes * 60:
                stopped = True
                break
            print(f"[progress] completed={len(results)}/{len(folds)*len(seeds)} fold={fold} seed={seed}", flush=True)
            results.append(train_one(split=fold_map[fold], fold=fold, seed=seed, Split=Split,
                CNNTerrain=CNNTerrain, dataset_hashes=dataset_hashes, revisions=revisions,
                runner_commit=run_commit, out_root=out_root, evaluator=evaluator))
        if stopped:
            break
    summary = {"proxy": "H03-ORIGINAL-CAUSAL", "completed": len(results),
        "total_requested": len(folds)*len(seeds), "requested_folds": folds, "requested_seeds": seeds,
        "budget_minutes": budget_minutes, "elapsed_seconds": time.monotonic()-started,
        "stopped_by_budget": stopped, "gpu": torch.cuda.get_device_name(0),
        "dataset_sha256": dataset_hashes, "model_source_commit": FABRICIO_COMMIT,
        "runs": [{"fold": m["fold"], "seed": m["seed"], "score_official": m["metrics"]["score_official"],
                  "fit_seconds": m["fit_seconds"], "predict_seconds": m["predict_seconds"],
                  "peak_vram_bytes": m["peak_vram_bytes"], "identity_sha256": m["identity_sha256"]} for m in results]}
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[complete] H03 {len(results)}/{summary['total_requested']} elapsed={summary['elapsed_seconds']:.1f}s stopped_by_budget={stopped}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--folds", default=",".join(FOLDS))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--budget-minutes", type=float, default=90.0)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(source_root=args.source_root, data_dir=args.data_dir, legacy_root=args.legacy_root,
        folds=[x for x in args.folds.split(",") if x], seeds=[int(x) for x in args.seeds.split(",") if x],
        budget_minutes=args.budget_minutes, out_root=args.out)


if __name__ == "__main__":
    main()
