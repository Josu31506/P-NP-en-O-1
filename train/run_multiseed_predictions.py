"""Train only missing fold/seed predictions for the frozen E05 architectures.

All predictions, manifests and optional checkpoints are private under train/outputs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.models.cnn_terrain import CNNTerrain, clear_terrain_cache, prepare_terrain_cache
from train.models.resnet_terrain import ResNetTerrain
from train.models.terrain_transformer import TerrainTransformer
from train.multiseed_ensemble import prediction_filename
from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "train" / "outputs" / "multiseed_ensemble"


def model_config(model_id: str, seed: int, device: str) -> tuple[type, dict]:
    common = {"batch_size": 32, "lr": 0.002, "weight_decay": 0.0001,
              "val_frac": 0.0, "seed": seed, "device": device}
    if model_id == "M1":
        return CNNTerrain, {**common, "width": 64, "epochs": 40, "terrain_set": "terrain_geometry"}
    if model_id == "M2":
        path = ROOT / "train" / "outputs" / "cnn_terrain_hpo_50" / "best_config.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        config = {k: saved[k] for k in ("epochs", "width", "batch_size", "lr", "weight_decay", "terrain_set")}
        config.update({"val_frac": 0.0, "seed": seed, "device": device})
        return CNNTerrain, config
    if model_id == "M3":
        saved = json.loads((ROOT / "train" / "outputs" / "advanced_terrain_hpo" / "resnet" / "resnet_best_config.json").read_text(encoding="utf-8"))
        return ResNetTerrain, {**saved["config"], "seed": seed, "device": device}
    if model_id == "M4":
        saved = json.loads((ROOT / "train" / "outputs" / "advanced_terrain_hpo" / "transformer" / "transformer_best_config.json").read_text(encoding="utf-8"))
        return TerrainTransformer, {**saved["config"], "seed": seed, "device": device}
    raise ValueError(f"unknown model id {model_id!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(model_ids: list[str], folds: list[str], seeds: list[int], device: str,
        output_dir: Path, save_checkpoints: bool = False, skip_existing: bool = True) -> pd.DataFrame:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions").mkdir(exist_ok=True)
    train, _ = load_data()
    fold_map = dict(make_folds(train, folds))
    prepare_terrain_cache(train, ("terrain_geometry",))
    rows: list[dict] = []
    for model_id in model_ids:
        for fold, split in fold_map.items():
            for seed in seeds:
                filename = prediction_filename(model_id, fold, seed)
                path = output_dir / "predictions" / filename
                if path.exists() and skip_existing:
                    bundle = np.load(path, allow_pickle=False)
                    rows.append({"model_id": model_id, "fold": fold, "seed": seed,
                                 "status": "reused", "prediction_file": filename})
                    bundle.close()
                    continue
                cls, config = model_config(model_id, seed, device)
                model = cls(**config)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                model.fit(split)
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                pred = model.predict(split).astype(np.float32, copy=False)
                predict_seconds = time.perf_counter() - start
                indices = split.eval_indices
                truth = split.Y[indices].astype(np.float32, copy=False)
                times = split.times[indices].astype(str)
                if pred.shape != truth.shape or pred.shape != (len(times), 70, 35, 4):
                    raise ValueError(f"unexpected output shape {pred.shape} for {model_id}/{fold}/seed{seed}")
                if not np.isfinite(pred).all():
                    raise ValueError(f"non-finite predictions for {model_id}/{fold}/seed{seed}")
                clim = climatology(split.Y[split.train_indices], split.times[split.train_indices])
                metrics = evaluate(pred, truth, times, clim, hours=range(0, 24, 3))
                config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, prediction=pred, truth=truth, times=times,
                                    model_id=np.asarray(model_id), fold=np.asarray(fold),
                                    seed=np.asarray(seed, dtype=np.int64), config_json=np.asarray(config_json))
                temp.replace(path)
                record = {"model_id": model_id, "fold": fold, "seed": seed, "status": "trained",
                          "score_3h": float(metrics["score"]), "fit_seconds": fit_seconds,
                          "predict_seconds": predict_seconds,
                          "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if device == "cuda" else None,
                          "prediction_file": filename, "config": config_json}
                for variable, value in metrics["rmse"].items():
                    record[f"rmse_3h_{variable}"] = float(value)
                rows.append(record)
                if save_checkpoints:
                    checkpoint = output_dir / "checkpoints" / f"{model_id}_{fold}_seed{seed}.pt"
                    checkpoint.parent.mkdir(exist_ok=True)
                    model.save(checkpoint)
                print(f"{model_id} {fold} seed={seed} score_3h={metrics['score']:.6f} "
                      f"fit={fit_seconds:.1f}s predict={predict_seconds:.2f}s "
                      f"VRAM={record['peak_vram_bytes']}", flush=True)
                del model, pred
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    clear_terrain_cache()
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "multiseed_metrics.csv", index=False)
    metadata = {"models": model_ids, "folds": folds, "seeds": seeds, "device": device,
                "variable_order": ["RH", "T", "U", "V"], "prediction_dtype": "float32, unrounded",
                "train_npz_sha256": _sha256(ROOT / "data" / "train.npz"),
                "static_npz_sha256": _sha256(ROOT / "data" / "static.npz"),
                "split_policy": "chronological expanding folds from train/utils/data.py",
                "f3_used_for_selection": False}
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("M1", "M2", "M3", "M4"), default=("M1", "M2"))
    parser.add_argument("--folds", nargs="+", choices=("F1", "F2", "F3", "F4"), default=("F1", "F2"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()
    print(run(args.models, args.folds, args.seeds, args.device, args.output_dir,
              args.save_checkpoints, not args.no_skip_existing).to_string(index=False))


if __name__ == "__main__":
    main()
