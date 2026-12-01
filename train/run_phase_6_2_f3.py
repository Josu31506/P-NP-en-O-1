"""Train only missing F3 diagnostics for the frozen Phase 6.2 candidates.

F3 remains diagnostic and never participates in model or blend selection. All
predictions and metrics are private, ignored outputs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from train.models.cnn_terrain import CNNTerrain, prepare_terrain_cache
from train.models.temporal_cnn import TemporalCNN
from train.models.temporal_architectures import Conv3DTerrain, ConvLSTMTerrain
from train.utils.data import load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "phase_6_2" / "f3_candidates"
CONFIG_PATH = ROOT / "train" / "outputs" / "cnn_terrain_hpo_50" / "best_config.json"


def run() -> list[dict]:
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 6.2 F3 candidates require the existing CUDA environment")
    saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    terrain_config = {k: saved[k] for k in ("epochs", "width", "batch_size", "lr", "weight_decay", "terrain_set")}
    temporal_config = {k: saved[k] for k in ("width", "epochs", "batch_size", "lr", "weight_decay", "terrain_set")}
    OUT.mkdir(parents=True, exist_ok=True)
    train, _ = load_data()
    split = dict(make_folds(train, ["F3"]))["F3"]
    prepare_terrain_cache(split, (terrain_config["terrain_set"],))
    results = []

    candidates = [("H02", 0)]
    candidates += [("T06", seed) for seed in (0, 1, 2)]
    candidates += [("ConvLSTM", 0), ("Conv3D", 0), ("L02", 0)]
    for model_id, seed in candidates:
        path = OUT / f"{model_id}_F3_seed{seed}.npz"
        config = {**(terrain_config if model_id in {"H02", "H03"} else {
                       "width": 64, "epochs": 40, "batch_size": 32, "lr": 0.002,
                       "weight_decay": 0.0001, "terrain_set": "terrain_geometry"}),
                  "seed": seed, "device": "cuda", "val_frac": 0.0}
        if model_id in {"T06", "L02"}:
            config.update(window_hours=3, use_availability_mask=True,
                          loss_id="L02" if model_id == "L02" else "L00")
        elif model_id in {"ConvLSTM", "Conv3D"}:
            config.update(window_hours=3, use_availability_mask=True)
        else:
            config["head_id"] = model_id
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                present = {"model_id", "fold", "seed", "config_json"}.issubset(archive.files)
                if (not present or str(archive["model_id"].item()) != model_id
                        or str(archive["fold"].item()) != "F3"
                        or int(archive["seed"].item()) != seed
                        or json.loads(str(archive["config_json"].item())) != config):
                    raise ValueError(f"existing F3 artifact identity/configuration mismatch: {path}")
            continue
        started = time.perf_counter()
        if model_id in {"T06", "L02"}:
            model = TemporalCNN(**config)
        elif model_id in {"ConvLSTM", "Conv3D"}:
            model_cls = ConvLSTMTerrain if model_id == "ConvLSTM" else Conv3DTerrain
            model = model_cls(**config)
        else:
            model = CNNTerrain(**config)
        torch.cuda.reset_peak_memory_stats()
        model.fit(split)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        prediction = model.predict(split).astype(np.float32, copy=False)
        torch.cuda.synchronize()
        predict_seconds = time.perf_counter() - started
        metrics = evaluate(prediction, split.Y_eval, split.times_eval, model.clim_, hours=range(0, 24, 3))
        metadata = {"model_id": model_id, "fold": "F3", "seed": seed,
                    "config": config, "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                    "selection_role": "f3_diagnostic_only"}
        np.savez_compressed(
            path,
            prediction=prediction,
            truth=split.Y_eval.astype(np.float32),
            times=split.times_eval.astype(str),
            model_id=np.asarray(model_id),
            fold=np.asarray("F3"),
            seed=np.asarray(seed, dtype=np.int64),
            config_json=np.asarray(json.dumps(config, sort_keys=True)),
        )
        result = {**metadata, "path": str(path.relative_to(ROOT)),
                  "score_3h": float(metrics["score"]), "rmse_3h": metrics["rmse"]}
        results.append(result)
        print(json.dumps(result, separators=(",", ":")), flush=True)
        del model, prediction
        torch.cuda.empty_cache()
    (OUT / "manifest.json").write_text(json.dumps({
        "fold": "F3", "selection_role": "diagnostic_only",
        "candidates": candidates,
        "config_source": str(CONFIG_PATH.relative_to(ROOT)),
        "results_file": "f3_candidate_metrics_private.json",
    }, indent=2) + "\n", encoding="utf-8")
    (OUT / "f3_candidate_metrics_private.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    run()
