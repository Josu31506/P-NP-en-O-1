"""Evaluate H01/H02 heads against cached M2 on the same F1/F2 folds."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.models.cnn_terrain import CNNTerrain, prepare_terrain_cache
from train.utils.data import VARS, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "phase_6_1" / "terrain_heads"
M2 = ROOT / "train" / "outputs" / "advanced_terrain_comparison"
CONFIG_PATH = ROOT / "train" / "outputs" / "cnn_terrain_hpo_50" / "best_config.json"


def run() -> pd.DataFrame:
    if not torch.cuda.is_available():
        raise RuntimeError("head ablation requires CUDA")
    train, _ = load_data()
    base = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = {key: base[key] for key in
              ("epochs", "width", "batch_size", "lr", "weight_decay", "terrain_set")}
    config.update(seed=0, device="cuda", val_frac=0.0)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for head_id in ("H01", "H02"):
        for fold, split in make_folds(train, ["F1", "F2"]):
            prepare_terrain_cache(split, (config["terrain_set"],))
            model = CNNTerrain(**config, head_id=head_id)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model.fit(split)
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            prediction = model.predict(split).astype(np.float32, copy=False)
            torch.cuda.synchronize()
            predict_seconds = time.perf_counter() - started
            score = evaluate(prediction, split.Y_eval, split.times_eval, model.clim_, hours=range(0, 24, 3))
            path = OUT / f"{head_id}_{fold}_seed0.npz"
            np.savez_compressed(path, prediction=prediction, truth=split.Y_eval.astype(np.float32),
                                times=split.times_eval.astype(str),
                                config_json=np.asarray(json.dumps({**config, "head_id": head_id}, sort_keys=True)))
            row = {"model": head_id, "fold": fold, "score_3h": float(score["score"]),
                   "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                   "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                   "parameter_count": sum(p.numel() for p in model.net_.parameters()),
                   "prediction_path": str(path.relative_to(ROOT))}
            row.update({f"rmse_3h_{key}": float(value) for key, value in score["rmse"].items()})
            rows.append(row)
            print(json.dumps(row, separators=(",", ":")), flush=True)
            del model, prediction
            torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "head_results.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "heads": ["H01_shared_pair_heads", "H02_two_specialized_decoders"],
        "baseline": "H00 original decoder, cached M2 HPO trial 26",
        "config": config, "folds": ["F1", "F2"], "seed": 0,
        "h03_gate": "not run unless H01/H02 are promising",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return frame


if __name__ == "__main__":
    run()
