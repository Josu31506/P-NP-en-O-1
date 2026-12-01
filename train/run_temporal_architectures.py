"""Compare ConvLSTM and Conv3D with the existing 3-hour TemporalCNN protocol."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.models.temporal_architectures import Conv3DTerrain, ConvLSTMTerrain
from train.utils.data import VARS, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "phase_6_1" / "temporal_architectures"
CONFIG = {"width": 64, "epochs": 40, "batch_size": 32, "lr": 0.002,
          "weight_decay": 0.0001, "val_frac": 0.0, "seed": 0,
          "device": "cuda", "terrain_set": "terrain_geometry",
          "window_hours": 3, "use_availability_mask": True}


def run() -> pd.DataFrame:
    if not torch.cuda.is_available():
        raise RuntimeError("temporal architecture comparison requires CUDA")
    train, _ = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_name, model_cls in (("ConvLSTM", ConvLSTMTerrain), ("Conv3D", Conv3DTerrain)):
        for fold, split in make_folds(train, ["F1", "F2"]):
            model = model_cls(**CONFIG)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model.fit(split)
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            prediction = model.predict(split).astype(np.float32, copy=False)
            torch.cuda.synchronize()
            predict_seconds = time.perf_counter() - started
            score = evaluate(prediction, split.Y_eval, split.times_eval, model.clim_, hours=range(0, 24, 3))
            path = OUT / f"{model_name}_{fold}_seed0.npz"
            np.savez_compressed(path, prediction=prediction,
                                truth=split.Y_eval.astype(np.float32),
                                times=split.times_eval.astype(str),
                                config_json=np.asarray(json.dumps(CONFIG, sort_keys=True)))
            row = {"model": model_name, "fold": fold, "seed": 0,
                   "score_3h": float(score["score"]), "fit_seconds": fit_seconds,
                   "predict_seconds": predict_seconds,
                   "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                   "parameter_count": sum(p.numel() for p in model.net_.parameters()),
                   "prediction_path": str(path.relative_to(ROOT))}
            row.update({f"rmse_3h_{key}": float(value) for key, value in score["rmse"].items()})
            rows.append(row)
            print(json.dumps(row, separators=(",", ":")), flush=True)
            del model, prediction
            torch.cuda.empty_cache()
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "comparison.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "models": ["ConvLSTM", "Conv3D"], "folds": ["F1", "F2"],
        "seed": 0, "config": CONFIG, "comparison": "T01 TemporalCNN width64/epochs40/batch32, same 3-hour window and loss",
        "f3_used_for_selection": False,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    run()
