"""Run L01-L03 against the already-completed L00 T06 run on F1/F2."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.models.temporal_cnn import TemporalCNN
from train.utils.data import VARS, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "phase_6_1" / "loss_ablation"
BASE = ROOT / "train" / "outputs" / "phase_6_1"
CONFIG_PATH = ROOT / "train" / "outputs" / "cnn_terrain_hpo_50" / "best_config.json"


def run() -> pd.DataFrame:
    if not torch.cuda.is_available():
        raise RuntimeError("loss ablation requires CUDA")
    train, _ = load_data()
    base = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = {key: base[key] for key in
              ("width", "epochs", "batch_size", "lr", "weight_decay", "terrain_set")}
    config.update(seed=0, device="cuda", val_frac=0.0, window_hours=3,
                  use_availability_mask=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    splits = dict(make_folds(train, ["F1", "F2"]))
    # L00 is the T06 run already completed under the same config.
    baseline = pd.read_csv(BASE / "t06_m2_comparison.csv")
    for fold, split in splits.items():
        row = baseline[(baseline.model_id == "T06") & (baseline.fold == fold)].iloc[0].to_dict()
        row.update(loss_id="L00", gradient_norms_RHTUV=None,
                   training_loss_start=None, training_loss_end=None,
                   training_loss_finite=True, note="reused completed T06 prediction")
        rows.append(row)
    for loss_id in ("L01", "L02", "L03"):
        for fold, split in splits.items():
            model = TemporalCNN(**config, loss_id=loss_id)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model.fit(split)
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            prediction = model.predict(split).astype(np.float32, copy=False)
            torch.cuda.synchronize()
            predict_seconds = time.perf_counter() - started
            score = evaluate(prediction, split.Y_eval, split.times_eval, model.clim_, hours=range(0, 24, 3))
            history = model.training_history_
            losses = np.asarray([item["loss"] for item in history], dtype=np.float64)
            gradient_norms = np.mean(np.asarray(
                [item["output_gradient_norms_RHTUV"] for item in history], dtype=np.float64
            ), axis=0)
            if not np.isfinite(losses).all() or not np.isfinite(gradient_norms).all():
                raise ValueError(f"non-finite optimization diagnostics for {loss_id}/{fold}")
            path = OUT / f"{loss_id}_{fold}_seed0.npz"
            np.savez_compressed(path, prediction=prediction, truth=split.Y_eval.astype(np.float32),
                                times=split.times_eval.astype(str),
                                config_json=np.asarray(json.dumps({**config, "loss_id": loss_id}, sort_keys=True)))
            row = {"model_id": loss_id, "fold": fold, "score_3h": float(score["score"]),
                   **{f"rmse_3h_{name}": float(value) for name, value in score["rmse"].items()},
                   "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                   "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                   "gradient_norms_RHTUV": json.dumps(gradient_norms.tolist()),
                   "training_loss_start": float(losses[0]), "training_loss_end": float(losses[-1]),
                   "training_loss_finite": True, "prediction_path": str(path.relative_to(ROOT))}
            rows.append(row)
            print(json.dumps(row, separators=(",", ":")), flush=True)
            del model, prediction
            torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "loss_results.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "losses": {"L00": "original normalized anomaly MSE",
                   "L01": "physical squared error divided by training-fold climatology RMSE squared",
                   "L02": "mean of per-variable minibatch normalized RMSE",
                   "L03": "equal mixture of L00 and L02"},
        "scale_policy": "all climatology scales are computed from the current fold's training partition with 1e-6 floor",
        "gradient_diagnostic": "per-target output gradient norm, averaged across minibatches and epochs; not full parameter-gradient attribution",
        "folds": ["F1", "F2"], "seed": 0, "config": config,
        "evaluation_metric": "unchanged score_3h",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return frame


if __name__ == "__main__":
    run()
