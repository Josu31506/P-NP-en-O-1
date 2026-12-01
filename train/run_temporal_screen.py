"""Run the fixed F1/F2 temporal-window ablation; all artifacts stay private."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from train.models.temporal_cnn import TemporalCNN
from train.utils.data import DATA_DIR, VARS, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "temporal_windows"
BASELINE = ROOT / "train" / "outputs" / "advanced_terrain_comparison"
WINDOWS = (3, 1, 6, 12, 24)
EXPERIMENT_ID = {3: "T01", 1: "T02", 6: "T03", 12: "T04", 24: "T05"}


def score_rows():
    train, _ = load_data()
    rows = []
    for fold, split in make_folds(train, ["F1", "F2"]):
        for hours in WINDOWS:
            started = time.perf_counter()
            model = TemporalCNN(width=64, epochs=40, batch_size=32, lr=0.002,
                                weight_decay=0.0001, val_frac=0, seed=0,
                                device="cuda", terrain_set="terrain_geometry",
                                window_hours=hours, use_availability_mask=True)
            torch.cuda.reset_peak_memory_stats()
            fit_start = time.perf_counter()
            model.fit(split)
            fit_seconds = time.perf_counter() - fit_start
            infer_start = time.perf_counter()
            prediction = model.predict(split)
            torch.cuda.synchronize()
            predict_seconds = time.perf_counter() - infer_start
            params = sum(int(p.numel()) for p in model.net_.parameters())
            score = evaluate(prediction, split.Y_eval, split.times_eval, model.clim_, hours=range(0,24,3))
            model_id = EXPERIMENT_ID[hours]
            pred_path = OUT / "predictions" / f"{model_id}_{fold}_seed0.npz"
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pred_path, prediction=prediction.astype(np.float32),
                                truth=split.Y_eval.astype(np.float32), times=split.times_eval.astype(str))
            row = {"model_id": model_id, "window_hours": hours, "fold": fold, "seed": 0,
                   "score_3h": score["score"], "fit_seconds": fit_seconds,
                   "predict_seconds": predict_seconds, "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                   "parameter_count": params, "prediction_path": str(pred_path.relative_to(ROOT)),
                   "config": json.dumps(model.config, sort_keys=True)}
            row.update({f"rmse_3h_{v}": score["rmse"][v] for v in VARS})
            rows.append(row)
            print(json.dumps(row, separators=(",", ":")), flush=True)
            del model, prediction
            torch.cuda.empty_cache()
    # Historical CNNTerrain baseline predictions; score without refitting.
    for fold in ("F1", "F2"):
        z = np.load(BASELINE / f"M1_geometry_40_{fold}_seed0_predictions.npz")
        # Check the cached evaluation is precisely aligned with the current fold.
        expected = next(s for n, s in make_folds(train, [fold]) if n == fold)
        if not np.array_equal(z["times"].astype(str), expected.times_eval.astype(str)):
            raise ValueError(f"historical M1 {fold} timestamps do not match current fold")
        clim_train = train.Y[expected.train_indices]
        from train.utils.data import climatology
        clim = climatology(clim_train, expected.times_train)
        score = evaluate(z["prediction"], z["truth"], z["times"], clim, hours=range(0,24,3))
        rows.append({"model_id": "T00", "window_hours": 3, "fold": fold, "seed": 0,
                     "score_3h": score["score"], "fit_seconds": np.nan, "predict_seconds": np.nan,
                     "peak_vram_bytes": np.nan, "parameter_count": np.nan,
                     "prediction_path": str((BASELINE / f"M1_geometry_40_{fold}_seed0_predictions.npz").relative_to(ROOT)),
                     "config": "historical CNNTerrain width64/epochs40/batch32/lr0.002/wd0.0001/terrain_geometry/seed0"} |
                    {f"rmse_3h_{v}": score["rmse"][v] for v in VARS})
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "temporal_window_results.csv", index=False)


def main():
    global WINDOWS
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", nargs="+", type=int, default=list(WINDOWS))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("this screen requires the configured CUDA GPU")
    if any(x not in WINDOWS for x in args.windows):
        raise ValueError(f"window values must be from {WINDOWS}")
    WINDOWS = tuple(args.windows)
    score_rows()


if __name__ == "__main__":
    main()
