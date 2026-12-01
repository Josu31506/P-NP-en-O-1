"""Run the frozen T06 temporal-CNN versus M2 comparison on private outputs."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.models.temporal_cnn import TemporalCNN
from train.utils.data import load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "train" / "outputs" / "phase_6_1"
M2_DIR = ROOT / "train" / "outputs" / "advanced_terrain_comparison"
CONFIG_PATH = ROOT / "train" / "outputs" / "cnn_terrain_hpo_50" / "best_config.json"


def run() -> pd.DataFrame:
    if not torch.cuda.is_available():
        raise RuntimeError("T06 comparison requires the configured CUDA GPU")
    config_doc = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = {key: config_doc[key] for key in
              ("width", "epochs", "batch_size", "lr", "weight_decay", "terrain_set")}
    config.update(seed=0, device="cuda", val_frac=0.0, window_hours=3,
                  use_availability_mask=True)
    if config != {
        "width": 128, "epochs": 100, "batch_size": 64,
        "lr": 0.0003049543880269472, "weight_decay": 0.0014291961380649045,
        "terrain_set": "terrain_geometry", "seed": 0, "device": "cuda",
        "val_frac": 0.0, "window_hours": 3, "use_availability_mask": True,
    }:
        raise ValueError(f"unexpected T06 configuration: {config}")
    baseline_records = pd.read_csv(ROOT / "train" / "outputs" / "advanced_terrain_comparison" /
                                   "architecture_comparison.csv")

    train, _ = load_data()
    rows = []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for fold, split in make_folds(train, ["F1", "F2"]):
        baseline_rows = baseline_records[(baseline_records.model.astype(str).str.contains("M2_optuna_trial26")) &
                                         (baseline_records.fold == fold) & (baseline_records.seed == 0)]
        if len(baseline_rows) != 1:
            raise ValueError(f"expected one verified M2 trial 26 record for {fold}")
        baseline_config = json.loads(baseline_rows.iloc[0].config_json)
        for key in ("width", "epochs", "batch_size", "lr", "weight_decay", "terrain_set", "seed"):
            expected = 0 if key == "seed" else config[key]
            if baseline_config.get(key) != expected:
                raise ValueError(f"M2 {fold} baseline config mismatch for {key}")
        baseline_path = M2_DIR / f"M2_optuna_trial26_{fold}_seed0_predictions.npz"
        with np.load(baseline_path, allow_pickle=False) as archive:
            m2_pred = archive["prediction"].copy()
            m2_truth = archive["truth"].copy()
            m2_times = archive["times"].astype(str)
        if (not np.array_equal(m2_times, split.times_eval.astype(str)) or
                not np.array_equal(m2_truth, split.Y_eval)):
            raise ValueError(f"M2 {fold} cache does not match the current fold")

        model = TemporalCNN(**config)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model.fit(split)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        t06_pred = model.predict(split).astype(np.float32, copy=False)
        torch.cuda.synchronize()
        predict_seconds = time.perf_counter() - started
        if t06_pred.shape != m2_pred.shape or not np.isfinite(t06_pred).all():
            raise ValueError(f"invalid T06 predictions for {fold}: {t06_pred.shape}")

        for model_id, prediction in (("M2", m2_pred), ("T06", t06_pred)):
            score = evaluate(prediction, split.Y_eval, split.times_eval,
                             model.clim_, hours=range(0, 24, 3))
            rows.append({
                "model_id": model_id, "fold": fold, "score_3h": float(score["score"]),
                **{f"rmse_3h_{name}": float(value) for name, value in score["rmse"].items()},
                "fit_seconds": fit_seconds if model_id == "T06" else None,
                "predict_seconds": predict_seconds if model_id == "T06" else None,
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if model_id == "T06" else None,
                "config": json.dumps(config, sort_keys=True) if model_id == "T06" else
                          "verified cached M2 trial 26, same fold and seed 0",
            })
        out = OUTPUT / f"T06_{fold}_seed0_predictions.npz"
        np.savez_compressed(out, prediction=t06_pred, truth=split.Y_eval.astype(np.float32),
                            times=split.times_eval.astype(str), config_json=np.asarray(json.dumps(config, sort_keys=True)))
        print(json.dumps(rows[-2:], separators=(",", ":")), flush=True)
        del model, t06_pred
        torch.cuda.empty_cache()

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "t06_m2_comparison.csv", index=False)
    (OUTPUT / "t06_manifest.json").write_text(json.dumps({
        "folds": ["F1", "F2"], "seed": 0, "device": torch.cuda.get_device_name(0),
        "T06_config": config, "baseline": "M2 HPO trial 26, cached predictions verified against fold timestamps and truth",
        "selection_note": "F1/F2 were used during HPO and are not independent holdouts",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    run()
