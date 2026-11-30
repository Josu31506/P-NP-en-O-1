"""Runs isolated CNN/CNNTerrain validation and stores results under ignored outputs/."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from train.models.cnn import CNN
from train.models.cnn_terrain import CNNTerrain
from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "cnn_terrain"


def run_model(name, model, fold, device):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.fit(fold)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    pred = model.predict(fold)
    predict_seconds = time.perf_counter() - started
    truth = fold.Y[fold.eval_indices]
    times = fold.times[fold.eval_indices]
    clim = climatology(fold.Y[fold.train_indices], fold.times[fold.train_indices])
    metrics = {
        "model": name,
        "score_official": evaluate(pred, truth, times, clim),
        "score_3h": evaluate(pred, truth, times, clim, hours=range(0, 24, 3)),
        "best_epoch": getattr(model, "best_epoch_", None),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "parameters": sum(p.numel() for p in model.net_.parameters()),
        "peak_vram_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }
    history = getattr(model, "training_history_", None)
    if history is not None:
        metrics["training_history"] = history
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "compare"), required=True)
    parser.add_argument("--terrain-set", default="terrain_morphology")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero torch.cuda.is_available() es False")
    epochs = args.epochs or (2 if args.mode == "smoke" else 25)
    train, _ = load_data()
    fold = dict(make_folds(train, ["F4"]))["F4"]
    models = []
    if args.mode == "compare":
        models.append(("B00", CNN(width=64, epochs=epochs, batch_size=32, lr=.002,
                                  weight_decay=.0001, val_frac=.15, seed=0, device=device)))
    models.append(("T02", CNNTerrain(width=64, epochs=epochs, batch_size=32, lr=.002,
                                      weight_decay=.0001, val_frac=.15, seed=0, device=device,
                                      terrain_set=args.terrain_set)))
    OUT.mkdir(parents=True, exist_ok=True)
    results = {
        "protocol": "F4 diagnostic only; overlaps F3. CNN historical internal-statistics-before-split behavior retained.",
        "mode": args.mode,
        "terrain_set": args.terrain_set,
        "config": {"width": 64, "epochs": epochs, "batch_size": 32, "lr": .002,
                   "weight_decay": .0001, "val_frac": .15, "seed": 0, "device": device},
        "n_train": len(fold.train_indices), "n_validation": len(fold.eval_indices),
        "results": {},
    }
    for name, model in models:
        result = run_model(name, model, fold, device)
        results["results"][name] = result
        (OUT / f"{args.mode}_{name.lower()}_metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        print(name, json.dumps({k: v for k, v in result.items() if k != "training_history"}, indent=2))
    target = OUT / f"{args.mode}_F4_metrics.json"
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved private metrics to {target}")


if __name__ == "__main__":
    main()
