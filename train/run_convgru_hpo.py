"""Resumable, private F1/F2 Optuna search for the ConvGRU terrain model."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch

from train.models.convgru_terrain import ConvGRUTerrain
from train.utils.data import VARS, climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get("PHASE7_OUTPUT_DIR", ROOT / "train" / "outputs" / "phase_7"))
PREDICTIONS = OUTPUT / "hpo_predictions"
STUDY_NAME = "convgru_f1_f2_tpe_v1"
CONTROL = {
    "window_hours": 3, "width": 64, "epochs": 40, "batch_size": 32,
    "lr": 0.002, "weight_decay": 0.0001, "recurrent_layers": 1,
    "dropout": 0.0, "terrain_set": "terrain_geometry",
}


def _suggest(trial: optuna.Trial) -> dict:
    return {
        "window_hours": trial.suggest_categorical("window_hours", [3, 6, 12]),
        "width": trial.suggest_categorical("width", [32, 64, 96, 128]),
        "epochs": trial.suggest_int("epochs", 20, 100),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "recurrent_layers": trial.suggest_categorical("recurrent_layers", [1, 2, 3]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.25),
        "terrain_set": trial.suggest_categorical(
            "terrain_set", ["terrain_basic", "terrain_geometry", "terrain_morphology"]
        ),
    }


def _control_prediction(fold: str, split) -> tuple[np.ndarray, dict]:
    """Load the existing seed-0 ST01 fold output instead of retraining it."""
    default = ROOT / "train" / "outputs" / "spatiotemporal" / "predictions"
    prediction_root = Path(os.environ.get("TERRAIN_ST01_PREDICTION_DIR", default))
    path = prediction_root / f"ConvGRU_{fold}_seed0.npz"
    if not path.is_file():
        raise FileNotFoundError(f"saved ST01 control prediction is missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"prediction", "truth", "times"}
        if not required.issubset(archive.files):
            raise ValueError(f"ST01 control artifact is incomplete: {path.name}")
        prediction = np.asarray(archive["prediction"], dtype=np.float32)
        truth = np.asarray(archive["truth"], dtype=np.float32)
        times = archive["times"].astype(str)
    expected_truth = split.Y[split.eval_indices].astype(np.float32, copy=False)
    expected_times = split.times[split.eval_indices].astype(str)
    if prediction.shape != expected_truth.shape or not np.array_equal(truth, expected_truth):
        raise ValueError(f"ST01 control truth or shape does not match {fold}")
    if not np.array_equal(times, expected_times) or not np.isfinite(prediction).all():
        raise ValueError(f"ST01 control timestamps or values are invalid for {fold}")
    stats_default = prediction_root.parent / "spatiotemporal_results.csv"
    stats_path = Path(os.environ.get("TERRAIN_ST01_METRICS_PATH", stats_default))
    stats = pd.read_csv(stats_path)
    row = stats[(stats.model == "ConvGRU") & (stats.fold == fold) & (stats.seed == 0)]
    if len(row) != 1:
        raise ValueError(f"saved ST01 run statistics are missing or ambiguous for {fold}")
    return prediction, row.iloc[0].to_dict()


def _evaluate_control(trial: optuna.Trial, folds: dict[str, object]) -> float:
    fold_metrics = {}
    scores = []
    for fold in ("F1", "F2"):
        split = folds[fold]
        prediction, saved = _control_prediction(fold, split)
        truth = split.Y[split.eval_indices]
        times = split.times[split.eval_indices]
        metric = evaluate(prediction, truth, times,
                          climatology(split.Y[split.train_indices], split.times[split.train_indices]),
                          hours=range(0, 24, 3))
        fold_metrics[fold] = {
            "score_3h": float(metric["score"]), "rmse_3h": metric["rmse"],
            "fit_seconds_reused": float(saved["fit_seconds"]),
            "parameter_count": int(saved["parameter_count"]),
            "peak_vram_bytes_reused": int(saved["peak_vram_bytes"]),
        }
        scores.append(float(metric["score"]))
    trial.set_user_attr("fold_metrics", fold_metrics)
    trial.set_user_attr("configuration", CONTROL)
    trial.set_user_attr("fit_seconds_total_reused", sum(v["fit_seconds_reused"] for v in fold_metrics.values()))
    trial.set_user_attr("parameter_count", fold_metrics["F1"]["parameter_count"])
    trial.set_user_attr("peak_vram_bytes", max(v["peak_vram_bytes_reused"] for v in fold_metrics.values()))
    trial.set_user_attr("reused_existing_st01_control", True)
    return float(np.mean(scores))


def _objective(trial: optuna.Trial, folds: dict[str, object]) -> float:
    if trial.user_attrs.get("use_saved_st01_control"):
        # Enqueued baseline parameters are materialized by Optuna before this check.
        return _evaluate_control(trial, folds)
    params = _suggest(trial)
    fold_metrics = {}
    scores, elapsed_total, parameter_count, peak_vram = [], 0.0, None, 0
    for fold in ("F1", "F2"):
        split = folds[fold]
        config = {
            **params, "seed": 0, "device": "cuda", "val_frac": 0.0,
            "use_availability_mask": True,
        }
        model = ConvGRUTerrain(**config)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            model.fit(split)
            fit_seconds = time.perf_counter() - started
            prediction = model.predict(split).astype(np.float32, copy=False)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError as exc:
            trial.set_user_attr("failure_reason", f"CUDA out of memory on {fold}: {exc}")
            del model
            torch.cuda.empty_cache()
            raise
        elapsed_total += fit_seconds
        peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated()))
        parameter_count = sum(parameter.numel() for parameter in model.net_.parameters())
        truth = split.Y[split.eval_indices]
        times = split.times[split.eval_indices]
        metric = evaluate(prediction, truth, times,
                          climatology(split.Y[split.train_indices], split.times[split.train_indices]),
                          hours=range(0, 24, 3))
        if prediction.shape != truth.shape or not np.isfinite(prediction).all():
            raise ValueError(f"invalid non-finite prediction or shape for {fold}")
        fold_metrics[fold] = {
            "score_3h": float(metric["score"]),
            "rmse_3h": {key: float(value) for key, value in metric["rmse"].items()},
            "fit_seconds": float(fit_seconds), "parameter_count": int(parameter_count),
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        }
        PREDICTIONS.mkdir(parents=True, exist_ok=True)
        prediction_path = PREDICTIONS / f"trial_{trial.number:03d}_{fold}_seed0.npz"
        np.savez_compressed(prediction_path, prediction=prediction, truth=truth.astype(np.float32),
                            times=times.astype(str), config_json=np.asarray(json.dumps(config, sort_keys=True)))
        fold_metrics[fold]["prediction_file"] = prediction_path.name
        scores.append(float(metric["score"]))
        print(f"[trial {trial.number}] {fold} done score_3h={metric['score']:.6f} "
              f"fit_s={fit_seconds:.1f} vram_mib={torch.cuda.max_memory_allocated()/2**20:.1f}", flush=True)
        del model, prediction
        torch.cuda.empty_cache()
    trial.set_user_attr("fold_metrics", fold_metrics)
    trial.set_user_attr("fit_seconds_total", float(elapsed_total))
    trial.set_user_attr("parameter_count", int(parameter_count or 0))
    trial.set_user_attr("peak_vram_bytes", int(peak_vram))
    trial.set_user_attr("prediction_files", [fold_metrics[f]["prediction_file"] for f in ("F1", "F2")])
    trial.set_user_attr("reused_existing_st01_control", False)
    return float(np.mean(scores))


def _export(study: optuna.Study, output: Path) -> None:
    rows = []
    for trial in study.trials:
        row = {"trial": trial.number, "state": trial.state.name, "score_f1_f2": trial.value,
               "parameters": json.dumps(trial.params or trial.user_attrs.get("configuration", {}), sort_keys=True),
               "fit_seconds": trial.user_attrs.get("fit_seconds_total",
                                                    trial.user_attrs.get("fit_seconds_total_reused")),
               "parameter_count": trial.user_attrs.get("parameter_count"),
               "peak_vram_bytes": trial.user_attrs.get("peak_vram_bytes"),
               "fold_metrics": json.dumps(trial.user_attrs.get("fold_metrics", {}), sort_keys=True),
               "reused_st01_control": trial.user_attrs.get("reused_existing_st01_control", False),
               "failure_reason": trial.user_attrs.get("failure_reason")}
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "convgru_hpo_trials_private.csv", index=False)
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    metadata = {
        "study_name": study.study_name, "completed_trials": len(complete),
        "total_trials": len(study.trials), "selection_folds": ["F1", "F2"],
        "diagnostic_fold": "F3_after_selection_only", "metric": "mean score_3h on F1/F2",
        "baseline_control_reused": True, "search_space": {
            "window_hours": [3, 6, 12], "width": [32, 64, 96, 128], "epochs": [20, 100],
            "batch_size": [16, 32, 64], "lr": [1e-4, 3e-3], "weight_decay": [1e-6, 1e-2],
            "recurrent_layers": [1, 2, 3], "dropout": [0.0, 0.25],
            "terrain_set": ["terrain_basic", "terrain_geometry", "terrain_morphology"],
        },
        "budget_seconds": 3600, "device": torch.cuda.get_device_name(0),
    }
    (output / "convgru_hpo_manifest_private.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run(total_trials: int = 20, timeout_seconds: int = 3600, seed: int = 703):
    if not torch.cuda.is_available():
        raise RuntimeError("ConvGRU HPO requires the existing CUDA environment")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    database = OUTPUT / "convgru_hpo.sqlite3"
    storage = f"sqlite:///{database.as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    study = optuna.create_study(study_name=STUDY_NAME, storage=storage, sampler=sampler,
                                direction="maximize", load_if_exists=True)
    has_control = any(t.user_attrs.get("use_saved_st01_control") for t in study.trials)
    if not has_control:
        study.enqueue_trial(CONTROL, user_attrs={"use_saved_st01_control": True})
    train, _ = load_data()
    folds = dict(make_folds(train, ["F1", "F2"]))
    current = sum(t.state in {optuna.trial.TrialState.COMPLETE,
                              optuna.trial.TrialState.PRUNED,
                              optuna.trial.TrialState.FAIL} for t in study.trials)
    remaining = max(0, int(total_trials) - current)
    print(f"[device] {torch.cuda.get_device_name(0)}; study={STUDY_NAME}; "
          f"existing={current}; remaining={remaining}; timeout_s={timeout_seconds}", flush=True)
    study.optimize(lambda trial: _objective(trial, folds), n_trials=remaining,
                   timeout=max(1, int(timeout_seconds)),
                   catch=(torch.cuda.OutOfMemoryError,), gc_after_trial=True,
                   show_progress_bar=False)
    _export(study, OUTPUT)
    print(f"[complete] trials={len(study.trials)} complete={sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)} "
          f"best={study.best_value if study.best_trial else None}", flush=True)
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20, help="target total study trials")
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=703)
    args = parser.parse_args()
    run(args.trials, args.timeout_seconds, args.seed)


if __name__ == "__main__":
    main()
