"""Optuna HPO and temporal finalist evaluation for CNNTerrain.

Examples (from repository root):
  python -m train.run_hpo --mode search --trials 50
  python -m train.run_hpo --mode search --trials 2 --folds F1 --study-name smoke
  python -m train.run_hpo --mode finalists --study-name cnn-terrain-geometry

All generated files default to ignored train/outputs/cnn_terrain_hpo/.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import torch

try:
    import optuna
except ImportError as exc:  # pragma: no cover - exercised in clean Kaggle environments
    raise SystemExit(
        "Optuna no está instalado. Instala optuna>=4,<5 en el entorno permitido, "
        "o proporciona un wheelhouse local permitido por la competencia."
    ) from exc

from train.models.cnn import CNN
from train.models.cnn_terrain import CNNTerrain, clear_terrain_cache, prepare_terrain_cache
from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate

LOG = logging.getLogger("terrain_hpo")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "train" / "outputs" / "cnn_terrain_hpo"
TERRAIN_SET = "terrain_geometry"
WIDTH_CHOICES = (32, 48, 64, 96, 128)
BATCH_CHOICES = (16, 32, 64)
EPOCH_CHOICES = (20, 21, *range(30, 121, 10))
LR_RANGE = (1e-4, 5e-3)
WEIGHT_DECAY_RANGE = (1e-6, 1e-2)

REFERENCE_21 = {"epochs": 21, "width": 64,
                "batch_size": 32, "lr": 0.002, "weight_decay": 0.0001}
REFERENCE_40 = {**REFERENCE_21, "epochs": 40}


def suggest_config(trial: optuna.Trial) -> dict:
    return {
        "terrain_set": TERRAIN_SET,
        "epochs": trial.suggest_categorical("epochs", list(EPOCH_CHOICES)),
        "width": trial.suggest_categorical("width", list(WIDTH_CHOICES)),
        "batch_size": trial.suggest_categorical("batch_size", list(BATCH_CHOICES)),
        "lr": trial.suggest_float("lr", *LR_RANGE, log=True),
        "weight_decay": trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
    }


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fold_metrics(model, split, device: str) -> tuple[dict, int | None]:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.fit(split)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    prediction = model.predict(split)
    predict_seconds = time.perf_counter() - started
    idx = split.eval_indices
    truth, times = split.Y[idx], split.times[idx]
    train_idx = split.train_indices
    clim = climatology(split.Y[train_idx], split.times[train_idx])
    full = evaluate(prediction, truth, times, clim)
    three_hour = evaluate(prediction, truth, times, clim, hours=range(0, 24, 3))
    result = {
        "score": full["score"], "score_3h": three_hour["score"],
        "rmse": full["rmse"], "bias": full["bias"], "ratio": full["ratio"],
        "rmse_3h": three_hour["rmse"], "bias_3h": three_hour["bias"],
        "ratio_3h": three_hour["ratio"],
        "best_epoch": getattr(model, "best_epoch_", None),
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "parameters": sum(p.numel() for p in model.net_.parameters()),
        "peak_vram_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }
    return result, len(idx)


def _make_objective(folds, device: str, train_seed: int):
    def objective(trial: optuna.Trial) -> float:
        config = suggest_config(trial)
        fold_results = {}
        model = None
        try:
            for fold_name, split in folds:
                model = CNNTerrain(
                    width=config["width"], epochs=config["epochs"],
                    batch_size=config["batch_size"], lr=config["lr"],
                    weight_decay=config["weight_decay"], val_frac=0.0,
                    seed=train_seed, device=device, terrain_set=TERRAIN_SET,
                )
                result, _ = _fold_metrics(model, split, device)
                fold_results[fold_name] = result
                LOG.info("trial=%d fold=%s score_3h=%.6f", trial.number, fold_name, result["score_3h"])
                del result, model
                _cleanup()
            value = float(np.mean([fold_results[name]["score_3h"] for name, _ in folds]))
            trial.set_user_attr("fold_metrics", fold_results)
            trial.set_user_attr("status", "complete")
            trial.set_user_attr("config", config)
            return value
        except BaseException as exc:
            if not _is_cuda_oom(exc):
                raise
            trial.set_user_attr("status", "cuda_oom")
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            trial.set_user_attr("config", config)
            LOG.exception("trial=%d falló por CUDA OOM; el estudio continúa", trial.number)
            del model
            _cleanup()
            return -1_000_000.0
    return objective


def _storage_uri(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    escaped = quote(path.resolve().as_posix(), safe="/:")
    return f"sqlite:///{escaped}"


def _enqueue_references(study: optuna.Study) -> None:
    study.enqueue_trial(REFERENCE_21, skip_if_exists=True, user_attrs={"reference": "geometry_21"})
    study.enqueue_trial(REFERENCE_40, skip_if_exists=True, user_attrs={"reference": "geometry_40"})


def _recover_interrupted_trials(study: optuna.Study) -> list[int]:
    """Mark abandoned RUNNING trials failed so a resumed study can replace them."""
    abandoned = [t.number for t in study.get_trials(deepcopy=False)
                 if t.state == optuna.trial.TrialState.RUNNING]
    for number in abandoned:
        study.tell(number, state=optuna.trial.TrialState.FAIL)
    return abandoned


def _study_frame(study: optuna.Study) -> pd.DataFrame:
    rows = []
    for trial in study.trials:
        row = {"number": trial.number, "state": trial.state.name, "value": trial.value,
               "status": trial.user_attrs.get("status", trial.state.name.lower()),
               "error": trial.user_attrs.get("error", "")}
        for key in ("terrain_set", "epochs", "width", "batch_size", "lr", "weight_decay"):
            row[key] = trial.user_attrs.get("config", {}).get(key, trial.params.get(key))
        fold_metrics = trial.user_attrs.get("fold_metrics", {})
        for fold, metrics in fold_metrics.items():
            row[f"score_3h_{fold}"] = metrics.get("score_3h")
        rows.append(row)
    return pd.DataFrame(rows)


def _export_importance(study: optuna.Study, out: Path) -> None:
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and t.value > -1000]
    if len(complete) < 2:
        data = {"status": "unavailable", "reason": "Se requieren al menos dos trials completos no OOM."}
    else:
        try:
            evaluator = optuna.importance.PedAnovaImportanceEvaluator()
            importance = optuna.importance.get_param_importances(study, evaluator=evaluator)
            data = {"status": "estimated", "method": "PED-ANOVA", "values": importance}
        except (ValueError, RuntimeError, AttributeError) as exc:
            data = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
    (out / "hyperparameter_importance.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _export_history_plot(study: optuna.Study, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trials = [t for t in study.trials if t.value is not None]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    if trials:
        x = [t.number for t in trials]
        y = [t.value for t in trials]
        ax.scatter(x, y, s=24, alpha=.75, label="trial objective")
        best = np.maximum.accumulate(y)
        ax.plot(x, best, color="darkorange", label="best so far")
    ax.set(title="Terrain Geometry HPO history", xlabel="Trial", ylabel="Mean F1/F2 score_3h")
    ax.grid(alpha=.25); ax.legend(loc="best")
    fig.savefig(out / "optimization_history.png", dpi=140)
    plt.close(fig)


def run_search(args) -> optuna.Study:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda pero torch.cuda.is_available() es False")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    train, _ = load_data()
    folds = make_folds(train, args.folds)
    prepare_terrain_cache(train, (TERRAIN_SET,))
    study = optuna.create_study(
        study_name=args.study_name, storage=_storage_uri(args.storage),
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.search_seed),
        load_if_exists=True,
    )
    _enqueue_references(study)
    interrupted = _recover_interrupted_trials(study)
    finished_count = sum(t.state != optuna.trial.TrialState.WAITING and t.number not in interrupted
                         for t in study.trials)
    remaining = max(0, args.trials - finished_count)
    LOG.info("study=%s existing=%d target=%d new_trials=%d folds=%s device=%s", study.study_name,
             len(study.trials), args.trials, remaining, args.folds, device)
    if remaining:
        study.optimize(_make_objective(folds, device, args.train_seed), n_trials=remaining,
                       gc_after_trial=True, show_progress_bar=True)
    _study_frame(study).to_csv(out / "hpo_trials.csv", index=False)
    _export_history_plot(study, out)
    _export_importance(study, out)
    valid = [t for t in study.trials if t.value is not None and t.value > -1000]
    if valid:
        best = study.best_trial
        config = {**best.params, "terrain_set": TERRAIN_SET,
                  "objective_mean_score_3h": best.value, "trial_number": best.number,
                  "search_folds": list(args.folds), "search_seed": args.search_seed,
                  "train_seed": args.train_seed, "val_frac": 0.0}
        (out / "best_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = {
        "study_name": study.study_name, "storage": str(args.storage),
        "target_trials": args.trials, "trials_recorded": len(study.trials),
        "recovered_interrupted_trials": interrupted,
        "completed_trials": len(valid), "oom_trials": sum(t.user_attrs.get("status") == "cuda_oom" for t in study.trials),
        "search_folds": list(args.folds), "objective": "maximize mean official score_3h on F1/F2",
        "terrain_set": TERRAIN_SET, "search_seed": args.search_seed, "train_seed": args.train_seed,
        "epoch_choices": list(EPOCH_CHOICES), "width_choices": WIDTH_CHOICES,
        "batch_size_choices": BATCH_CHOICES, "lr_log_range": LR_RANGE,
        "weight_decay_log_range": WEIGHT_DECAY_RANGE,
        "reference_trials_enqueued": [REFERENCE_21, REFERENCE_40],
        "best_value": max((t.value for t in valid), default=None),
    }
    (out / "search_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    clear_terrain_cache(); _cleanup()
    return study


def _flatten_result(candidate: str, seed: int, fold: str, result: dict) -> dict:
    row = {"candidate": candidate, "seed": seed, "fold": fold,
           "score": result["score"], "score_3h": result["score_3h"],
           "parameters": result["parameters"], "best_epoch": result["best_epoch"],
           "fit_seconds": result["fit_seconds"], "predict_seconds": result["predict_seconds"],
           "peak_vram_bytes": result["peak_vram_bytes"]}
    for metric in ("rmse", "bias", "ratio", "rmse_3h", "bias_3h", "ratio_3h"):
        for variable, value in result[metric].items():
            row[f"{metric}_{variable}"] = value
    return row


def run_finalists(args) -> None:
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    storage = _storage_uri(args.storage)
    study = optuna.load_study(study_name=args.study_name, storage=storage)
    complete = [t for t in study.trials if t.value is not None and t.value > -1000]
    if not complete:
        raise RuntimeError("El estudio no tiene trials exitosos para evaluar.")
    ranked = sorted(complete, key=lambda t: (-float(t.value), t.number))[:args.top_k]
    frozen = [{"rank": i + 1, "trial_number": t.number, "objective_mean_score_3h": t.value,
               "params": {**t.params, "terrain_set": TERRAIN_SET}}
              for i, t in enumerate(ranked)]
    ranking_path = out / "finalist_ranking.json"
    ranking_path.write_text(json.dumps({"ranking_source": "F1/F2 only; frozen before F3/F4 evaluation",
                                        "finalists": frozen}, indent=2), encoding="utf-8")

    train, _ = load_data()
    fold_names = ["F3"] + (["F4"] if args.include_f4 else [])
    folds = dict(make_folds(train, fold_names))
    prepare_terrain_cache(train, (TERRAIN_SET,))
    rows = []
    candidate_configs = [(f"trial_{item['trial_number']}", item["params"]) for item in frozen]
    candidate_configs.extend([
        ("CNN_original_40", {"width": 64, "epochs": 40, "batch_size": 32,
                              "lr": .002, "weight_decay": .0001}),
        ("Geometry_reference_40", dict(REFERENCE_40)),
    ])
    for fold_name, split in folds.items():
        for candidate, config in candidate_configs:
            for seed in args.finalist_seeds:
                common = dict(width=int(config["width"]), epochs=int(config["epochs"]),
                              batch_size=int(config["batch_size"]), lr=float(config["lr"]),
                              weight_decay=float(config["weight_decay"]), val_frac=0.0,
                              seed=int(seed), device=device)
                if candidate == "CNN_original_40":
                    model = CNN(**common)
                else:
                    model = CNNTerrain(**common, terrain_set=TERRAIN_SET)
                try:
                    result, _ = _fold_metrics(model, split, device)
                    rows.append(_flatten_result(candidate, int(seed), fold_name, result))
                    LOG.info("finalist=%s seed=%d fold=%s score_3h=%.6f", candidate, seed,
                             fold_name, result["score_3h"])
                    del result, model
                except BaseException as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    rows.append({"candidate": candidate, "seed": seed, "fold": fold_name,
                                 "status": "cuda_oom", "error": f"{type(exc).__name__}: {exc}"})
                    del model
                finally:
                    _cleanup()
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "finalist_metrics.csv", index=False)
    numeric = [c for c in frame.columns if c.startswith(("score", "rmse_", "bias_", "ratio_", "fit_seconds", "peak_vram"))]
    valid = frame.dropna(subset=["score_3h"]) if "score_3h" in frame else pd.DataFrame()
    if len(valid):
        grouped = valid.groupby(["candidate", "fold"])[numeric].agg(["mean", "std"])
        grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
        grouped.reset_index().to_csv(out / "finalist_summary_by_seed.csv", index=False)
    summary = {
        "ranking_frozen_before_f3": True, "f3_used_for_final_selection": False,
        "f4_role": "diagnostic only; overlaps the later part of F3",
        "selection_rule": "best F1/F2 search objective; do not select using F3/F4",
        "ranking_file": str(ranking_path), "finalist_count": len(frozen),
        "finalist_seeds": list(args.finalist_seeds), "evaluated_folds": fold_names,
        "controlled_references": ["CNN_original_40", "Geometry_reference_40"],
        "rows": len(frame), "successful_rows": int(valid.shape[0]),
    }
    (out / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    clear_terrain_cache(); _cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("search", "finalists"), default="search")
    parser.add_argument("--trials", type=int, default=50, help="target total trial count, including enqueued references")
    parser.add_argument("--study-name", default="cnn-terrain-geometry")
    parser.add_argument("--storage", type=Path, default=DEFAULT_OUT / "hpo_study.sqlite3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", nargs="+", choices=("F1", "F2"), default=("F1", "F2"))
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--finalist-seeds", type=int, nargs="+", default=(0, 1, 2))
    parser.add_argument("--include-f4", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.mode == "search":
        run_search(args)
    else:
        run_finalists(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
