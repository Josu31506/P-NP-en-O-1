"""Evaluate the five F1/F2 ConvGRU HPO finalists with three seeds and F3 diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch

from train.models.convgru_terrain import ConvGRUTerrain
from train.run_convgru_hpo import CONTROL, OUTPUT, STUDY_NAME
from train.utils.data import VARS, climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = OUTPUT / "finalists"


def _array_hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _dataset_hashes() -> dict[str, str]:
    paths = {name: ROOT / "data" / name
             for name in ("train.npz", "test.npz", "static.npz", "sample_submission.csv")}
    result = {}
    for name, path in paths.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[name] = digest.hexdigest()
    return result


def _saved_prediction(fold: str, seed: int, split):
    directory = ROOT / "train" / "outputs" / "spatiotemporal" / "predictions"
    candidates = ([directory / f"ConvGRU_{fold}_seed0.npz"] if seed == 0 else [])
    candidates += [directory / f"ST01_{fold}_seed{seed}.npz"]
    for path in candidates:
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as archive:
            if not {"prediction", "truth", "times"}.issubset(archive.files):
                continue
            prediction = np.asarray(archive["prediction"], dtype=np.float32)
            truth = np.asarray(archive["truth"], dtype=np.float32)
            times = archive["times"].astype(str)
        expected_truth = split.Y[split.eval_indices]
        expected_times = split.times[split.eval_indices].astype(str)
        if np.array_equal(truth, expected_truth) and np.array_equal(times, expected_times):
            return prediction, {"cache_path": str(path.relative_to(ROOT)), "fit_seconds": 0.0,
                                "parameter_count": None, "peak_vram_bytes": None}
    return None


def _hpo_seed0(trial, fold: str, split, config: dict):
    record = trial.user_attrs.get("fold_metrics", {}).get(fold, {})
    filename = record.get("prediction_file")
    if not filename:
        return None
    path = OUTPUT / "hpo_predictions" / filename
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        prediction = np.asarray(archive["prediction"], dtype=np.float32)
        truth = np.asarray(archive["truth"], dtype=np.float32)
        times = archive["times"].astype(str)
        saved_config = json.loads(str(archive["config_json"].item()))
    if any(saved_config.get(name) != value for name, value in config.items()):
        raise ValueError(f"HPO seed-0 config mismatch for trial {trial.number}/{fold}")
    if int(saved_config.get("seed", -1)) != 0 or saved_config.get("device") != "cuda":
        raise ValueError(f"HPO seed-0 runtime identity mismatch for trial {trial.number}/{fold}")
    if not np.array_equal(truth, split.Y[split.eval_indices]) or not np.array_equal(times, split.times[split.eval_indices]):
        raise ValueError(f"HPO seed-0 prediction truth/timestamps mismatch: trial {trial.number}/{fold}")
    return prediction, {"cache_path": str(path.relative_to(ROOT)),
                        "fit_seconds": record.get("fit_seconds"),
                        "parameter_count": record.get("parameter_count"),
                        "peak_vram_bytes": record.get("peak_vram_bytes")}


def _fit_prediction(config: dict, fold: str, seed: int, split):
    model_config = {**config, "seed": int(seed), "device": "cuda", "val_frac": 0.0,
                    "use_availability_mask": True}
    model = ConvGRUTerrain(**model_config)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.fit(split)
    fit_seconds = time.perf_counter() - started
    prediction = model.predict(split).astype(np.float32, copy=False)
    torch.cuda.synchronize()
    info = {"cache_path": None, "fit_seconds": float(fit_seconds),
            "parameter_count": int(sum(parameter.numel() for parameter in model.net_.parameters())),
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated())}
    del model
    torch.cuda.empty_cache()
    return prediction, info


def _get_prediction(trial, config, fold, seed, split):
    # Reuse original ST01 artifacts for the control and cached seed-0 trial predictions.
    if config == CONTROL:
        cached = _saved_prediction(fold, seed, split)
        if cached is not None:
            return cached
    if seed == 0:
        cached = _hpo_seed0(trial, fold, split, config)
        if cached is not None:
            return cached
    return _fit_prediction(config, fold, seed, split)


def _score_fold(predictions: list[np.ndarray], split) -> tuple[float, dict]:
    mean_prediction = np.mean(np.stack(predictions).astype(np.float64), axis=0).astype(np.float32)
    indices = split.eval_indices
    metrics = evaluate(mean_prediction, split.Y[indices], split.times[indices],
                       climatology(split.Y[split.train_indices], split.times[split.train_indices]),
                       hours=range(0, 24, 3))
    return float(metrics["score"]), {"rmse_3h": metrics["rmse"], "mean_prediction": mean_prediction}


def _write_prediction(path: Path, prediction, truth, times, *, config, fold, seed, dataset_hashes):
    manifest = {"schema_version": 1, "model_id": "ConvGRU_HPO", "fold": fold,
                "seed": int(seed), "config": config, "shape": list(prediction.shape),
                "dtype": str(prediction.dtype), "variable_order": list(VARS),
                "timestamp_count": int(len(times)),
                "timestamp_sha256": hashlib.sha256("\n".join(times.astype(str)).encode("utf-8")).hexdigest(),
                "dataset_sha256": dataset_hashes, "prediction_sha256": _array_hash(prediction)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, prediction=prediction, truth=truth.astype(np.float32), times=times.astype(str),
                        variables=np.asarray(VARS), manifest_json=np.asarray(json.dumps(manifest, sort_keys=True)))


def run(finalists: int = 5, f3_top_k: int = 3) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("ConvGRU finalist evaluation requires CUDA")
    storage = f"sqlite:///{(OUTPUT / 'convgru_hpo.sqlite3').as_posix()}"
    study = optuna.load_study(study_name=STUDY_NAME, storage=storage)
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    ranked = sorted(complete, key=lambda trial: float(trial.value), reverse=True)[:finalists]
    if not ranked:
        raise RuntimeError("No completed HPO trials are available")
    train, _ = load_data()
    folds = dict(make_folds(train, ["F1", "F2", "F3"]))
    hashes = _dataset_hashes()
    results = []
    for rank, trial in enumerate(ranked, 1):
        config = CONTROL if trial.user_attrs.get("reused_existing_st01_control") else dict(trial.params)
        record = {"rank_hpo": rank, "trial": trial.number, "single_seed_hpo_score_f1_f2": float(trial.value),
                  "config": config, "folds": {}}
        selected_for_f3 = rank <= f3_top_k
        for fold in ("F1", "F2", *(('F3',) if selected_for_f3 else ())):
            split = folds[fold]
            seed_predictions, seed_rows = [], []
            for seed in (0, 1, 2):
                prediction, info = _get_prediction(trial, config, fold, seed, split)
                if prediction.shape != split.Y[split.eval_indices].shape or not np.isfinite(prediction).all():
                    raise ValueError(f"invalid final prediction for {fold}/seed{seed}/trial{trial.number}")
                seed_predictions.append(prediction)
                truth, times = split.Y[split.eval_indices], split.times[split.eval_indices]
                pred_path = OUT / f"trial_{trial.number:03d}_{fold}_seed{seed}_predictions.npz"
                _write_prediction(pred_path, prediction, truth, times, config=config, fold=fold,
                                  seed=seed, dataset_hashes=hashes)
                seed_rows.append({"seed": seed, **{key: value for key, value in info.items() if key != "cache_path"},
                                  "reused_prediction": info.get("cache_path")})
            fold_score, output = _score_fold(seed_predictions, split)
            _write_prediction(OUT / f"trial_{trial.number:03d}_{fold}_mean_predictions.npz",
                              output["mean_prediction"], split.Y[split.eval_indices],
                              split.times[split.eval_indices], config=config, fold=fold,
                              seed=999, dataset_hashes=hashes)
            record["folds"][fold] = {"score_3seed": fold_score, "rmse_3h": output["rmse_3h"],
                                      "seed_runs": seed_rows,
                                      "role": "diagnostic_only" if fold == "F3" else "selection"}
        record["f1_f2_mean_3seed"] = float(np.mean([record["folds"][f]["score_3seed"] for f in ("F1", "F2")]))
        results.append(record)
        print(f"[finalist {rank}/{len(ranked)}] trial={trial.number} seed3_F1F2={record['f1_f2_mean_3seed']:.6f} "
              f"F3={record['folds'].get('F3', {}).get('score_3seed')}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "convgru_finalists_private.json").write_text(
        json.dumps({"selection_folds": ["F1", "F2"], "f3_role": "post_selection_diagnostic_only",
                    "finalists": results}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (OUTPUT / "convgru_finalists_private.csv").write_text(
        pd.DataFrame([{key: value for key, value in row.items() if key != "folds"} for row in results])
        .to_csv(index=False), encoding="utf-8"
    )
    return {"finalists": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalists", type=int, default=5)
    parser.add_argument("--f3-top-k", type=int, default=3)
    args = parser.parse_args()
    run(args.finalists, args.f3_top_k)


if __name__ == "__main__":
    main()
