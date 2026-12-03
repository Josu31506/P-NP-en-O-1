"""Probe block bagging and CNN regularization on the held-out F3 month."""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from train.models.cnn_specialists import CNNSpecialists
from train.utils.common import HISTORY_DIR
from train.utils.data import Split, load_data, make_folds
from train.utils.metrics import climatology, evaluate

ROOT = Path(__file__).resolve().parents[3]
SEED_RUNS = (
    "cnn_specialists/2026-12-01/23.56.19",
    "cnn_specialists/2026-12-02/00.08.33",
    "cnn_specialists/2026-12-02/00.20.25",
)
HOURS_3H = tuple(range(0, 24, 3))
REGULARIZATION_VARIANTS = {
    "input_noise": {"input_noise_std": 0.05},
    "dropout": {"dropout": 0.1},
    "mixup": {"mixup_alpha": 0.2},
    "weight_decay": {"weight_decay": 1e-3},
}


def _score(prediction: np.ndarray, split: Split, clim: np.ndarray) -> dict:
    target = split.Y[split.eval_indices]
    times = split.times[split.eval_indices]
    return {
        "all_hours": evaluate(prediction, target, times, clim),
        "hours_3h": evaluate(prediction, target, times, clim, hours=HOURS_3H),
    }


def _load_seed_prediction(relative_path: str, fold: str = "F3") -> tuple[dict, np.ndarray]:
    run_dir = HISTORY_DIR / relative_path
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / fold / "metrics.json").read_text(encoding="utf-8"))
    prediction = np.load(run_dir / fold / "pred.npy")
    if not np.isfinite(prediction).all():
        raise ValueError(f"non-finite prediction in {run_dir / fold / 'pred.npy'}")
    return {"config": config, "metrics": metrics}, prediction


def _training_config(run: dict) -> dict:
    config = dict(run["config"]["config"])
    config["val_frac"] = 0.0
    config["epochs_per_var"] = run["metrics"]["refit"]["epochs_per_var"]
    return config


def _block_bootstrap_indices(
    times: np.ndarray,
    train_indices: np.ndarray,
    rng: np.random.Generator,
    block_days: int = 7,
) -> np.ndarray:
    ordered = np.asarray(train_indices, dtype=np.int64)
    ordered = ordered[np.argsort(times[ordered])]
    datetimes = pd.to_datetime(times[ordered], format="%Y%m%d%H").to_numpy()
    breaks = np.flatnonzero(
        np.diff(datetimes).astype("timedelta64[h]").astype(np.int64) != 1
    ) + 1
    segments = np.split(ordered, breaks)
    block_hours = block_days * 24
    blocks = [
        segment[start:start + block_hours]
        for segment in segments
        for start in range(0, len(segment), block_hours)
    ]
    if len(blocks) < 2:
        raise ValueError("block bootstrap requires at least two temporal blocks")

    sampled = [blocks[-1]]
    n_samples = sum(len(block) for block in sampled)
    while n_samples < len(ordered):
        block = blocks[int(rng.integers(len(blocks)))]
        sampled.append(block)
        n_samples += len(block)
    return np.concatenate(sampled)[:len(ordered)]


def _fit_and_score(
    config: dict,
    split: Split,
    clim: np.ndarray,
    train_indices: np.ndarray | None = None,
) -> tuple[dict, np.ndarray]:
    fit_split = split
    if train_indices is not None:
        fit_split = Split(
            X=split.X,
            times=split.times,
            static=split.static,
            Y=split.Y,
            train_idx=train_indices,
            eval_idx=split.eval_idx,
        )
    model = CNNSpecialists(**config)
    started = time.perf_counter()
    model.fit(fit_split)
    elapsed = time.perf_counter() - started
    prediction = model.predict(split)
    result = _score(prediction, split, clim)
    result["fit_time_s"] = round(elapsed, 2)
    result["epochs_per_var"] = config["epochs_per_var"]
    result["config"] = config
    return result, prediction


def _error_correlation(predictions: list[np.ndarray], target: np.ndarray) -> dict:
    errors = [prediction - target for prediction in predictions]
    result = {}
    for channel, name in enumerate(("RH", "T", "U", "V")):
        flattened = [error[..., channel].ravel() for error in errors]
        correlations = [
            float(np.corrcoef(flattened[i], flattened[j])[0, 1])
            for i in range(len(flattened))
            for j in range(i + 1, len(flattened))
        ]
        result[name] = float(np.mean(correlations))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "bagging", "regularization"),
        default="all",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="JSON output path; defaults to a timestamped experiment result",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s %(message)s",
        datefmt="%H:%M:%S",
    )
    output = Path(args.out) if args.out else (
        ROOT / "train/experiments/cnn_robustness/results"
        / datetime.now().strftime("%Y%m%d_%H%M%S") / "f3_ablation.json"
    )
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    def persist() -> None:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    train, _ = load_data()
    folds = dict(make_folds(train, ["F3"]))
    split = folds["F3"]
    clim = climatology(split.Y[split.train_indices], split.times[split.train_indices])
    target = split.Y[split.eval_indices]

    seed_runs = [_load_seed_prediction(path) for path in SEED_RUNS]
    reference_config = dict(seed_runs[0][0]["config"]["config"])
    reference_model = seed_runs[0][0]["config"]["model"]
    reference_config.pop("seed", None)
    for run, _ in seed_runs[1:]:
        candidate_config = dict(run["config"]["config"])
        candidate_config.pop("seed", None)
        if run["config"]["model"] != reference_model or candidate_config != reference_config:
            raise ValueError("reference seed runs do not share the same model configuration")
    reference_predictions = [prediction for _, prediction in seed_runs]
    for prediction in reference_predictions:
        if prediction.shape != target.shape:
            raise ValueError(
                f"reference prediction shape {prediction.shape} != target {target.shape}"
            )
    reference_ensemble = np.mean(reference_predictions, axis=0).astype(np.float32)

    result = {
        "protocol": "F3 heldout; fixed refit epochs from existing seed-specific selectors",
        "fold": "F3",
        "block_days": 7,
        "reference_seed_runs": list(SEED_RUNS),
        "reference_seed_ensemble": _score(reference_ensemble, split, clim),
        "reference_seed_error_correlation": _error_correlation(reference_predictions, target),
        "bagging": None,
        "regularization": None,
    }
    persist()

    if args.mode in ("all", "bagging"):
        bagging_runs = []
        bagging_predictions = []
        for run, _ in seed_runs:
            config = _training_config(run)
            rng = np.random.default_rng(20261202 + int(config["seed"]))
            sampled_indices = _block_bootstrap_indices(
                split.times, split.train_indices, rng
            )
            member_result, prediction = _fit_and_score(
                config, split, clim, sampled_indices
            )
            member_result["seed"] = config["seed"]
            member_result["unique_train_hours"] = int(np.unique(sampled_indices).size)
            bagging_runs.append(member_result)
            bagging_predictions.append(prediction)
        bagged_ensemble = np.mean(bagging_predictions, axis=0).astype(np.float32)
        result["bagging"] = {
            "members": bagging_runs,
            "ensemble": _score(bagged_ensemble, split, clim),
            "mean_pairwise_error_correlation": _error_correlation(
                bagging_predictions, target
            ),
        }
        persist()

    if args.mode in ("all", "regularization"):
        baseline_run, _ = seed_runs[0]
        baseline_config = _training_config(baseline_run)
        variants = {}
        for name, overrides in REGULARIZATION_VARIANTS.items():
            config = dict(baseline_config)
            config.update(overrides)
            variant_result, _ = _fit_and_score(config, split, clim)
            variants[name] = variant_result
        result["regularization"] = {
            "baseline_seed_run": SEED_RUNS[0],
            "baseline_seed_prediction": _score(
                reference_predictions[0], split, clim
            ),
            "variants": variants,
        }
        persist()

    print(f"results: {output}")
    print(json.dumps({
        "reference_seed_ensemble_3h": result["reference_seed_ensemble"]["hours_3h"]["score"],
        "bagging_ensemble_3h": (
            result["bagging"]["ensemble"]["hours_3h"]["score"]
            if result["bagging"] else None
        ),
        "regularization_3h": {
            name: value["hours_3h"]["score"]
            for name, value in (result["regularization"] or {}).get("variants", {}).items()
        },
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
