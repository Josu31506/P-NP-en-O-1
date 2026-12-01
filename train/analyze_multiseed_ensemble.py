"""Evaluate seed averaging and frozen E05 weights on matching chronological folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.multiseed_ensemble import (
    MODEL_IDS, VARIABLES, average_seeds, combine_architectures,
    existing_prediction_path, load_prediction, load_weights, prediction_filename,
)
from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "train" / "outputs" / "multiseed_ensemble"


def _prediction(root: Path, model_id: str, fold: str, seed: int) -> tuple[dict, str]:
    try:
        path = existing_prediction_path(root, model_id, fold, seed)
    except FileNotFoundError:
        path = OUTPUT / "predictions" / prediction_filename(model_id, fold, seed)
    return load_prediction(path, fold=fold), path.as_posix()


def analyze(output_dir: Path = OUTPUT, folds: tuple[str, ...] = ("F1", "F2"),
            seeds: tuple[int, ...] = (0, 1, 2)) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, _ = load_data()
    fold_map = dict(make_folds(train, list(folds)))
    weights = load_weights(ROOT / "train" / "outputs" / "terrain_ensemble" / "frozen_ensemble_configs.json")
    score_rows: list[dict] = []
    diversity_rows: list[dict] = []
    for fold, split in fold_map.items():
        bundles: dict[str, dict[int, dict]] = {}
        paths: dict[str, dict[int, str]] = {}
        for model_id in MODEL_IDS:
            bundles[model_id], paths[model_id] = {}, {}
            for seed in seeds:
                try:
                    bundle, path = _prediction(ROOT / "train" / "outputs", model_id, fold, seed)
                except FileNotFoundError:
                    if model_id in {"M1", "M2"} or seed == 0:
                        raise
                    continue
                bundles[model_id][seed], paths[model_id][seed] = bundle, path
        if not set(seeds).issubset(bundles["M1"]) or not set(seeds).issubset(bundles["M2"]):
            raise FileNotFoundError("M1/M2 predictions for every requested seed are required")
        reference = bundles["M1"][seeds[0]]
        expected_shape = reference["prediction"].shape
        for model_id in MODEL_IDS:
            for seed, bundle in bundles[model_id].items():
                if bundle["prediction"].shape != expected_shape:
                    raise ValueError(f"shape mismatch for {model_id}/{fold}/seed{seed}")
                if not np.array_equal(bundle["times"], reference["times"]):
                    raise ValueError(f"timestamp mismatch for {model_id}/{fold}/seed{seed}")
                if not np.array_equal(bundle["truth"], reference["truth"]):
                    raise ValueError(f"truth mismatch for {model_id}/{fold}/seed{seed}")
        model_seeds = {mid: sorted(bundles[mid]) for mid in MODEL_IDS}
        means = [average_seeds([bundles[mid][s]["prediction"] for s in model_seeds[mid]]) for mid in MODEL_IDS]
        truth, times = reference["truth"], reference["times"]
        eval_idx = split.eval_indices
        if not np.array_equal(times, split.times[eval_idx]) or not np.array_equal(truth, split.Y[eval_idx]):
            raise ValueError(f"cached truth/timestamps do not match current {fold} data split")
        clim = climatology(split.Y[split.train_indices], split.times[split.train_indices])

        for model_id in MODEL_IDS:
            for seed, bundle in bundles[model_id].items():
                metric = evaluate(bundle["prediction"], truth, times, clim, hours=range(0, 24, 3))
                row = {"experiment": f"I_{model_id}_seed{seed}", "fold": fold,
                       "score_3h": float(metric["score"]),
                       "seed_counts_by_model": json.dumps({model_id: 1}, sort_keys=True)}
                row.update({f"rmse_3h_{v}": float(metric["rmse"][v]) for v in VARIABLES})
                score_rows.append(row)

        candidates: dict[str, np.ndarray] = {"S00_E05_seed0": combine_architectures(
            [bundles[mid][0]["prediction"] for mid in MODEL_IDS], weights)}
        candidate_seed_counts: dict[str, dict[str, int]] = {
            "S00_E05_seed0": {mid: 1 for mid in MODEL_IDS}}
        for i, mid in enumerate(MODEL_IDS):
            experiment = f"S0{i+1}_{mid}_seed_mean" if len(model_seeds[mid]) > 1 else f"S0{i+1}_{mid}_seed0"
            candidates[experiment] = means[i]
            candidate_seed_counts[experiment] = {mid: len(model_seeds[mid])}
        candidates["S05_E05_M1_M2_seed_mean"] = combine_architectures(
            [means[0], means[1], bundles["M3"][0]["prediction"], bundles["M4"][0]["prediction"]], weights)
        candidate_seed_counts["S05_E05_M1_M2_seed_mean"] = {"M1": len(model_seeds["M1"]), "M2": len(model_seeds["M2"]), "M3": 1, "M4": 1}
        if all(len(model_seeds[mid]) == len(seeds) for mid in MODEL_IDS):
            candidates["S06_E05_all_seed_mean"] = combine_architectures(means, weights)
            candidates["S07_uniform_all_seed_mean"] = combine_architectures(
                means, np.full((4, 4), 0.25, dtype=np.float64))
            candidate_seed_counts["S06_E05_all_seed_mean"] = {mid: len(model_seeds[mid]) for mid in MODEL_IDS}
            candidate_seed_counts["S07_uniform_all_seed_mean"] = {mid: len(model_seeds[mid]) for mid in MODEL_IDS}
        for name, prediction in candidates.items():
            metric = evaluate(prediction, truth, times, clim, hours=range(0, 24, 3))
            row = {"experiment": name, "fold": fold, "score_3h": float(metric["score"]),
                   "seed_counts_by_model": json.dumps(candidate_seed_counts[name], sort_keys=True)}
            row.update({f"rmse_3h_{v}": float(metric["rmse"][v]) for v in VARIABLES})
            score_rows.append(row)

        selected = np.asarray([int(str(t)[-2:]) % 3 == 0 for t in times], dtype=bool)
        for mi, model_id in enumerate(MODEL_IDS):
            errors = {seed: (bundles[model_id][seed]["prediction"][selected] - truth[selected]).reshape(-1, 4)
                      for seed in model_seeds[model_id]}
            for left_i, left in enumerate(model_seeds[model_id]):
                for right in model_seeds[model_id][left_i + 1:]:
                    for vi, variable in enumerate(VARIABLES):
                        corr = float(np.corrcoef(errors[left][:, vi], errors[right][:, vi])[0, 1])
                        diversity_rows.append({"fold": fold, "left_model": model_id, "left_seed": left,
                                               "right_model": model_id, "right_seed": right,
                                               "variable": variable, "error_correlation": corr})
        for i, left in enumerate(MODEL_IDS):
            for right in MODEL_IDS[i + 1:]:
                for vi, variable in enumerate(VARIABLES):
                    a = (means[i][selected, ..., vi] - truth[selected, ..., vi]).reshape(-1)
                    b = (means[MODEL_IDS.index(right)][selected, ..., vi] - truth[selected, ..., vi]).reshape(-1)
                    diversity_rows.append({"fold": fold, "left_model": left, "left_seed": "mean012",
                                           "right_model": right, "right_seed": "mean012",
                                           "variable": variable,
                                           "error_correlation": float(np.corrcoef(a, b)[0, 1])})
    score_frame, diversity_frame = pd.DataFrame(score_rows), pd.DataFrame(diversity_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    score_frame.to_csv(output_dir / "multiseed_ensemble_scores.csv", index=False)
    diversity_frame.to_csv(output_dir / "error_correlations.csv", index=False)
    return score_frame, diversity_frame


if __name__ == "__main__":
    scores, correlations = analyze()
    print(scores.to_string(index=False))
    print("\nError correlations:", correlations.groupby(["left_model", "right_model", "variable"])
          ["error_correlation"].mean().to_dict())
