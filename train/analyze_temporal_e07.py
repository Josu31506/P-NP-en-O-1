"""Fit private per-variable regularized ensemble weights for temporal candidates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from train.analyze_temporal_blends import (
    ENSEMBLE, MULTISEED, OUT, SPATIO, TEMPORAL_WINDOWS, _m2m3_path, _read,
)
from train.utils.data import hour_of_day, load_data, make_folds

BASE_VARIANTS = ("E05", "S05", "S06")
TEMPORALS = ("T01", "ST01")
MODEL_IDS = ("M1", "M2", "M3", "M4")
ALPHAS = (0.0, 0.001, 0.01, 0.05)


def _member_predictions(base: str, fold: str):
    seed_map = {
        "E05": {model: () for model in MODEL_IDS},
        "S05": {"M1": (1, 2), "M2": (1, 2), "M3": (), "M4": ()},
        "S06": {model: (1, 2) for model in MODEL_IDS},
    }[base]
    if fold == "F3":
        seed_map = {**seed_map, "M3": (), "M4": ()}
    members, truth, times = [], None, None
    for model in MODEL_IDS:
        paths = [_m2m3_path(model, fold)] + [MULTISEED / f"{model}_{fold}_seed{seed}_predictions.npz"
                                             for seed in seed_map[model]]
        bundles = [_read(path) for path in paths]
        if any(not np.array_equal(bundle[1], bundles[0][1]) or
               not np.array_equal(bundle[2], bundles[0][2]) for bundle in bundles[1:]):
            raise ValueError(f"seed truth/timestamp mismatch in {base}/{model}/{fold}")
        members.append(np.mean(np.stack([item[0] for item in bundles]).astype(np.float64), axis=0).astype(np.float32))
        if truth is None:
            truth, times = bundles[0][1], bundles[0][2]
        elif not np.array_equal(truth, bundles[0][1]) or not np.array_equal(times, bundles[0][2]):
            raise ValueError(f"model alignment mismatch in {base}/{fold}")
    return members, truth, times


def _temporal(model_id: str, fold: str):
    members, truth, times = [], None, None
    for seed in (0, 1, 2):
        if model_id == "T01":
            path = TEMPORAL_WINDOWS / f"T01_{fold}_seed{seed}.npz"
        elif seed == 0:
            path = SPATIO / f"ConvGRU_{fold}_seed0.npz"
            if not path.is_file():
                path = SPATIO / f"ST01_{fold}_seed0.npz"
        else:
            path = SPATIO / f"ST01_{fold}_seed{seed}.npz"
        prediction, current_truth, current_times = _read(path)
        if truth is None:
            truth, times = current_truth, current_times
        elif not np.array_equal(truth, current_truth) or not np.array_equal(times, current_times):
            raise ValueError(f"temporal seed alignment mismatch for {model_id}/{fold}")
        members.append(prediction)
    return np.mean(np.stack(members).astype(np.float64), axis=0).astype(np.float32), truth, times


def _moments(predictions: list[np.ndarray], truth: np.ndarray, times: np.ndarray,
             clim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    use = np.isin(hour_of_day(times), list(range(0, 24, 3)))
    if not use.any():
        raise ValueError("fold lacks official evaluation hours")
    matrix = np.empty((4, len(predictions), len(predictions)), dtype=np.float64)
    clim_mse = np.empty(4, dtype=np.float64)
    for variable in range(4):
        errors = np.stack([p[use, ..., variable] - truth[use, ..., variable] for p in predictions])
        flat = errors.reshape(len(predictions), -1)
        matrix[variable] = flat @ flat.T / flat.shape[1]
        clim_error = clim[hour_of_day(times[use]), ..., variable] - truth[use, ..., variable]
        clim_mse[variable] = np.mean(clim_error ** 2)
    return matrix, clim_mse


def _score(weights: np.ndarray, moments: np.ndarray, clim_mse: np.ndarray) -> float:
    ratios = [np.sqrt(max(0.0, float(weights[v] @ moments[v] @ weights[v])) / clim_mse[v])
              for v in range(4)]
    return float(1.0 - np.mean(ratios))


def _fit(moments: dict[str, np.ndarray], clim: dict[str, np.ndarray],
         alpha: float, folds: tuple[str, ...]) -> np.ndarray:
    n_models = moments[folds[0]].shape[-1]
    uniform = np.full(n_models, 1.0 / n_models)
    rows = []
    for variable in range(4):
        def objective(weights):
            candidate = np.broadcast_to(uniform, (4, n_models)).copy()
            candidate[variable] = weights
            score = np.mean([_score(candidate, moments[fold], clim[fold]) for fold in folds])
            return -float(score) + alpha * float(np.sum((weights - uniform) ** 2))
        optimum = minimize(objective, uniform.copy(), method="SLSQP", bounds=[(0.0, 1.0)] * n_models,
                           constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},),
                           options={"ftol": 1e-13, "maxiter": 1000})
        if not optimum.success:
            raise RuntimeError(f"regularized E07 failed for variable {variable}, alpha {alpha}: {optimum.message}")
        weights = np.clip(optimum.x, 0.0, 1.0)
        weights /= weights.sum()
        rows.append(weights)
    return np.stack(rows)


def run():
    train, _ = load_data()
    splits = dict(make_folds(train, ["F1", "F2", "F3"]))
    fold_data = {}
    for fold, split in splits.items():
        from train.utils.data import climatology
        clim = climatology(split.Y_train, split.times_train)
        fold_data[fold] = (split, clim)
    predictions = {}
    moments, clim_mse = {}, {}
    for base in BASE_VARIANTS:
        for temporal in TEMPORALS:
            key = f"{base}+{temporal}"
            predictions[key] = {}
            for fold in ("F1", "F2", "F3"):
                base_members, truth, times = _member_predictions(base, fold)
                temporal_pred, temporal_truth, temporal_times = _temporal(temporal, fold)
                if not np.array_equal(truth, temporal_truth) or not np.array_equal(times, temporal_times):
                    raise ValueError(f"blend alignment mismatch for {key}/{fold}")
                members = [*base_members, temporal_pred]
                predictions[key][fold] = (members, truth, times)
                _, clim = fold_data[fold]
                moments[key, fold], clim_mse[key, fold] = _moments(members, truth, times, clim)

    result_rows, private_weights = [], {}
    for key, folds in predictions.items():
        fit_moments = {fold: moments[key, fold] for fold in ("F1", "F2")}
        fit_clim = {fold: clim_mse[key, fold] for fold in ("F1", "F2")}
        for alpha in ALPHAS:
            weights = _fit(fit_moments, fit_clim, alpha, ("F1", "F2"))
            private_weights[f"{key}:alpha={alpha:g}"] = weights.tolist()
            for fold in ("F1", "F2", "F3"):
                score = _score(weights, moments[key, fold], clim_mse[key, fold])
                result_rows.append({"candidate": key, "alpha": alpha, "fold": fold,
                                    "selection": "f3_diagnostic" if fold == "F3" else "fit_fold",
                                    "score_3h": score})
        for source, target in (("F1", "F2"), ("F2", "F1")):
            weights = _fit({source: moments[key, source]}, {source: clim_mse[key, source]},
                           0.01, (source,))
            private_weights[f"{key}:transfer_{source}_to_{target}"] = weights.tolist()
            score = _score(weights, moments[key, target], clim_mse[key, target])
            result_rows.append({"candidate": key, "alpha": 0.01, "fold": target,
                                "selection": f"transfer_{source}_to_{target}", "score_3h": score})

    out = OUT / "temporal_e07"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows).to_csv(out / "e07_results.csv", index=False)
    # Coefficients are intentionally local and ignored by Git.
    (out / "e07_weights_private.json").write_text(json.dumps(private_weights, indent=2, sort_keys=True) + "\n",
                                                      encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "members": ["M1", "M2", "M3", "M4", "temporal"],
        "objective": "exact E07 mean official score with alpha * squared distance to uniform simplex weights",
        "regularization": list(ALPHAS), "fit_folds": ["F1", "F2"],
        "f3_role": "diagnostic only", "private_weights_file": "e07_weights_private.json",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return pd.DataFrame(result_rows)


if __name__ == "__main__":
    frame = run()
    print(f"Wrote private temporal E07 analysis with {len(frame)} evaluation rows")
