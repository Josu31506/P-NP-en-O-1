"""Private E07 direct-score ensemble analysis on archived seed-0 predictions.

This runner never retrains models and never overwrites the E01-E06 artifacts.
All coefficients, diagnostics, and prediction-derived results stay in outputs/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from train.run_ensemble import DEFAULT_OUT, DEFAULT_HPO, MODEL_FILES, load_fold_bundle, _fold_climatology
from train.utils.data import load_data
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "terrain_ensemble_e07"
MODELS = tuple(MODEL_FILES)
VARIABLES = ("RH", "T", "U", "V")
FOLDS = ("F1", "F2")
REGULARIZATION = (0.0, 0.001, 0.01, 0.05)
UNIFORM = np.full(len(MODELS), 1 / len(MODELS), dtype=np.float64)


def validate_weights(weights: np.ndarray, *, n_models: int, tolerance: float = 1e-8) -> np.ndarray:
    """Validate shared (M,) or independent per-variable (4,M) simplex weights."""
    w = np.asarray(weights, dtype=np.float64)
    if w.shape not in {(n_models,), (4, n_models)}:
        raise ValueError(f"weight shape must be ({n_models},) or (4,{n_models}); got {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("weights must be finite")
    if np.any(w < -tolerance):
        raise ValueError("weights must be non-negative")
    sums = w.sum(axis=-1)
    if not np.allclose(sums, 1.0, rtol=0.0, atol=tolerance):
        raise ValueError("each weight vector must sum to one")
    return w


def build_error_moments(predictions: np.ndarray, truth: np.ndarray, times: np.ndarray,
                        clim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-fold/model error second moments S[v,m,n] and climatology MSE[v]."""
    if predictions.ndim != 5 or predictions.shape[2:] != truth.shape[1:]:
        raise ValueError("predictions must have shape (M,T,H,W,C) matching truth")
    if predictions.shape[0] != len(MODELS) or predictions.shape[-1] != 4:
        raise ValueError("expected four models and channels RH,T,U,V")
    hours = np.asarray([int(str(t)[-2:]) for t in times])
    use = np.isin(hours, np.arange(0, 24, 3))
    if not use.any():
        raise ValueError("fold has no official 3-hour evaluation times")
    moments = np.empty((4, len(MODELS), len(MODELS)), dtype=np.float64)
    clim_mse = np.empty(4, dtype=np.float64)
    for variable in range(4):
        # Boolean indexing should preserve the leading model axis; indexing the
        # channel after the time mask avoids NumPy's advanced-index axis reorder.
        selected = predictions[:, use][..., variable]
        e = (selected - truth[use, ..., variable]).reshape(len(MODELS), -1)
        moments[variable] = (e @ e.T) / e.shape[1]
        clim_error = clim[hours[use], ..., variable] - truth[use, ..., variable]
        clim_mse[variable] = np.mean(np.square(clim_error))
    return moments, clim_mse


def score_from_moments(weights: np.ndarray, moments: np.ndarray, clim_mse: np.ndarray) -> float:
    # SLSQP finite-difference probes can deviate slightly from equality
    # constraints; accepted final weights are revalidated at 1e-8.
    w = validate_weights(weights, n_models=moments.shape[-1], tolerance=1e-5)
    if w.ndim == 1:
        w = np.broadcast_to(w, (4, len(w)))
    rmse_ratio = [np.sqrt(max(0.0, float(w[v] @ moments[v] @ w[v])) / clim_mse[v])
                  for v in range(4)]
    return float(1.0 - np.mean(rmse_ratio))


def fit_per_variable(fold_moments: dict[str, np.ndarray], fold_clim: dict[str, np.ndarray],
                     *, alpha: float = 0.0, fit_folds: tuple[str, ...] = FOLDS) -> np.ndarray:
    """Optimize official mean score; alpha is a penalty toward uniform weights."""
    rows = []
    for variable in range(4):
        def objective(w: np.ndarray) -> float:
            candidate = np.zeros((4, len(MODELS)), dtype=np.float64)
            candidate[:] = UNIFORM
            candidate[variable] = w
            skill = np.mean([score_from_moments(candidate, fold_moments[f], fold_clim[f])
                             for f in fit_folds])
            # Scale-free regularization: penalty directly lowers the official score.
            return -float(skill) + alpha * float(np.sum((w - UNIFORM) ** 2))

        opt = minimize(objective, UNIFORM.copy(), method="SLSQP",
                       bounds=[(0.0, 1.0)] * len(MODELS),
                       constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1)},),
                       options={"ftol": 1e-13, "maxiter": 1000})
        if not opt.success:
            raise RuntimeError(f"E07 optimization failed for {VARIABLES[variable]} alpha={alpha}: {opt.message}")
        rows.append(validate_weights(opt.x / opt.x.sum(), n_models=len(MODELS)))
    return validate_weights(np.stack(rows), n_models=len(MODELS))


def _paths(fold: str, f3: bool = False) -> dict[str, Path]:
    if not f3:
        return {"M1_geometry40": DEFAULT_OUT / "../advanced_terrain_comparison" / MODEL_FILES["M1_geometry40"].format(fold=fold),
                "M2_geometry_hpo26": DEFAULT_OUT / "../advanced_terrain_comparison" / MODEL_FILES["M2_geometry_hpo26"].format(fold=fold),
                "M3_resnet_hpo11": DEFAULT_OUT / "model_predictions" / MODEL_FILES["M3_resnet_hpo11"].format(fold=fold),
                "M4_transformer_hpo17": DEFAULT_OUT / "model_predictions" / MODEL_FILES["M4_transformer_hpo17"].format(fold=fold)}
    return {"M1_geometry40": DEFAULT_OUT / "model_predictions/M1_geometry40_F3_seed0_predictions.npz",
            "M2_geometry_hpo26": DEFAULT_OUT / "model_predictions/M2_geometry_hpo26_F3_seed0_predictions.npz",
            "M3_resnet_hpo11": DEFAULT_HPO / "resnet/pred_trial11_F3_seed0.npz",
            "M4_transformer_hpo17": DEFAULT_HPO / "transformer/pred_trial17_F3_seed0.npz"}


def _load_fold(fold: str, train, *, f3: bool = False) -> dict:
    split, clim = _fold_climatology(train, fold)
    times, truth = split.times[split.eval_indices], split.Y[split.eval_indices]
    pred_list = []
    for name in MODELS:
        path = _paths(fold, f3=f3)[name]
        if not path.is_file():
            raise FileNotFoundError(f"Missing compatible archived prediction for {name}/{fold}: {path}")
        pred, _, _ = load_fold_bundle(path, times, truth)
        pred_list.append(pred)
    return {"times": times, "truth": truth, "clim": clim, "pred": np.stack(pred_list)}


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    train, _ = load_data()
    folds = {f: _load_fold(f, train) for f in FOLDS}
    moments, clim_mse = {}, {}
    for f, data in folds.items():
        moments[f], clim_mse[f] = build_error_moments(data["pred"], data["truth"], data["times"], data["clim"])

    # Recover the frozen E05 weights from the existing local private record.
    frozen = json.loads((DEFAULT_OUT / "frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    e05 = validate_weights(np.asarray(frozen["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"]), n_models=4)
    candidates: dict[str, np.ndarray] = {"E02_uniform": np.broadcast_to(UNIFORM, (4, 4)).copy(), "E05_frozen": e05}
    for alpha in REGULARIZATION:
        candidates[f"E07_alpha_{alpha:g}"] = fit_per_variable(moments, clim_mse, alpha=alpha)
    candidates["E07_fit_F1"] = fit_per_variable(moments, clim_mse, alpha=0.0, fit_folds=("F1",))
    candidates["E07_fit_F2"] = fit_per_variable(moments, clim_mse, alpha=0.0, fit_folds=("F2",))

    rows = []
    for name, weights in candidates.items():
        for fold, data in folds.items():
            if name == "E07_fit_F1" and fold == "F1":
                continue
            if name == "E07_fit_F2" and fold == "F2":
                continue
            scores = [score_from_moments(weights, moments[fold], clim_mse[fold])]
            rows.append({"experiment": name, "fold": fold, "score_3h": scores[0],
                         **{f"w_{VARIABLES[v]}_{MODELS[m]}": weights[v, m] for v in range(4) for m in range(4)}})
    # Individual and historical E01-E06 scores are computed/merged for the requested comparison.
    for fold, data in folds.items():
        for m, model in enumerate(MODELS):
            single = np.zeros((4, 4)); single[:, m] = 1
            rows.append({"experiment": f"individual_{model}", "fold": fold,
                         "score_3h": score_from_moments(single, moments[fold], clim_mse[fold])})
    pd.DataFrame(rows).to_csv(OUT / "e07_f1_f2_scores.csv", index=False)

    # Model-to-model residual correlation by variable (complementarity diagnostic).
    corr_rows = []
    for fold, data in folds.items():
        use = np.isin([int(str(t)[-2:]) for t in data["times"]], np.arange(0, 24, 3))
        for v, var in enumerate(VARIABLES):
            selected = data["pred"][:, use][..., v]
            err = (selected - data["truth"][use, ..., v]).reshape(4, -1)
            corr = np.corrcoef(err)
            for i in range(4):
                for j in range(i, 4):
                    corr_rows.append({"fold": fold, "variable": var, "model_a": MODELS[i],
                                      "model_b": MODELS[j], "error_correlation": corr[i, j]})
    pd.DataFrame(corr_rows).to_csv(OUT / "model_error_correlations_by_variable.csv", index=False)

    # Save sufficient statistics, never the individual prediction tensors.
    np.savez_compressed(OUT / "error_second_moments_private.npz",
                        **{f"{f}_moments": moments[f] for f in FOLDS},
                        **{f"{f}_climatology_mse": clim_mse[f] for f in FOLDS})
    (OUT / "frozen_e07_weights_private.json").write_text(
        json.dumps({"models": MODELS, "variables": VARIABLES,
                    "regularization_levels": REGULARIZATION,
                    "weights": {k: v.tolist() for k, v in candidates.items()},
                    "weight_constraint": "nonnegative; each variable row sums to one",
                    "selection": "F1/F2 mean official score_3h; F3 evaluation is diagnostic only"}, indent=2),
        encoding="utf-8")

    # Apply the unregularized jointly fitted E07 and frozen E05 to the diagnostic F3.
    f3 = _load_fold("F3", train, f3=True)
    f3_rows = []
    for name, weights in (("E02_uniform", candidates["E02_uniform"]),
                          ("E05_frozen", e05), ("E07_alpha_0", candidates["E07_alpha_0"])):
        pred = np.stack([np.einsum("m,mthw->thw", weights[v], f3["pred"][..., v]) for v in range(4)], axis=-1)
        met = evaluate(pred, f3["truth"], f3["times"], f3["clim"], hours=range(0, 24, 3))
        f3_rows.append({"experiment": name, "fold": "F3_diagnostic", "score_3h": met["score"],
                        **{f"rmse_3h_{k}": val for k, val in met["rmse"].items()}})
    for model_index, model_name in enumerate(MODELS):
        single = np.zeros((4, 4), dtype=np.float64)
        single[:, model_index] = 1.0
        pred = np.stack([np.einsum("m,mthw->thw", single[v], f3["pred"][..., v])
                         for v in range(4)], axis=-1)
        met = evaluate(pred, f3["truth"], f3["times"], f3["clim"], hours=range(0, 24, 3))
        f3_rows.append({"experiment": f"individual_{model_name}", "fold": "F3_diagnostic",
                        "score_3h": met["score"],
                        **{f"rmse_3h_{k}": val for k, val in met["rmse"].items()}})
    pd.DataFrame(f3_rows).to_csv(OUT / "e07_f3_diagnostic.csv", index=False)
    return {"rows": len(rows), "out": str(OUT), "candidates": list(candidates)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
