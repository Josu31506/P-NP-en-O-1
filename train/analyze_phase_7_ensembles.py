"""Private F1/F2 analysis for Phase 7 E09/E10; outputs stay under train/outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.multiseed_ensemble import load_prediction, load_weights
from train.analyze_temporal_blends import _base_prediction, _temporal_prediction
from train.bootstrap_temporal_blends import _daily_squared_errors, _moving_block_sample
from feature_engineering.terrain_features import load_static, spatial_derivatives
from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "phase_7"
PRED_ROOT = ROOT / "train" / "outputs" / "spatiotemporal" / "predictions"
H03_ROOT = ROOT / "train" / "outputs" / "phase_6_1" / "terrain_heads"
GRID = np.round(np.arange(0.0, 0.60001, 0.05), 2)
VARIABLES = ("RH", "T", "U", "V")


def _bundle(path: Path, fold: str) -> dict[str, np.ndarray]:
    return load_prediction(path, fold=fold)


def _temporal(fold: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rows, ref = [], None
    for seed in (0, 1, 2):
        path = PRED_ROOT / (f"ConvGRU_{fold}_seed0.npz" if seed == 0 else f"ST01_{fold}_seed{seed}.npz")
        bundle = _bundle(path, fold)
        if ref is None:
            ref = bundle
        if not np.array_equal(bundle["times"], ref["times"]) or not np.array_equal(bundle["truth"], ref["truth"]):
            raise ValueError(f"ST01 alignment mismatch {fold}/seed{seed}")
        rows.append(bundle["prediction"])
    assert ref is not None
    return np.mean(np.stack(rows).astype(np.float64), axis=0).astype(np.float32), ref


def _h03(fold: str, reference: dict[str, np.ndarray]) -> np.ndarray:
    bundle = _bundle(H03_ROOT / f"H03_{fold}_seed0.npz", fold)
    if not np.array_equal(bundle["times"], reference["times"]) or not np.array_equal(bundle["truth"], reference["truth"]):
        raise ValueError(f"H03 truth/timestamp mismatch for {fold}")
    return bundle["prediction"].astype(np.float64)


def _metrics(prediction: np.ndarray, reference: dict[str, np.ndarray], split) -> dict:
    truth, times = reference["truth"].astype(np.float64), reference["times"]
    clim = climatology(split.Y[split.train_indices], split.times[split.train_indices]).astype(np.float64)
    result = evaluate(np.asarray(prediction, dtype=np.float64), truth, times, clim, hours=range(0, 24, 3))
    return {"score_3h": float(result["score"]),
            "rmse_3h": {v: float(result["rmse"][v]) for v in VARIABLES}}


def _score_var(prediction: np.ndarray, reference: dict[str, np.ndarray], split, vi: int) -> float:
    truth, times = reference["truth"].astype(np.float64), reference["times"]
    clim = climatology(split.Y[split.train_indices], split.times[split.train_indices]).astype(np.float64)
    idx = np.isin(__import__("train.utils.data", fromlist=["hour_of_day"]).hour_of_day(times), range(0, 24, 3))
    h = __import__("train.utils.data", fromlist=["hour_of_day"]).hour_of_day(times)[idx]
    base = clim[h, ..., vi]
    rmse = np.sqrt(np.mean((prediction[idx, ..., vi] - truth[idx, ..., vi]) ** 2))
    base_rmse = np.sqrt(np.mean((base - truth[idx, ..., vi]) ** 2))
    return float(1 - rmse / base_rmse)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _masked_score(prediction, truth, times, clim, mask) -> dict:
    from train.utils.data import hour_of_day
    hours = hour_of_day(times)
    use = np.isin(hours, range(0, 24, 3))[:, None, None] & mask
    y = truth[use].astype(np.float64)
    p = prediction[use].astype(np.float64)
    h = np.broadcast_to(hours[:, None, None], mask.shape)[use]
    c = np.broadcast_to(clim[hours], (*mask.shape, 4))[use].astype(np.float64)
    rmse = np.sqrt(np.mean((p - y) ** 2, axis=0))
    baseline = np.sqrt(np.mean((c - y) ** 2, axis=0))
    return {"sample_cells": int(len(y)), "score_3h": float(1 - np.mean(rmse / baseline)),
            "rmse_3h": {name: float(value) for name, value in zip(VARIABLES, rmse)}}


def run() -> dict:
    train, _ = load_data()
    folds = dict(make_folds(train, ["F1", "F2"]))
    weights = load_weights(ROOT / "train" / "outputs" / "terrain_ensemble" / "frozen_ensemble_configs.json")
    data: dict[str, dict] = {}
    for fold, split in folds.items():
        s06_values, s06_truth, s06_times = _base_prediction("S06", fold, weights)
        ref = {"truth": s06_truth, "times": s06_times}
        if not np.array_equal(ref["truth"], split.Y[split.eval_indices]) or not np.array_equal(ref["times"], split.times[split.eval_indices].astype(str)):
            raise ValueError(f"S06 predictions do not align with current {fold} split")
        s06 = s06_values.astype(np.float64)
        st01, temporal_ref = _temporal(fold)
        if not np.array_equal(ref["truth"], temporal_ref["truth"]) or not np.array_equal(ref["times"], temporal_ref["times"]):
            raise ValueError(f"ST01/E05 alignment mismatch for {fold}")
        e08 = 0.7 * s06 + 0.3 * st01.astype(np.float64)
        data[fold] = {"split": split, "reference": ref, "s06": s06, "st01": st01.astype(np.float64),
                      "e08b": e08, "h03": _h03(fold, ref)}

    scalar_rows, var_rows = [], []
    for fold, item in data.items():
        for alpha in GRID:
            pred = (1 - alpha) * item["s06"] + alpha * item["st01"]
            scalar_rows.append({"fold": fold, "alpha": float(alpha), **_metrics(pred, item["reference"], item["split"])})
    scalar = pd.DataFrame(scalar_rows)
    scalar.to_csv(OUT / "e09_scalar_grid_private.csv", index=False, encoding="utf-8")
    fold_best = {fold: scalar[scalar.fold == fold].sort_values("score_3h", ascending=False).iloc[0].to_dict()
                 for fold in data}
    scalar_mean = scalar.groupby("alpha", as_index=False).score_3h.mean().sort_values("score_3h", ascending=False)
    alpha_scalar = float(scalar_mean.iloc[0].alpha)

    # Variable-specific alphas are fitted on the mean normalized score over F1/F2,
    # with an explicit quadratic penalty toward the established alpha=0.30.
    penalty = 0.01
    for vi, variable in enumerate(VARIABLES):
        for alpha in GRID:
            per_fold = []
            for fold, item in data.items():
                pred = (1 - alpha) * item["s06"] + alpha * item["st01"]
                per_fold.append(_score_var(pred, item["reference"], item["split"], vi))
            objective = float(np.mean(per_fold) - penalty * (float(alpha) - 0.30) ** 2)
            var_rows.append({"variable": variable, "alpha": float(alpha), "mean_score": float(np.mean(per_fold)),
                             "regularized_objective": objective, "penalty": penalty})
    variable_frame = pd.DataFrame(var_rows)
    variable_frame.to_csv(OUT / "e09_variable_grid_private.csv", index=False, encoding="utf-8")
    selected_var_alpha = {variable: float(variable_frame[variable_frame.variable == variable]
                                                   .sort_values("regularized_objective", ascending=False).iloc[0].alpha)
                          for variable in VARIABLES}

    transfer = []
    for fit_fold, eval_fold in (("F1", "F2"), ("F2", "F1")):
        alpha = float(fold_best[fit_fold]["alpha"])
        item = data[eval_fold]
        pred = (1 - alpha) * item["s06"] + alpha * item["st01"]
        transfer.append({"fit_fold": fit_fold, "eval_fold": eval_fold, "alpha": alpha,
                         **_metrics(pred, item["reference"], item["split"])})

    # Use alpha chosen from F1/F2 only, then estimate H03 incremental contribution on those folds.
    e09_pred = {}
    for fold, item in data.items():
        e09_pred[fold] = (1 - alpha_scalar) * item["s06"] + alpha_scalar * item["st01"]
    e10_rows, complementarity = [], []
    for fold, item in data.items():
        bases = {"E10-A_S06": item["s06"], "E10-B_E08B": item["e08b"], "E10-C_E09": e09_pred[fold]}
        residual_h = (item["h03"] - item["reference"]["truth"]).reshape(-1, 4)
        for candidate, base in bases.items():
            residual_b = (base - item["reference"]["truth"]).reshape(-1, 4)
            for vi, variable in enumerate(VARIABLES):
                complementarity.append({"fold": fold, "candidate": candidate, "variable": variable,
                                        "residual_correlation_h03_base": float(np.corrcoef(residual_h[:, vi], residual_b[:, vi])[0, 1])})
            for alpha in np.round(np.arange(0.05, 0.30001, 0.05), 2):
                pred = (1 - alpha) * base + alpha * item["h03"]
                e10_rows.append({"fold": fold, "candidate": candidate, "h03_weight": float(alpha),
                                 **_metrics(pred, item["reference"], item["split"])})
    e10 = pd.DataFrame(e10_rows)
    e10.to_csv(OUT / "e10_h03_grid_private.csv", index=False, encoding="utf-8")
    pd.DataFrame(complementarity).to_csv(OUT / "e10_residual_complementarity_private.csv", index=False, encoding="utf-8")
    e10_mean = e10.groupby(["candidate", "h03_weight"], as_index=False).score_3h.mean()

    # F3 is opened only after the F1/F2 selections are frozen. It is a used-fold
    # diagnostic; bootstrap intervals do not restore independent test status.
    f3split = dict(make_folds(train, ["F3"]))["F3"]
    s06_f3, truth_f3, times_f3 = _base_prediction("S06", "F3", weights)
    st01_f3, truth_st01, times_st01 = _temporal_prediction("ST01", "F3")
    if not np.array_equal(truth_f3, truth_st01) or not np.array_equal(times_f3, times_st01):
        raise ValueError("F3 S06 and ST01 artifacts are not aligned")
    h03_f3_bundle = _bundle(H03_ROOT / "H03_F3_seed0.npz", "F3")
    if not np.array_equal(h03_f3_bundle["truth"], truth_f3) or not np.array_equal(h03_f3_bundle["times"], times_f3):
        raise ValueError("F3 H03 predictions are not aligned")
    e08_f3 = 0.70 * s06_f3.astype(np.float64) + 0.30 * st01_f3.astype(np.float64)
    e10_f3 = 0.75 * e08_f3 + 0.25 * h03_f3_bundle["prediction"].astype(np.float64)
    f3_ref = {"truth": truth_f3, "times": times_f3}
    f3_clim = climatology(f3split.Y[f3split.train_indices], f3split.times[f3split.train_indices])
    f3_scores = {"E08-B": _metrics(e08_f3, f3_ref, f3split),
                 "E10-B_H03_0.25": _metrics(e10_f3, f3_ref, f3split)}
    f3_days, baseline_daily, clim_daily = _daily_squared_errors(e08_f3, truth_f3, f3_clim, times_f3)
    candidate_days, candidate_daily, candidate_clim = _daily_squared_errors(e10_f3, truth_f3, f3_clim, times_f3)
    if not np.array_equal(f3_days, candidate_days) or not np.array_equal(clim_daily, candidate_clim):
        raise ValueError("F3 bootstrap daily blocks do not align")
    rng = np.random.default_rng(703)
    bootstrap = []
    for block_days in (1, 2, 4):
        deltas = np.empty(2000, dtype=np.float64)
        for replicate in range(len(deltas)):
            sample_idx = _moving_block_sample(f3_days, block_days, rng)
            clim_rmse = np.sqrt(clim_daily[sample_idx].sum(axis=0))
            baseline_rmse = np.sqrt(baseline_daily[sample_idx].sum(axis=0))
            candidate_rmse = np.sqrt(candidate_daily[sample_idx].sum(axis=0))
            deltas[replicate] = np.mean((baseline_rmse - candidate_rmse) / clim_rmse)
        observed = f3_scores["E10-B_H03_0.25"]["score_3h"] - f3_scores["E08-B"]["score_3h"]
        bootstrap.append({"block_days": block_days, "replicates": len(deltas), "seed": 703,
                          "observed_delta_vs_e08b": float(observed),
                          "ci95_low": float(np.quantile(deltas, 0.025)),
                          "ci95_high": float(np.quantile(deltas, 0.975)),
                          "role": "F3 post-selection diagnostic; previously inspected"})

    static = load_static(ROOT / "data" / "static.npz")
    dem = static["dem"]
    dh_dx, dh_dy, *_ = spatial_derivatives(dem, static["wrf_lats"], static["wrf_lons"])
    slope = np.rad2deg(np.arctan(np.hypot(dh_dx, dh_dy)))
    wind_speed = np.hypot(truth_f3[..., 2], truth_f3[..., 3])
    from train.utils.data import hour_of_day
    h3 = hour_of_day(times_f3)
    subgroup_rows = []

    def add_quantile_groups(kind: str, field: np.ndarray, label_units: str):
        quantiles = np.unique(np.quantile(field, np.linspace(0.0, 1.0, 6)))
        if len(quantiles) < 3:
            subgroup_rows.append({"grouping": kind, "group": "insufficient_variation", "model": "E08-B",
                                  **_masked_score(e08_f3, truth_f3, times_f3, f3_clim, np.ones_like(wind_speed, dtype=bool))})
            return
        group_ids = np.digitize(field, quantiles[1:-1], right=False)
        for group_id in range(len(quantiles)-1):
            cell_mask = group_ids == group_id
            if field.ndim == 2:
                cell_mask = np.broadcast_to(cell_mask, wind_speed.shape)
            for model_id, pred in (("E08-B", e08_f3), ("E10-B_H03_0.25", e10_f3)):
                stats = _masked_score(pred, truth_f3, times_f3, f3_clim, cell_mask)
                subgroup_rows.append({"grouping": kind,
                                      "group": f"q{group_id+1}:{quantiles[group_id]:.4g}-{quantiles[group_id+1]:.4g} {label_units}",
                                      "model": model_id, **stats})

    add_quantile_groups("elevation", dem, "m")
    add_quantile_groups("slope", slope, "degrees")
    add_quantile_groups("wind_speed", wind_speed, "m/s")
    for hour in range(0, 24, 3):
        time_mask = (h3 == hour)[:, None, None] & np.ones_like(wind_speed, dtype=bool)
        for model_id, pred in (("E08-B", e08_f3), ("E10-B_H03_0.25", e10_f3)):
            stats = _masked_score(pred, truth_f3, times_f3, f3_clim, time_mask)
            subgroup_rows.append({"grouping": "utc_hour", "group": f"{hour:02d} UTC", "model": model_id, **stats})
    pd.DataFrame(subgroup_rows).to_csv(OUT / "f3_stratified_diagnostics_private.csv", index=False, encoding="utf-8")

    result = {"selection_folds": ["F1", "F2"], "f3_role": "post_selection diagnostic only; previously inspected",
              "baseline_e08b": {fold: _metrics(item["e08b"], item["reference"], item["split"]) for fold, item in data.items()},
              "e09_scalar_best_mean_alpha": alpha_scalar,
              "e09_scalar_best_mean_score": float(scalar_mean.iloc[0].score_3h),
              "e09_transfer": transfer,
              "e09_variable_alpha_regularization": {"center": 0.30, "quadratic_penalty": penalty,
                                                    "selected_alpha": selected_var_alpha},
              "e09_variable_fold_scores": {fold: {v: _score_var((1-selected_var_alpha[v])*item["s06"] + selected_var_alpha[v]*item["st01"],
                                                                         item["reference"], item["split"], i)
                                                           for i, v in enumerate(VARIABLES)}
                                            for fold, item in data.items()},
              "e10_best_on_f1_f2": e10_mean.sort_values("score_3h", ascending=False).to_dict(orient="records"),
              "f3_diagnostic_only": f3_scores,
              "f3_paired_block_bootstrap_e10b_vs_e08b": bootstrap,
              "f3_stratified_groups": "f3_stratified_diagnostics_private.csv; elevation, slope, UTC hour, and observed wind-speed quintiles",
              "limits": ["F1/F2 have been used for selection", "F3 must not select weights", "alpha grid ends at 0.60",
                         "H03 is a single seed and its frozen outputs are reused"]}
    _write_json(OUT / "phase7_ensemble_analysis_private.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
