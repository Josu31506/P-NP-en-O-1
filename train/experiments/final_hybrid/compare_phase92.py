"""Frozen-alpha, multiseed H03/F15 causal comparison and private report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train.experiments.final_hybrid.assemble_proxy import (
    ENSEMBLES, EXPERT_W, OOF, PHASE92, WEIGHT_FILE, component_manifests,
)
from train.experiments.final_hybrid.audit import (
    sha256, validate_oof_ensemble_manifest, validate_oof_manifest,
)
from train.experiments.final_hybrid.metrics import evaluate_pooled, OFFICIAL_HOURS
from train.experiments.final_hybrid.validation import paired_block_bootstrap
from train.utils.data import DATA_DIR, VARS
from train.utils.metrics import OFFICIAL_CLIM_RMSE

ALPHA = 0.10
FOLDS = ("F1", "F2", "F3")
SEEDS = (0, 1, 2)


def _h03_items(root: Path, repo_root: Path) -> dict[tuple[str, int], dict]:
    found = {}
    for path in root.glob("*/manifest.json"):
        item = validate_oof_manifest(path, repo_root=repo_root, data_dir=DATA_DIR)
        m = item["manifest"]
        if m["identity"]["component"] != "h03:terrain_geometry":
            continue
        key = (m["fold"], int(m["seed"]))
        if key in found:
            raise ValueError(f"duplicate H03 causal output {key}")
        found[key] = item
    expected = {(fold, seed) for fold in FOLDS for seed in SEEDS}
    if found.keys() != expected:
        raise RuntimeError(f"H03 OOF inventory incomplete: missing={expected-found.keys()} extra={found.keys()-expected}")
    return found


def _ensemble(path: Path, repo_root: Path) -> dict:
    return validate_oof_ensemble_manifest(path, repo_root=repo_root, data_dir=DATA_DIR)


def _metric(pred: np.ndarray, item: dict) -> dict:
    return evaluate_pooled([(pred, item["truth"], item["climatology"], item["times"])])


def _blend_report(pred: np.ndarray, baseline: np.ndarray, item: dict) -> dict:
    metric = _metric(pred, item)
    base_metric = _metric(baseline, item)
    return {
        "metrics": metric,
        "baseline_metrics": base_metric,
        "score_delta": metric["score_official"] - base_metric["score_official"],
        "rmse_delta_by_variable": {v: metric["rmse"][v] - base_metric["rmse"][v] for v in VARS},
        "normalized_rmse_delta_by_variable": {
            v: (metric["rmse"][v] - base_metric["rmse"][v]) / OFFICIAL_CLIM_RMSE[v] for v in VARS
        },
    }


def _residual_correlations(a: np.ndarray, b: np.ndarray, truth: np.ndarray, times: np.ndarray) -> dict:
    mask = np.isin(np.asarray([int(t[-2:]) for t in times]), OFFICIAL_HOURS)
    ra = (a[mask] - truth[mask]).reshape(-1, 4)
    rb = (b[mask] - truth[mask]).reshape(-1, 4)
    return {v: float(np.corrcoef(ra[:, i], rb[:, i])[0, 1]) for i, v in enumerate(VARS)}


def eligible_equal_base_models(variable: str) -> tuple[str, ...]:
    """Return only base models that emit the requested target variable."""
    if variable not in VARS:
        raise ValueError(f"unknown variable: {variable}")
    names = ("spec", "uv", "rt", "convlstm", "unet", "vae")
    return tuple(name for name in names if not (variable in ("U", "V") and name == "rt"))


def _residual_complementarity(
    h03: np.ndarray, f15: np.ndarray, truth: np.ndarray, times: np.ndarray
) -> dict:
    """Per-variable residual and marginal blend diagnostics on official hours."""
    mask = np.isin(np.asarray([int(t[-2:]) for t in times]), OFFICIAL_HOURS)
    h = np.asarray(h03[mask], dtype=np.float64)
    f = np.asarray(f15[mask], dtype=np.float64)
    y = np.asarray(truth[mask], dtype=np.float64)
    blend = (0.90 * f + 0.10 * h).astype(np.float64)
    blend[..., 0] = np.clip(blend[..., 0], 0.0, 100.0)
    result = {}
    for i, variable in enumerate(VARS):
        eh, ef = h[..., i] - y[..., i], f[..., i] - y[..., i]
        eb = blend[..., i] - y[..., i]
        cov = float(np.mean((eh - eh.mean()) * (ef - ef.mean())))
        sh, sf = float(eh.std()), float(ef.std())
        result[variable] = {
            "n": int(eh.size),
            "mse_h03": float(np.mean(eh * eh)),
            "mse_f15": float(np.mean(ef * ef)),
            "residual_covariance_h03_f15": cov,
            "residual_correlation_h03_f15": float(cov / (sh * sf)) if sh and sf else None,
            "bias_h03": float(eh.mean()),
            "bias_f15": float(ef.mean()),
            "rmse_normalized_h03": float(np.sqrt(np.mean(eh * eh)) / OFFICIAL_CLIM_RMSE[variable]),
            "rmse_normalized_f15": float(np.sqrt(np.mean(ef * ef)) / OFFICIAL_CLIM_RMSE[variable]),
            "rmse_normalized_delta_h03_minus_f15": float(
                (np.sqrt(np.mean(eh * eh)) - np.sqrt(np.mean(ef * ef)))
                / OFFICIAL_CLIM_RMSE[variable]
            ),
            "marginal_normalized_rmse_gain_alpha_0_10": float(
                (np.sqrt(np.mean(ef * ef)) - np.sqrt(np.mean(eb * eb)))
                / OFFICIAL_CLIM_RMSE[variable]
            ),
            "h03_lower_absolute_error_fraction": float(np.mean(np.abs(eh) < np.abs(ef))),
        }
    return result


def _historical_diagnostics(h03: dict, legacy_root: Path, folds: tuple[str, ...] = ("F1", "F2")) -> dict:
    result = {}
    for fold in folds:
        entries = {}
        for seed in SEEDS:
            if fold == "F3" and seed != 0:
                continue
            candidates = [
                legacy_root / "phase_6_1" / "terrain_heads" / f"H03_{fold}_seed{seed}.npz",
                legacy_root / "phase_8" / "h03_predictions" / f"H03_{fold}_seed{seed}.npz",
            ]
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                entries[str(seed)] = {"available": False}
                continue
            with np.load(path, allow_pickle=False) as z:
                old_pred = z["prediction"].copy()
                old_times = z["times"].astype(str)
                old_truth = z["truth"].copy()
                old_config = json.loads(str(z["config_json"].item())) if "config_json" in z else None
            new = h03[(fold, seed)]
            max_abs = float(np.max(np.abs(new["prediction"].astype(np.float64) - old_pred.astype(np.float64))))
            entries[str(seed)] = {
                "available": True,
                "times_equal": bool(np.array_equal(old_times, new["times"])),
                "truth_equal": bool(np.array_equal(old_truth, new["truth"])),
                "max_absolute_prediction_difference": max_abs,
                "max_relative_prediction_difference": float(np.max(np.abs(new["prediction"].astype(np.float64)-old_pred.astype(np.float64)) / np.maximum(np.abs(old_pred.astype(np.float64)),1e-12))),
                "historical_config_json_present": old_config is not None,
                "historical_prediction_sha256": sha256(path),
                "reproducibility_class": "diagnostic only; historical runner/source cutoff is not attested",
            }
            if old_config is not None and {k:v for k,v in old_config.items() if k != "seed"} != {k:v for k,v in new["manifest"]["configuration"].items() if k != "seed"}:
                raise ValueError(f"historical configuration differs at {fold}/seed{seed}")
        mean_path = legacy_root / "phase_8" / "h03_predictions" / f"H03_{fold}_seed012_mean.npz"
        if mean_path.is_file():
            with np.load(mean_path, allow_pickle=False) as z:
                old_mean = z["prediction"].copy()
            new_mean = np.mean(np.stack([h03[(fold,s)]["prediction"].astype(np.float64) for s in SEEDS]),axis=0).astype(np.float32)
            entries["seed012_mean"] = {"available": True,
                "max_absolute_prediction_difference": float(np.max(np.abs(new_mean.astype(np.float64)-old_mean.astype(np.float64)))),
                "max_relative_prediction_difference": float(np.max(np.abs(new_mean.astype(np.float64)-old_mean.astype(np.float64))/np.maximum(np.abs(old_mean.astype(np.float64)),1e-12))),
                "reproducibility_class": "diagnostic only; historical runner/source cutoff is not attested"}
        result[fold] = entries
    return result


def _f15_components(fold: str, seed: int, repo_root: Path) -> dict[str, dict]:
    manifests = component_manifests(fold, seed)
    return {key: validate_oof_manifest(path, repo_root=repo_root, data_dir=DATA_DIR)
            for key, path in manifests.items()}


def _strategy_b(fold: str, h03_mean: np.ndarray, base_prediction: np.ndarray,
                experts: dict[str, np.ndarray]) -> np.ndarray:
    base_mixed = (1.0 - ALPHA) * base_prediction.astype(np.float64) + ALPHA * h03_mean.astype(np.float64)
    output = np.zeros_like(base_mixed)
    for channel, variable in enumerate(VARS):
        mix = EXPERT_W[variable]
        output[..., channel] = (1.0 - sum(mix.values())) * base_mixed[..., channel]
        for lag, weight in mix.items():
            output[..., channel] += weight * experts[f"expert:{variable}:{lag}"][..., channel]
    output[..., 0] = np.clip(output[..., 0], 0.0, 100.0)
    return output.astype(np.float32)


def compare(repo_root: Path, out_path: Path, legacy_root: Path) -> dict:
    h03 = _h03_items(PHASE92 / "h03" / "oof", repo_root)
    results = {}
    final_blocks = []
    base_blocks = []
    pooled_f15 = []
    pooled_h03 = []
    pooled_a = []
    pooled_s0 = []
    pooled_a_s0 = []
    pooled_b = []
    pooled_times = []
    seed_stability = {}
    equal_weight_check = {}

    # Only F1/F2 have complete, verified F15 seed ensembles in this budget.
    # F3 is kept as an H03-only diagnostic below and cannot influence selection.
    for fold in ("F1", "F2"):
        f15 = {seed: _ensemble((ENSEMBLES / fold / "manifest.json") if seed == 0 else (PHASE92 / "ensembles" / f"S{seed}" / fold / "manifest.json"), repo_root)
               for seed in SEEDS}
        multiseed = _ensemble(PHASE92 / "ensembles" / "MULTISEED-012" / fold / "manifest.json", repo_root)
        h_items = {seed: h03[(fold,seed)] for seed in SEEDS}
        truth, times, clim = multiseed["truth"], multiseed["times"], multiseed["climatology"]
        for seed in SEEDS:
            if not (np.array_equal(h_items[seed]["truth"],truth) and np.array_equal(h_items[seed]["times"],times)):
                raise ValueError(f"{fold}/H03 seed{seed} is not aligned to multiseed F15")
        hmean = np.mean(np.stack([h_items[s]["prediction"].astype(np.float64) for s in SEEDS]),axis=0).astype(np.float32)
        old_proxy = f15[0]["prediction"]
        ms = multiseed["prediction"]
        strategy_a_s0 = ((1-ALPHA)*old_proxy.astype(np.float64)+ALPHA*hmean.astype(np.float64)).astype(np.float32)
        strategy_a_s0[...,0] = np.clip(strategy_a_s0[...,0],0,100)
        strategy_a = ((1-ALPHA)*ms.astype(np.float64)+ALPHA*hmean.astype(np.float64)).astype(np.float32)
        strategy_a[...,0] = np.clip(strategy_a[...,0],0,100)
        component_by_seed = {s: _f15_components(fold,s,repo_root) for s in SEEDS}
        bases = [component_by_seed[s]["base:spec"]["prediction"] for s in SEEDS]
        # Each ensemble archive stores the exact base-only blend used by F15.
        base_ms = multiseed["base_prediction"]
        if base_ms is None:
            raise ValueError(f"{fold}: F15-MULTISEED-012 lacks its base-only tensor")
        experts = {}
        for var, lags in (("RH",(6,12)),("T",(6,12)),("U",(6,12,24)),("V",(6,12,24))):
            for lag in lags:
                key=f"expert:{var}:{lag}"
                experts[key]=np.mean(np.stack([component_by_seed[s][key]["prediction"].astype(np.float64) for s in SEEDS]),axis=0).astype(np.float32)
        strategy_b = _strategy_b(fold,hmean,base_ms,experts)
        f15_seed_metrics={str(s):_metric(f15[s]["prediction"],f15[s]) for s in SEEDS}
        individual={}
        for seed in SEEDS:
            a0=((1-ALPHA)*old_proxy.astype(np.float64)+ALPHA*h_items[seed]["prediction"].astype(np.float64)).astype(np.float32)
            a0[...,0]=np.clip(a0[...,0],0,100)
            a_same=((1-ALPHA)*f15[seed]["prediction"].astype(np.float64)+ALPHA*h_items[seed]["prediction"].astype(np.float64)).astype(np.float32)
            a_same[...,0]=np.clip(a_same[...,0],0,100)
            individual[str(seed)]={
                "H03_seed_score":_metric(h_items[seed]["prediction"],h_items[seed]),
                "J01_A_against_F15_S0":_blend_report(a0,old_proxy,h_items[seed]),
                "matched_seed_blend_against_F15_same_seed":_blend_report(a_same,f15[seed]["prediction"],h_items[seed]),
                "matched_seed_baseline":f15_seed_metrics[str(seed)],
            }
        result={
            "F15_S0_score":_metric(old_proxy,f15[0]),
            "F15_S1_score":f15_seed_metrics["1"],
            "F15_S2_score":f15_seed_metrics["2"],
            "F15_MULTISEED_012_score":_metric(ms,multiseed),
            "H03_seed_mean_score":_metric(hmean,multiseed),
            "J01_A_against_F15_S0":_blend_report(strategy_a_s0,old_proxy,multiseed),
            "J01_A_against_F15_MULTISEED":_blend_report(strategy_a,ms,multiseed),
            "J01_B_against_F15_MULTISEED":_blend_report(strategy_b,ms,multiseed),
            "individual_seed_comparisons":individual,
            "J01_A_residual_correlation_with_F15_MULTISEED":_residual_correlations(strategy_a,ms,truth,times),
            "H03_residual_correlation_with_F15_MULTISEED":_residual_correlations(hmean,ms,truth,times),
            "residual_complementarity_by_variable":_residual_complementarity(hmean,ms,truth,times),
            "seed_contribution_score_delta":{
                str(s):_metric(((1-ALPHA)*ms.astype(np.float64)+ALPHA*h_items[s]["prediction"].astype(np.float64)).astype(np.float32),multiseed)["score_official"]-_metric(ms,multiseed)["score_official"]
                for s in SEEDS},
        }
        results[fold]=result
        seed_stability[fold]={"H03_scores":{str(s):result["individual_seed_comparisons"][str(s)]["H03_seed_score"]["score_official"] for s in SEEDS},
            "H03_score_range":float(max(v["score_official"] for v in (result["individual_seed_comparisons"][str(s)]["H03_seed_score"] for s in SEEDS))-min(v["score_official"] for v in (result["individual_seed_comparisons"][str(s)]["H03_seed_score"] for s in SEEDS))),
            "J01_A_seed_contribution":result["seed_contribution_score_delta"],
            "J01_A_contribution_range":float(max(result["seed_contribution_score_delta"].values())-min(result["seed_contribution_score_delta"].values()))}
        if fold in ("F1","F2"):
            final_blocks.append((strategy_a,truth,clim,times))
            base_blocks.append((ms,truth,clim,times))
            pooled_s0.append(old_proxy);pooled_a_s0.append(strategy_a_s0)
            pooled_f15.append(ms);pooled_a.append(strategy_a);pooled_b.append(strategy_b);pooled_times.extend(times.tolist())
            pooled_h03.append(hmean)

        # Predeclared equal weights over models eligible for each variable;
        # F12 expert coefficients remain frozen and historically exposed.
        if fold in ("F1","F2"):
            base_equal=np.zeros_like(base_ms,dtype=np.float32)
            for channel,var in enumerate(VARS):
                eligible=eligible_equal_base_models(var)
                base_equal[...,channel]=np.mean(np.stack([component_by_seed[s][f"base:{name}"]["prediction"][...,channel].astype(np.float64)
                    for s in SEEDS for name in eligible]),axis=0).astype(np.float32)
            equal_final=np.zeros_like(base_equal,dtype=np.float64)
            for channel,var in enumerate(VARS):
                mix=EXPERT_W[var];equal_final[...,channel]=(1-sum(mix.values()))*base_equal[...,channel]
                for lag,w in mix.items():equal_final[...,channel]+=w*experts[f"expert:{var}:{lag}"][...,channel]
            equal_final[...,0]=np.clip(equal_final[...,0],0,100)
            equal_j01=((1-ALPHA)*equal_final+ALPHA*hmean.astype(np.float64)).astype(np.float32)
            equal_j01[...,0]=np.clip(equal_j01[...,0],0,100)
            equal_weight_check[fold]={"F15_equal_base_weights_score":_metric(equal_final, multiseed),
                "J01_A_equal_base_weights_score":_metric(equal_j01,multiseed),
                "gain":_metric(equal_j01,multiseed)["score_official"]-_metric(equal_final,multiseed)["score_official"],
                "base_weights":"equal across eligible base models per variable (rt excluded for U/V); F12 expert weights remain historical/fixed",
                "eligible_base_models_by_variable":{v:list(eligible_equal_base_models(v)) for v in VARS}}

    pooled_baseline=evaluate_pooled(base_blocks)
    pooled_a_metric=evaluate_pooled(final_blocks)
    pooled_b_metric=evaluate_pooled([(pooled_b[i],base_blocks[i][1],base_blocks[i][2],base_blocks[i][3]) for i in range(len(base_blocks))])
    all_truth=np.concatenate([b[1] for b in base_blocks]);all_times=np.asarray(pooled_times)
    base_pred=np.concatenate(pooled_f15); a_pred=np.concatenate(pooled_a)
    b_pred=np.concatenate(pooled_b)
    s0_pred=np.concatenate(pooled_s0);a_s0_pred=np.concatenate(pooled_a_s0)
    bootstrap={"J01_A":{str(days):paired_block_bootstrap(base_pred,a_pred,all_truth,all_times,block_days=days,replicates=2000,seed=20261207)
               for days in (1,2,4)},
               "J01_B":{str(days):paired_block_bootstrap(base_pred,b_pred,all_truth,all_times,block_days=days,replicates=2000,seed=20261207)
               for days in (1,2,4)},
               "J01_A_vs_F15_S0":{str(days):paired_block_bootstrap(s0_pred,a_s0_pred,all_truth,all_times,block_days=days,replicates=2000,seed=20261207)
               for days in (1,2,4)}}
    fold_deltas={f:results[f]["J01_A_against_F15_MULTISEED"]["score_delta"] for f in ("F1","F2")}
    normalized_rmse= {v:(pooled_a_metric["rmse"][v]-pooled_baseline["rmse"][v])/OFFICIAL_CLIM_RMSE[v] for v in VARS}
    residual_diagnostics=_residual_complementarity(np.concatenate(pooled_h03),np.concatenate(pooled_f15),all_truth,all_times)
    residual_error_ranking=sorted(
        ({"variable":v,"normalized_rmse":pooled_baseline["rmse"][v]/OFFICIAL_CLIM_RMSE[v],
          "rmse":pooled_baseline["rmse"][v],"official_denominator":OFFICIAL_CLIM_RMSE[v]} for v in VARS),
        key=lambda x:x["normalized_rmse"],reverse=True)
    gate_checks={
        "pooled_gain_at_least_0_002": pooled_a_metric["score_official"]-pooled_baseline["score_official"] >= .002,
        "improves_at_least_two_of_two_predeclared_selection_folds": sum(x>0 for x in fold_deltas.values())>=2,
        "bootstrap_2d_lower_positive": bootstrap["J01_A"]["2"]["ci95_low"]>0,
        "bootstrap_4d_lower_positive": bootstrap["J01_A"]["4"]["ci95_low"]>0,
        "no_important_variable_regression": all(x<=.01 for x in normalized_rmse.values()),
        "stable_across_seeds_range_at_most_0_005": all(v["H03_score_range"]<=.005 and v["J01_A_contribution_range"]<=.005 for v in seed_stability.values()),
        "causal_model_and_dataset_provenance_verified": True,
        "independent_reproduction_rerun_verified": False,
        "historical_blend_selection_fully_causal": False,
    }
    f3_h03_mean=np.mean(np.stack([h03[("F3",s)]["prediction"].astype(np.float64) for s in SEEDS]),axis=0).astype(np.float32)
    f3_reference=h03[("F3",0)]
    f3_f15_s0=_ensemble(ENSEMBLES/"F3"/"manifest.json",repo_root)
    f3_blend=((1-ALPHA)*f3_f15_s0["prediction"].astype(np.float64)+ALPHA*f3_h03_mean.astype(np.float64)).astype(np.float32)
    f3_blend[...,0]=np.clip(f3_blend[...,0],0,100)
    f3_f15_multiseed=_ensemble(PHASE92/"ensembles"/"MULTISEED-012"/"F3"/"manifest.json",repo_root)
    f3_blend_multiseed=((1-ALPHA)*f3_f15_multiseed["prediction"].astype(np.float64)+ALPHA*f3_h03_mean.astype(np.float64)).astype(np.float32)
    f3_blend_multiseed[...,0]=np.clip(f3_blend_multiseed[...,0],0,100)
    f3_diagnostic={"F15_S0":_metric(f3_f15_s0["prediction"],f3_f15_s0),
        "J01_A_against_F15_S0":_blend_report(f3_blend,f3_f15_s0["prediction"],f3_reference),
        "F15_MULTISEED_012":_metric(f3_f15_multiseed["prediction"],f3_f15_multiseed),
        "J01_A_against_F15_MULTISEED_012":_blend_report(f3_blend_multiseed,f3_f15_multiseed["prediction"],f3_reference),
        "H03_residual_correlation_with_F15_MULTISEED":_residual_correlations(f3_h03_mean,f3_f15_multiseed["prediction"],f3_f15_multiseed["truth"],f3_f15_multiseed["times"]),
        "J01_A_residual_correlation_with_F15_MULTISEED":_residual_correlations(f3_blend_multiseed,f3_f15_multiseed["prediction"],f3_f15_multiseed["truth"],f3_f15_multiseed["times"]),
        "residual_complementarity_by_variable":_residual_complementarity(f3_h03_mean,f3_f15_multiseed["prediction"],f3_f15_multiseed["truth"],f3_f15_multiseed["times"]),
        "H03_seed_scores":{str(s):_metric(h03[("F3",s)]["prediction"],h03[("F3",s)]) for s in SEEDS},
        "H03_multiseed_mean":_metric(f3_h03_mean,f3_reference),
        "use":"diagnostic only; compared against both single-seed F15-S0 and F15-MULTISEED-012; not used for weight choice or promotion"}
    report={"candidate":"J01-A: 0.90 F15-MULTISEED-012 + 0.10 H03-MULTISEED-012",
        "secondary_candidate":"J01-B: replace only the F15 base tensor with 0.90 base + 0.10 H03; preserve fixed F12 experts",
        "alpha":ALPHA,"alpha_was_swept":False,"selection_folds":["F1","F2"],"diagnostic_only_folds":["F3"],
        "pooled_F1_F2":{"F15_MULTISEED_012":pooled_baseline,"J01_A":pooled_a_metric,"J01_A_gain":pooled_a_metric["score_official"]-pooled_baseline["score_official"],
          "J01_B":pooled_b_metric,"J01_B_gain":pooled_b_metric["score_official"]-pooled_baseline["score_official"],
          "F15_S0":evaluate_pooled([(p,base_blocks[i][1],base_blocks[i][2],base_blocks[i][3]) for i,p in enumerate(pooled_s0)]),
          "J01_A_vs_F15_S0":evaluate_pooled([(p,base_blocks[i][1],base_blocks[i][2],base_blocks[i][3]) for i,p in enumerate(pooled_a_s0)]),
          "J01_A_vs_F15_S0_gain":evaluate_pooled([(p,base_blocks[i][1],base_blocks[i][2],base_blocks[i][3]) for i,p in enumerate(pooled_a_s0)])["score_official"]-evaluate_pooled([(p,base_blocks[i][1],base_blocks[i][2],base_blocks[i][3]) for i,p in enumerate(pooled_s0)])["score_official"],
          "J01_A_normalized_rmse_delta_by_variable":normalized_rmse,"J01_A_residual_error_correlations":_residual_correlations(a_pred,base_pred,all_truth,all_times),
          "J01_B_residual_error_correlations":_residual_correlations(b_pred,base_pred,all_truth,all_times),
          "paired_block_bootstrap":bootstrap},
        "per_fold":results,"h03_seed_stability":seed_stability,"predeclared_equal_base_weight_diagnostic":equal_weight_check,
        "residual_error_diagnostics_pooled_F1_F2":residual_diagnostics,
        "F15_normalized_error_contribution_ranking":residual_error_ranking,
        "F3_diagnostic_only":f3_diagnostic,
        "historical_h03_reproducibility_diagnostics":_historical_diagnostics(h03,legacy_root,folds=("F1","F2","F3")),
        "promotion_gates":gate_checks,"promote":all(gate_checks.values()),
        "limitations":["F1/F2/F3 were previously inspected and are not virgin holdouts.",
          "Historical F15 base weights were selected using June labels; the pooled retrospective comparison is not fully causal for that selection procedure.",
          "The equal-base-weight diagnostic predefines only the base blend independently; F12 expert weights remain historical and potentially exposed.",
          "The historical H03 seed artifacts do not attest the exact execution source or temporal cutoff; their comparison is reproducibility diagnosis only.",
          "An accidental duplicate same-seed GPU rerun was preserved and compared; its predictions were not bitwise equal, so training reproducibility remains approximate and hardware-sensitive.",
          "F3 is diagnostic only and did not affect alpha or selection.",
          "No local score is a Kaggle leaderboard result."],
        "private_artifact_note":"Predictions, weights, manifests, dataset hashes and derived metrics are private under train/outputs/phase_9_1, phase_9_2 and phase_9_3; these paths are ignored by Git."}
    out_path.parent.mkdir(parents=True,exist_ok=True)
    out_path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"[comparison] J01-A gain F1/F2={report['pooled_F1_F2']['J01_A_gain']:+.8f}; promotion={report['promote']}; F3 diagnostic only; report={out_path}",flush=True)
    return report


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=PHASE92/"comparison_private.json")
    parser.add_argument("--legacy-root",type=Path,required=True,help="private root containing phase_6_1 and phase_8 H03 predictions")
    args=parser.parse_args()
    compare(Path(__file__).resolve().parents[3],args.output,args.legacy_root)


if __name__=="__main__":
    main()
