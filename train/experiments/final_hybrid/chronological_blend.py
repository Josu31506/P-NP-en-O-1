"""Chronological, regularized per-variable H03 blend using prior OOF blocks only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.experiments.final_hybrid.assemble_proxy import (
    ENSEMBLES, EXPERT_W, PHASE92, component_manifests,
)
from train.experiments.final_hybrid.audit import validate_oof_ensemble_manifest, validate_oof_manifest
from train.experiments.final_hybrid.compare_phase92 import eligible_equal_base_models
from train.experiments.final_hybrid.metrics import evaluate_pooled
from train.experiments.final_hybrid.validation import paired_block_bootstrap
from train.utils.data import DATA_DIR, VARS
from train.utils.metrics import OFFICIAL_CLIM_RMSE

REGULARIZATION_MULTIPLIER = 4.0
ALPHA_FIXED = 0.10
SEEDS = (0, 1, 2)


def fit_regularized_weights(f15: np.ndarray, h03: np.ndarray, truth: np.ndarray,
                            times: np.ndarray, multiplier: float = REGULARIZATION_MULTIPLIER) -> dict:
    """Fit convex H03 weights on official hours, penalized toward pure F15."""
    if multiplier < 0 or not np.isfinite(multiplier):
        raise ValueError("regularization multiplier must be finite and nonnegative")
    hours = np.asarray([int(t[-2:]) for t in np.asarray(times, dtype=str)])
    keep = np.isin(hours, (0, 3, 6, 9, 12, 15, 18, 21))
    official_times = np.asarray(times, dtype=str)[keep]
    f, h, y = (np.asarray(a[keep], dtype=np.float64) for a in (f15, h03, truth))
    if not len(f):
        raise ValueError("no official training timestamps")
    result = {}
    for i, variable in enumerate(VARS):
        delta = h[..., i] - f[..., i]
        target = y[..., i] - f[..., i]
        energy = float(np.mean(delta * delta))
        covariance = float(np.mean(delta * target))
        penalty = multiplier * energy
        beta = float(np.clip(covariance / (energy + penalty), 0.0, 1.0)) if energy > 1e-18 else 0.0
        result[variable] = {
            "h03_weight": beta,
            "f15_weight": 1.0 - beta,
            "training_covariance_delta_target": covariance,
            "training_delta_energy": energy,
            "ridge_penalty": penalty,
            "regularization_multiplier": float(multiplier),
            "training_n": int(delta.size),
            "training_start": str(official_times[0]),
            "training_end": str(official_times[-1]),
        }
    return result


def apply_weights(f15: np.ndarray, h03: np.ndarray, weights: dict) -> np.ndarray:
    out = np.asarray(f15, dtype=np.float64).copy()
    h = np.asarray(h03, dtype=np.float64)
    for i, variable in enumerate(VARS):
        beta = float(weights[variable]["h03_weight"])
        if not 0 <= beta <= 1:
            raise ValueError(f"non-convex weight for {variable}: {beta}")
        out[..., i] = (1.0-beta) * out[..., i] + beta * h[..., i]
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out.astype(np.float32)


def _load_fold(fold: str, root: Path) -> dict:
    data_dir = Path(DATA_DIR)
    f15 = validate_oof_ensemble_manifest(
        PHASE92 / "ensembles" / "MULTISEED-012" / fold / "manifest.json",
        repo_root=root, data_dir=data_dir)
    h_items=[]
    for seed in SEEDS:
        candidates=list((PHASE92/"h03"/"oof").glob("*/manifest.json"))
        manifest=None
        for candidate in candidates:
            identity=json.loads(candidate.read_text(encoding="utf-8")).get("identity",{})
            if (identity.get("fold")==fold and identity.get("seed")==seed
                    and identity.get("component")=="h03:terrain_geometry"):
                manifest=candidate
                break
        if manifest is None: raise FileNotFoundError(f"H03 {fold} seed{seed} manifest missing")
        h_items.append(validate_oof_manifest(manifest,repo_root=root,data_dir=data_dir))
    h03=np.mean(np.stack([x["prediction"].astype(np.float64) for x in h_items]),axis=0).astype(np.float32)
    return {"f15":f15["prediction"],"h03":h03,"truth":f15["truth"],"times":f15["times"],"climatology":f15["climatology"]}


def _equal_base_reference(fold: str, root: Path, shape: tuple[int,...]) -> np.ndarray:
    data_dir=Path(DATA_DIR); components={}
    for seed in SEEDS:
        manifests=component_manifests(fold,seed)
        components[seed]={key:validate_oof_manifest(path,repo_root=root,data_dir=data_dir)
                          for key,path in manifests.items()}
    ref=components[0]["base:spec"]
    base=np.zeros(shape,dtype=np.float64)
    for i,variable in enumerate(VARS):
        keys=eligible_equal_base_models(variable)
        base[...,i]=np.mean(np.stack([components[s][f"base:{name}"]["prediction"][...,i].astype(np.float64)
            for s in SEEDS for name in keys]),axis=0)
    result=np.zeros(shape,dtype=np.float64)
    for i,variable in enumerate(VARS):
        mix=EXPERT_W[variable]
        result[...,i]=(1-sum(mix.values()))*base[...,i]
        for lag,weight in mix.items():
            expert=np.mean(np.stack([components[s][f"expert:{variable}:{lag}"]["prediction"][...,i].astype(np.float64)
                for s in SEEDS]),axis=0)
            result[...,i]+=weight*expert
    result[...,0]=np.clip(result[...,0],0,100)
    return result.astype(np.float32)


def _score(prediction, item):
    return evaluate_pooled([(prediction,item["truth"],item["climatology"],item["times"])])


def run(output: Path = PHASE92.parent/"phase_9_3"/"chronological_blend_private.json") -> dict:
    root=Path(__file__).resolve().parents[3]
    folds={name:_load_fold(name,root) for name in ("F1","F2","F3")}
    results={}
    specifications=(("F2",("F1",)),("F3",("F1","F2")))
    for held,training_folds in specifications:
        train_items=[folds[name] for name in training_folds]
        fit_pred=np.concatenate([x["f15"] for x in train_items])
        fit_h03=np.concatenate([x["h03"] for x in train_items])
        fit_truth=np.concatenate([x["truth"] for x in train_items])
        fit_times=np.concatenate([x["times"] for x in train_items])
        weights=fit_regularized_weights(fit_pred,fit_h03,fit_truth,fit_times)
        item=folds[held]
        chronological=apply_weights(item["f15"],item["h03"],weights)
        fixed=((1-ALPHA_FIXED)*item["f15"].astype(np.float64)+ALPHA_FIXED*item["h03"].astype(np.float64)).astype(np.float32)
        fixed[...,0]=np.clip(fixed[...,0],0,100)
        equal=_equal_base_reference(held,root,item["f15"].shape)
        groups={"F15_MULTISEED_012":item["f15"],"EQUAL_ELIGIBLE_BASES":equal,
                "J01_A_ALPHA_0_10":fixed,"CHRONOLOGICAL_REGULARIZED":chronological}
        scores={name:_score(pred,item) for name,pred in groups.items()}
        paired={}
        for name,pred in (("CHRONOLOGICAL_REGULARIZED",chronological),("J01_A_ALPHA_0_10",fixed)):
            paired[name]={str(days):paired_block_bootstrap(item["f15"],pred,item["truth"],item["times"],block_days=days,replicates=2000,seed=20261207)
                          for days in (1,2,4)}
        results[held]={"training_folds":list(training_folds),"evaluation_fold":held,
            "role":"chronological transfer; F3 is diagnostic only" if held=="F3" else "chronological evaluation",
            "fitted_weights":weights,"scores":scores,
            "score_delta_vs_F15":{name:scores[name]["score_official"]-scores["F15_MULTISEED_012"]["score_official"] for name in groups if name!="F15_MULTISEED_012"},
            "normalized_rmse_delta_vs_F15":{name:{v:(scores[name]["rmse"][v]-scores["F15_MULTISEED_012"]["rmse"][v])/OFFICIAL_CLIM_RMSE[v] for v in VARS} for name in groups if name!="F15_MULTISEED_012"},
            "paired_bootstrap_vs_F15":paired,
            "F3_used_for_fitting_or_tuning":False}
    report={"candidate":"per-variable convex F15/H03 blend, training-only ridge toward F15",
        "coefficient_method":"beta=max(0,min(1, mean((H03-F15)*(Y-F15))/(mean((H03-F15)^2)+lambda)))",
        "regularization_multiplier":REGULARIZATION_MULTIPLIER,
        "lambda_rule":"lambda = 4 * mean((H03-F15)^2) on prior training OOF blocks; frozen before F2/F3 evaluation",
        "selection_protocol":"fit F1 -> evaluate F2; fit F1+F2 -> evaluate F3 diagnostically only",
        "references":["historical F15 multiseed frozen weights","predeclared equal weights over eligible base models, with rt excluded for U/V","J01-A fixed alpha=0.10"],
        "results":results,
        "limitations":["F15 historical weights were exposed to June labels; this is not an independent audit of that historical selection procedure.","F1/F2 were inspected before this procedure; only F2 is a chronological evaluation block, while F3 remains diagnostic.","Coefficients are a new procedure fitted only on prior OOF folds, not a promotion of the retrospectively frozen J01-A blend."]}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    print(f"[chronological] F2 delta={results['F2']['score_delta_vs_F15']['CHRONOLOGICAL_REGULARIZED']:+.8f}; F3 diagnostic delta={results['F3']['score_delta_vs_F15']['CHRONOLOGICAL_REGULARIZED']:+.8f}; report={output}",flush=True)
    return report


if __name__=="__main__":run()
