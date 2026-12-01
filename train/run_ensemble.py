"""Train-fold-only ensemble analysis for archived validation prediction bundles.

All generated metrics, weights, and predictions are written under train/outputs/.
The optimizer is a small convex simplex problem; this module never reads F3/F4
while fitting ensemble weights.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "train" / "outputs" / "advanced_terrain_comparison"
DEFAULT_OUT = ROOT / "train" / "outputs" / "terrain_ensemble"
DEFAULT_HPO = ROOT / "train" / "outputs" / "advanced_terrain_hpo"
MODEL_FILES = {
    "M1_geometry40": "M1_geometry_40_{fold}_seed0_predictions.npz",
    "M2_geometry_hpo26": "M2_optuna_trial26_{fold}_seed0_predictions.npz",
    "M3_resnet_hpo11": "M3_resnet_hpo_trial11_{fold}_seed0_predictions.npz",
    "M4_transformer_hpo17": "M4_transformer_hpo_trial17_{fold}_seed0_predictions.npz",
}


def load_fold_bundle(path: Path, expected_times: np.ndarray, expected_truth: np.ndarray | None = None):
    with np.load(path, allow_pickle=False) as z:
        required = {"prediction", "truth", "times"}
        if not required.issubset(z.files):
            raise ValueError(f"{path}: faltan claves {sorted(required-set(z.files))}")
        pred, truth, times = z["prediction"], z["truth"], z["times"].astype(str)
    if pred.shape != truth.shape or pred.ndim != 4 or pred.shape[1:] != (70, 35, 4):
        raise ValueError(f"{path}: shapes incompatibles pred={pred.shape}, truth={truth.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError(f"{path}: predicción/truth contiene NaN o Inf")
    if not np.array_equal(times, np.asarray(expected_times).astype(str)):
        raise ValueError(f"{path}: timestamps no coinciden con el fold de evaluación")
    if expected_truth is not None and not np.array_equal(truth, expected_truth):
        raise ValueError(f"{path}: truth no coincide exactamente entre bundles")
    return pred.astype(np.float64), truth.astype(np.float64), times


def _objective(weights: np.ndarray, predictions: np.ndarray, truth: np.ndarray,
               times: np.ndarray, clim: np.ndarray) -> float:
    pred = np.einsum("m,mtchw->tchw", weights, predictions, optimize=True)
    return evaluate(pred, truth, times, clim, hours=range(0, 24, 3))["score"]


def fit_simplex(predictions: np.ndarray, truth: np.ndarray, times: np.ndarray,
                clim: np.ndarray, *, alpha: float = 0.0) -> np.ndarray:
    """Minimize 1-score_3h under shared or channel-specific convex weights.

    alpha optionally regularizes a shared vector toward uniform in squared
    distance. Variables are normalized in the official score objective.
    """
    n_models = predictions.shape[0]
    initial = np.full(n_models, 1.0 / n_models)
    def objective(w):
        penalty = alpha * float(np.sum((w - initial) ** 2))
        return 1.0 - _objective(w, predictions, truth, times, clim) + penalty
    result = minimize(objective, initial, method="SLSQP",
                      bounds=[(0.0, 1.0)] * n_models,
                      constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},),
                      options={"ftol": 1e-12, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"simplex optimizer failed: {result.message}")
    weights = np.maximum(result.x, 0)
    return weights / weights.sum()


def _fold_climatology(train, fold_name):
    split = dict(make_folds(train, [fold_name]))[fold_name]
    return (split, climatology(split.Y[split.train_indices], split.times[split.train_indices]))


def write_model_diagnostics(folds: dict, output_dir: Path) -> None:
    """Private fold-wise bias, error dependence, and geography/time strata."""
    from train.utils.data import load_static
    from feature_engineering.dynamic.spatial_gradients import physical_gradient
    static=load_static(); dhdx,dhdy=physical_gradient(static.dem,static.wrf_lats,static.wrf_lons)
    slope=np.hypot(dhdx,dhdy)
    elev_edges=np.quantile(static.dem,[.25,.5,.75]);slope_edges=np.quantile(slope,[.25,.5,.75])
    metric_rows=[];corr_rows=[];full_train,_=load_data()
    for fold,data in folds.items():
        split=dict(make_folds(full_train,[fold]))[fold]
        times=data["times"]; hour=np.array([int(t[-2:]) for t in times])
        mask3=np.isin(hour,range(0,24,3));truth=data["truth"]
        wind=np.hypot(split.X[split.eval_indices,...,2],split.X[split.eval_indices,...,3]).mean(axis=(1,2))
        wind_edges=np.quantile(wind,[.25,.5,.75])
        for model,pred in data["pred"].items():
            residual=pred-truth
            metric_rows.append({"model":model,"fold":fold,"stratum":"all_3h","bin":"all",
                "variable":"all","rmse":float(np.sqrt(np.mean(residual[mask3]**2))),
                "mae":float(np.mean(np.abs(residual[mask3]))),"bias":float(np.mean(residual[mask3])),
                "prediction_std":float(np.std(pred[mask3]))})
            corr=np.corrcoef(residual[mask3].reshape(-1,4),rowvar=False)
            for i,a in enumerate(("RH","T","U","V")):
                for j,b in enumerate(("RH","T","U","V")):
                    corr_rows.append({"model":model,"fold":fold,"error_variable_a":a,
                                      "error_variable_b":b,"correlation":float(corr[i,j])})
            for variable,var in enumerate(("RH","T","U","V")):
                for label,edges,grid in (("elevation_q",elev_edges,static.dem),("slope_q",slope_edges,slope)):
                    bins=np.digitize(grid,edges)
                    for bi in range(4):
                        spatial=bins==bi; vals=residual[mask3,...,variable][:,spatial]
                        metric_rows.append({"model":model,"fold":fold,"stratum":label,"bin":bi,
                            "variable":var,"rmse":float(np.sqrt(np.mean(vals**2))),"mae":float(np.mean(np.abs(vals))),
                            "bias":float(np.mean(vals)),"prediction_std":float(np.std(pred[mask3,...,variable][:,spatial]))})
                for bi in range(4):
                    times_bin=mask3 & (np.digitize(wind,wind_edges)==bi)
                    vals=residual[times_bin,...,variable]
                    metric_rows.append({"model":model,"fold":fold,"stratum":"domain_mean_wind_q","bin":bi,
                        "variable":var,"rmse":float(np.sqrt(np.mean(vals**2))),"mae":float(np.mean(np.abs(vals))),
                        "bias":float(np.mean(vals)),"prediction_std":float(np.std(pred[times_bin,...,variable]))})
                for hh in range(0,24,3):
                    sel=hour==hh;vals=residual[sel,...,variable]
                    metric_rows.append({"model":model,"fold":fold,"stratum":"hour_utc","bin":hh,
                        "variable":var,"rmse":float(np.sqrt(np.mean(vals**2))),"mae":float(np.mean(np.abs(vals))),
                        "bias":float(np.mean(vals)),"prediction_std":float(np.std(pred[sel,...,variable]))})
    import pandas as pd
    pd.DataFrame(metric_rows).to_csv(output_dir/"model_error_diagnostics.csv",index=False)
    pd.DataFrame(corr_rows).to_csv(output_dir/"model_error_correlations.csv",index=False)


def run(input_dir: Path, output_dir: Path, include_reference: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    train, _ = load_data()
    models = ["M1_geometry40", "M2_geometry_hpo26", "M3_resnet_hpo11", "M4_transformer_hpo17"]
    if include_reference:
        # Explicitly identified as old controlled references, never mislabeled HPO.
        MODEL_FILES.update({
            "M3_resnet_reference": "M3_resnet_reference_{fold}_seed0_predictions.npz",
            "M4_transformer_reference": "M4_transformer_reference_{fold}_seed0_predictions.npz",
        })
        models = ["M1_geometry40", "M2_geometry_hpo26", "M3_resnet_reference", "M4_transformer_reference"]
    folds = {}
    for fold in ("F1", "F2"):
        split, clim = _fold_climatology(train, fold)
        times, truth = split.times[split.eval_indices], split.Y[split.eval_indices]
        fold_data = {"times": times, "truth": truth, "clim": clim, "pred": {}}
        for model in models:
            path = input_dir / MODEL_FILES[model].format(fold=fold)
            if not path.is_file():
                path = DEFAULT_OUT / "model_predictions" / path.name
            if not path.is_file():
                raise FileNotFoundError(f"Falta bundle para {model}/{fold}: {path}")
            pred, _, _ = load_fold_bundle(path, times, truth)
            fold_data["pred"][model] = pred
        folds[fold] = fold_data
    write_model_diagnostics(folds, output_dir)

    configs: dict[str, dict] = {}
    configs["E01_CNN_pair_uniform"] = {"models": models[:2], "mode": "uniform"}
    configs["E02_all_uniform"] = {"models": models, "mode": "uniform"}
    configs["E04_all_shared_simplex"] = {"models": models, "mode": "shared"}
    configs["E05_all_per_variable_simplex"] = {"models": models, "mode": "per_variable"}
    for size in (2, 3):
        for subset in itertools.combinations(models, size):
            key = "E06_subset_" + "_".join(subset)
            configs[key] = {"models": list(subset), "mode": "shared"}

    rows, frozen = [], {}
    for name, spec in configs.items():
        n_models = len(spec["models"])
        initial = np.full(n_models, 1.0 / n_models)
        pred_by_fold = {fold: np.stack([data["pred"][m] for m in spec["models"]])
                        for fold, data in folds.items()}
        if spec["mode"] == "uniform":
            weights = initial
        elif spec["mode"] == "shared":
            def shared_objective(w):
                return np.mean([1.0 - _objective(w, pred_by_fold[fold], data["truth"],
                                                data["times"], data["clim"])
                                for fold, data in folds.items()]) + 1e-4*np.sum((w-initial)**2)
            opt = minimize(shared_objective, initial, method="SLSQP", bounds=[(0,1)]*n_models,
                           constraints=({"type":"eq","fun":lambda w:w.sum()-1.0},),
                           options={"ftol":1e-10,"maxiter":300})
            if not opt.success: raise RuntimeError(f"shared simplex {name}: {opt.message}")
            weights=np.maximum(opt.x,0); weights/=weights.sum()
        else:
            channel_weights=[]
            for variable in range(4):
                def channel_objective(w):
                    losses=[]
                    for fold,data in folds.items():
                        hours=np.array([int(t[-2:]) for t in data["times"]])
                        mask=np.isin(hours,range(0,24,3)); truth=data["truth"][mask,...,variable]
                        predicted=np.einsum("m,mthw->thw",w,pred_by_fold[fold][...,variable][:,mask])
                        clim=data["clim"][hours[mask],:,:,variable]
                        norm_mse=np.mean((predicted-truth)**2)/max(np.mean((clim-truth)**2),1e-20)
                        losses.append(norm_mse)
                    return float(np.mean(losses))+1e-4*np.sum((w-initial)**2)
                opt=minimize(channel_objective,initial,method="SLSQP",bounds=[(0,1)]*n_models,
                             constraints=({"type":"eq","fun":lambda w:w.sum()-1.0},),
                             options={"ftol":1e-10,"maxiter":300})
                if not opt.success: raise RuntimeError(f"per-variable simplex {name}/channel{variable}: {opt.message}")
                w=np.maximum(opt.x,0); channel_weights.append(w/w.sum())
            weights=np.asarray(channel_weights)
        for fold, data in folds.items():
            pred=pred_by_fold[fold]
            if spec["mode"] == "per_variable":
                blended=np.stack([np.einsum("m,mthw->thw",weights[v],pred[...,v])
                                  for v in range(4)],axis=-1)
            else:
                blended=np.einsum("m,mtchw->tchw",weights,pred)
            metric = evaluate(blended, data["truth"], data["times"], data["clim"], hours=range(0,24,3))
            rows.append({"experiment": name, "fold": fold, "score_3h": metric["score"],
                         "weights": json.dumps(np.asarray(weights).tolist()),
                         **{f"rmse_3h_{k}":v for k,v in metric["rmse"].items()},
                         **{f"bias_3h_{k}":v for k,v in metric["bias"].items()}})
        frozen[name] = {**spec, "weights_fit_jointly_F1_F2": np.asarray(weights).tolist(),
                        "selection_rule": "one simplex optimized over F1/F2 validation scores; use frozen weights for F3"}
    import pandas as pd
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "ensemble_validation_metrics.csv", index=False)
    (output_dir / "frozen_ensemble_configs.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    metadata = {"folds": ["F1", "F2"], "targets": "fold truth arrays; score_3h only",
                "weights_fit_on": "validation predictions from F1/F2; never F3/F4",
                "channel_order": ["RH", "T", "U", "V"],
                "models": models, "f3_independent": False,
                "hpo_bundle_note": "M3/M4 HPO mode requires newly generated exact-trial11/trial17 F1/F2 bundles; reference mode is explicitly non-HPO."}
    (output_dir / "ensemble_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"metrics": frame, "metadata": metadata}


def evaluate_f3(output_dir: Path = DEFAULT_OUT, hpo_dir: Path = DEFAULT_HPO) -> Path:
    """Apply F1/F2-frozen weights to already-generated F3 predictions.

    F3 has been inspected in earlier research and is explicitly diagnostic.
    No F3 value is used to optimize or change the saved weights.
    """
    train, _ = load_data()
    split, clim = _fold_climatology(train, "F3")
    times, truth = split.times[split.eval_indices], split.Y[split.eval_indices]
    model_paths = {
        "M1_geometry40": DEFAULT_OUT / "model_predictions/M1_geometry40_F3_seed0_predictions.npz",
        "M2_geometry_hpo26": DEFAULT_OUT / "model_predictions/M2_geometry_hpo26_F3_seed0_predictions.npz",
        "M3_resnet_hpo11": hpo_dir / "resnet/pred_trial11_F3_seed0.npz",
        "M4_transformer_hpo17": hpo_dir / "transformer/pred_trial17_F3_seed0.npz",
    }
    predictions={}
    for name,path in model_paths.items():
        if not path.is_file(): raise FileNotFoundError(f"Falta predicción F3 de diagnóstico: {path}")
        predictions[name],_,_=load_fold_bundle(path,times,truth)
    configs=json.loads((output_dir/"frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    rows=[]; pred_archive={}
    for name,spec in configs.items():
        weights=np.asarray(spec["weights_fit_jointly_F1_F2"],dtype=np.float64)
        members=np.stack([predictions[m] for m in spec["models"]])
        if spec["mode"]=="per_variable":
            blended=np.stack([np.einsum("m,mthw->thw",weights[v],members[...,v])
                              for v in range(4)],axis=-1)
        else:
            blended=np.einsum("m,mtchw->tchw",weights,members)
        met=evaluate(blended,truth,times,clim,hours=range(0,24,3))
        rows.append({"experiment":name,"fold":"F3_diagnostic","score_3h":met["score"],
                     "weights_fit_F1_F2":json.dumps(weights.tolist()),
                     **{f"rmse_3h_{k}":v for k,v in met["rmse"].items()},
                     **{f"mae_3h_{k}":float(np.abs(blended[...,i]-truth[...,i])[np.isin(np.array([int(t[-2:]) for t in times]),range(0,24,3))].mean())
                        for i,k in enumerate(("RH","T","U","V"))},
                     **{f"bias_3h_{k}":v for k,v in met["bias"].items()}})
        pred_archive[name]=blended.astype(np.float32)
    # Seed averaging is a separate diagnostic recipe, available for the two
    # architectures whose selected HPO trial has seeds 0/1/2 on F3.
    for name,subdir,trial in (("M3_resnet_hpo11","resnet",11),("M4_transformer_hpo17","transformer",17)):
        seed_preds=[]
        for seed in (0,1,2):
            path=hpo_dir/subdir/f"pred_trial{trial}_F3_seed{seed}.npz"
            seed_preds.append(load_fold_bundle(path,times,truth)[0])
        avg=np.mean(seed_preds,axis=0)
        met=evaluate(avg,truth,times,clim,hours=range(0,24,3))
        rows.append({"experiment":f"E03_{name}_seed_mean","fold":"F3_diagnostic","score_3h":met["score"],
                     "weights_fit_F1_F2":"seed arithmetic mean; F3 only diagnostic",
                     **{f"rmse_3h_{k}":v for k,v in met["rmse"].items()},
                     **{f"mae_3h_{k}":float(np.abs(avg[...,i]-truth[...,i])[np.isin(np.array([int(t[-2:]) for t in times]),range(0,24,3))].mean())
                        for i,k in enumerate(("RH","T","U","V"))},
                     **{f"bias_3h_{k}":v for k,v in met["bias"].items()}})
        pred_archive[f"E03_{name}_seed_mean"]=avg.astype(np.float32)
    import pandas as pd
    path=output_dir/"f3_diagnostic_metrics.csv"
    pd.DataFrame(rows).to_csv(path,index=False)
    np.savez_compressed(output_dir/"f3_diagnostic_ensemble_predictions.npz",
                        times=times.astype(str),truth=truth.astype(np.float32),**pred_archive)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--include-reference", action="store_true",
                        help="use legacy reference bundles and label them as references")
    parser.add_argument("--evaluate-f3", action="store_true",
                        help="apply saved F1/F2 weights to existing F3 bundles (diagnostic only)")
    args = parser.parse_args()
    if args.evaluate_f3:
        print(evaluate_f3(args.output_dir))
    else:
        result = run(args.input_dir, args.output_dir, args.include_reference)
        print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
