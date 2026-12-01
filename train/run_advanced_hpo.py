"""Optuna search and seed-based finalist evaluation for advanced terrain models.

Examples:
  python -m train.run_advanced_hpo --architecture resnet --trials 50
  python -m train.run_advanced_hpo --architecture transformer --trials 2 --folds F1
  python -m train.run_advanced_hpo --architecture resnet --mode finalists

The SQLite study and all derived outputs stay under ignored train/outputs/.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import optuna
import pandas as pd
import torch

from train.models.cnn_terrain import clear_terrain_cache, prepare_terrain_cache
from train.models.resnet_terrain import ResNetTerrain
from train.models.terrain_transformer import TerrainTransformer
from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate

LOG = logging.getLogger("advanced_terrain_hpo")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "advanced_terrain_hpo"
MODELS = {"resnet": ResNetTerrain, "transformer": TerrainTransformer}


def suggest(trial: optuna.Trial, architecture: str) -> dict:
    common = {
        "epochs": trial.suggest_int("epochs", 20, 120),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "lr": trial.suggest_float("lr", 1e-4, 5e-3 if architecture == "resnet" else 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "val_frac": 0.0,
    }
    if architecture == "resnet":
        common.update(width=trial.suggest_categorical("width", [32, 48, 64, 96, 128]),
                      encoder_blocks=trial.suggest_int("encoder_blocks", 1, 4),
                      decoder_blocks=trial.suggest_int("decoder_blocks", 1, 4),
                      normalization=trial.suggest_categorical("normalization", ["none", "groupnorm"]),
                      dropout=trial.suggest_float("dropout", 0.0, 0.2))
    else:
        dim = trial.suggest_categorical("embedding_dim", [32, 64, 96, 128])
        heads = trial.suggest_categorical("attention_heads", [2, 4, 8])
        # A sampled incompatible pair is rejected deterministically and Optuna marks it failed.
        if dim % heads:
            raise optuna.TrialPruned(f"embedding_dim={dim} no divisible por attention_heads={heads}")
        common.update(embedding_dim=dim, attention_heads=heads,
                      transformer_layers=trial.suggest_int("transformer_layers", 1, 4),
                      mlp_ratio=trial.suggest_categorical("mlp_ratio", [2, 4]),
                      decoder_width=trial.suggest_categorical("decoder_width", [32, 64, 96, 128]),
                      decoder_blocks=trial.suggest_int("decoder_blocks", 1, 3),
                      dropout=trial.suggest_float("dropout", 0.0, 0.2),
                      positional_encoding=trial.suggest_categorical("positional_encoding", ["geographic", "learned_2d"]))
    return common


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _metrics(model, split, device):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter(); model.fit(split); fit_s = time.perf_counter() - started
    started = time.perf_counter(); pred = model.predict(split); pred_s = time.perf_counter() - started
    idx = split.eval_indices; target = split.Y[idx]; times = split.times[idx]
    clim = climatology(split.Y[split.train_indices], split.times[split.train_indices])
    full = evaluate(pred, target, times, clim)
    h3 = evaluate(pred, target, times, clim, hours=range(0, 24, 3))
    return {"score": full["score"], "score_3h": h3["score"], "rmse": full["rmse"],
            "ratio": full["ratio"], "bias": full["bias"], "rmse_3h": h3["rmse"],
            "ratio_3h": h3["ratio"], "bias_3h": h3["bias"], "fit_seconds": fit_s,
            "predict_seconds": pred_s, "parameters": sum(p.numel() for p in model.net_.parameters()),
            "peak_vram_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "prediction": pred}


def _uri(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + quote(path.resolve().as_posix(), safe="/:")


def _references(architecture: str) -> list[dict]:
    common = {"epochs": 40, "batch_size": 32, "lr": .002, "weight_decay": .0001, "val_frac": 0.0}
    if architecture == "resnet":
        geometry_40 = {**common, "width": 64, "encoder_blocks": 2, "decoder_blocks": 2,
                       "normalization": "none", "dropout": 0.0}
        trial26 = {**common, "epochs": 100, "batch_size": 64,
                   "lr": 0.0003049543880269472, "weight_decay": 0.0014291961380649045,
                   "width": 128, "encoder_blocks": 2, "decoder_blocks": 2,
                   "normalization": "none", "dropout": 0.0}
    else:
        geometry_40 = {**common, "embedding_dim": 64, "attention_heads": 4,
                       "transformer_layers": 2, "mlp_ratio": 2, "decoder_width": 64,
                       "decoder_blocks": 2, "dropout": 0.0, "positional_encoding": "geographic"}
        trial26 = {**common, "epochs": 100, "batch_size": 64,
                   "lr": 0.0003049543880269472, "weight_decay": 0.0014291961380649045,
                   "embedding_dim": 128, "attention_heads": 8, "transformer_layers": 2,
                   "mlp_ratio": 2, "decoder_width": 128, "decoder_blocks": 2,
                   "dropout": 0.0, "positional_encoding": "geographic"}
    return [geometry_40, trial26]


def run_search(args):
    arch_dir = args.output_dir / args.architecture
    arch_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=args.study_name, storage=_uri(args.storage),
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.search_seed),
        load_if_exists=True)
    abandoned = [t.number for t in study.get_trials(deepcopy=False)
                 if t.state == optuna.trial.TrialState.RUNNING]
    for number in abandoned:
        study.tell(number, state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        for idx, config in enumerate(_references(args.architecture)):
            study.enqueue_trial(config, user_attrs={"kind": f"controlled_reference_{idx+1}"})
    train, _ = load_data(); folds = make_folds(train, args.folds)
    prepare_terrain_cache(train, ("terrain_geometry",))
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda solicitado, pero CUDA no está disponible")

    def objective(trial):
        cfg = suggest(trial, args.architecture); result = {}
        try:
            for fold_name, split in folds:
                model = MODELS[args.architecture](**cfg, seed=args.train_seed, device=device)
                item = _metrics(model, split, device); item.pop("prediction", None)
                result[fold_name] = item
                LOG.info("%s trial %d %s score_3h=%.6f time=%.1fs", args.architecture,
                         trial.number, fold_name, item["score_3h"], item["fit_seconds"])
                del model; _cleanup()
            value = float(np.mean([result[n]["score_3h"] for n, _ in folds]))
            trial.set_user_attr("fold_metrics", result); trial.set_user_attr("config", cfg)
            trial.set_user_attr("status", "complete")
            return value
        except torch.cuda.OutOfMemoryError as exc:
            trial.set_user_attr("status", "cuda_oom"); trial.set_user_attr("error", str(exc))
            _cleanup(); return -1_000_000.0
    terminal_states = {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL,
                       optuna.trial.TrialState.PRUNED}
    attempts_done = sum(t.state in terminal_states for t in study.trials)
    # WAITING enqueued trials are consumed by optimize(n_trials=...), so don't count
    # them as already completed toward the requested total.
    target = max(0, args.trials - attempts_done)
    study.optimize(objective, n_trials=target, gc_after_trial=True)
    _cleanup(); clear_terrain_cache()
    trial_rows=[]
    for t in study.trials:
        row={"number":t.number,"state":t.state.name,"objective_mean_score_3h":t.value,
             "status":t.user_attrs.get("status",t.state.name.lower()),
             "error":t.user_attrs.get("error", ""),**t.params}
        for fold_name,metrics in t.user_attrs.get("fold_metrics",{}).items():
            row[f"score_3h_{fold_name}"]=metrics.get("score_3h")
            row[f"fit_seconds_{fold_name}"]=metrics.get("fit_seconds")
            row[f"peak_vram_bytes_{fold_name}"]=metrics.get("peak_vram_bytes")
            for metric in ("rmse","ratio","bias","rmse_3h","ratio_3h","bias_3h"):
                for variable,value in metrics.get(metric,{}).items():
                    row[f"{metric}_{fold_name}_{variable}"]=value
        trial_rows.append(row)
    pd.DataFrame(trial_rows).to_csv(arch_dir / f"{args.architecture}_hpo_trials.csv", index=False)
    complete = [t for t in study.trials if t.value is not None and t.value > -1000]
    if complete:
        best = max(complete, key=lambda t: t.value)
        config = {**best.params, "val_frac": 0.0, "seed": args.train_seed, "device": device}
        (arch_dir / f"{args.architecture}_best_config.json").write_text(json.dumps(
            {"trial_number": best.number, "objective_mean_score_3h_F1_F2": best.value,
             "config": config, "folds": args.folds, "search_seed": args.search_seed}, indent=2), encoding="utf-8")
    if len(complete) >= 10:
        try:
            importance=optuna.importance.get_param_importances(
                study,evaluator=optuna.importance.PedAnovaImportanceEvaluator())
            importance_doc={"status":"estimated","method":"PED-ANOVA","values":importance}
        except (ValueError,RuntimeError,AttributeError) as exc:
            importance_doc={"status":"unavailable","reason":f"{type(exc).__name__}: {exc}"}
    else:
        importance_doc={"status":"pending","reason":"Se requieren al menos diez trials exitosos para una estimación exploratoria."}
    (arch_dir/f"{args.architecture}_hyperparameter_importance.json").write_text(
        json.dumps(importance_doc,indent=2),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    finished=[t for t in study.trials if t.value is not None]
    if finished:
        ax.plot([t.number for t in finished],[t.value for t in finished],"o-",alpha=.75)
        ax.set(xlabel="Trial",ylabel="Mean score_3h F1/F2",title=f"{args.architecture} Optuna")
    fig.savefig(arch_dir/f"{args.architecture}_optimization_history.png",dpi=140); plt.close(fig)
    (arch_dir / "search_summary.json").write_text(json.dumps({
        "architecture": args.architecture, "study_name": args.study_name,
        "trials_total": len(study.trials), "complete_successful": len(complete),
        "trials_remaining_to_target": max(0, args.trials-sum(t.state in terminal_states for t in study.trials)),
        "target_trials": args.trials, "folds": args.folds, "device": device,
        "objective": "mean(score_3h on F1,F2)", "f3_used_for_search": False,
        "sqlite": str(args.storage)}, indent=2), encoding="utf-8")
    return study


def run_finalists(args):
    arch_dir = args.output_dir / args.architecture; arch_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.load_study(study_name=args.study_name, storage=_uri(args.storage))
    valid = sorted((t for t in study.trials if t.value is not None and t.value > -1000),
                   key=lambda t: (-t.value, t.number))[:args.top_k]
    ranking = [{"rank": i+1, "trial_number": t.number, "objective_mean_score_3h_F1_F2": t.value,
                "params": t.params} for i,t in enumerate(valid)]
    (arch_dir / "finalist_ranking.json").write_text(json.dumps({
        "ranking_frozen_before_F3": True, "ranking": ranking}, indent=2), encoding="utf-8")
    train,_=load_data(); folds=dict(make_folds(train,["F3"] + (["F4"] if args.include_f4 else [])))
    prepare_terrain_cache(train,("terrain_geometry",)); device="cuda" if args.device=="auto" and torch.cuda.is_available() else args.device
    rows=[]
    for item in ranking:
        for fold_name,split in folds.items():
            for seed in args.seeds:
                cfg={**item["params"],"val_frac":0.0,"seed":seed,"device":device}
                model=MODELS[args.architecture](**cfg)
                result=_metrics(model,split,device); pred=result.pop("prediction")
                row={"architecture":args.architecture,"trial_number":item["trial_number"],
                     "fold":fold_name,"seed":seed,**{k:v for k,v in result.items() if k not in ("rmse","ratio","bias","rmse_3h","ratio_3h","bias_3h")}}
                for key in ("rmse","ratio","bias","rmse_3h","ratio_3h","bias_3h"):
                    row.update({f"{key}_{name}":value for name,value in result[key].items()})
                rows.append(row)
                np.savez_compressed(arch_dir/f"pred_trial{item['trial_number']}_{fold_name}_seed{seed}.npz",
                                    prediction=pred.astype(np.float32), truth=split.Y[split.eval_indices],
                                    times=split.times[split.eval_indices],
                                    model_id=np.asarray(args.architecture),
                                    fold=np.asarray(fold_name),
                                    seed=np.asarray(seed,dtype=np.int64),
                                    trial_number=np.asarray(item["trial_number"],dtype=np.int64),
                                    config_json=np.asarray(json.dumps(cfg,sort_keys=True)))
                del model,pred; _cleanup()
    frame=pd.DataFrame(rows)
    frame.to_csv(arch_dir / "finalist_metrics.csv",index=False)
    numeric=[c for c in frame.columns if c.startswith(("score","rmse_","ratio_","bias_","fit_seconds","peak_vram"))]
    valid=frame.dropna(subset=["score_3h"]) if "score_3h" in frame else pd.DataFrame()
    if not valid.empty:
        grouped=valid.groupby(["trial_number","fold"])[numeric].agg(["mean","std"])
        grouped.columns=[f"{name}_{stat}" for name,stat in grouped.columns]
        grouped.reset_index().to_csv(arch_dir/"finalist_summary_by_seed.csv",index=False)
    clear_terrain_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--architecture",choices=tuple(MODELS),required=True)
    p.add_argument("--mode",choices=("search","finalists"),default="search")
    p.add_argument("--trials",type=int,default=50); p.add_argument("--study-name")
    p.add_argument("--storage",type=Path); p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--folds",nargs="+",choices=("F1","F2"),default=("F1","F2"))
    p.add_argument("--search-seed",type=int,default=0); p.add_argument("--train-seed",type=int,default=0)
    p.add_argument("--top-k",type=int,default=5); p.add_argument("--seeds",type=int,nargs="+",default=(0,1,2))
    p.add_argument("--include-f4",action="store_true"); p.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    args=p.parse_args(); args.study_name=args.study_name or f"advanced-{args.architecture}-f1f2"
    args.storage=args.storage or OUT/args.architecture/"study.sqlite3"
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    (run_search if args.mode=="search" else run_finalists)(args)


if __name__=="__main__": main()
