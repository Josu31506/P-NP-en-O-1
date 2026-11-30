"""Controlled F1/F2 comparison for M0--M4; outputs are private/ignored."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.models.cnn import CNN
from train.models.cnn_terrain import CNNTerrain, clear_terrain_cache, prepare_terrain_cache
from train.models.resnet_terrain import ResNetTerrain
from train.models.terrain_transformer import TerrainTransformer
from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "advanced_terrain_comparison"


def candidates(best_config_path: Path):
    best = json.loads(best_config_path.read_text(encoding="utf-8"))
    m2 = {k: best[k] for k in ("epochs", "width", "batch_size", "lr", "weight_decay")}
    return [
        ("M0_CNN_original", CNN, {"width": 64, "epochs": 40, "batch_size": 32,
                                  "lr": .002, "weight_decay": .0001, "val_frac": 0.0}),
        ("M1_geometry_40", CNNTerrain, {"width": 64, "epochs": 40, "batch_size": 32,
                                       "lr": .002, "weight_decay": .0001, "val_frac": 0.0,
                                       "terrain_set": "terrain_geometry"}),
        ("M2_optuna_trial26", CNNTerrain, {**m2, "val_frac": 0.0,
                                           "terrain_set": "terrain_geometry"}),
        ("M3_resnet_reference", ResNetTerrain, {"width": 64, "encoder_blocks": 2,
              "decoder_blocks": 2, "normalization": "none", "dropout": 0.0,
              "epochs": 40, "batch_size": 32, "lr": .002, "weight_decay": .0001,
              "val_frac": 0.0}),
        ("M4_transformer_reference", TerrainTransformer, {"embedding_dim": 64,
              "attention_heads": 4, "transformer_layers": 2, "mlp_ratio": 2,
              "decoder_width": 64, "decoder_blocks": 2, "dropout": 0.0,
              "positional_encoding": "geographic", "epochs": 40, "batch_size": 32,
              "lr": .002, "weight_decay": .0001, "val_frac": 0.0}),
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds", nargs="+", choices=("F1","F2","F3","F4"), default=("F1","F2"))
    p.add_argument("--seeds", type=int, nargs="+", default=(0,))
    p.add_argument("--device", choices=("auto","cuda","cpu"), default="auto")
    p.add_argument("--epochs-cap", type=int, default=None,
                   help="acota épocas sólo para smoke tests; no usar esos scores para ranking")
    p.add_argument("--best-config", type=Path, default=ROOT/"train/outputs/cnn_terrain_hpo_50/best_config.json")
    p.add_argument("--output-dir", type=Path, default=OUT)
    args=p.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    device="cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device)
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA no disponible")
    train,_=load_data(); folds=dict(make_folds(train,args.folds))
    prepare_terrain_cache(train,("terrain_geometry",))
    rows=[]
    for name,cls,base_cfg in candidates(args.best_config):
        for fold_name,split in folds.items():
            for seed in args.seeds:
                cfg={**base_cfg,"seed":seed,"device":device}
                if args.epochs_cap is not None:
                    if args.epochs_cap < 1: raise ValueError("--epochs-cap debe ser positivo")
                    cfg["epochs"]=min(int(cfg["epochs"]),args.epochs_cap)
                model=cls(**cfg)
                if device=="cuda": torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter(); model.fit(split); fit_s=time.perf_counter()-t
                t=time.perf_counter(); pred=model.predict(split); predict_s=time.perf_counter()-t
                idx=split.eval_indices; truth=split.Y[idx]; times=split.times[idx]
                clim=climatology(split.Y[split.train_indices],split.times[split.train_indices])
                all_m=evaluate(pred,truth,times,clim); h3=evaluate(pred,truth,times,clim,hours=range(0,24,3))
                row={"model":name,"fold":fold_name,"seed":seed,"score":all_m["score"],
                     "score_3h":h3["score"],"fit_seconds":fit_s,"predict_seconds":predict_s,
                     "parameters":sum(q.numel() for q in model.net_.parameters()) if hasattr(model,"net_") else sum(q.numel() for q in model.parameters()),
                     "peak_vram_bytes":torch.cuda.max_memory_allocated() if device=="cuda" else None,
                     "config_json":json.dumps(cfg,sort_keys=True)}
                for met,source_key,target_key in (
                    (all_m,"rmse","rmse"),(all_m,"ratio","ratio"),(all_m,"bias","bias"),
                    (h3,"rmse","rmse_3h"),(h3,"ratio","ratio_3h"),(h3,"bias","bias_3h")):
                    row.update({f"{target_key}_{v}":x for v,x in met[source_key].items()})
                rows.append(row)
                np.savez_compressed(args.output_dir/f"{name}_{fold_name}_seed{seed}_predictions.npz",
                                    prediction=pred.astype(np.float32),truth=truth.astype(np.float32),
                                    times=times.astype(str))
                print(f"{name} {fold_name} seed={seed} score_3h={h3['score']:.6f} fit={fit_s:.1f}s vram={row['peak_vram_bytes']}",flush=True)
                del model,pred; import gc; gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
    comparison=pd.DataFrame(rows)
    comparison.to_csv(args.output_dir/"architecture_comparison.csv",index=False)
    grouped=comparison.groupby("model",as_index=False).agg(
        mean_score_3h=("score_3h","mean"),std_score_3h=("score_3h","std"),
        mean_fit_seconds=("fit_seconds","mean"),parameters=("parameters","first"),
        peak_vram_bytes=("peak_vram_bytes","max"))
    summary={"folds":args.folds,"seeds":args.seeds,"device":device,
        "epochs_cap":args.epochs_cap,"smoke_only":args.epochs_cap is not None,
        "f3_used_for_selection":False,"f4_role":"diagnostic only; overlaps F3",
        "previous_f3_exposure":"F3 has been consulted in prior research and is not independent",
        "results":grouped.where(pd.notna(grouped),None).to_dict(orient="records")}
    (args.output_dir/"architecture_experiment_summary.json").write_text(
        json.dumps(summary,indent=2,default=lambda x:int(x) if isinstance(x,np.integer) else float(x)),encoding="utf-8")
    (args.output_dir/"comparison_metadata.json").write_text(json.dumps({
      "folds":args.folds,"seeds":args.seeds,"device":device,
      "epochs_cap":args.epochs_cap,"smoke_only":args.epochs_cap is not None,
      "epochs_cap":args.epochs_cap,"smoke_only":args.epochs_cap is not None,
      "selection_warning":"F3 was consulted in earlier research and is not independent; F4 overlaps F3; neither is an HPO objective.",
      "m2_config_source":str(args.best_config)},indent=2),encoding="utf-8")
    clear_terrain_cache()

if __name__=="__main__": main()
