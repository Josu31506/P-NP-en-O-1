"""P00-P10 screening for causal physics-guided input features (private outputs)."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.models.cnn_terrain import prepare_terrain_cache, clear_terrain_cache
from train.models.physics_guided_cnn import PhysicsGuidedCNN
from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"train/outputs/physics_guided_screen"
GROUPS={"P00":"none","P01":"wind","P02":"thermodynamic",
        "P03":"gradients_advection","P04":"temporal",
        "P05":"wind_thermodynamic","P06":"wind_gradients",
        "P07":"thermodynamic_gradients","P08":"full",
        "P09":"orographic","P10":"full_orographic"}


def run(groups, folds, epochs, seed, device, output_dir):
    output_dir.mkdir(parents=True,exist_ok=True)
    train,_=load_data(); fold_map=dict(make_folds(train,folds))
    prepare_terrain_cache(train,("terrain_geometry",))
    rows=[]
    for group in groups:
        feature_set=GROUPS[group]
        for fold,split in fold_map.items():
            model=PhysicsGuidedCNN(width=64,epochs=epochs,batch_size=32,lr=.002,
                weight_decay=.0001,val_frac=0.,seed=seed,device=device,
                terrain_set="terrain_geometry",dynamic_features=feature_set)
            if device=="cuda": torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter(); model.fit(split); fit_s=time.perf_counter()-started
            started=time.perf_counter(); pred=model.predict(split); predict_s=time.perf_counter()-started
            idx=split.eval_indices; truth=split.Y[idx]; times=split.times[idx]
            clim=climatology(split.Y[split.train_indices],split.times[split.train_indices])
            all_metrics=evaluate(pred,truth,times,clim)
            h3=evaluate(pred,truth,times,clim,hours=range(0,24,3))
            row={"group":group,"dynamic_features":feature_set,"fold":fold,"seed":seed,
                 "score_3h":h3["score"],"score":all_metrics["score"],"fit_seconds":fit_s,
                 "predict_seconds":predict_s,"peak_vram_bytes":torch.cuda.max_memory_allocated() if device=="cuda" else None,
                 "dynamic_feature_count":len(model.dynamic_feature_names_),
                 "orographic_feature_count":len(model.orographic_feature_names_),
                 "feature_count":len(model.dynamic_feature_names_)+len(model.orographic_feature_names_),
                 "config":json.dumps(model.config,sort_keys=True)}
            for k,v in h3["rmse"].items(): row[f"rmse_3h_{k}"]=v
            rows.append(row)
            np.savez_compressed(output_dir/f"{group}_{fold}_seed{seed}_predictions.npz",
                prediction=pred.astype(np.float32),truth=truth.astype(np.float32),times=times.astype(str))
            print(f"{group} {fold} score_3h={h3['score']:.6f} fit={fit_s:.1f}s vram={row['peak_vram_bytes']}",flush=True)
            del model,pred;gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(output_dir/"screen_metrics.csv",index=False)
    (output_dir/"screen_metadata.json").write_text(json.dumps({"groups":groups,"folds":folds,
       "epochs":epochs,"seed":seed,"device":device,"F3_used_for_selection":False,
       "selection_status":"F1/F2 screening is exploratory and correlated with previous HPO"},indent=2),encoding="utf-8")
    clear_terrain_cache();return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups",nargs="+",choices=tuple(GROUPS),default=tuple(GROUPS))
    p.add_argument("--folds",nargs="+",choices=("F1","F2"),default=("F1","F2"))
    p.add_argument("--epochs",type=int,default=40);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--output-dir",type=Path,default=OUT)
    a=p.parse_args()
    if a.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    print(run(a.groups,a.folds,a.epochs,a.seed,a.device,a.output_dir).to_string(index=False))

if __name__=="__main__":main()
