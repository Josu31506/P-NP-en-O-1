"""Evaluate a fixed candidate mixture with frozen E05 weights (private output)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"train"/"outputs"/"spatiotemporal"
MODEL_FILES={
 "M1": lambda f: ROOT/"train"/"outputs"/"advanced_terrain_comparison"/f"M1_geometry_40_{f}_seed0_predictions.npz",
 "M2": lambda f: ROOT/"train"/"outputs"/"advanced_terrain_comparison"/f"M2_optuna_trial26_{f}_seed0_predictions.npz",
 "M3": lambda f: ROOT/"train"/"outputs"/"terrain_ensemble"/"model_predictions"/f"M3_resnet_hpo_trial11_{f}_seed0_predictions.npz",
 "M4": lambda f: ROOT/"train"/"outputs"/"terrain_ensemble"/"model_predictions"/f"M4_transformer_hpo_trial17_{f}_seed0_predictions.npz",
}


def main():
    cfg=json.loads((ROOT/"train"/"outputs"/"terrain_ensemble"/"frozen_ensemble_configs.json").read_text(encoding="utf-8"))["E05_all_per_variable_simplex"]
    weights=np.asarray(cfg["weights_fit_jointly_F1_F2"],dtype=np.float64)
    if weights.shape!=(4,4): raise ValueError(f"unexpected E05 weight shape {weights.shape}")
    train,_=load_data();rows=[]
    for fold,split in make_folds(train,["F1","F2"]):
        loaded=[]
        for model in ("M1","M2","M3","M4"):
            z=np.load(MODEL_FILES[model](fold));loaded.append(z)
        ref=loaded[0];times=ref["times"].astype(str);truth=ref["truth"]
        if not np.array_equal(times,split.times[split.eval_indices]) or not np.array_equal(truth,split.Y[split.eval_indices]):
            raise ValueError(f"E05 predictions misaligned for {fold}")
        for model,z in zip(("M1","M2","M3","M4"),loaded):
            if not np.array_equal(z["times"].astype(str),times) or not np.array_equal(z["truth"],truth):
                raise ValueError(f"cached truth/timestamps mismatch for {model}/{fold}")
        e05=np.stack([z["prediction"].astype(np.float64) for z in loaded])
        base=np.stack([np.einsum("m,mthw->thw",weights[v],e05[..., v]) for v in range(4)],axis=-1)
        cand=np.load(OUTPUT/"predictions"/f"ConvGRU_{fold}_seed0.npz")
        if not np.array_equal(cand["times"].astype(str),times) or not np.array_equal(cand["truth"],truth):
            raise ValueError(f"ConvGRU truth/timestamps mismatch for {fold}")
        candidate=cand["prediction"].astype(np.float64)
        clim=climatology(train.Y[split.train_indices],split.times[split.train_indices])
        corr={v:float(np.corrcoef((base[...,i]-truth[...,i]).reshape(-1),(candidate[...,i]-truth[...,i]).reshape(-1))[0,1]) for i,v in enumerate(("RH","T","U","V"))}
        for alpha in (0.,.1,.2,.3,.5,1.):
            mixture=(1-alpha)*base+alpha*candidate
            metric=evaluate(mixture,truth,times,clim,hours=range(0,24,3))
            rows.append({"fold":fold,"candidate":"ConvGRU","candidate_weight":alpha,"score_3h":metric["score"],
                         "error_correlation_by_variable":json.dumps(corr,sort_keys=True),
                         **{f"rmse_3h_{v}":metric["rmse"][v] for v in ("RH","T","U","V")}})
    OUTPUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT/"incremental_ensemble_results.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":main()
