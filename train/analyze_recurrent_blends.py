"""Evaluate whether ConvLSTM/Conv3D add value to frozen E05 on F1/F2."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from train.analyze_temporal_blends import ENSEMBLE, OUT, _base_prediction, _read
from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT=Path(__file__).resolve().parents[1]
PRED=OUT/"temporal_architectures"
ALPHAS=(0.0,.05,.10,.15,.20,.25)

def run():
    config=json.loads((ENSEMBLE/"frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    weights=np.asarray(config["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"],dtype=np.float64)
    train,_=load_data(); splits=dict(make_folds(train,["F1","F2"]))
    rows=[]
    for fold,split in splits.items():
        base,truth,times=_base_prediction("E05",fold,weights)
        clim=climatology(split.Y_train,split.times_train)
        for model in ("ConvLSTM","Conv3D"):
            candidate,ct,ctime=_read(PRED/f"{model}_{fold}_seed0.npz")
            if not np.array_equal(truth,ct) or not np.array_equal(times,ctime):
                raise ValueError(f"fold alignment mismatch for {model}/{fold}")
            for alpha in ALPHAS:
                score=evaluate((1-alpha)*base+alpha*candidate,truth,times,clim,hours=range(0,24,3))["score"]
                rows.append({"model":model,"fold":fold,"alpha":alpha,"score_3h":score})
    frame=pd.DataFrame(rows); frame.to_csv(OUT/"recurrent_blend_grid.csv",index=False); return frame

if __name__=="__main__": print(f"Wrote {len(run())} private recurrent blend evaluations")
