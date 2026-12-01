"""Check whether experimental decoder heads complement frozen E05 on F1/F2."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from train.analyze_temporal_blends import ENSEMBLE, OUT, _base_prediction, _read
from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT=Path(__file__).resolve().parents[1]
HEAD_DIR=OUT/"terrain_heads"
ALPHAS=(0.0,.05,.10,.15,.20,.25)

def run():
    conf=json.loads((ENSEMBLE/"frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    weights=np.asarray(conf["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"],dtype=np.float64)
    train,_=load_data(); splits=dict(make_folds(train,["F1","F2"]))
    rows=[]
    for fold,split in splits.items():
        base,truth,times=_base_prediction("E05",fold,weights)
        clim=climatology(split.Y_train,split.times_train)
        for head in ("H01","H02","H03"):
            pred,truth2,times2=_read(HEAD_DIR/f"{head}_{fold}_seed0.npz")
            if not np.array_equal(truth,truth2) or not np.array_equal(times,times2):
                raise ValueError(f"head alignment mismatch {head}/{fold}")
            for alpha in ALPHAS:
                metric=evaluate((1-alpha)*base+alpha*pred,truth,times,clim,hours=range(0,24,3))
                rows.append({"head":head,"fold":fold,"alpha":alpha,"score_3h":metric["score"],
                             **{f"rmse_3h_{key}":value for key,value in metric["rmse"].items()}})
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"terrain_head_blends.csv",index=False)
    return frame

if __name__=="__main__":
    print(f"Wrote {len(run())} private head blend evaluations")
