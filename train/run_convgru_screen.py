"""Fixed, paired F1/F2 first ConvGRU screen; outputs remain private."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from train.models.convgru_terrain import ConvGRUTerrain
from train.utils.data import VARS, load_data, make_folds
from train.utils.metrics import evaluate

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"train"/"outputs"/"spatiotemporal"


def main():
    if not torch.cuda.is_available(): raise RuntimeError("ConvGRU screen requires CUDA")
    train,_=load_data(); rows=[]
    for fold,split in make_folds(train,["F1","F2"]):
        cfg={"width":64,"epochs":40,"batch_size":32,"lr":.002,"weight_decay":.0001,
             "val_frac":0.,"seed":0,"device":"cuda","terrain_set":"terrain_geometry",
             "window_hours":3,"use_availability_mask":True}
        model=ConvGRUTerrain(**cfg); torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter();model.fit(split);fit_s=time.perf_counter()-t
        t=time.perf_counter();pred=model.predict(split);torch.cuda.synchronize();infer_s=time.perf_counter()-t
        metric=evaluate(pred,split.Y_eval,split.times_eval,model.clim_,hours=range(0,24,3))
        params=sum(p.numel() for p in model.net_.parameters())
        dest=OUT/"predictions"/f"ConvGRU_{fold}_seed0.npz";dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,prediction=pred.astype(np.float32),truth=split.Y_eval.astype(np.float32),times=split.times_eval.astype(str))
        row={"model":"ConvGRU","fold":fold,"seed":0,"window_hours":3,"score_3h":metric["score"],
             "fit_seconds":fit_s,"predict_seconds":infer_s,"peak_vram_bytes":torch.cuda.max_memory_allocated(),
             "parameter_count":params,"prediction_path":str(dest.relative_to(ROOT)),"config":json.dumps(cfg,sort_keys=True)}
        row.update({f"rmse_3h_{v}":metric["rmse"][v] for v in VARS});rows.append(row)
        print(json.dumps(row,separators=(",",":")),flush=True)
        del model,pred;torch.cuda.empty_cache()
    import pandas as pd
    OUT.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(OUT/"spatiotemporal_results.csv",index=False)


if __name__=="__main__":main()
