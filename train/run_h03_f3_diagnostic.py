"""Fit H03 on F3 only after freezing its F1/F2 exploratory blend choice."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch
from train.models.cnn_terrain import CNNTerrain,prepare_terrain_cache
from train.utils.data import load_data,make_folds
from train.utils.metrics import evaluate

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"train"/"outputs"/"phase_6_1"/"terrain_heads"
def run():
    if not torch.cuda.is_available(): raise RuntimeError("H03 F3 diagnostic requires CUDA")
    cfg=json.loads((ROOT/"train"/"outputs"/"cnn_terrain_hpo_50"/"best_config.json").read_text(encoding="utf-8"))
    config={k:cfg[k] for k in ("epochs","width","batch_size","lr","weight_decay","terrain_set")}
    config.update(seed=0,device="cuda",val_frac=0.0,head_id="H03")
    train,_=load_data(); split=next(s for n,s in make_folds(train,["F3"]) if n=="F3")
    prepare_terrain_cache(split,(config["terrain_set"],)); model=CNNTerrain(**config)
    torch.cuda.reset_peak_memory_stats(); started=time.perf_counter(); model.fit(split); fit=time.perf_counter()-started
    started=time.perf_counter(); pred=model.predict(split).astype(np.float32,copy=False); torch.cuda.synchronize(); infer=time.perf_counter()-started
    metric=evaluate(pred,split.Y_eval,split.times_eval,model.clim_,hours=range(0,24,3))
    path=OUT/"H03_F3_seed0.npz"; np.savez_compressed(path,prediction=pred,truth=split.Y_eval.astype(np.float32),times=split.times_eval.astype(str))
    result={"fold":"F3","model":"H03","score_3h":metric["score"],"rmse_3h":metric["rmse"],"fit_seconds":fit,"predict_seconds":infer,"peak_vram_bytes":int(torch.cuda.max_memory_allocated()),"parameter_count":sum(p.numel() for p in model.net_.parameters()),"frozen_E05_blend_alpha":0.25}
    (OUT/"h03_f3_diagnostic.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(result,separators=(",",":")))
if __name__=="__main__": run()
