"""Complete T06 seeds 1/2 for the modest F1/F2 blend contribution check."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train.models.temporal_cnn import TemporalCNN
from train.utils.data import load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "phase_6_1"
CONFIG_PATH = ROOT / "train" / "outputs" / "cnn_terrain_hpo_50" / "best_config.json"

def run():
    if not torch.cuda.is_available():
        raise RuntimeError("T06 seed extension requires CUDA")
    saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = {key: saved[key] for key in ("width", "epochs", "batch_size", "lr", "weight_decay", "terrain_set")}
    train, _ = load_data()
    rows=[]
    for seed in (1, 2):
        for fold, split in make_folds(train, ["F1", "F2"]):
            model=TemporalCNN(**config, seed=seed, device="cuda", val_frac=0.0,
                              window_hours=3, use_availability_mask=True)
            torch.cuda.reset_peak_memory_stats(); started=time.perf_counter(); model.fit(split)
            fit_seconds=time.perf_counter()-started; started=time.perf_counter()
            pred=model.predict(split).astype(np.float32,copy=False); torch.cuda.synchronize()
            predict_seconds=time.perf_counter()-started
            score=evaluate(pred,split.Y_eval,split.times_eval,model.clim_,hours=range(0,24,3))
            path=OUT/f"T06_{fold}_seed{seed}_predictions.npz"
            np.savez_compressed(path,prediction=pred,truth=split.Y_eval.astype(np.float32),
                                times=split.times_eval.astype(str),config_json=np.asarray(json.dumps({**config,"seed":seed,"window_hours":3,"loss_id":"L00"},sort_keys=True)))
            row={"model_id":"T06","fold":fold,"seed":seed,"score_3h":float(score["score"]),
                 "fit_seconds":fit_seconds,"predict_seconds":predict_seconds,
                 "peak_vram_bytes":int(torch.cuda.max_memory_allocated()),"prediction_path":str(path.relative_to(ROOT))}
            row.update({f"rmse_3h_{key}":float(value) for key,value in score["rmse"].items()})
            rows.append(row); print(json.dumps(row,separators=(",",":")),flush=True)
            del model,pred; torch.cuda.empty_cache()
    frame=pd.DataFrame(rows); frame.to_csv(OUT/"t06_extra_seeds.csv",index=False)
    return frame

if __name__=="__main__": run()
