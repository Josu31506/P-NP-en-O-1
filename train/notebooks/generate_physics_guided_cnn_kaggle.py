"""Generate an offline Kaggle notebook for the PhysicsGuidedCNN experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
NOTEBOOK=Path(__file__).resolve().parent/"physics_guided_cnn_kaggle.ipynb"
SOURCES=(
 "feature_engineering/config.py","feature_engineering/terrain_features.py",
 "feature_engineering/landform_classifier.py","feature_engineering/build_features.py",
 "feature_engineering/feature_sets.py","feature_engineering/boundary_features.py",
 "feature_engineering/hessian_features.py",
 "feature_engineering/dynamic/__init__.py","feature_engineering/dynamic/advection_features.py",
 "feature_engineering/dynamic/dynamic_feature_sets.py","feature_engineering/dynamic/normalization.py",
 "feature_engineering/dynamic/orographic_features.py","feature_engineering/dynamic/spatial_gradients.py",
 "feature_engineering/dynamic/temporal_features.py","feature_engineering/dynamic/thermodynamic_features.py",
 "feature_engineering/dynamic/validation.py","feature_engineering/dynamic/wind_features.py",
 "train/__init__.py","train/models/base.py","train/models/cnn_terrain.py",
 "train/models/physics_guided_cnn.py","train/utils/__init__.py","train/utils/data.py",
 "train/utils/metrics.py","train/utils/common.py",
)


def _cell(source: str, kind="code"):
    if kind=="markdown": return {"cell_type":"markdown","metadata":{},"source":source.splitlines(keepends=True)}
    return {"cell_type":"code","execution_count":None,"id":hashlib.sha1(source.encode("utf-8")).hexdigest()[:12],
            "metadata":{},"outputs":[],"source":source.splitlines(keepends=True)}


def main():
    model_config={"width":64,"epochs":40,"batch_size":32,"lr":0.002,"weight_decay":0.0001,
                  "val_frac":0.0,"seed":0,"device":"auto","terrain_set":"terrain_geometry",
                  "dynamic_features":"none"}
    bundled={rel:(ROOT/rel).read_text(encoding="utf-8") for rel in SOURCES}
    bundled["feature_engineering/__init__.py"]=""
    bundled["train/models/__init__.py"]=""  # Import only the selected model; avoid importing unrelated architectures.
    config="""# Configuration — dynamic_features defaults to the untouched CNNTerrain control
MODEL_CONFIG = """+repr(model_config)+"""
OUTPUT_CSV = "/kaggle/working/physics_guided_cnn_submission.csv"
SAVE_PRIVATE_CHECKPOINT = False
"""
    cells=[
      _cell("# Physics-guided CNN submission\\n\\nOffline notebook. The first code cell is the editable model configuration. No repository clone, package installation, or network request is performed.","markdown"),
      _cell(config),
      _cell("""import os,sys,time,json
from pathlib import Path
import numpy as np,pandas as pd,torch
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
ROOT_IN=Path("/kaggle/input") if Path("/kaggle/input").exists() else Path.cwd()/"data"
REQUIRED={"train.npz","test.npz","static.npz","sample_submission.csv"}
CANDIDATES=[p for p in [ROOT_IN,*([q for q in ROOT_IN.rglob("*") if q.is_dir()] if ROOT_IN.exists() else [])]
            if p.is_dir() and REQUIRED.issubset({f.name for f in p.iterdir() if f.is_file()})]
if len(CANDIDATES)!=1: raise RuntimeError(f"Expected one dataset directory, found {CANDIDATES}")
DATA_DIR=CANDIDATES[0]
WORK=Path("/kaggle/working/physics_guided_source") if Path("/kaggle/working").exists() else Path.cwd()/"physics_guided_source"
WORK.mkdir(parents=True,exist_ok=True)
BUNDLED="""+repr(bundled)+"""
for rel,source in BUNDLED.items():
    target=WORK/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(source,encoding="utf-8")
sys.path.insert(0,str(WORK));os.environ["DATA_DIR"]=str(DATA_DIR)
from train.utils.data import load_data
train_split,test_split=load_data()
sample=pd.read_csv(DATA_DIR/"sample_submission.csv")
assert sample.columns.tolist()==["id","RH","T","U","V"] and len(sample)==646800 and sample.id.is_unique
print({"device":DEVICE,"gpu":torch.cuda.get_device_name(0) if DEVICE=="cuda" else None,
       "X":train_split.X.shape,"Y":train_split.Y.shape,"test":test_split.X.shape})
"""),
      _cell("""from train.models.physics_guided_cnn import PhysicsGuidedCNN
config=dict(MODEL_CONFIG);config["device"]=DEVICE;config["val_frac"]=0.0
model=PhysicsGuidedCNN(**config)
started=time.perf_counter();model.fit(train_split);fit_seconds=time.perf_counter()-started
pred=model.predict(test_split)
if pred.shape!=(len(test_split),70,35,4) or not np.isfinite(pred).all(): raise ValueError("Invalid model predictions")
parts=sample.id.astype(str).str.extract(r"^(\\d{10})_(\\d+)_(\\d+)$")
if parts.isna().any().any(): raise ValueError("Invalid sample IDs")
time_index={str(t):i for i,t in enumerate(test_split.times)};ti=parts[0].map(time_index)
if ti.isna().any(): raise ValueError("A sample timestamp is absent from test input")
r=parts[1].astype(np.int64).to_numpy();c=parts[2].astype(np.int64).to_numpy()
if np.any((r<0)|(r>=70)|(c<0)|(c>=35)): raise ValueError("Spatial sample index out of bounds")
submission=pd.DataFrame({"id":sample.id.astype(str)})
for j,name in enumerate(("RH","T","U","V")):submission[name]=pred[ti.to_numpy(dtype=np.int64),r,c,j].round(3)
if submission.columns.tolist()!=["id","RH","T","U","V"] or len(submission)!=646800 or not submission.id.is_unique: raise ValueError("Invalid submission schema/order")
submission.to_csv(OUTPUT_CSV,index=False)
metrics={"config":config,"fit_seconds":fit_seconds,"epochs":len(getattr(model,"training_history_",[])),
         "feature_set":config["dynamic_features"],"peak_vram_bytes":torch.cuda.max_memory_allocated() if DEVICE=="cuda" else None,
         "kaggle_score":None,"submission_rows":len(submission)}
Path("/kaggle/working/physics_guided_cnn_run.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
if SAVE_PRIVATE_CHECKPOINT:model.save(Path("/kaggle/working/physics_guided_private.pt"))
print("Saved submission",OUTPUT_CSV,"metrics",metrics)
"""),
    ]
    doc={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
         "language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
    NOTEBOOK.write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Wrote",NOTEBOOK)

if __name__=="__main__":main()
