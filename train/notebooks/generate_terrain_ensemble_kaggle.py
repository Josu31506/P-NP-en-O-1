"""Generate an offline Kaggle notebook for CSV blending or standalone training."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

NOTEBOOKS=(Path(__file__).resolve().parent/"terrain_ensemble_kaggle.ipynb",
           Path(__file__).resolve().parent/"terrain_ensemble_kaggle_v2.ipynb")
SOURCES=(
 "feature_engineering/__init__.py","feature_engineering/config.py",
 "feature_engineering/terrain_features.py","feature_engineering/landform_classifier.py",
 "feature_engineering/build_features.py","feature_engineering/feature_sets.py",
 "feature_engineering/boundary_features.py","feature_engineering/hessian_features.py",
 "train/__init__.py","train/models/__init__.py","train/models/base.py",
 "train/models/cnn_terrain.py",
 "train/models/resnet_terrain.py","train/models/terrain_advanced.py",
 "train/models/terrain_transformer.py","train/utils/__init__.py",
 "train/utils/data.py","train/utils/metrics.py","train/utils/common.py",
)


def _config(path: str, fallback: dict) -> dict:
    p=ROOT/path
    if not p.exists(): return fallback
    doc=json.loads(p.read_text(encoding="utf-8"))
    return doc.get("config",doc)


def _cell(source: str, kind="code"):
    if kind=="markdown": return {"cell_type":"markdown","metadata":{},"source":source.splitlines(keepends=True)}
    return {"cell_type":"code","execution_count":None,"id":hashlib.sha1(source.encode()).hexdigest()[:12],
            "metadata":{},"outputs":[],"source":source.splitlines(keepends=True)}


def main():
    common={"epochs":40,"batch_size":32,"lr":.002,"weight_decay":.0001,"val_frac":0.0,"seed":0,"device":"auto"}
    m1={**common,"width":64,"terrain_set":"terrain_geometry"}
    m2=_config("train/outputs/cnn_terrain_hpo_50/best_config.json",{**common,"width":128,"epochs":100,"batch_size":64,
         "lr":.0003049543880269472,"weight_decay":.0014291961380649045,"terrain_set":"terrain_geometry"})
    m2={k:m2[k] for k in ("epochs","width","batch_size","lr","weight_decay","terrain_set") if k in m2}
    # The stored finalist was evaluated with train_seed=0 and val_frac=0.0.
    m2.update({"seed":0,"val_frac":0.0,"device":"auto"})
    m3=_config("train/outputs/advanced_terrain_hpo/resnet/resnet_best_config.json",{**common,"width":32,"epochs":70,"batch_size":64,
         "lr":.0013178098369042584,"weight_decay":2.9178272754933623e-05,"encoder_blocks":2,"decoder_blocks":4,
         "normalization":"none","dropout":.18653965556040036})
    m4=_config("train/outputs/advanced_terrain_hpo/transformer/transformer_best_config.json",{**common,"embedding_dim":64,
         "attention_heads":8,"transformer_layers":1,"mlp_ratio":4,"decoder_width":96,"decoder_blocks":1,
         "dropout":.16727386652705786,"positional_encoding":"geographic","epochs":82,"batch_size":64,
         "lr":.0005627653891530769,"weight_decay":7.997501408611187e-05})
    if "device" not in m3: m3["device"]="auto"
    if "device" not in m4: m4["device"]="auto"
    if "seed" not in m3: m3["seed"]=0
    if "seed" not in m4: m4["seed"]=0
    # Never embed local fitted coefficients or predictions in a public notebook.
    # Users may supply their own reviewed, authorized weights in the config cell.
    model_weights=[0.25,0.25,0.25,0.25]
    sources=load_bundled_sources(ROOT, SOURCES)
    config="""# Configuration cell — choose one mode and review model weights/configs
MODE = "combine_submissions"  # combine_submissions | train_standalone
INPUT_SUBMISSIONS = ["/kaggle/input/submission-a/submission.csv", "/kaggle/input/submission-b/submission.csv"]
ENSEMBLE_WEIGHTS = [0.5, 0.5]  # shared OR shape (4, number_of_submissions), order RH,T,U,V
OUTPUT_CSV = "/kaggle/working/terrain_ensemble_submission.csv"
SAVE_PRIVATE_CHECKPOINTS = False
MODEL_SPECS = """+repr([
        {"name":"M1_geometry40","module":"train.models.cnn_terrain","class":"CNNTerrain","config":m1},
        {"name":"M2_geometry_hpo26","module":"train.models.cnn_terrain","class":"CNNTerrain","config":m2},
        {"name":"M3_resnet_hpo11","module":"train.models.resnet_terrain","class":"ResNetTerrain","config":m3},
        {"name":"M4_transformer_hpo17","module":"train.models.terrain_transformer","class":"TerrainTransformer","config":m4},
    ])+"""
MODEL_WEIGHTS = """+repr(model_weights)+"""
"""
    cells=[
      _cell("# Terrain ensemble submission helper\\n\\nOffline notebook: it can blend precomputed Kaggle CSVs or train configured models from the attached official dataset.","markdown"),
      _cell(config),
      _cell("""import os, sys, time, json, importlib
from pathlib import Path
import numpy as np, pandas as pd, torch
if not torch.cuda.is_available(): print("CUDA unavailable; running on CPU")
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT=Path("/kaggle/input") if Path("/kaggle/input").exists() else Path.cwd()/"data"
NEEDED={"train.npz","test.npz","static.npz","sample_submission.csv"}
DATA_CANDIDATES=[p for p in [DATA_ROOT,*([d for d in DATA_ROOT.rglob("*") if d.is_dir()] if DATA_ROOT.exists() else [])]
                 if p.is_dir() and NEEDED.issubset({q.name for q in p.iterdir() if q.is_file()})]
if len(DATA_CANDIDATES)!=1: raise RuntimeError(f"Expected one official-data directory; found {DATA_CANDIDATES}")
DATA_DIR=DATA_CANDIDATES[0]
WORK=Path("/kaggle/working/terrain_ensemble_source") if Path("/kaggle/working").exists() else Path.cwd()/"terrain_ensemble_source"
WORK.mkdir(parents=True,exist_ok=True)
BUNDLED="""+repr(sources)+"""
for rel,src in BUNDLED.items():
    path=WORK/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(src,encoding="utf-8")
sys.path.insert(0,str(WORK));os.environ["DATA_DIR"]=str(DATA_DIR)
sample=pd.read_csv(DATA_DIR/"sample_submission.csv")
assert sample.columns.tolist()==["id","RH","T","U","V"] and len(sample)==646800 and sample.id.is_unique
print({"device":DEVICE,"gpu":torch.cuda.get_device_name(0) if DEVICE=="cuda" else None,"data":str(DATA_DIR),"sample_rows":len(sample)})
"""),
      _cell("""def validate_submission(frame, reference_ids):
    if frame.columns.tolist()!=["id","RH","T","U","V"]: raise ValueError("Incorrect submission columns/order")
    if len(frame)!=646800 or not frame.id.is_unique: raise ValueError("Expected 646800 unique IDs")
    if not np.array_equal(frame.id.astype(str).to_numpy(),reference_ids.astype(str).to_numpy()): raise ValueError("Submission IDs/order differ")
    if not np.isfinite(frame[["RH","T","U","V"]].to_numpy()).all(): raise ValueError("Non-finite submission values")

def validate_simplex_weights(weights, n_members, *, per_variable=False):
    w=np.asarray(weights,dtype=np.float64)
    expected=(4,n_members) if per_variable else (n_members,)
    if w.shape not in {(n_members,), (4,n_members)}:
        raise ValueError(f"weights must have shape ({n_members},) or (4,{n_members})")
    if not np.isfinite(w).all() or np.any(w<0):
        raise ValueError("weights must be finite and non-negative")
    sums=w.sum(axis=-1)
    if not np.allclose(sums,1.0,rtol=0,atol=1e-8):
        raise ValueError("each shared/per-variable weight vector must sum to one")
    return w

if MODE=="combine_submissions":
    w=validate_simplex_weights(ENSEMBLE_WEIGHTS,len(INPUT_SUBMISSIONS))
    frames=[pd.read_csv(path) for path in INPUT_SUBMISSIONS]
    for f in frames: validate_submission(f,sample.id)
    stacked=np.stack([f[["RH","T","U","V"]].to_numpy(dtype=np.float64) for f in frames])
    if w.ndim==1:
        values=np.einsum("m,mtv->tv",w,stacked)
    else:
        values=np.stack([np.einsum("m,mt->t",w[v],stacked[:,:,v]) for v in range(4)],axis=-1)
    result=pd.DataFrame({"id":sample.id.astype(str)})
    result[["RH","T","U","V"]]=np.round(values,3)
    validate_submission(result,sample.id)
    result.to_csv(OUTPUT_CSV,index=False)
    print("Wrote blended submission",OUTPUT_CSV)
elif MODE=="train_standalone":
    from train.utils.data import load_data
    train_split,test_split=load_data()
    preds=[];names=[];metrics=[]
    for spec in MODEL_SPECS:
        cls=getattr(importlib.import_module(spec["module"]),spec["class"])
        cfg=dict(spec["config"]);cfg["device"]=DEVICE;cfg["val_frac"]=0.0
        model=cls(**cfg);started=time.perf_counter();model.fit(train_split);fit_seconds=time.perf_counter()-started
        pred=model.predict(test_split)
        assert pred.shape==(len(test_split),70,35,4) and np.isfinite(pred).all()
        preds.append(pred);names.append(spec["name"])
        metrics.append({"model":spec["name"],"config":cfg,"fit_seconds":fit_seconds,
                        "epochs":len(getattr(model,"training_history_",[])),
                        "peak_vram_bytes":torch.cuda.max_memory_allocated() if DEVICE=="cuda" else None})
        if SAVE_PRIVATE_CHECKPOINTS: model.save(Path("/kaggle/working")/(spec["name"]+"_private.pt"))
        del model;torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if len(preds)!=len(MODEL_SPECS): raise ValueError("predictions must align with model specs")
    w=validate_simplex_weights(MODEL_WEIGHTS,len(preds))
    if w.ndim==1:
        pred=np.einsum("m,mthwv->thwv",w,np.stack(preds))
    else:
        stack=np.stack(preds)
        pred=np.stack([np.einsum("m,mthw->thw",w[v],stack[...,v]) for v in range(4)],axis=-1)
    parts=sample.id.astype(str).str.extract(r"^(\\d{10})_(\\d+)_(\\d+)$")
    time_pos={str(t):i for i,t in enumerate(test_split.times)}; ti=parts[0].map(time_pos)
    if parts.isna().any().any() or ti.isna().any(): raise ValueError("Invalid/unmapped sample ID")
    r=parts[1].astype(int).to_numpy();c=parts[2].astype(int).to_numpy()
    result=pd.DataFrame({"id":sample.id.astype(str)})
    for j,v in enumerate(("RH","T","U","V")): result[v]=pred[ti.to_numpy(dtype=int),r,c,j].round(3)
    validate_submission(result,sample.id);result.to_csv(OUTPUT_CSV,index=False)
    Path("/kaggle/working/terrain_ensemble_training_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print("Wrote standalone ensemble",OUTPUT_CSV,"models",names)
else: raise ValueError(f"Unknown MODE={MODE}")
"""),
    ]
    doc={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
         "language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
    rendered=json.dumps(doc,indent=1,ensure_ascii=False)+"\n"
    for notebook in NOTEBOOKS:
        notebook.write_text(rendered,encoding="utf-8")
        print("Wrote",notebook)

if __name__=="__main__": main()
