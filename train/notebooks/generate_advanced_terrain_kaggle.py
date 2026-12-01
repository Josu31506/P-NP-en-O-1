"""Generate two standalone, offline Kaggle training notebooks.

Run from the repository root after local HPO. The notebooks embed their Python
sources and never clone this repository or download data/dependencies.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

NOTEBOOK_DIR=Path(__file__).resolve().parent
SOURCES=(
    "feature_engineering/__init__.py","feature_engineering/config.py",
    "feature_engineering/terrain_features.py","feature_engineering/landform_classifier.py",
    "feature_engineering/build_features.py","feature_engineering/feature_sets.py",
    "feature_engineering/boundary_features.py","feature_engineering/hessian_features.py",
    "train/__init__.py","train/models/__init__.py","train/models/base.py",
    "train/models/cnn.py","train/models/cnn_terrain.py","train/models/resnet_terrain.py",
    "train/models/terrain_advanced.py","train/models/terrain_transformer.py",
    "train/models/climatology.py","train/models/unet.py","train/models/vae.py",
    "train/models/vae_cnn.py","train/utils/__init__.py","train/utils/data.py",
    "train/utils/metrics.py","train/utils/common.py",
)


def code(src:str)->dict:
    return {"cell_type":"code","execution_count":None,
            "id":hashlib.sha1(src.encode("utf-8")).hexdigest()[:12],
            "metadata":{},"outputs":[],"source":src.splitlines(keepends=True)}


def config_for(architecture:str)->dict:
    config_path=ROOT/"train/outputs/advanced_terrain_hpo"/architecture/f"{architecture}_best_config.json"
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))["config"]
    common={"epochs":40,"batch_size":32,"lr":.002,"weight_decay":.0001,
            "val_frac":0.0,"seed":0,"device":"auto"}
    if architecture=="resnet":
        return {**common,"width":64,"encoder_blocks":2,"decoder_blocks":2,
                "normalization":"none","dropout":0.0}
    return {**common,"embedding_dim":64,"attention_heads":4,"transformer_layers":2,
            "mlp_ratio":2,"decoder_width":64,"decoder_blocks":2,"dropout":0.0,
            "positional_encoding":"geographic"}


def notebook(architecture:str)->dict:
    bundled=load_bundled_sources(ROOT, SOURCES)
    config=config_for(architecture)
    model_class="ResNetTerrain" if architecture=="resnet" else "TerrainTransformer"
    cells=[
      code("""# Configuration — edit before running
MODEL_CONFIG = """+repr(config)+"""
GENERATE_SUBMISSION = True
SAVE_PRIVATE_CHECKPOINT = False
FINAL_SEED = int(MODEL_CONFIG.get("seed", 0))
"""),
      code("""# Offline runtime and official-data discovery
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
if not all(__import__(name) for name in ("scipy",)):
    raise RuntimeError("SciPy no disponible en la imagen Kaggle; usar una imagen permitida que lo incluya. El notebook no accede a Internet.")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_ROOT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path(os.environ.get("DATA_DIR", Path.cwd()/"data"))
REQUIRED = {"train.npz", "test.npz", "static.npz", "sample_submission.csv"}
CANDIDATES = [p for p in [INPUT_ROOT, *([q for q in INPUT_ROOT.rglob("*") if q.is_dir()] if INPUT_ROOT.exists() else [])]
              if p.is_dir() and REQUIRED.issubset({f.name for f in p.iterdir() if f.is_file()})]
if len(CANDIDATES) != 1: raise RuntimeError(f"Se esperaba un único directorio de datos oficiales; hallados: {CANDIDATES}")
DATA_DIR = CANDIDATES[0]
sample = pd.read_csv(DATA_DIR/"sample_submission.csv")
assert sample.columns.tolist() == ["id", "RH", "T", "U", "V"]
with np.load(DATA_DIR/"static.npz", allow_pickle=False) as z:
    static = {k:z[k].copy() for k in z.files}
assert static["dem"].shape == (70,35)
print({"data":str(DATA_DIR),"torch":torch.__version__,"device":DEVICE,
       "gpu":torch.cuda.get_device_name(0) if DEVICE=="cuda" else None})
"""),
      code("# Embedded source bundle; no repository clone or network access\nBUNDLED = "+repr(bundled)+"""
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()/"advanced_terrain_work"
WORK.mkdir(parents=True, exist_ok=True)
for rel, source in BUNDLED.items():
    target=WORK/rel; target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
if str(WORK) not in sys.path: sys.path.insert(0,str(WORK))
os.environ["DATA_DIR"] = str(DATA_DIR)
from train.utils.data import load_data
train_split, test_split = load_data()
assert train_split.X.shape[1:] == (17,13,4) and train_split.Y.shape[1:] == (70,35,4)
assert test_split.X.shape[1:] == (17,13,4)
print("train",train_split.X.shape,train_split.Y.shape,"test",test_split.X.shape)
"""),
      code("from train.models."+ ("resnet_terrain" if architecture=="resnet" else "terrain_transformer")+
           " import "+model_class+"\nfinal_config={**MODEL_CONFIG,'device':DEVICE,'val_frac':0.0,'seed':FINAL_SEED}\nmodel = "+model_class+"(**final_config)\n"+
           "started=time.perf_counter(); model.fit(train_split); fit_seconds=time.perf_counter()-started\n"+
           "print({'parameters':sum(p.numel() for p in model.net_.parameters()),'fit_seconds':fit_seconds,'epochs':len(model.training_history_)})"),
      code("""# Predict and map rows exactly to sample_submission
pred=model.predict(test_split)
assert pred.shape == (len(test_split),70,35,4) and np.isfinite(pred).all()
parts=sample["id"].astype(str).str.extract(r"^(\\d{10})_(\\d+)_(\\d+)$")
if parts.isna().any().any(): raise ValueError("ID inválido en sample_submission")
time_pos={str(t):i for i,t in enumerate(test_split.times)}
ti=parts[0].map(time_pos)
if ti.isna().any(): raise ValueError("Hay tiempos del sample que faltan en test")
r=parts[1].astype(np.int64).to_numpy(); c=parts[2].astype(np.int64).to_numpy()
if np.any((r<0)|(r>=70)|(c<0)|(c>=35)): raise ValueError("Índice espacial fuera de rango")
submission=pd.DataFrame({"id":sample["id"].astype(str)})
for j,name in enumerate(("RH","T","U","V")):
    submission[name]=pred[ti.to_numpy(dtype=np.int64),r,c,j].round(3)
assert submission.columns.tolist()==["id","RH","T","U","V"]
assert len(submission)==646800 and submission.id.is_unique
assert np.isfinite(submission[["RH","T","U","V"]].to_numpy()).all()
"""),
      code("""# Private outputs: submission, training metrics/config, optional checkpoint
if GENERATE_SUBMISSION:
    submission.to_csv(WORK/"submission.csv",index=False)
metrics={"architecture":"""+repr(architecture)+""", "seed":FINAL_SEED,
         "fit_seconds":fit_seconds,"epochs":len(model.training_history_),
         "parameters":sum(p.numel() for p in model.net_.parameters()),
         "peak_vram_bytes":torch.cuda.max_memory_allocated() if DEVICE=="cuda" else None,
         "submission_rows":len(submission) if GENERATE_SUBMISSION else None,
         "kaggle_score":None,"training_history":model.training_history_}
(WORK/"training_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
(WORK/"model_config.json").write_text(json.dumps(MODEL_CONFIG,indent=2),encoding="utf-8")
if SAVE_PRIVATE_CHECKPOINT: model.save(WORK/"private_model.pt")
print("outputs:",WORK,"submission rows:",len(submission))
display(submission.head())
"""),
    ]
    return {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
             "language_info":{"name":"python","version":"3.10.12"}},"nbformat":4,"nbformat_minor":5}


def main():
    for architecture in ("resnet","transformer"):
        path=NOTEBOOK_DIR/("resnet_terrain_kaggle.ipynb" if architecture=="resnet" else "terrain_transformer_kaggle.ipynb")
        path.write_text(json.dumps(notebook(architecture),indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
        print("Wrote",path)

if __name__=="__main__":main()
