"""Generate an isolated Kaggle notebook for the experimental ConvGRU model."""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

OUT=Path(__file__).with_name("convgru_terrain_kaggle.ipynb")
SOURCES=(
 "feature_engineering/__init__.py","feature_engineering/config.py","feature_engineering/terrain_features.py",
 "feature_engineering/landform_classifier.py","feature_engineering/build_features.py","feature_engineering/feature_sets.py",
 "feature_engineering/boundary_features.py","feature_engineering/hessian_features.py","train/__init__.py",
 "train/models/__init__.py","train/models/base.py","train/models/cnn_terrain.py","train/models/temporal_cnn.py",
 "train/models/convgru_terrain.py","train/models/resnet_terrain.py","train/models/terrain_advanced.py",
 "train/models/terrain_transformer.py","train/utils/__init__.py","train/utils/data.py","train/utils/metrics.py",
 "train/utils/common.py","train/utils/temporal_windows.py")

def cell(source,kind="code"):
 if kind=="markdown":return {"cell_type":"markdown","metadata":{},"source":source.splitlines(keepends=True)}
 return {"cell_type":"code","execution_count":None,"id":hashlib.sha1(source.encode()).hexdigest()[:12],"metadata":{},"outputs":[],"source":source.splitlines(keepends=True)}

def main():
 bundled=load_bundled_sources(ROOT,SOURCES)
 cells=[
  cell("# ConvGRU terrain (experimental)\n\nConvGRU recurrent state is processed on the coarse GFS grid and then mapped to WRF. This is an adaptation, not a faithful reproduction of a cited model.","markdown"),
  cell("""WINDOW_HOURS=3\nSEEDS=[0,1,2]\nWIDTH=64\nEPOCHS=40\nBATCH_SIZE=32\nLR=0.002\nWEIGHT_DECAY=0.0001\nTERRAIN_SET=\"terrain_geometry\"\nSAVE_PRIVATE_PREDICTIONS=True\nSAVE_PRIVATE_CHECKPOINTS=False\nOUTPUT_CSV=\"/kaggle/working/convgru_submission.csv\"\n"""),
  cell("""import os,sys,json,time\nfrom pathlib import Path\nimport numpy as np,pandas as pd,torch\nBUNDLED="""+repr(bundled)+"""\nWORK=Path(\"/kaggle/working/convgru_source\") if Path(\"/kaggle/working\").exists() else Path.cwd()/\"convgru_source\"\nfor rel,source in BUNDLED.items():\n p=WORK/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(source,encoding=\"utf-8\")\nsys.path.insert(0,str(WORK))\nDATA_ROOT=Path(\"/kaggle/input\") if Path(\"/kaggle/input\").exists() else Path.cwd()/\"data\"\nneeded={\"train.npz\",\"test.npz\",\"static.npz\",\"sample_submission.csv\"}\ncandidates=[p for p in [DATA_ROOT,*([d for d in DATA_ROOT.rglob(\"*\") if d.is_dir()] if DATA_ROOT.exists() else [])] if p.is_dir() and needed.issubset({x.name for x in p.iterdir() if x.is_file()})]\nif len(candidates)!=1:raise RuntimeError(f\"Expected one official-data directory: {candidates}\")\nDATA_DIR=candidates[0];os.environ[\"DATA_DIR\"]=str(DATA_DIR)\nfrom train.utils.data import load_data\nfrom train.models.convgru_terrain import ConvGRUTerrain\ntrain_split,test_split=load_data();sample=pd.read_csv(DATA_DIR/\"sample_submission.csv\")\nassert sample.columns.tolist()==[\"id\",\"RH\",\"T\",\"U\",\"V\"] and len(sample)==646800 and sample.id.is_unique\nDEVICE=\"cuda\" if torch.cuda.is_available() else \"cpu\"\nRUN_DIR=Path(\"/kaggle/working/convgru_runs\");RUN_DIR.mkdir(parents=True,exist_ok=True)\n"""),
  cell("""if WINDOW_HOURS not in {1,3,6,12,24} or len(SEEDS)!=len(set(SEEDS)):raise ValueError(\"invalid window/seeds\")\noutputs=[];metrics=[]\nfor seed in SEEDS:\n cfg={\"width\":WIDTH,\"epochs\":EPOCHS,\"batch_size\":BATCH_SIZE,\"lr\":LR,\"weight_decay\":WEIGHT_DECAY,\"val_frac\":0.,\"seed\":int(seed),\"device\":DEVICE,\"terrain_set\":TERRAIN_SET,\"window_hours\":WINDOW_HOURS,\"use_availability_mask\":True}\n model=ConvGRUTerrain(**cfg);torch.cuda.reset_peak_memory_stats() if DEVICE==\"cuda\" else None\n t=time.perf_counter();model.fit(train_split);fit_s=time.perf_counter()-t\n pred=model.predict(test_split);torch.cuda.synchronize() if DEVICE==\"cuda\" else None\n if pred.shape!=(len(test_split),70,35,4) or not np.isfinite(pred).all():raise ValueError(\"invalid prediction tensor\")\n outputs.append(pred.astype(np.float32))\n if SAVE_PRIVATE_PREDICTIONS:np.savez_compressed(RUN_DIR/f\"convgru_seed{seed}_predictions.npz\",prediction=pred.astype(np.float32),times=test_split.times.astype(str),variables=np.array([\"RH\",\"T\",\"U\",\"V\"]))\n if SAVE_PRIVATE_CHECKPOINTS:model.save(RUN_DIR/f\"convgru_seed{seed}.pt\")\n metrics.append({\"config\":cfg,\"fit_seconds\":fit_s,\"parameters\":sum(p.numel() for p in model.net_.parameters()),\"peak_vram_bytes\":torch.cuda.max_memory_allocated() if DEVICE==\"cuda\" else None})\n del model\npred=np.mean(np.stack(outputs).astype(np.float64),axis=0)\nparts=sample.id.astype(str).str.extract(r\"^(\\d{10})_(\\d+)_(\\d+)$\");time_pos={str(t):i for i,t in enumerate(test_split.times)};ti=parts[0].map(time_pos)\nif parts.isna().any().any() or ti.isna().any():raise ValueError(\"sample IDs are not aligned\")\nr=parts[1].astype(int).to_numpy();c=parts[2].astype(int).to_numpy();sub=pd.DataFrame({\"id\":sample.id.astype(str)})\nfor j,v in enumerate((\"RH\",\"T\",\"U\",\"V\")):sub[v]=np.round(pred[ti.to_numpy(dtype=int),r,c,j],3)\nassert len(sub)==646800 and sub.id.is_unique and np.isfinite(sub.iloc[:,1:].to_numpy()).all()\nsub.to_csv(OUTPUT_CSV,index=False)\n(RUN_DIR/\"manifest.json\").write_text(json.dumps({\"seeds\":SEEDS,\"window_hours\":WINDOW_HOURS,\"runs\":metrics},indent=2),encoding=\"utf-8\")\nprint({\"submission\":OUTPUT_CSV,\"shape\":sub.shape,\"runs\":len(metrics)})\n"""),
 ]
 doc={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
 OUT.write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n",encoding="utf-8");print("Wrote",OUT)

if __name__=="__main__":main()
