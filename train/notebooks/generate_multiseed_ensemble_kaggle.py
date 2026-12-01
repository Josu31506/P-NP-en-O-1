"""Build a standalone Kaggle notebook for reproducible seed ensembles."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

OUT = Path(__file__).with_name("multiseed_ensemble_kaggle.ipynb")
SOURCES = (
    "feature_engineering/__init__.py", "feature_engineering/config.py",
    "feature_engineering/terrain_features.py", "feature_engineering/landform_classifier.py",
    "feature_engineering/build_features.py", "feature_engineering/feature_sets.py",
    "feature_engineering/boundary_features.py", "feature_engineering/hessian_features.py",
    "train/__init__.py", "train/models/__init__.py", "train/models/base.py",
    "train/models/cnn_terrain.py", "train/models/resnet_terrain.py",
    "train/models/terrain_advanced.py", "train/models/terrain_transformer.py",
    "train/utils/__init__.py", "train/utils/data.py", "train/utils/metrics.py", "train/utils/common.py",
)


def cell(source: str, kind: str = "code") -> dict:
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}
    return {"cell_type": "code", "execution_count": None, "id": hashlib.sha1(source.encode()).hexdigest()[:12],
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def main() -> None:
    bundled = load_bundled_sources(ROOT, SOURCES)
    specs = [
        {"name": "M1_geometry40", "module": "train.models.cnn_terrain", "class": "CNNTerrain",
         "config": {"width": 64, "epochs": 40, "batch_size": 32, "lr": .002, "weight_decay": .0001,
                    "val_frac": 0., "seed": 0, "device": "auto", "terrain_set": "terrain_geometry"}},
        {"name": "M2_geometry_hpo26", "module": "train.models.cnn_terrain", "class": "CNNTerrain",
         "config": {"width": 128, "epochs": 100, "batch_size": 64, "lr": .0003049543880269472,
                    "weight_decay": .0014291961380649045, "val_frac": 0., "seed": 0,
                    "device": "auto", "terrain_set": "terrain_geometry"}},
        {"name": "M3_resnet_hpo11", "module": "train.models.resnet_terrain", "class": "ResNetTerrain",
         "config": {"width": 32, "epochs": 70, "batch_size": 64, "lr": .0013178098369042584,
                    "weight_decay": 2.9178272754933623e-05, "val_frac": 0., "seed": 0, "device": "auto",
                    "encoder_blocks": 2, "decoder_blocks": 4, "normalization": "none", "dropout": .18653965556040036}},
        {"name": "M4_transformer_hpo17", "module": "train.models.terrain_transformer", "class": "TerrainTransformer",
         "config": {"embedding_dim": 64, "attention_heads": 8, "transformer_layers": 1, "mlp_ratio": 4,
                    "decoder_width": 96, "decoder_blocks": 1, "dropout": .16727386652705786,
                    "positional_encoding": "geographic", "epochs": 82, "batch_size": 64,
                    "lr": .0005627653891530769, "weight_decay": 7.997501408611187e-05,
                    "val_frac": 0., "seed": 0, "device": "auto"}},
    ]
    cells = [
        cell("# Seed ensemble (standalone)\n\n" +
             "Entrena cada arquitectura por seed o combina predicciones guardadas. Los coeficientes locales de E05 no se incluyen; introduce y revisa tus propios pesos antes de crear una submission.", "markdown"),
        cell("""# Configuración editable\nMODE = \"train\"  # train | combine_saved_predictions\nSEEDS = [0, 1, 2]\nSAVE_INDIVIDUAL_PREDICTIONS = True\nSAVE_PRIVATE_CHECKPOINTS = False\n# Pesos ilustrativos uniformes por arquitectura, no son los coeficientes E05.\nARCHITECTURE_WEIGHTS = [0.25, 0.25, 0.25, 0.25]\nOUTPUT_CSV = \"/kaggle/working/multiseed_submission.csv\"\nMODEL_SPECS = """ + repr(specs)),
        cell("""import os, sys, json, time, importlib\nfrom pathlib import Path\nimport numpy as np, pandas as pd, torch\nBUNDLED = """ + repr(bundled) + """\nWORK = Path(\"/kaggle/working/terrain_multiseed_source\") if Path(\"/kaggle/working\").exists() else Path.cwd()/\"terrain_multiseed_source\"\nfor rel, source in BUNDLED.items():\n    path=WORK/rel; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(source,encoding=\"utf-8\")\nsys.path.insert(0,str(WORK))\nDATA_ROOT=Path(\"/kaggle/input\") if Path(\"/kaggle/input\").exists() else Path.cwd()/\"data\"\nneeded={\"train.npz\",\"test.npz\",\"static.npz\",\"sample_submission.csv\"}\ncandidates=[p for p in [DATA_ROOT,*([d for d in DATA_ROOT.rglob(\"*\") if d.is_dir()] if DATA_ROOT.exists() else [])] if p.is_dir() and needed.issubset({x.name for x in p.iterdir() if x.is_file()})]\nif len(candidates)!=1: raise RuntimeError(f\"Expected one official dataset directory, got {candidates}\")\nDATA_DIR=candidates[0]; os.environ[\"DATA_DIR\"]=str(DATA_DIR)\nfrom train.utils.data import load_data\ntrain_split,test_split=load_data(); sample=pd.read_csv(DATA_DIR/\"sample_submission.csv\")\nassert sample.columns.tolist()==[\"id\",\"RH\",\"T\",\"U\",\"V\"] and len(sample)==646800 and sample.id.is_unique\nDEVICE=\"cuda\" if torch.cuda.is_available() else \"cpu\"\nRUN_DIR=Path(\"/kaggle/working/multiseed_predictions\"); RUN_DIR.mkdir(parents=True,exist_ok=True)\nprint({\"device\":DEVICE,\"gpu\":torch.cuda.get_device_name(0) if DEVICE==\"cuda\" else None,\"test_hours\":len(test_split)})\n"""),
        cell("""if len(SEEDS)!=len(set(SEEDS)) or not SEEDS: raise ValueError(\"SEEDS must be nonempty and unique\")\nweights=np.asarray(ARCHITECTURE_WEIGHTS,dtype=np.float64)\nif weights.shape!=(len(MODEL_SPECS),) or not np.isfinite(weights).all() or np.any(weights<0) or not np.isclose(weights.sum(),1):\n    raise ValueError(\"architecture weights must be a finite nonnegative simplex vector\")\nper_arch=[]; run_manifest=[]\nfor spec in MODEL_SPECS:\n    seed_predictions=[]\n    for seed in SEEDS:\n        path=RUN_DIR/f\"{spec['name']}_seed{seed}.npz\"\n        config=dict(spec[\"config\"]); config.update(seed=int(seed),device=DEVICE,val_frac=0.0)\n        if MODE==\"train\":\n            cls=getattr(importlib.import_module(spec[\"module\"]),spec[\"class\"])\n            model=cls(**config); started=time.perf_counter(); model.fit(train_split); fit_seconds=time.perf_counter()-started\n            pred=model.predict(test_split); torch.cuda.synchronize() if DEVICE==\"cuda\" else None\n            if pred.shape!=(len(test_split),70,35,4) or not np.isfinite(pred).all(): raise ValueError(\"invalid predictions\")\n            if SAVE_INDIVIDUAL_PREDICTIONS: np.savez_compressed(path,prediction=pred.astype(np.float32),times=test_split.times.astype(str),variables=np.array([\"RH\",\"T\",\"U\",\"V\"]))\n            if SAVE_PRIVATE_CHECKPOINTS: model.save(RUN_DIR/f\"{spec['name']}_seed{seed}.pt\")\n            run_manifest.append({\"model\":spec[\"name\"],\"config\":config,\"fit_seconds\":fit_seconds,\"peak_vram_bytes\":torch.cuda.max_memory_allocated() if DEVICE==\"cuda\" else None})\n            del model\n        elif MODE!=\"combine_saved_predictions\": raise ValueError(f\"unknown MODE={MODE}\")\n        if not path.exists(): raise FileNotFoundError(path)\n        saved=np.load(path); pred=np.asarray(saved[\"prediction\"],dtype=np.float32)\n        if not np.array_equal(saved[\"times\"].astype(str),test_split.times.astype(str)) or pred.shape!=(len(test_split),70,35,4): raise ValueError(f\"prediction mismatch {path}\")\n        if not np.isfinite(pred).all(): raise ValueError(f\"non-finite prediction {path}\")\n        seed_predictions.append(pred)\n    per_arch.append(np.mean(np.stack(seed_predictions).astype(np.float64),axis=0))\narch_pred=np.stack(per_arch)\npred=np.einsum(\"m,mthwv->thwv\",weights,arch_pred)\nassert pred.shape==(len(test_split),70,35,4) and np.isfinite(pred).all()\nif SAVE_INDIVIDUAL_PREDICTIONS: np.savez_compressed(RUN_DIR/\"architecture_seed_means.npz\",prediction=arch_pred.astype(np.float32),times=test_split.times.astype(str),model_names=np.array([s[\"name\"] for s in MODEL_SPECS]))\nparts=sample.id.astype(str).str.extract(r\"^(\\d{10})_(\\d+)_(\\d+)$\")\ntime_pos={str(t):i for i,t in enumerate(test_split.times)}; ti=parts[0].map(time_pos)\nif parts.isna().any().any() or ti.isna().any(): raise ValueError(\"sample IDs do not map to test times\")\nr=parts[1].astype(int).to_numpy(); c=parts[2].astype(int).to_numpy()\nif np.any((r<0)|(r>=70)|(c<0)|(c>=35)): raise ValueError(\"sample grid coordinates out of range\")\nsub=pd.DataFrame({\"id\":sample.id.astype(str)})\nfor j,v in enumerate((\"RH\",\"T\",\"U\",\"V\")): sub[v]=np.round(pred[ti.to_numpy(dtype=int),r,c,j],3)\nassert len(sub)==646800 and sub.id.is_unique and np.isfinite(sub.iloc[:,1:].to_numpy()).all()\nsub.to_csv(OUTPUT_CSV,index=False)\n(RUN_DIR/\"run_manifest.json\").write_text(json.dumps({\"seeds\":SEEDS,\"mode\":MODE,\"models\":run_manifest,\"architecture_weights\":weights.tolist(),\"variables\":[\"RH\",\"T\",\"U\",\"V\"],\"timestamps\":test_split.times.astype(str).tolist()},indent=2),encoding=\"utf-8\")\nprint({\"submission\":OUTPUT_CSV,\"shape\":sub.shape,\"mode\":MODE,\"models\":len(MODEL_SPECS),\"seeds\":SEEDS})\n"""),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
