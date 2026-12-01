"""Generate the standalone causal TemporalCNN notebook."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

OUT = Path(__file__).with_name("temporal_cnn_kaggle.ipynb")
T06_MANIFEST = ROOT / "train" / "outputs" / "phase_6_1" / "t06_manifest.json"
SOURCES = (
    "feature_engineering/__init__.py", "feature_engineering/config.py",
    "feature_engineering/terrain_features.py", "feature_engineering/landform_classifier.py",
    "feature_engineering/build_features.py", "feature_engineering/feature_sets.py",
    "feature_engineering/boundary_features.py", "feature_engineering/hessian_features.py",
    "train/__init__.py", "train/models/__init__.py", "train/models/base.py",
    "train/models/cnn_terrain.py", "train/models/temporal_cnn.py",
    "train/utils/__init__.py", "train/utils/data.py", "train/utils/metrics.py",
    "train/utils/temporal_windows.py",
)


def cell(source: str, kind: str = "code") -> dict:
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}
    return {"cell_type": "code", "execution_count": None, "id": hashlib.sha1(source.encode()).hexdigest()[:12],
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def t06_config() -> dict:
    if not T06_MANIFEST.is_file():
        raise FileNotFoundError("Missing private T06 manifest; run the temporal-window study before notebook generation")
    manifest = json.loads(T06_MANIFEST.read_text(encoding="utf-8"))
    config = dict(manifest["T06_config"])
    config["loss_id"] = "L00"
    return config


def main() -> None:
    bundled = load_bundled_sources(ROOT, SOURCES)
    config = t06_config()
    cells = [
        cell("# TemporalCNN standalone\n\n" +
             "Selección T06: CNN causal con ventana GFS de 3 horas y máscara de disponibilidad. La configuración se congela desde el estudio F1/F2; F3 no se utilizó para elegir hiperparámetros. El score de Kaggle permanece desconocido hasta el envío.", "markdown"),
        cell("# Configuración congelada T06\nMODEL_CONFIG = " + repr(config) + "\nSEEDS = [0, 1, 2]\nSAVE_PRIVATE_PREDICTIONS = True\nSAVE_PRIVATE_CHECKPOINTS = False\nOUTPUT_CSV = \"/kaggle/working/temporal_cnn_T06_submission.csv\"\n"),
        cell("""import os, sys, json, time\nfrom pathlib import Path\nimport numpy as np, pandas as pd, torch\nBUNDLED = """ + repr(bundled) + """\nWORK=Path(\"/kaggle/working/temporal_cnn_source\") if Path(\"/kaggle/working\").exists() else Path.cwd()/\"temporal_cnn_source\"\nfor rel,source in BUNDLED.items():\n    p=WORK/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(source,encoding=\"utf-8\")\nsys.path.insert(0,str(WORK))\nDATA_ROOT=Path(\"/kaggle/input\") if Path(\"/kaggle/input\").exists() else Path.cwd()/\"data\"\nneeded={\"train.npz\",\"test.npz\",\"static.npz\",\"sample_submission.csv\"}\ncandidates=[p for p in [DATA_ROOT,*([d for d in DATA_ROOT.rglob(\"*\") if d.is_dir()] if DATA_ROOT.exists() else [])] if p.is_dir() and needed.issubset({x.name for x in p.iterdir() if x.is_file()})]\nif len(candidates)!=1: raise RuntimeError(f\"Expected exactly one official-data directory: {candidates}\")\nDATA_DIR=candidates[0]; os.environ[\"DATA_DIR\"]=str(DATA_DIR)\nfrom train.utils.data import load_data\nfrom train.models.temporal_cnn import TemporalCNN\ntrain_split,test_split=load_data(); sample=pd.read_csv(DATA_DIR/\"sample_submission.csv\")\nassert sample.columns.tolist()==[\"id\",\"RH\",\"T\",\"U\",\"V\"] and len(sample)==646800 and sample.id.is_unique\nDEVICE=\"cuda\" if torch.cuda.is_available() else \"cpu\"\nRUN_DIR=Path(\"/kaggle/working/temporal_cnn_runs\"); RUN_DIR.mkdir(parents=True,exist_ok=True)\nprint({\"device\":DEVICE,\"gpu\":torch.cuda.get_device_name(0) if DEVICE==\"cuda\" else None,\"window_hours\":WINDOW_HOURS})\n"""),
        cell("""if MODEL_CONFIG[\"window_hours\"] not in {1,3,6,12,24}: raise ValueError(\"unsupported window length\")\nif not SEEDS or len(set(SEEDS))!=len(SEEDS): raise ValueError(\"SEEDS must be nonempty and unique\")\nseed_predictions=[]; manifests=[]\nfor seed in SEEDS:\n    config={**MODEL_CONFIG,\"seed\":int(seed),\"device\":DEVICE,\"val_frac\":0.0}\n    model=TemporalCNN(**config)\n    if DEVICE==\"cuda\": torch.cuda.reset_peak_memory_stats()\n    started=time.perf_counter(); model.fit(train_split); fit_seconds=time.perf_counter()-started\n    pred=model.predict(test_split); torch.cuda.synchronize() if DEVICE==\"cuda\" else None\n    if pred.shape!=(len(test_split),70,35,4) or not np.isfinite(pred).all(): raise ValueError(\"invalid temporal predictions\")\n    seed_predictions.append(pred.astype(np.float32))\n    if SAVE_PRIVATE_PREDICTIONS: np.savez_compressed(RUN_DIR/f\"T06_seed{seed}_predictions.npz\",prediction=pred.astype(np.float32),times=test_split.times.astype(str),variables=np.array([\"RH\",\"T\",\"U\",\"V\"]))\n    if SAVE_PRIVATE_CHECKPOINTS: model.save(RUN_DIR/f\"T06_seed{seed}.pt\")\n    manifests.append({\"config\":config,\"fit_seconds\":fit_seconds,\"parameters\":sum(p.numel() for p in model.net_.parameters()),\"peak_vram_bytes\":torch.cuda.max_memory_allocated() if DEVICE==\"cuda\" else None})\n    del model\npred=np.mean(np.stack(seed_predictions).astype(np.float64),axis=0)\nparts=sample.id.astype(str).str.extract(r\"^(\\d{10})_(\\d+)_(\\d+)$\")\ntime_pos={str(t):i for i,t in enumerate(test_split.times)}; ti=parts[0].map(time_pos)\nif parts.isna().any().any() or ti.isna().any(): raise ValueError(\"sample IDs do not map to test timestamps\")\nr=parts[1].astype(int).to_numpy(); c=parts[2].astype(int).to_numpy()\nif np.any((r<0)|(r>=70)|(c<0)|(c>=35)): raise ValueError(\"sample grid indices are outside 70x35\")\nsub=pd.DataFrame({\"id\":sample.id.astype(str)})\nfor j,var in enumerate((\"RH\",\"T\",\"U\",\"V\")): sub[var]=np.round(pred[ti.to_numpy(dtype=int),r,c,j],3)\nassert len(sub)==646800 and sub.id.is_unique and np.isfinite(sub.iloc[:,1:].to_numpy()).all()\nsub.to_csv(OUTPUT_CSV,index=False)\n(RUN_DIR/\"manifest.json\").write_text(json.dumps({\"model_id\":\"T06\",\"seeds\":SEEDS,\"variables\":[\"RH\",\"T\",\"U\",\"V\"],\"model_runs\":manifests},indent=2),encoding=\"utf-8\")\nprint({\"submission\":OUTPUT_CSV,\"rows\":len(sub),\"seeds\":SEEDS,\"kaggle_score\":None})\n"""),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
