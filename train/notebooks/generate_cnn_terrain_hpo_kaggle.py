"""Build standalone Kaggle notebook from repository source modules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

OUT = Path(__file__).with_name("cnn_terrain_hpo_kaggle.ipynb")
SOURCES = (
    "feature_engineering/__init__.py", "feature_engineering/config.py",
    "feature_engineering/terrain_features.py", "feature_engineering/landform_classifier.py",
    "feature_engineering/build_features.py", "feature_engineering/feature_sets.py",
    "feature_engineering/boundary_features.py", "feature_engineering/hessian_features.py",
    "train/__init__.py", "train/models/__init__.py", "train/models/base.py",
    "train/models/cnn.py", "train/models/cnn_terrain.py", "train/models/climatology.py",
    "train/models/unet.py", "train/models/vae.py", "train/models/vae_cnn.py",
    "train/utils/__init__.py", "train/utils/data.py", "train/utils/metrics.py",
    "train/run_hpo.py",
)


def code(source: str) -> dict:
    cell_id = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    return {"cell_type": "code", "execution_count": None, "id": cell_id,
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def main() -> None:
    bundled = load_bundled_sources(ROOT, SOURCES)
    cells = [
        code('''# Cell 1 — Configuración del experimento\nN_TRIALS = 50\nSEARCH_SEED = 0\nTRAIN_SEED = 0\nSEARCH_FOLDS = ["F1", "F2"]\nTOP_K = 5\nFINALIST_SEEDS = [0, 1, 2]\nGENERATE_SUBMISSION = True\nINCLUDE_F4_DIAGNOSTIC = True\n'''),
        code('''# Cell 2 — Entorno y dependencia Optuna (sin acceso a Internet)\nimport os, sys, json, time, subprocess, gc\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport torch\nDEVICE = "cuda" if torch.cuda.is_available() else "cpu"\nif DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()\nprint({"torch": torch.__version__, "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None})\ntry:\n    import optuna\nexcept ImportError:\n    wheel_dir = Path(os.environ.get("OPTUNA_WHEEL_DIR", "/kaggle/input/optuna-wheelhouse"))\n    print("Optuna no está instalado.")\n    if not wheel_dir.is_dir():\n        raise RuntimeError("Adjunta como Kaggle Input un wheelhouse de Optuna y sus dependencias que esté permitido por las reglas de la competencia. Define OPTUNA_WHEEL_DIR al directorio con los .whl y vuelve a ejecutar. El notebook no descargará paquetes de Internet.")\n    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wheel_dir), "optuna>=4,<5"], check=True)\n    import optuna\nprint("Optuna", optuna.__version__)\n'''),
        code('''# Cell 3 — Localizar y validar los cuatro archivos oficiales\nINPUT_ROOT = Path("/kaggle/input")\nif not INPUT_ROOT.exists():\n    INPUT_ROOT = Path(os.environ.get("DATA_DIR", Path.cwd() / "data"))\nrequired_files = {"train.npz", "test.npz", "static.npz", "sample_submission.csv"}\ncandidates = []\nfor folder in [INPUT_ROOT, *[p for p in INPUT_ROOT.rglob("*") if p.is_dir()]]:\n    if required_files.issubset({p.name for p in folder.iterdir() if p.is_file()}): candidates.append(folder)\nif len(candidates) != 1: raise RuntimeError(f"Se esperaba un único directorio con los 4 archivos oficiales; encontrados={candidates}")\nDATA_DIR = candidates[0]; os.environ["DATA_DIR"] = str(DATA_DIR)\nwith np.load(DATA_DIR / "static.npz", allow_pickle=False) as z: static_data = {k:z[k].copy() for k in z.files}\nwith np.load(DATA_DIR / "train.npz", allow_pickle=False) as z: train_check = {k:z[k].copy() for k in z.files}\nwith np.load(DATA_DIR / "test.npz", allow_pickle=False) as z: test_check = {k:z[k].copy() for k in z.files}\nsample = pd.read_csv(DATA_DIR / "sample_submission.csv")\nassert static_data["dem"].shape == (70,35) and static_data["wrf_lats"].shape == (70,) and static_data["wrf_lons"].shape == (35,)\nassert train_check["X"].shape[1:] == (17,13,4) and train_check["Y"].shape[1:] == (70,35,4)\nassert test_check["X"].shape[1:] == (17,13,4)\nassert static_data["vars"].astype(str).tolist() == ["RH","T","U","V"]\nassert sorted(train_check["times"].astype(str))[-1] < sorted(test_check["times"].astype(str))[0]\nassert sample.columns.tolist() == ["id","RH","T","U","V"]\nprint("dataset directory=",DATA_DIR,"train=",train_check["X"].shape,"test=",test_check["X"].shape,"sample rows=",len(sample))\n'''),
        code("# Cell 4 — Código sincronizado y autónomo (fuentes UTF-8 del repositorio)\nBUNDLED_SOURCE = " + repr(bundled) + '''\nWORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(os.environ.get("TERRAIN_WORKING_DIR", Path.cwd() / "train" / "outputs" / "cnn_terrain_hpo"))\nWORK_DIR.mkdir(parents=True, exist_ok=True)\nfor relative, source in BUNDLED_SOURCE.items():\n    target = WORK_DIR / relative; target.parent.mkdir(parents=True, exist_ok=True)\n    target.write_text(source, encoding="utf-8")\nif str(WORK_DIR) not in sys.path: sys.path.insert(0, str(WORK_DIR))\nos.environ["DATA_DIR"] = str(DATA_DIR)\nfrom train.utils.data import load_data\nfrom train.models.cnn_terrain import _terrain_bundle, prepare_terrain_cache\ntrain_split, test_split = load_data()\nprepare_terrain_cache(train_split, ("terrain_geometry",))\nterrain_tensor, terrain_names = _terrain_bundle(train_split, "terrain_geometry")\nassert terrain_tensor.shape == (7,70,35) and len(terrain_names) == len(set(terrain_names))\nassert np.isfinite(terrain_tensor).all()\nprint("terrain_geometry channels=",terrain_names,"tensor=",terrain_tensor.shape,"features cached for search/folds")\n'''),
        code('''# Cell 5 — Búsqueda Optuna en F1/F2\nfrom types import SimpleNamespace\nfrom train import run_hpo\nhpo_args = SimpleNamespace(mode="search", trials=N_TRIALS, study_name="cnn-terrain-geometry",\n    storage=WORK_DIR / "hpo_study.sqlite3", output_dir=WORK_DIR, folds=SEARCH_FOLDS,\n    search_seed=SEARCH_SEED, train_seed=TRAIN_SEED, device=DEVICE)\nstudy = run_hpo.run_search(hpo_args)\nprint("trials=",len(study.trials),"best F1/F2 mean score_3h=",study.best_value,"best params=",study.best_trial.params)\n'''),
        code('''# Cell 6 — Congelar ranking F1/F2 y evaluar finalistas en F3 (+F4 diagnóstico)\nfinalist_args = SimpleNamespace(study_name="cnn-terrain-geometry", storage=WORK_DIR / "hpo_study.sqlite3",\n    output_dir=WORK_DIR, top_k=TOP_K, finalist_seeds=FINALIST_SEEDS,\n    include_f4=INCLUDE_F4_DIAGNOSTIC, device=DEVICE)\nrun_hpo.run_finalists(finalist_args)\nranking = json.loads((WORK_DIR / "finalist_ranking.json").read_text(encoding="utf-8"))\nprint("ranking congelado por F1/F2 antes de F3:",ranking["finalists"])\ndisplay(pd.read_csv(WORK_DIR / "finalist_summary_by_seed.csv").head(20))\n'''),
        code('''# Cell 7 — Selección para entrenamiento final: exclusivamente el mejor objetivo F1/F2\nbest_config = json.loads((WORK_DIR / "best_config.json").read_text(encoding="utf-8"))\nprint("config final seleccionada sin usar F3/F4:",best_config)\nif not GENERATE_SUBMISSION:\n    print("GENERATE_SUBMISSION=False: se omite el entrenamiento final y la submission.")\n'''),
        code('''# Cell 8 — Entrenamiento final con todo train (sin etiquetas test)\nfinal_model = None\nif GENERATE_SUBMISSION:\n    from train.models.cnn_terrain import CNNTerrain\n    final_model = CNNTerrain(width=int(best_config["width"]),epochs=int(best_config["epochs"]),\n        batch_size=int(best_config["batch_size"]),lr=float(best_config["lr"]),\n        weight_decay=float(best_config["weight_decay"]),val_frac=0.0,seed=TRAIN_SEED,\n        device=DEVICE,terrain_set="terrain_geometry")\n    torch.cuda.reset_peak_memory_stats() if DEVICE == "cuda" else None\n    started = time.perf_counter(); final_model.fit(train_split); final_fit_seconds = time.perf_counter()-started\n    final_parameters = sum(p.numel() for p in final_model.net_.parameters())\n    final_peak_vram = torch.cuda.max_memory_allocated() if DEVICE == "cuda" else None\n    print({"epochs":best_config["epochs"],"parameters":final_parameters,"fit_seconds":final_fit_seconds,"peak_vram_bytes":final_peak_vram})\n'''),
        code('''# Cell 9 — Inferencia física sobre todas las horas test\npredictions = None\nif GENERATE_SUBMISSION:\n    predictions = final_model.predict(test_split)\n    assert predictions.shape == (len(test_split),70,35,4) and np.isfinite(predictions).all()\n    print("predictions=",predictions.shape,"units: RH %, T K, U/V m/s")\n'''),
        code('''# Cell 10 — Submission en el orden del sample y registro de artefactos\nif GENERATE_SUBMISSION:\n    parts = sample["id"].astype(str).str.extract(r"^(\\d{10})_(\\d+)_(\\d+)$")\n    if parts.isna().any().any(): raise ValueError("ID con formato inválido")\n    positions = {str(t):i for i,t in enumerate(test_split.times)}\n    time_index = parts[0].map(positions)\n    row = parts[1].astype(int).to_numpy(); col = parts[2].astype(int).to_numpy()\n    if time_index.isna().any(): raise ValueError("El sample contiene tiempos ausentes en test")\n    if np.any((row<0)|(row>=70)|(col<0)|(col>=35)): raise ValueError("Índices fuera de la grilla")\n    submission = pd.DataFrame({"id":sample["id"].astype(str)})\n    for k,name in enumerate(("RH","T","U","V")):\n        submission[name] = predictions[time_index.to_numpy(dtype=int),row,col,k].round(3)\n    assert submission.columns.tolist()==["id","RH","T","U","V"] and len(submission)==646800\n    assert submission.id.is_unique and np.isfinite(submission[["RH","T","U","V"]].to_numpy()).all()\n    submission.to_csv(WORK_DIR/"submission.csv",index=False)\n    run_record={"best_config_from":"F1/F2 objective; F3/F4 not used for selection","final_seed":TRAIN_SEED,\n        "fit_seconds":final_fit_seconds,"parameters":final_parameters,"peak_vram_bytes":final_peak_vram,\n        "epochs":len(final_model.training_history_),"training_history":final_model.training_history_,\n        "submission_rows":len(submission),"kaggle_score":None}\n    (WORK_DIR/"experiment_config.json").write_text(json.dumps(best_config,indent=2),encoding="utf-8")\n    (WORK_DIR/"training_metrics.json").write_text(json.dumps(run_record,indent=2),encoding="utf-8")\n    print("submission saved:",WORK_DIR/"submission.csv",submission.shape,"score Kaggle: desconocido hasta envío")\n    display(submission.head())\n'''),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                "language_info": {"name": "python", "version": "3.10.12"}},
                "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
