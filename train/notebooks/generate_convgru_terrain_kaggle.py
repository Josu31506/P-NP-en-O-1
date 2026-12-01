"""Generate the standalone ConvGRU Kaggle notebook with provenance and progress logs."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

OUT = Path(__file__).with_name("convgru_terrain_kaggle.ipynb")
SOURCES = (
    "feature_engineering/__init__.py", "feature_engineering/config.py",
    "feature_engineering/terrain_features.py", "feature_engineering/landform_classifier.py",
    "feature_engineering/build_features.py", "feature_engineering/feature_sets.py",
    "feature_engineering/boundary_features.py", "feature_engineering/hessian_features.py",
    "train/__init__.py", "train/models/__init__.py", "train/models/base.py",
    "train/models/cnn_terrain.py", "train/models/temporal_cnn.py", "train/models/convgru_terrain.py",
    "train/models/resnet_terrain.py", "train/models/terrain_advanced.py",
    "train/models/terrain_transformer.py", "train/utils/__init__.py", "train/utils/data.py",
    "train/utils/metrics.py", "train/utils/common.py", "train/utils/temporal_windows.py",
)


def cell(source: str, kind: str = "code") -> dict:
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}
    return {"cell_type": "code", "execution_count": None,
            "id": hashlib.sha1(source.encode("utf-8")).hexdigest()[:12],
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def main() -> None:
    bundled = load_bundled_sources(ROOT, SOURCES)
    setup = '''import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
BUNDLED = __BUNDLED__
WORK = Path("/kaggle/working/convgru_source")
for relative, source in BUNDLED.items():
    target = WORK / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
sys.path.insert(0, str(WORK))
DATA_ROOT = Path("/kaggle/input")
required = {"train.npz", "test.npz", "static.npz", "sample_submission.csv"}
candidates = [p for p in [DATA_ROOT, *DATA_ROOT.rglob("*")] if p.is_dir()
              and required.issubset({item.name for item in p.iterdir() if item.is_file()})]
if len(candidates) != 1:
    raise RuntimeError(f"Expected exactly one official data directory, got {candidates}")
DATA_DIR = candidates[0]
os.environ["DATA_DIR"] = str(DATA_DIR)
from train.utils.data import load_data
from train.models.convgru_terrain import ConvGRUTerrain
train_split, test_split = load_data()
sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": str})
assert sample.columns.tolist() == ["id", "RH", "T", "U", "V"] and len(sample) == 646800 and sample.id.is_unique
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[device] CUDA available={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'} torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
RUN_DIR = Path("/kaggle/working/convgru_runs")
RUN_DIR.mkdir(parents=True, exist_ok=True)
def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
DATA_HASHES = {name: file_sha256(DATA_DIR / name)
               for name in ("train.npz", "test.npz", "static.npz", "sample_submission.csv")}
TIMES = test_split.times.astype(str)
TIME_HASH = hashlib.sha256("\\n".join(TIMES).encode("utf-8")).hexdigest()
'''.replace("__BUNDLED__", repr(bundled))
    runtime = r'''if WINDOW_HOURS not in {1, 3, 6, 12, 24} or len(SEEDS) != len(set(SEEDS)):
    raise ValueError("invalid window or seeds")
outputs, metrics = [], []
started_all = time.perf_counter()
for member_number, seed in enumerate(SEEDS, 1):
    member_started = time.perf_counter()
    print(f"[member {member_number}/{len(SEEDS)}] ConvGRU seed={seed} training start", flush=True)
    config = {"width": WIDTH, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
              "weight_decay": WEIGHT_DECAY, "val_frac": 0., "seed": int(seed), "device": DEVICE,
              "terrain_set": TERRAIN_SET, "window_hours": WINDOW_HOURS, "use_availability_mask": True}
    model = ConvGRUTerrain(**config)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    fit_started = time.perf_counter()
    model.fit(train_split)
    fit_seconds = time.perf_counter() - fit_started
    prediction = np.asarray(model.predict(test_split), dtype=np.float32)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    if prediction.shape != (len(test_split), 70, 35, 4) or not np.isfinite(prediction).all():
        raise ValueError("invalid ConvGRU prediction tensor")
    outputs.append(prediction)
    if SAVE_PRIVATE_PREDICTIONS:
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        manifest = {"schema_version": 1, "model_id": "ST01", "experiment": "ST01", "seed": int(seed),
                    "config": config, "config_sha256": config_hash, "dataset_sha256": DATA_HASHES,
                    "timestamp_count": len(TIMES), "timestamp_sha256": TIME_HASH,
                    "shape": list(prediction.shape), "dtype": "float32", "variable_order": ["RH", "T", "U", "V"],
                    "prediction_sha256": hashlib.sha256(np.ascontiguousarray(prediction).tobytes()).hexdigest()}
        manifest["artifact_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        pred_path = RUN_DIR / f"convgru_seed{seed}_predictions.npz"
        np.savez_compressed(pred_path, prediction=prediction, times=TIMES,
                            variables=np.array(["RH", "T", "U", "V"]),
                            manifest_json=np.array(json.dumps(manifest, sort_keys=True)))
        print(f"[saved] prediction={pred_path}", flush=True)
    if SAVE_PRIVATE_CHECKPOINTS:
        checkpoint_path = RUN_DIR / f"convgru_seed{seed}.pt"
        model.save(checkpoint_path)
        print(f"[saved] checkpoint={checkpoint_path}", flush=True)
    peak = torch.cuda.max_memory_allocated() if DEVICE == "cuda" else None
    metrics.append({"config": config, "fit_seconds": fit_seconds,
                    "parameters": sum(param.numel() for param in model.net_.parameters()),
                    "peak_vram_bytes": peak})
    print(f"[member {member_number}/{len(SEEDS)}] ConvGRU seed={seed} done; fit_s={fit_seconds:.1f}; "
          f"peak_vram_mib={None if peak is None else round(peak / 2**20, 1)}; "
          f"elapsed_s={time.perf_counter()-member_started:.1f}; cumulative_s={time.perf_counter()-started_all:.1f}", flush=True)
    del model

combined = np.mean(np.stack(outputs).astype(np.float64), axis=0).astype(np.float32)
parts = sample.id.str.extract(r"^(\d{10})_(\d+)_(\d+)$")
time_positions = {str(value): index for index, value in enumerate(TIMES)}
time_index = parts[0].map(time_positions)
if parts.isna().any().any() or time_index.isna().any():
    raise ValueError("sample IDs do not align with prediction timestamps")
rows, cols = parts[1].astype(int).to_numpy(), parts[2].astype(int).to_numpy()
if np.any((rows >= 70) | (cols >= 35)):
    raise ValueError("sample ID coordinate out of range")
submission = pd.DataFrame({"id": sample.id.astype(str)})
for variable_index, variable in enumerate(("RH", "T", "U", "V")):
    submission[variable] = np.round(combined[time_index.to_numpy(dtype=int), rows, cols, variable_index], 3)
if len(submission) != 646800 or not submission.id.equals(sample.id) or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
    raise ValueError("invalid ConvGRU submission")
submission.to_csv(OUTPUT_CSV, index=False)
ids_hash = hashlib.sha256("\n".join(submission.id.astype(str)).encode("utf-8")).hexdigest()
csv_hash = file_sha256(OUTPUT_CSV)
sidecar = {"schema_version": 1, "model_id": "ST01", "dataset_sha256": DATA_HASHES,
           "variable_order": ["RH", "T", "U", "V"], "row_count": len(submission),
           "ids_sha256": ids_hash, "submission_sha256": csv_hash}
Path(OUTPUT_CSV + ".manifest.json").write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
run_manifest = {"schema_version": 1, "experiment": "ST01", "dataset_sha256": DATA_HASHES,
                "timestamp_sha256": TIME_HASH, "seeds": SEEDS, "window_hours": WINDOW_HOURS, "runs": metrics}
(RUN_DIR / "manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
print(f"[saved] submission={OUTPUT_CSV}; rows={len(submission)}; elapsed_s={time.perf_counter()-started_all:.1f}", flush=True)
'''
    cells = [
        cell("# ConvGRU terrain (ST01) — semillas 0, 1, 2\n\n"
             "Ejecución con mensajes de progreso explícitos. Los NPZ y CSV quedan en el entorno privado de Kaggle; "
             "cada predicción incluye identidad del dataset, marcas temporales, orden de variables y checksum." , "markdown"),
        cell('''WINDOW_HOURS=3
SEEDS=[0,1,2]
WIDTH=64
EPOCHS=40
BATCH_SIZE=32
LR=0.002
WEIGHT_DECAY=0.0001
TERRAIN_SET="terrain_geometry"
SAVE_PRIVATE_PREDICTIONS=True
SAVE_PRIVATE_CHECKPOINTS=False
OUTPUT_CSV="/kaggle/working/convgru_submission.csv"
'''),
        cell(setup), cell(runtime),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                               "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
