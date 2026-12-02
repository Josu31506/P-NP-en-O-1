"""Generate an offline standalone H03 submission notebook from frozen local HPO config."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

NOTEBOOK_DIR = Path(__file__).resolve().parent
OUT = NOTEBOOK_DIR / "terrain_h03_kaggle.ipynb"
SOURCES = (
    "feature_engineering/__init__.py", "feature_engineering/config.py",
    "feature_engineering/terrain_features.py", "feature_engineering/landform_classifier.py",
    "feature_engineering/build_features.py", "feature_engineering/feature_sets.py",
    "feature_engineering/boundary_features.py", "feature_engineering/hessian_features.py",
    "feature_engineering/artifact_validation.py", "train/__init__.py",
    "train/models/__init__.py", "train/models/base.py", "train/models/cnn_terrain.py",
    "train/utils/__init__.py", "train/utils/data.py", "train/utils/metrics.py",
    "train/utils/temporal_windows.py",
)


def _cell(source: str, kind: str = "code") -> dict:
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}
    return {"cell_type": "code", "execution_count": None,
            "id": hashlib.sha1(source.encode("utf-8")).hexdigest()[:12],
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def _config() -> dict:
    path = ROOT / "train" / "outputs" / "cnn_terrain_hpo_50" / "best_config.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    keys = ("epochs", "width", "batch_size", "lr", "weight_decay", "terrain_set")
    return {key: saved[key] for key in keys}


def notebook() -> dict:
    bundled = load_bundled_sources(ROOT, SOURCES)
    setup = r'''import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
BUNDLED = __BUNDLED__
WORK = Path("/kaggle/working/terrain_h03_source")
for relative, source in BUNDLED.items():
    target = WORK / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
sys.path.insert(0, str(WORK))
DATA_ROOT = Path("/kaggle/input")
required = {"train.npz", "test.npz", "static.npz", "sample_submission.csv"}
candidates = [p for p in [DATA_ROOT, *DATA_ROOT.rglob("*")] if p.is_dir()
              and required.issubset({item.name for item in p.iterdir() if item.is_file()})]
if len(candidates) != 1: raise RuntimeError(f"Expected one official dataset directory, found {candidates}")
DATA_DIR = candidates[0]
os.environ["DATA_DIR"] = str(DATA_DIR)
from train.utils.data import load_data
from train.models.cnn_terrain import CNNTerrain
train_split, test_split = load_data()
sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": str})
assert sample.columns.tolist() == ["id", "RH", "T", "U", "V"] and len(sample) == 646800
assert sample.id.is_unique
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE != "cuda": raise RuntimeError("H03 Kaggle notebook requires the assigned GPU")
torch.cuda.reset_peak_memory_stats()
print(f"[runtime] cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0)} "
      f"torch={torch.__version__} cuda_version={torch.version.cuda}", flush=True)
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()
DATA_HASHES = {name: sha256(DATA_DIR / name) for name in sorted(required)}
'''.replace("__BUNDLED__", repr(bundled))
    cells = [
        _cell("# H03 terrain specialist — standalone offline candidate\n\n"
              "H03 is included because local F1/F2 analysis showed a small incremental blend signal. "
              "F3 was used only after selecting the local blend and is diagnostic, not an untouched test. "
              "This notebook trains H03 from the official training data and does not contain validation "
              "predictions, weights, or a claimed Kaggle score.", "markdown"),
        _cell("MODEL_CONFIG = " + repr(_config()) + "\nHEAD_ID='H03'\nSEED=0\n"
              "SAVE_PRIVATE_PREDICTIONS=True\nSAVE_PRIVATE_CHECKPOINT=False\n"),
        _cell(setup),
        _cell(r'''from train.models.cnn_terrain import CNNTerrain
config = {**MODEL_CONFIG, "seed": SEED, "device": DEVICE, "val_frac": 0.0}
model = CNNTerrain(**config, head_id=HEAD_ID)
started = time.perf_counter()
model.fit(train_split)
fit_seconds = time.perf_counter() - started
print(f"[training done] seconds={fit_seconds:.1f} epochs={len(model.training_history_)} "
      f"parameters={sum(p.numel() for p in model.net_.parameters())} "
      f"peak_vram_mib={torch.cuda.max_memory_allocated()/2**20:.1f}", flush=True)
'''),
        _cell(r'''started = time.perf_counter()
prediction = np.asarray(model.predict(test_split), dtype=np.float32)
torch.cuda.synchronize()
if prediction.shape != (len(test_split), 70, 35, 4) or not np.isfinite(prediction).all():
    raise ValueError(f"H03 output tensor invalid: {prediction.shape}")
times = test_split.times.astype(str)
prediction_path = Path("/kaggle/working/H03_seed0_predictions.npz")
prediction_manifest = {"schema_version": 1, "model_id": "H03", "seed": SEED,
                       "dataset_sha256": DATA_HASHES, "timestamp_count": len(times),
                       "timestamp_sha256": hashlib.sha256("\n".join(times).encode("utf-8")).hexdigest(),
                       "variable_order": ["RH", "T", "U", "V"], "shape": list(prediction.shape),
                       "dtype": str(prediction.dtype),
                       "prediction_sha256": hashlib.sha256(np.ascontiguousarray(prediction).tobytes()).hexdigest()}
if SAVE_PRIVATE_PREDICTIONS:
    np.savez_compressed(prediction_path, prediction=prediction, times=times,
                        variables=np.asarray(["RH", "T", "U", "V"]),
                        manifest_json=np.asarray(json.dumps(prediction_manifest, sort_keys=True)))
    print(f"[saved] private raw H03 predictions={prediction_path}; sha256={prediction_manifest['prediction_sha256']}", flush=True)
parts = sample.id.str.extract(r"^(\d{10})_(\d+)_(\d+)$")
time_map = {str(value): i for i, value in enumerate(test_split.times.astype(str))}
time_index = parts[0].map(time_map)
if parts.isna().any().any() or time_index.isna().any(): raise ValueError("official sample IDs do not align with prediction timestamps")
rows, cols = parts[1].astype(int).to_numpy(), parts[2].astype(int).to_numpy()
if np.any((rows < 0) | (rows >= 70) | (cols < 0) | (cols >= 35)): raise ValueError("official grid index out of range")
submission = pd.DataFrame({"id": sample.id.astype(str)})
for vi, name in enumerate(("RH", "T", "U", "V")):
    submission[name] = np.round(prediction[time_index.to_numpy(dtype=int), rows, cols, vi], 3)
if len(submission) != 646800 or not submission.id.equals(sample.id) or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
    raise ValueError("submission failed format/ordering/finiteness checks")
output = Path("/kaggle/working/terrain_h03_submission.csv")
submission.to_csv(output, index=False)
sidecar = {"model_id": "H03", "seed": SEED, "config": config,
           "dataset_sha256": DATA_HASHES, "variable_order": ["RH", "T", "U", "V"],
           "row_count": len(submission), "submission_sha256": sha256(output),
           "kaggle_score": None}
(Path(str(output) + ".manifest.json")).write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
print(f"[saved] {output}; rows={len(submission)}; predict_s={time.perf_counter()-started:.1f}; "
      f"elapsed_s={time.perf_counter():.1f}", flush=True)
if SAVE_PRIVATE_CHECKPOINT: model.save(Path("/kaggle/working/H03_private.pt"))
'''),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    OUT.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
