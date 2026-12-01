"""Create a self-contained Kaggle notebook for frozen S06 + ST01 blending."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("extended_ensemble_kaggle.ipynb")


def _cell(source: str, kind: str = "code") -> dict:
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}
    return {"cell_type": "code", "execution_count": None,
            "id": hashlib.sha1(source.encode("utf-8")).hexdigest()[:12],
            "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


CONFIG = r'''# E08-B congelado: 70% S06 + 30% ST01. No se entrena ningún modelo.
S06_MODE = "combined_npz"  # combined_npz | architecture_means | individual_npz | csv
ST01_MODE = "seed_npz"     # seed_npz | csv
S06_COMBINED_NPZ = "/kaggle/input/private/S06_combined_predictions.npz"
S06_ARCHITECTURE_MEANS_NPZ = "/kaggle/input/private/S06_architecture_seed_means.npz"
S06_INDIVIDUAL_DIR = "/kaggle/input/private/S06_predictions"
S06_RUN_MANIFEST = "/kaggle/input/private/S06_run_manifest.json"
# Supply a local private JSON (frozen_ensemble_configs.json) or a 4x4 matrix in RH,T,U,V x M1..M4 order.
S06_WEIGHTS_JSON = None
S06_WEIGHTS_MATRIX = None
ST01_SEED_PATHS = {0: "/kaggle/input/private/convgru_seed0_predictions.npz",
                   1: "/kaggle/input/private/convgru_seed1_predictions.npz",
                   2: "/kaggle/input/private/convgru_seed2_predictions.npz"}
S06_CSV = None
S06_CSV_MANIFEST = None
ST01_CSV = None
ST01_CSV_MANIFEST = None
ALPHA = 0.30  # máximo de la rejilla ya evaluada; no ampliar ni ajustar con F3
OUTPUT_CSV = "/kaggle/working/extended_ensemble_submission.csv"
'''


SETUP = r'''import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

BUNDLED = __BUNDLED__
WORK = Path("/kaggle/working/extended_ensemble_source")
for relative, source in BUNDLED.items():
    target = WORK / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
sys.path.insert(0, str(WORK))
from train.extended_ensemble import (
    VARIABLES, blend_predictions, blend_submissions, build_submission,
    dataset_identity, load_architecture_means_npz, load_combined_npz,
    load_s06_individual_npz, load_st01_seeds, load_submission_csv,
    submission_sidecar,
)

DATA_ROOT = Path("/kaggle/input")
required = {"train.npz", "test.npz", "static.npz", "sample_submission.csv"}
candidates = [p for p in [DATA_ROOT, *DATA_ROOT.rglob("*")] if p.is_dir()
              and required.issubset({x.name for x in p.iterdir() if x.is_file()})]
if len(candidates) != 1:
    raise RuntimeError(f"Se esperaba un único directorio oficial de datos; encontrados: {candidates}")
DATA_DIR = candidates[0]
DATA_HASHES = dataset_identity(DATA_DIR)
sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": str})
if sample.columns.tolist() != ["id", *VARIABLES] or len(sample) != 646800 or not sample.id.is_unique:
    raise ValueError("El sample_submission oficial debe tener 646800 IDs únicos y columnas id,RH,T,U,V")
TIMES = pd.unique(sample.id.str.extract(r"^(\d{10})")[0]).astype(str)
if len(TIMES) * 70 * 35 != len(sample):
    raise ValueError("Las marcas temporales del sample no cubren exactamente la malla oficial 70x35")

def s06_weights():
    if S06_WEIGHTS_MATRIX is not None:
        return np.asarray(S06_WEIGHTS_MATRIX, dtype=np.float64)
    if S06_WEIGHTS_JSON:
        config = json.loads(Path(S06_WEIGHTS_JSON).read_text(encoding="utf-8"))
        return np.asarray(config["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"], dtype=np.float64)
    raise ValueError("architecture_means/individual_npz requieren los pesos S06 congelados localmente")

def load_s06():
    if S06_MODE == "combined_npz":
        return load_combined_npz(S06_COMBINED_NPZ, DATA_HASHES, TIMES)
    if S06_MODE == "architecture_means":
        return load_architecture_means_npz(S06_ARCHITECTURE_MEANS_NPZ, DATA_HASHES, TIMES, s06_weights())
    if S06_MODE == "individual_npz":
        return load_s06_individual_npz(S06_INDIVIDUAL_DIR, S06_RUN_MANIFEST, DATA_HASHES, TIMES, s06_weights())
    raise ValueError("CSV se carga como DataFrame y debe seleccionarse para ambos miembros")

started = time.perf_counter()
if S06_MODE == "csv" or ST01_MODE == "csv":
    if S06_MODE != "csv" or ST01_MODE != "csv":
        raise ValueError("Para usar CSV como alternativa, seleccione csv en S06_MODE y ST01_MODE")
    first = load_submission_csv(S06_CSV, S06_CSV_MANIFEST, DATA_HASHES, sample.id)
    second = load_submission_csv(ST01_CSV, ST01_CSV_MANIFEST, DATA_HASHES, sample.id)
    submission = blend_submissions(first, second, ALPHA)
    for variable in VARIABLES:
        submission[variable] = np.round(submission[variable].to_numpy(dtype=np.float64), 3)
    source_hashes = {"S06_csv": hashlib.sha256(Path(S06_CSV).read_bytes()).hexdigest(),
                     "ST01_csv": hashlib.sha256(Path(ST01_CSV).read_bytes()).hexdigest()}
else:
    s06 = load_s06()
    if ST01_MODE != "seed_npz":
        raise ValueError("ST01_MODE debe ser seed_npz o csv")
    st01 = load_st01_seeds(ST01_SEED_PATHS, DATA_HASHES, TIMES)
    blended = blend_predictions(s06, st01, ALPHA)
    submission = build_submission(sample, TIMES, blended)
    source_paths = ([Path(S06_COMBINED_NPZ)] if S06_MODE == "combined_npz" else
                    [Path(S06_ARCHITECTURE_MEANS_NPZ)] if S06_MODE == "architecture_means" else
                    [Path(S06_INDIVIDUAL_DIR) / f"{m}_seed{s}_predictions.npz"
                     for m in ("M1", "M2", "M3", "M4") for s in (0, 1, 2)])
    source_paths += [Path(ST01_SEED_PATHS[s]) for s in (0, 1, 2)]
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}

if len(submission) != 646800 or submission.columns.tolist() != ["id", *VARIABLES]:
    raise ValueError("La submission final no cumple el contrato oficial de filas/columnas")
if not submission.id.equals(sample.id) or not np.isfinite(submission.loc[:, VARIABLES].to_numpy()).all():
    raise ValueError("La submission final tiene IDs, orden o valores inválidos")
submission.to_csv(OUTPUT_CSV, index=False)
sidecar = submission_sidecar(submission, OUTPUT_CSV, DATA_HASHES, model_id="E08-B",
                             source_artifact_hashes=source_hashes)
sidecar["blend"] = {"S06": 0.70, "ST01": 0.30, "alpha": ALPHA}
Path(OUTPUT_CSV + ".manifest.json").write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
print(f"[done] {OUTPUT_CSV}; rows={len(submission)}; columns={submission.columns.tolist()}; "
      f"elapsed_s={time.perf_counter()-started:.1f}", flush=True)
'''


def main() -> None:
    bundle = {relative: (ROOT / relative).read_text(encoding="utf-8")
              for relative in ("train/__init__.py", "train/extended_ensemble.py")}
    setup = SETUP.replace("__BUNDLED__", repr(bundle))
    cells = [
        _cell("# E08-B — combinación standalone de predicciones congeladas\n\n"
              "Combina S06 con ST01 sin reentrenar miembros. La prioridad son NPZ de predicción en float32; "
              "los CSV con sidecar verificado son una alternativa con precisión ya redondeada. "
              "No contiene pesos privados ni predicciones. El alpha 0.30 fue congelado con F1/F2 y es el "
              "extremo superior de la rejilla anterior.", "markdown"),
        _cell(CONFIG), _cell(setup)
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
