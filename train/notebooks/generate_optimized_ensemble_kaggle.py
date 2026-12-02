"""Generate the standalone optimized S06/ST01 ensemble notebook without private coefficients."""
from __future__ import annotations

import json
from pathlib import Path

from train.notebooks.generate_extended_ensemble_kaggle import CONFIG, ROOT, SETUP, _cell

OUT = Path(__file__).with_name("optimized_ensemble_kaggle.ipynb")


def notebook() -> dict:
    config = CONFIG.replace(
        'ALPHA = 0.30  # máximo de la rejilla ya evaluada; no ampliar ni ajustar con F3',
        'ALPHA = 0.30  # public E08-B fallback; local private JSON can provide four weights\n'
        'ALPHA_CONFIG_PATH = None  # optional private Kaggle input JSON; never commit it\n'
        'H03_NPZ_PATH = None  # optional raw prediction artifact from terrain_h03_kaggle.ipynb\n'
        'H03_ALPHA = 0.0  # optional third-member weight; set through private config'
    )
    bundled = {relative: (ROOT / relative).read_text(encoding="utf-8")
               for relative in ("train/__init__.py", "train/extended_ensemble.py")}
    setup = SETUP.replace("__BUNDLED__", repr(bundled)).replace(
        'started = time.perf_counter()\n',
        '''# Optional private config: {"alpha_by_variable": {"RH": ..., "T": ..., "U": ..., "V": ...}, "h03_alpha": 0.0}
if ALPHA_CONFIG_PATH:
    private_config = json.loads(Path(ALPHA_CONFIG_PATH).read_text(encoding="utf-8"))
    if "alpha_by_variable" in private_config:
        alpha_map = private_config["alpha_by_variable"]
        if set(alpha_map) != set(VARIABLES): raise ValueError("private alpha config must specify RH,T,U,V")
        ALPHA = [alpha_map[name] for name in VARIABLES]
    elif "alpha" in private_config:
        ALPHA = private_config["alpha"]
    else:
        raise ValueError("private config requires alpha_by_variable or alpha")
    H03_ALPHA = private_config.get("h03_alpha", 0.0)
    print("[config] loaded private frozen blend weights from the attached input", flush=True)
else:
    print("[config] using frozen E08-B scalar alpha=0.30", flush=True)

if np.any(np.asarray(H03_ALPHA, dtype=np.float64) > 0) and not H03_NPZ_PATH:
    raise ValueError("positive H03_ALPHA requires a provenance-checked H03 prediction NPZ")
if S06_MODE == "csv" and np.any(np.asarray(H03_ALPHA, dtype=np.float64) > 0):
    raise ValueError("H03 blending requires raw S06/ST01 prediction tensors, not rounded CSVs")

started = time.perf_counter()
'''
    ).replace(
        '    VARIABLES, blend_predictions, blend_submissions, build_submission,',
        '    VARIABLES, blend_predictions, blend_three_predictions, blend_submissions, build_submission,')
    setup = setup.replace(
        '    load_s06_individual_npz, load_st01_seeds, load_submission_csv,',
        '    load_model_prediction_npz, load_s06_individual_npz, load_st01_seeds, load_submission_csv,')
    setup = setup.replace(
        '    blended = blend_predictions(s06, st01, ALPHA)',
        '''    h03 = load_model_prediction_npz(H03_NPZ_PATH, "H03", 0, DATA_HASHES, TIMES) if H03_NPZ_PATH else None
    if h03 is not None:
        blended = blend_three_predictions(s06, st01, h03, ALPHA, H03_ALPHA)
    else:
        blended = blend_predictions(s06, st01, ALPHA)''')
    setup = setup.replace(
        '    source_paths += [Path(ST01_SEED_PATHS[s]) for s in (0, 1, 2)]',
        '    source_paths += [Path(ST01_SEED_PATHS[s]) for s in (0, 1, 2)]\n'
        '    if H03_NPZ_PATH: source_paths += [Path(H03_NPZ_PATH)]')
    setup = setup.replace(
        'sidecar = submission_sidecar(submission, OUTPUT_CSV, DATA_HASHES, model_id="E08-B",',
        'has_h03 = bool(H03_NPZ_PATH) and np.any(np.asarray(H03_ALPHA, dtype=np.float64) > 0)\n'
        'sidecar = submission_sidecar(submission, OUTPUT_CSV, DATA_HASHES, model_id="E10-B" if has_h03 else "E08-B",')
    setup = setup.replace(
        'sidecar["blend"] = {"S06": 0.70, "ST01": 0.30, "alpha": ALPHA}',
        'sidecar["blend"] = {"S06": np.asarray(1-np.asarray(ALPHA)-np.asarray(H03_ALPHA)).tolist(),\n'
        '                    "ST01": np.asarray(ALPHA).tolist(), "H03": np.asarray(H03_ALPHA).tolist()}')
    cells = [
        _cell("# Optimized ensemble — standalone prediction combiner\n\n"
              "Combines frozen S06 and ST01 outputs without re-training; an optional provenance-checked "
              "H03 raw prediction can be added without re-training H03. Prefers provenance-checked NPZ "
              "predictions; verified CSV submissions are a lower-precision fallback. E09 per-variable "
              "coefficients may be loaded from a private Kaggle input JSON and are not embedded here. "
              "The default remains the previously evaluated E08-B alpha=0.30. Validation folds are not "
              "used inside this notebook to tune coefficients.", "markdown"),
        _cell(config),
        _cell(setup),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    OUT.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
