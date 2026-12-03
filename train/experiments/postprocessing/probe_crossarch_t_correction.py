"""Mide transferencia de Ridge T-only al F3 de hybrid_crossarch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.experiments.postprocessing.probe_ridge_alpha_stability import (
    PENALTY,
    RESULTS,
)
from train.experiments.postprocessing.run_correctors import (
    CACHE,
    MAX_ROWS_PER_FOLD,
    evaluate_prediction,
    fit_ridge,
    load_folds,
    local_mean,
    predict_ridge,
    sample_rows,
)
from train.utils.data import VARS


ROOT = Path(__file__).resolve().parents[3]
ARCHITECTURES = {
    "convlstm": "2026-12-01/20.36.42",
    "unet": "2026-12-01/20.46.01",
    "vae_per_var": "2026-12-01/20.58.31",
}
RIDGE_ALPHA_T = 1.25


def _hybrid_ens_uv_f3() -> np.ndarray:
    specs = [
        np.load(CACHE / f"F3_spec{seed}.npy", mmap_mode="r")
        for seed in range(3)
    ]
    uv, rt0, rt1 = (
        np.load(CACHE / f"F3_{name}.npy", mmap_mode="r")
        for name in ("uv0", "rt0", "rt1")
    )
    return np.stack(
        [
            np.mean([member[..., 0] for member in specs + [uv]], axis=0),
            np.mean([uv[..., 1], rt0[..., 1], rt1[..., 1]], axis=0),
            np.mean([member[..., 2] for member in specs], axis=0),
            np.mean([member[..., 3] for member in specs + [uv]], axis=0),
        ],
        axis=-1,
    ).astype(np.float32)


def _crossarch_f3() -> tuple[np.ndarray, dict[str, str]]:
    base = _hybrid_ens_uv_f3()
    model_predictions = []
    sources = {}
    for model, run in ARCHITECTURES.items():
        path = ROOT / "train" / "history" / model / run / "F3" / "pred.npy"
        if not path.is_file():
            raise FileNotFoundError(f"falta predicción OOF para {model}: {path}")
        prediction = np.load(path, mmap_mode="r")
        if prediction.shape != base.shape:
            raise ValueError(
                f"forma inesperada para {model}: {prediction.shape}, "
                f"esperada {base.shape}"
            )
        model_predictions.append(np.asarray(prediction, dtype=np.float32))
        sources[model] = str(path)

    mean_models = np.mean(model_predictions, axis=0)
    crossarch = base.copy()
    for channel in (VARS.index("RH"), VARS.index("U"), VARS.index("V")):
        crossarch[..., channel] = (
            0.5 * base[..., channel] + 0.5 * mean_models[..., channel]
        )
    crossarch[..., VARS.index("RH")] = np.clip(
        crossarch[..., VARS.index("RH")], 0.0, 100.0
    )
    return crossarch.astype(np.float32), sources


def main() -> None:
    data = load_folds()
    f3 = data["F3"]
    crossarch, sources = _crossarch_f3()

    samples = [
        sample_rows(data[fold], MAX_ROWS_PER_FOLD, seed=seed)
        for fold, seed in (("F1", 101), ("F2", 102))
    ]
    model = fit_ridge(
        np.concatenate([item[0] for item in samples]),
        np.concatenate([item[1] for item in samples]),
        PENALTY,
    )

    features = f3["features"].copy()
    features[..., :4] = crossarch
    features[..., 4:8] = local_mean(crossarch)
    correction = predict_ridge(model, features)
    corrected = crossarch.copy()
    t_index = VARS.index("T")
    corrected[..., t_index] += (
        np.float32(RIDGE_ALPHA_T) * correction[..., t_index]
    )

    result = {
        "baseline": "hybrid_crossarch (F3 OOF)",
        "corrector_training_base": "hybrid_ens (F1+F2 OOF residuals)",
        "ridge_alpha": PENALTY,
        "T_alpha_selected_on_F2": RIDGE_ALPHA_T,
        "architecture_predictions": sources,
        "F3_base": evaluate_prediction(crossarch, f3),
        "F3_T_only": evaluate_prediction(corrected, f3),
        "F3_base_rounded_3dp": evaluate_prediction(
            np.round(crossarch, 3).astype(np.float32), f3
        ),
        "F3_T_only_rounded_3dp": evaluate_prediction(
            np.round(corrected, 3).astype(np.float32), f3
        ),
        "transfer_caveat": (
            "The residual model is trained on hybrid_ens F1+F2. T predictions "
            "match hybrid_crossarch, while RH/U/V feature channels differ; "
            "this F3 check measures that transfer but does not provide "
            "crossarch-specific F1/F2 residual training."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "crossarch_t_correction.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
