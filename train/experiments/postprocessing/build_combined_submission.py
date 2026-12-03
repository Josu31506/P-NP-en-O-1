"""Aplica el Ridge T-only validado al submission base de hybrid_crossarch."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.experiments.postprocessing.probe_ridge_alpha_stability import (
    PENALTY,
    RESULTS as RESULTS_DIR,
)
from train.experiments.postprocessing.run_correctors import (
    MAX_ROWS_PER_FOLD,
    build_features,
    evaluate_prediction,
    fit_ridge,
    load_folds,
    predict_ridge,
    sample_rows,
    upsample_gfs_inputs,
)
from train.utils.data import (
    DATA_DIR,
    VARS,
    load_data,
)


BASE_SUBMISSION = Path("/tmp/opencode/sub_crossarch.csv")
DEFAULT_OUTPUT = Path("/tmp/opencode/sub_crossarch_t_ridge.csv")
RIDGE_ALPHA_T = 1.25


def _fit_ridge(data: dict, fold_names: tuple[str, ...], seed_start: int):
    features, residuals = [], []
    for offset, fold_name in enumerate(fold_names):
        x, r = sample_rows(
            data[fold_name],
            MAX_ROWS_PER_FOLD,
            seed=seed_start + offset,
        )
        features.append(x)
        residuals.append(r)
    return fit_ridge(
        np.concatenate(features),
        np.concatenate(residuals),
        PENALTY,
    )


def _apply_corrections(
    prediction: np.ndarray,
    correction: np.ndarray,
) -> np.ndarray:
    adjusted = prediction.copy()
    t_index = VARS.index("T")
    adjusted[..., t_index] += np.float32(RIDGE_ALPHA_T) * correction[..., t_index]
    return adjusted.astype(np.float32, copy=False)


def _read_base_grid(
    base_path: Path,
    sample: pd.DataFrame,
    test_times: np.ndarray,
    spatial_shape: tuple[int, int],
) -> tuple[
    pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    base = pd.read_csv(base_path)
    if base.columns.tolist() != ["id", *VARS]:
        raise ValueError(f"columnas inesperadas en base: {base.columns.tolist()}")
    if not sample["id"].equals(base["id"]):
        raise ValueError("los IDs del submission base no coinciden con sample_submission")

    parts = sample["id"].str.split("_", n=2, expand=True)
    if parts.shape[1] != 3:
        raise ValueError("formato inesperado de id; se esperan timestamp_fila_columna")
    timestamps = parts[0].astype(str).to_numpy()
    rows = parts[1].to_numpy(dtype=np.int64)
    cols = parts[2].to_numpy(dtype=np.int64)
    n_rows, n_cols = spatial_shape
    if (
        (rows < 0).any() or (rows >= n_rows).any()
        or (cols < 0).any() or (cols >= n_cols).any()
    ):
        raise ValueError("el submission base contiene índices espaciales fuera de rango")

    scored_times = np.asarray(list(dict.fromkeys(timestamps)), dtype=str)
    test_positions = {str(timestamp): i for i, timestamp in enumerate(test_times)}
    missing = [timestamp for timestamp in scored_times if timestamp not in test_positions]
    if missing:
        raise ValueError(f"sample_submission contiene horas ausentes de test: {missing[:5]}")
    test_indices = np.asarray(
        [test_positions[timestamp] for timestamp in scored_times], dtype=np.int64
    )
    time_positions = {timestamp: i for i, timestamp in enumerate(scored_times)}
    scored_indices = np.asarray(
        [time_positions[timestamp] for timestamp in timestamps], dtype=np.int64
    )

    grid_shape = (len(scored_times), n_rows, n_cols)
    cell_indices = np.ravel_multi_index(
        (scored_indices, rows, cols), grid_shape
    )
    if len(np.unique(cell_indices)) != len(sample):
        raise ValueError("sample_submission contiene celdas duplicadas")
    if len(sample) != int(np.prod(grid_shape)):
        raise ValueError("sample_submission no cubre todas las celdas de cada hora")

    prediction = np.empty(grid_shape + (len(VARS),), dtype=np.float32)
    for channel, variable in enumerate(VARS):
        values = base[variable].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"el submission base contiene valores no finitos en {variable}")
        prediction[scored_indices, rows, cols, channel] = values
    return base, prediction, scored_times, test_indices, scored_indices, rows, cols


def _write_submission(
    output_path: Path,
    sample: pd.DataFrame,
    base_submission: pd.DataFrame,
    prediction: np.ndarray,
    scored_indices: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> None:
    if not sample["id"].equals(base_submission["id"]):
        raise ValueError("el submission base no conserva IDs del sample")
    submission = base_submission.copy()
    t_index = VARS.index("T")
    submission["T"] = prediction[scored_indices, rows, cols, t_index].round(3)
    if submission.isna().any().any():
        raise ValueError("el submission generado contiene valores nulos")
    if not np.isfinite(submission[list(VARS)].to_numpy(dtype=np.float64)).all():
        raise ValueError("el submission generado contiene valores no finitos")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    if len(submission) != len(sample) or not submission["id"].equals(sample["id"]):
        raise ValueError("el submission generado no conserva filas/IDs del sample")


def build_submission(base_path: Path, output_path: Path) -> dict:
    train, test = load_data()
    oof = load_folds(train)
    baseline_f3 = oof["F3"]["pred"]

    validation_model = _fit_ridge(oof, ("F1", "F2"), seed_start=101)
    correction_f3 = predict_ridge(validation_model, oof["F3"]["features"])
    corrected_f3 = _apply_corrections(
        baseline_f3,
        correction_f3,
    )
    hybrid_ens_reference_f3 = {
        "baseline": evaluate_prediction(baseline_f3, oof["F3"]),
        "combined": evaluate_prediction(corrected_f3, oof["F3"]),
        "baseline_rounded_3dp": evaluate_prediction(
            np.round(baseline_f3, 3).astype(np.float32), oof["F3"]
        ),
        "combined_rounded_3dp": evaluate_prediction(
            np.round(corrected_f3, 3).astype(np.float32), oof["F3"]
        ),
    }

    final_model = validation_model
    del oof
    gc.collect()

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    (
        base_submission,
        base_grid,
        scored_times,
        test_indices,
        scored_indices,
        rows,
        cols,
    ) = _read_base_grid(
        base_path,
        sample,
        test.times,
        (len(test.static.wrf_lats), len(test.static.wrf_lons)),
    )
    test_features = build_features(
        base_grid,
        upsample_gfs_inputs(test.X[test_indices], test.static),
        scored_times,
        test.static,
    )
    correction_test = predict_ridge(final_model, test_features)

    corrected_test = _apply_corrections(
        base_grid,
        correction_test,
    )
    _write_submission(
        output_path,
        sample,
        base_submission,
        corrected_test,
        scored_indices,
        rows,
        cols,
    )
    return {
        "base_submission": str(base_path),
        "output_submission": str(output_path.resolve()),
        "n_rows": len(sample),
        "n_scored_times": len(scored_times),
        "ridge_alpha_T": RIDGE_ALPHA_T,
        "ridge_training_folds": ["F1", "F2"],
        "ridge_training_reference": "hybrid_ens OOF residuals",
        "reference_oof_base": "hybrid_ens",
        "reference_F3_oof_metrics": hybrid_ens_reference_f3,
        "crossarch_transfer_validation": str(
            RESULTS_DIR / "crossarch_t_correction.json"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-submission", type=Path, default=BASE_SUBMISSION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.base_submission.is_file():
        raise FileNotFoundError(f"no existe el submission base: {args.base_submission}")
    result = build_submission(args.base_submission, args.out)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / "crossarch_submission_build.json"
    report_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
