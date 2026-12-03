"""Amplía el barrido de alpha Ridge para corregir únicamente T."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.experiments.postprocessing.probe_ridge_alpha_stability import PENALTY
from train.experiments.postprocessing.run_correctors import (
    CACHE,
    MAX_ROWS_PER_FOLD,
    evaluate_prediction,
    fit_ridge,
    load_folds,
    predict_ridge,
    sample_rows,
)
from train.utils.data import VARS


ALPHAS = (
    0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25,
    1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0,
)
RESULTS = Path(__file__).parent / "results" / "2026-12-02"


def _t_only_prediction(base: np.ndarray, correction: np.ndarray, alpha: float):
    scales = np.zeros(len(VARS), dtype=np.float32)
    scales[VARS.index("T")] = alpha
    return base + correction * scales[None, None, None, :]


def main() -> None:
    data = load_folds()
    x1, r1 = sample_rows(data["F1"], MAX_ROWS_PER_FOLD, seed=101)
    x2, r2 = sample_rows(data["F2"], MAX_ROWS_PER_FOLD, seed=102)

    selector = fit_ridge(x1, r1, PENALTY)
    correction2 = predict_ridge(selector, data["F2"]["features"])
    f2_curve = {}
    for alpha in ALPHAS:
        prediction = _t_only_prediction(
            data["F2"]["pred"], correction2, alpha
        )
        f2_curve[str(alpha)] = evaluate_prediction(
            prediction, data["F2"]
        )["score_3h_by_variable"]["T"]
    selected_alpha = max(ALPHAS, key=lambda alpha: f2_curve[str(alpha)])

    refit = fit_ridge(
        np.concatenate([x1, x2]), np.concatenate([r1, r2]), PENALTY
    )
    correction3 = predict_ridge(refit, data["F3"]["features"])
    f3_base = evaluate_prediction(data["F3"]["pred"], data["F3"])
    f3_curve = {}
    for alpha in ALPHAS:
        metrics = evaluate_prediction(
            _t_only_prediction(data["F3"]["pred"], correction3, alpha),
            data["F3"],
        )
        f3_curve[str(alpha)] = {
            "score_3h": metrics["score_3h"],
            "score_3h_T": metrics["score_3h_by_variable"]["T"],
        }

    result = {
        "cache": str(CACHE),
        "ridge_penalty": PENALTY,
        "alpha_grid": list(ALPHAS),
        "alpha_selected_on_F2_for_T": selected_alpha,
        "F2_score_T_by_alpha": f2_curve,
        "F3_base": f3_base,
        "F3_T_only_by_alpha_diagnostic": f3_curve,
        "F3_selected_on_F2": f3_curve[str(selected_alpha)],
        "selection_note": (
            "Alpha is selected using only T's F2 score. The full F3 curve is "
            "diagnostic and must not be used to select alpha."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "ridge_t_alpha_sweep.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "alpha_selected_on_F2_for_T": selected_alpha,
        "F2_T_score_at_selected_alpha": f2_curve[str(selected_alpha)],
        "F3_base_score": f3_base["score_3h"],
        "F3_selected_alpha": f3_curve[str(selected_alpha)],
        "F3_diagnostic_curve": f3_curve,
    }, indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
