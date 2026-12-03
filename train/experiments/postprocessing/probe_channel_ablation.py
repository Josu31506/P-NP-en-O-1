"""Ablación Ridge: primero solo T, luego un canal adicional por prueba."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.experiments.postprocessing.probe_ridge_alpha_stability import (
    ALPHAS,
    PENALTY,
    _per_variable_alpha,
)
from train.experiments.postprocessing.run_correctors import (
    CACHE,
    FOLDS,
    MAX_ROWS_PER_FOLD,
    evaluate_prediction,
    fit_ridge,
    load_folds,
    predict_ridge,
    sample_rows,
)
from train.utils.data import VARS


RESULTS = Path(__file__).parent / "results" / "2026-12-02"


def _apply_channels(base: np.ndarray, correction: np.ndarray, alphas: dict) -> np.ndarray:
    scales = np.asarray(
        [alphas.get(variable, 0.0) for variable in VARS], dtype=np.float32
    )
    return base + correction * scales[None, None, None, :]


def main() -> None:
    data = load_folds()
    x1, r1 = sample_rows(data["F1"], MAX_ROWS_PER_FOLD, seed=101)
    x2, r2 = sample_rows(data["F2"], MAX_ROWS_PER_FOLD, seed=102)

    selector = fit_ridge(x1, r1, PENALTY)
    correction2 = predict_ridge(selector, data["F2"]["features"])
    selected_alphas, alpha_scores = _per_variable_alpha(
        data["F2"]["pred"], correction2, data["F2"]
    )

    refit = fit_ridge(np.concatenate([x1, x2]), np.concatenate([r1, r2]), PENALTY)
    correction3 = predict_ridge(refit, data["F3"]["features"])
    base = data["F3"]["pred"]
    baseline_metrics = evaluate_prediction(base, data["F3"])
    scenarios = {}

    t_only = {variable: 0.0 for variable in VARS}
    t_only["T"] = selected_alphas["T"]
    t_pred = _apply_channels(base, correction3, t_only)
    t_metrics = evaluate_prediction(t_pred, data["F3"])
    scenarios["T_only"] = {
        "alphas": t_only,
        "metrics": t_metrics,
        "delta_vs_base": t_metrics["score_3h"] - baseline_metrics["score_3h"],
    }

    if scenarios["T_only"]["delta_vs_base"] > 0:
        for variable in ("RH", "U", "V"):
            alphas = dict(t_only)
            alphas[variable] = selected_alphas[variable]
            metrics = evaluate_prediction(
                _apply_channels(base, correction3, alphas), data["F3"]
            )
            scenarios[f"T_plus_{variable}"] = {
                "alphas": alphas,
                "metrics": metrics,
                "delta_vs_base": metrics["score_3h"] - baseline_metrics["score_3h"],
                "delta_vs_T_only": metrics["score_3h"] - t_metrics["score_3h"],
            }

    result = {
        "cache": str(CACHE),
        "ridge_penalty": PENALTY,
        "alpha_search": list(ALPHAS),
        "alpha_selected_on_F2": selected_alphas,
        "F2_score_by_alpha_and_variable": alpha_scores,
        "F3_base": baseline_metrics,
        "F3_scenarios": scenarios,
        "selection_note": (
            "All alphas were selected in F2. F3 is a single diagnostic fold; "
            "do not select a final composition on F3 alone."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "ridge_channel_ablation.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "alpha_F2": selected_alphas,
        "base_F3": baseline_metrics["score_3h"],
        "scenarios": {
            name: {
                "score_3h": details["metrics"]["score_3h"],
                "delta_vs_base": details["delta_vs_base"],
                "delta_vs_T_only": details.get("delta_vs_T_only"),
            }
            for name, details in scenarios.items()
        },
    }, indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
