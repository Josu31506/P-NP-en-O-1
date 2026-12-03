"""Prueba alpha Ridge por variable y estabilidad temporal del residuo OOF."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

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
from train.utils.data import VARS, hour_of_day
from train.utils.metrics import evaluate


ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25)
PENALTY = 1.0
RESULTS = Path(__file__).parent / "results" / "2026-12-02"


def _per_variable_alpha(pred, correction, fold) -> tuple[dict, dict]:
    scores = {variable: {} for variable in VARS}
    for alpha in ALPHAS:
        metrics = evaluate(
            pred + alpha * correction,
            fold["true"],
            fold["times"],
            fold["clim"],
            hours=tuple(range(0, 24, 3)),
        )
        for variable in VARS:
            scores[variable][str(alpha)] = float(
                metrics["score_by_variable"][variable]
            )
    selected = {
        variable: max(ALPHAS, key=lambda a: scores[variable][str(a)])
        for variable in VARS
    }
    return selected, scores


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    a, b = left.reshape(-1), right.reshape(-1)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _residual_stability(data: dict) -> dict:
    diagnostics = {}
    for fold_name in FOLDS:
        fold = data[fold_name]
        selected = np.isin(
            hour_of_day(fold["times"]), np.arange(0, 24, 3)
        )
        residual = (fold["true"] - fold["pred"])[selected]
        times = fold["times"][selected]

        per_variable = {}
        for index, variable in enumerate(VARS):
            values = residual[..., index]
            map_bias = values.mean(axis=0)
            row_corr = _correlation(values[:, 1:, :], values[:, :-1, :])
            col_corr = _correlation(values[:, :, 1:], values[:, :, :-1])
            spatial_correlations = [
                value for value in (row_corr, col_corr) if value is not None
            ]
            per_variable[variable] = {
                "mean_correction_target": float(values.mean()),
                "std": float(values.std()),
                "spatial_lag1_corr": (
                    float(np.mean(spatial_correlations))
                    if spatial_correlations else None
                ),
                "cell_bias_map": map_bias,
                "oracle_cell_bias_fraction": float(
                    (map_bias ** 2).mean() / (values ** 2).mean()
                ),
                "hour_bias": {
                    str(hour): float(
                        values[hour_of_day(times) == hour].mean()
                    )
                    for hour in range(0, 24, 3)
                },
            }
        diagnostics[fold_name] = per_variable

    map_correlations = {}
    hour_correlations = {}
    for left, right in combinations(FOLDS, 2):
        map_correlations[f"{left}-{right}"] = {}
        hour_correlations[f"{left}-{right}"] = {}
        for variable in VARS:
            left_map = diagnostics[left][variable]["cell_bias_map"]
            right_map = diagnostics[right][variable]["cell_bias_map"]
            map_correlations[f"{left}-{right}"][variable] = _correlation(
                left_map, right_map
            )
            left_hour = np.asarray(
                list(diagnostics[left][variable]["hour_bias"].values())
            )
            right_hour = np.asarray(
                list(diagnostics[right][variable]["hour_bias"].values())
            )
            hour_correlations[f"{left}-{right}"][variable] = _correlation(
                left_hour, right_hour
            )

    report = {}
    for fold_name in FOLDS:
        report[fold_name] = {}
        for variable in VARS:
            current = diagnostics[fold_name][variable]
            report[fold_name][variable] = {
                key: value
                for key, value in current.items()
                if key != "cell_bias_map"
            }
    return {
        "per_fold": report,
        "cell_bias_map_correlation": map_correlations,
        "hour_bias_correlation_3h": hour_correlations,
        "note": (
            "oracle_cell_bias_fraction is descriptive within-fold variance "
            "explained by that fold's mean residual per cell; it is not an "
            "out-of-fold estimate of a deployable correction."
        ),
    }


def main() -> None:
    data = load_folds()
    x1, r1 = sample_rows(data["F1"], MAX_ROWS_PER_FOLD, seed=101)
    x2, r2 = sample_rows(data["F2"], MAX_ROWS_PER_FOLD, seed=102)
    selector = fit_ridge(x1, r1, PENALTY)
    correction2 = predict_ridge(selector, data["F2"]["features"])
    alphas, alpha_scores = _per_variable_alpha(
        data["F2"]["pred"], correction2, data["F2"]
    )

    x_train = np.concatenate([x1, x2])
    r_train = np.concatenate([r1, r2])
    refit = fit_ridge(x_train, r_train, PENALTY)
    correction3 = predict_ridge(refit, data["F3"]["features"])
    alpha_array = np.asarray([alphas[v] for v in VARS], dtype=np.float32)
    corrected3 = data["F3"]["pred"] + correction3 * alpha_array[None, None, None, :]

    result = {
        "cache": str(CACHE),
        "ridge_penalty": PENALTY,
        "alpha_selected_per_variable_on_F2": alphas,
        "F2_score_by_alpha_and_variable": alpha_scores,
        "F3_base": evaluate_prediction(data["F3"]["pred"], data["F3"]),
        "F3_ridge_per_variable_alpha": evaluate_prediction(
            corrected3, data["F3"]
        ),
        "residual_stability": _residual_stability(data),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "ridge_alpha_stability.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "alpha_F2": alphas,
        "F3_base": result["F3_base"]["score_3h"],
        "F3_ridge_per_variable_alpha":
            result["F3_ridge_per_variable_alpha"]["score_3h"],
        "bias_map_corr": result["residual_stability"][
            "cell_bias_map_correlation"
        ],
    }, indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
