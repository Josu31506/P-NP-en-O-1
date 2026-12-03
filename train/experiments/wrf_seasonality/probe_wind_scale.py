"""Compara escalas mensuales de anomalías U/V con una contracción fija."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.experiments.postprocessing.run_correctors import (
    CACHE,
    FOLDS,
    compose_hybrid_ens,
)
from train.utils.data import VARS, hour_of_day, load_data, make_folds
from train.utils.metrics import climatology, evaluate


HOURS_3H = tuple(range(0, 24, 3))
WIND_VARIABLES = ("U", "V")
SCALE_GRID = tuple(np.round(np.arange(0.5, 1.501, 0.05), 2))
RESULTS = Path(__file__).parent / "results" / "2026-12-02"


def _forecast_month_scales(
    split, validation_month: int | None = None
) -> tuple[dict, dict]:
    times, targets = split.times, split.Y
    months = pd.to_datetime(times, format="%Y%m%d%H").month.to_numpy()
    hours = hour_of_day(times)
    train_ids = split.train_indices
    monthly_scales, monthly_counts = {}, {}

    for month in sorted(np.unique(months[train_ids])):
        ids = train_ids[
            (months[train_ids] == month)
            & np.isin(hours[train_ids], HOURS_3H)
        ]
        month_clim = climatology(targets[ids], times[ids])
        anomalies = targets[ids] - month_clim[hours[ids]]
        monthly_scales[int(month)] = anomalies.std(axis=(0, 1, 2))
        monthly_counts[int(month)] = int(
            len(ids) * np.prod(targets.shape[1:3])
        )

    available_months = np.asarray(sorted(monthly_scales))
    monthly_values = np.stack(
        [monthly_scales[int(month)] for month in available_months]
    )
    weights = np.asarray(
        [monthly_counts[int(month)] for month in available_months],
        dtype=np.float64,
    )
    train_scale = np.sqrt(np.average(monthly_values ** 2, axis=0, weights=weights))
    carry_scale = monthly_values[-1]
    log_slope = np.polyfit(
        available_months.astype(np.float64),
        np.log(np.maximum(monthly_values, 1e-8)),
        deg=1,
    )[0]
    next_month = (
        int(months[split.eval_indices[0]])
        if validation_month is None else int(validation_month)
    )
    trend_scale = np.exp(
        np.log(np.maximum(carry_scale, 1e-8))
        + log_slope * (next_month - available_months[-1])
    )
    return {
        "carry": carry_scale / train_scale,
        "trend": trend_scale / train_scale,
    }, {
        "training_months": available_months.tolist(),
        "validation_month": next_month,
        "monthly_anomaly_std": {
            str(month): {
                variable: float(monthly_scales[int(month)][index])
                for index, variable in enumerate(VARS)
            }
            for month in available_months
        },
        "estimated_next_month_std": {
            method: {
                variable: float(scale[index])
                for index, variable in enumerate(VARS)
            }
            for method, scale in (
                ("carry", carry_scale),
                ("trend", trend_scale),
            )
        },
    }


def _scale_prediction(prediction, clim, times, factors):
    hours = hour_of_day(times)
    clim_at_time = clim[hours]
    return clim_at_time + (prediction - clim_at_time) * factors[
        None, None, None, :
    ]


def _evaluate_scale(prediction, true, times, clim, factors) -> dict:
    adjusted = _scale_prediction(prediction, clim, times, factors)
    metrics = evaluate(adjusted, true, times, clim, hours=HOURS_3H)
    return {
        "score_3h": float(metrics["score"]),
        "score_3h_by_variable": {
            variable: float(metrics["score_by_variable"][variable])
            for variable in VARS
        },
        "factors": {
            variable: float(factors[index])
            for index, variable in enumerate(VARS)
        },
    }


def main() -> None:
    train, _ = load_data()
    splits = dict(make_folds(train, list(FOLDS)))
    folds = {}
    for fold in FOLDS:
        prediction = compose_hybrid_ens(fold)
        true = np.load(CACHE / f"{fold}_true.npy")
        times = np.load(CACHE / f"{fold}_times.npy")
        clim = np.load(CACHE / f"{fold}_clim.npy")
        scales, scale_diagnostics = _forecast_month_scales(splits[fold])
        folds[fold] = {
            "prediction": prediction,
            "true": true,
            "times": times,
            "clim": clim,
            "scales": scales,
            "scale_diagnostics": scale_diagnostics,
        }

    fixed_scales = np.ones(len(VARS), dtype=np.float32)
    validation = folds["F2"]
    for variable in WIND_VARIABLES:
        index = VARS.index(variable)
        best = None
        for alpha in SCALE_GRID:
            factors = np.ones(len(VARS), dtype=np.float32)
            factors[index] = alpha
            metrics = evaluate(
                _scale_prediction(
                    validation["prediction"],
                    validation["clim"],
                    validation["times"],
                    factors,
                ),
                validation["true"],
                validation["times"],
                validation["clim"],
                hours=HOURS_3H,
            )
            score = metrics["score_by_variable"][variable]
            if best is None or score > best["score"]:
                best = {"alpha": float(alpha), "score": float(score)}
        fixed_scales[index] = best["alpha"]

    result = {
        "cache": str(CACHE),
        "scored_hours_utc": list(HOURS_3H),
        "monthly_scale_definition": (
            "within-month anomaly std after removing that month's "
            "hour/cell climatology, estimated from training data only"
        ),
        "carry_factor_definition": (
            "last training month's anomaly std / pooled training monthly std"
        ),
        "trend_factor_definition": (
            "log-linear extrapolation of training monthly anomaly std / "
            "pooled training monthly std"
        ),
        "fixed_alpha_selected_on_F2": {
            variable: float(fixed_scales[VARS.index(variable)])
            for variable in WIND_VARIABLES
        },
        "fixed_alpha_grid": list(SCALE_GRID),
        "per_fold": {},
        "selection_note": (
            "The fixed shrinkage is selected on F2 and evaluated on F3. "
            "Fold results are exploratory; test WRF labels are unavailable."
        ),
    }
    for fold, data in folds.items():
        baseline = np.ones(len(VARS), dtype=np.float32)
        carry = baseline.copy()
        carry[2:4] = data["scales"]["carry"][2:4]
        trend = baseline.copy()
        trend[2:4] = data["scales"]["trend"][2:4]
        result["per_fold"][fold] = {
            "scale_diagnostics": data["scale_diagnostics"],
            "scores": {
                method: _evaluate_scale(
                    data["prediction"], data["true"], data["times"],
                    data["clim"], factors,
                )
                for method, factors in (
                    ("baseline", baseline),
                    ("carry_month_scale", carry),
                    ("extrapolated_trend", trend),
                    ("fixed_alpha_selected_on_F2", fixed_scales),
                )
            },
        }

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "monthly_wind_scale.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    compact = {
        fold: {
            method: values["score_3h"]
            for method, values in entry["scores"].items()
        }
        for fold, entry in result["per_fold"].items()
    }
    print(json.dumps({
        "fixed_alpha_selected_on_F2": result["fixed_alpha_selected_on_F2"],
        "scores_by_fold": compact,
    }, indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
