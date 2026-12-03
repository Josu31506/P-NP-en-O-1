"""Resume cambios mensuales de WRF y scores OOF del ensamble."""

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
from train.utils.data import VARS, hour_of_day, load_data
from train.utils.metrics import climatology, evaluate


HOURS_3H = tuple(range(0, 24, 3))
RESULTS = Path(__file__).parent / "results" / "2026-12-02"


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    a = left.reshape(-1).astype(np.float64)
    b = right.reshape(-1).astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _monthly_wrf(train) -> tuple[dict, dict]:
    datetimes = pd.to_datetime(train.times, format="%Y%m%d%H")
    hours = hour_of_day(train.times)
    score_hour_mask = np.isin(hours, HOURS_3H)
    monthly, monthly_climatologies = {}, {}

    for month in sorted(datetimes.month.unique()):
        mask = (datetimes.month == month) & score_hour_mask
        values = train.Y[mask]
        selected_hours = hours[mask]
        month_clim = climatology(values, train.times[mask])
        monthly_climatologies[int(month)] = month_clim
        anomalies = values - month_clim[selected_hours]
        monthly[int(month)] = {
            "n_hours_3h": int(mask.sum()),
            "variables": {},
        }
        for index, variable in enumerate(VARS):
            raw = values[..., index].reshape(-1)
            anomaly = anomalies[..., index].reshape(-1)
            monthly[int(month)]["variables"][variable] = {
                "mean": float(raw.mean()),
                "std": float(raw.std()),
                "p05": float(np.quantile(raw, 0.05)),
                "p50": float(np.quantile(raw, 0.50)),
                "p95": float(np.quantile(raw, 0.95)),
                "within_month_hour_cell_anomaly_std": float(anomaly.std()),
            }

    climatology_pairs = {}
    months = sorted(monthly_climatologies)
    for position, left_month in enumerate(months):
        for right_month in months[position + 1:]:
            comparison = {}
            for index, variable in enumerate(VARS):
                left = monthly_climatologies[left_month][..., index]
                right = monthly_climatologies[right_month][..., index]
                difference = left - right
                comparison[variable] = {
                    "cell_hour_map_correlation": _correlation(left, right),
                    "mean_absolute_change": float(np.abs(difference).mean()),
                    "rms_change": float(np.sqrt(np.square(difference).mean())),
                }
            climatology_pairs[f"{left_month}-{right_month}"] = comparison
    return monthly, climatology_pairs


def _oof_scores() -> dict:
    scores = {}
    for fold in FOLDS:
        prediction = compose_hybrid_ens(fold)
        true = np.load(CACHE / f"{fold}_true.npy")
        times = np.load(CACHE / f"{fold}_times.npy")
        clim = np.load(CACHE / f"{fold}_clim.npy")
        metrics = evaluate(prediction, true, times, clim, hours=HOURS_3H)
        scores[fold] = {
            "score_3h": float(metrics["score"]),
            "score_3h_by_variable": {
                variable: float(metrics["score_by_variable"][variable])
                for variable in VARS
            },
        }
    return scores


def main() -> None:
    train, test = load_data()
    monthly, climatology_pairs = _monthly_wrf(train)
    test_times = pd.to_datetime(test.times, format="%Y%m%d%H")
    result = {
        "cache": str(CACHE),
        "scored_hours_utc": list(HOURS_3H),
        "monthly_wrf_3h": monthly,
        "monthly_cell_hour_climatology_comparisons": climatology_pairs,
        "hybrid_ens_oof_scores_3h": _oof_scores(),
        "test_labels_available": test.Y is not None,
        "test_period": [
            str(test_times.min()),
            str(test_times.max()),
        ],
        "note": (
            "Monthly target statistics are descriptive. Test WRF labels are "
            "unavailable; do not infer their distribution from train."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "monthly_wrf.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "monthly_wrf_3h": monthly,
        "hybrid_ens_oof_scores_3h": result["hybrid_ens_oof_scores_3h"],
        "test_labels_available": result["test_labels_available"],
        "test_period": result["test_period"],
    }, indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
