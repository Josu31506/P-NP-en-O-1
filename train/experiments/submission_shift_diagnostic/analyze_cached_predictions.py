"""Compare saved fold-weighted and recency predictions without fitting models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.models import MODELS
from train.utils.common import HISTORY_DIR
from train.utils.data import DATA_DIR, VARS, load_data

ROOT = Path(__file__).resolve().parents[3]
FOLD_WEIGHTS = HISTORY_DIR / "cnn_specialists_fold_ensemble" / "weights.pt"
RECENCY_WEIGHTS = HISTORY_DIR / "cnn_specialists" / "weights.pt"
RECENCY_SUBMISSION = ROOT / "train" / "submission_rec_s2.csv"


def _submission_frame(prediction: np.ndarray, sample: pd.DataFrame, times: np.ndarray) -> pd.DataFrame:
    position = {time: i for i, time in enumerate(times)}
    parts = sample["id"].str.split("_", expand=True)
    time_idx = parts[0].map(position)
    if time_idx.isna().any():
        raise ValueError("sample submission contains timestamps absent from test data")
    rows = parts[1].to_numpy(dtype=np.int64)
    cols = parts[2].to_numpy(dtype=np.int64)
    result = pd.DataFrame({"id": sample["id"]})
    for channel_idx, channel in enumerate(VARS):
        values = prediction[time_idx.to_numpy(dtype=np.int64), rows, cols, channel_idx]
        result[channel] = values.round(3)
    return result


def _prediction_metrics(left: np.ndarray, right: np.ndarray) -> dict:
    delta = left.astype(np.float64) - right.astype(np.float64)
    return {
        "mean_delta": float(delta.mean()),
        "std_delta": float(delta.std()),
        "mean_absolute_delta": float(np.abs(delta).mean()),
        "p95_absolute_delta": float(np.quantile(np.abs(delta), 0.95)),
        "prediction_correlation": float(np.corrcoef(left, right)[0, 1]),
    }


def _time_gaps(times: np.ndarray) -> dict:
    parsed = pd.DatetimeIndex(pd.to_datetime(times, format="%Y%m%d%H"))
    complete = pd.date_range(parsed.min(), parsed.max(), freq="h")
    missing = complete.difference(parsed)
    missing_runs = []
    if len(missing):
        run_ids = missing.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum()
        for _, run in missing.to_series().groupby(run_ids):
            missing_runs.append({
                "start": run.iloc[0].strftime("%Y%m%d%H"),
                "end": run.iloc[-1].strftime("%Y%m%d%H"),
                "hours": int(len(run)),
            })
    return {
        "start": parsed.min().strftime("%Y%m%d%H"),
        "end": parsed.max().strftime("%Y%m%d%H"),
        "available_hours": int(len(parsed)),
        "missing_hours_inside_span": int(len(missing)),
        "missing_runs": missing_runs,
    }


def _missing_lag_counts(sample: pd.DataFrame, times: np.ndarray) -> dict:
    available = set(pd.to_datetime(times, format="%Y%m%d%H"))
    target_times = pd.to_datetime(sample["id"].str[:10], format="%Y%m%d%H")
    affected: dict[str, int] = {}
    affected_times = []
    for timestamp in target_times.unique():
        missing = [
            lag for lag in (2, 1)
            if timestamp - pd.Timedelta(hours=lag) not in available
        ]
        if missing:
            key = ",".join(map(str, missing))
            affected[key] = affected.get(key, 0) + 1
            affected_times.append(timestamp.strftime("%Y%m%d%H"))
    return {
        "target_timestamps_with_missing_lags": int(len(affected_times)),
        "affected_target_times": affected_times,
        "missing_lag_patterns_hours": affected,
        "fallback": "make_windows uses X[current] for each missing lag; it does not use a neighboring row",
    }


def _weekly_domain_rh(prediction: np.ndarray, times: np.ndarray) -> dict:
    frame = pd.DataFrame({
        "time": pd.to_datetime(times, format="%Y%m%d%H"),
        "mean_rh": prediction[..., VARS.index("RH")].mean(axis=(1, 2)),
    })
    frame["week"] = frame["time"].dt.to_period("W-SUN").astype(str)
    weekly = {
        week: float(group["mean_rh"].mean())
        for week, group in frame.groupby("week", sort=True)
    }
    return {
        "overall": float(frame["mean_rh"].mean()),
        "weekly": weekly,
        "hour_count_by_week": {
            week: int(len(group))
            for week, group in frame.groupby("week", sort=True)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="train/experiments/submission_shift_diagnostic/results/cached_fold_vs_recency_s2.json",
    )
    args = parser.parse_args()

    train, test = load_data()
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    recency_csv = pd.read_csv(RECENCY_SUBMISSION)
    if not sample["id"].equals(recency_csv["id"]):
        raise ValueError("recency CSV identifiers do not match sample submission order")

    model_specs = (
        ("fold_weighted", "cnn_specialists_fold_ensemble", FOLD_WEIGHTS),
        ("recency_s2", "cnn_specialists", RECENCY_WEIGHTS),
    )
    predictions: dict[str, pd.DataFrame] = {}
    raw_predictions: dict[str, np.ndarray] = {}
    loaded_models = {}
    model_metadata = {}
    for label, model_name, weights_path in model_specs:
        if not weights_path.is_file():
            raise FileNotFoundError(f"missing saved checkpoint: {weights_path}")
        model = MODELS[model_name].load(weights_path)
        loaded_models[label] = model
        prediction = model.predict(test)
        if prediction.shape != (len(test), 70, 35, len(VARS)):
            raise ValueError(f"{label}: unexpected prediction shape {prediction.shape}")
        if not np.isfinite(prediction).all():
            raise ValueError(f"{label}: prediction contains non-finite values")
        raw_predictions[label] = prediction
        predictions[label] = _submission_frame(prediction, sample, test.times)
        model_metadata[label] = json.loads(
            weights_path.with_suffix(".json").read_text(encoding="utf-8")
        )

    recency_reproduction = predictions["recency_s2"]
    recency_exact_after_rounding = all(
        np.array_equal(
            np.round(recency_reproduction[channel].to_numpy(dtype=np.float64), 3),
            np.round(recency_csv[channel].to_numpy(dtype=np.float64), 3),
        )
        for channel in VARS
    )
    if not recency_exact_after_rounding:
        raise ValueError("saved recency checkpoint does not reproduce the local CSV")

    fold_frame = predictions["fold_weighted"]
    delta = fold_frame[list(VARS)].to_numpy(dtype=np.float64) - recency_csv[
        list(VARS)
    ].to_numpy(dtype=np.float64)
    target_times = pd.to_datetime(fold_frame["id"].str[:10], format="%Y%m%d%H")
    grouped = pd.DataFrame({"time": target_times})
    for index, channel in enumerate(VARS):
        grouped[channel] = delta[:, index]
    grouped["week"] = grouped["time"].dt.to_period("W-SUN").astype(str)

    weekly = {}
    for week, frame in grouped.groupby("week", sort=True):
        weekly[week] = {
            "target_timestamps": int(frame["time"].nunique()),
            "by_channel": {
                channel: {
                    "mean_delta": float(frame[channel].mean()),
                    "mean_absolute_delta": float(frame[channel].abs().mean()),
                    "std_delta": float(frame[channel].std()),
                }
                for channel in VARS
            },
        }

    lag_diagnostics = _missing_lag_counts(sample, test.times)
    affected = set(lag_diagnostics["affected_target_times"])
    affected_mask = fold_frame["id"].str[:10].isin(affected).to_numpy()
    gap_rows = {}
    for label, mask in (
        ("targets_with_missing_lags", affected_mask),
        ("other_targets", ~affected_mask),
    ):
        gap_rows[label] = {
            "target_timestamps": int(grouped.loc[mask, "time"].nunique()),
            "by_channel": {
                channel: _prediction_metrics(
                    fold_frame.loc[mask, channel].to_numpy(),
                    recency_csv.loc[mask, channel].to_numpy(),
                )
                for channel in VARS
            },
        }
    gap_timestamp_metrics = {
        timestamp: {
            channel: _prediction_metrics(
                fold_frame.loc[
                    fold_frame["id"].str.startswith(timestamp), channel
                ].to_numpy(),
                recency_csv.loc[
                    recency_csv["id"].str.startswith(timestamp), channel
                ].to_numpy(),
            )
            for channel in VARS
        }
        for timestamp in lag_diagnostics["affected_target_times"]
    }

    fold_model = loaded_models["fold_weighted"]
    fold_members = {
        name: member.predict(test)
        for name, member in fold_model.members_.items()
    }
    member_weighted_prediction = sum(
        fold_members[name] * fold_model.member_weights_[name]
        for name in fold_members
    )
    if not np.allclose(
        member_weighted_prediction,
        raw_predictions["fold_weighted"],
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError("weighted fold members do not reproduce the ensemble prediction")

    domain_rh = {
        "fold_weighted": _weekly_domain_rh(
            raw_predictions["fold_weighted"], test.times
        ),
        "recency_s2": _weekly_domain_rh(
            raw_predictions["recency_s2"], test.times
        ),
        "fold_members": {
            name: _weekly_domain_rh(prediction, test.times)
            for name, prediction in fold_members.items()
        },
    }
    domain_rh["fold_minus_recency_by_week"] = {
        week: domain_rh["fold_weighted"]["weekly"][week]
        - domain_rh["recency_s2"]["weekly"][week]
        for week in domain_rh["fold_weighted"]["weekly"]
    }
    gfs_rh = pd.DataFrame({
        "time": pd.to_datetime(test.times, format="%Y%m%d%H"),
        "mean_rh": test.X[..., VARS.index("RH")].mean(axis=(1, 2)),
    })
    gfs_rh["week"] = gfs_rh["time"].dt.to_period("W-SUN").astype(str)
    domain_rh["gfs_input"] = {
        "overall": float(gfs_rh["mean_rh"].mean()),
        "weekly": {
            week: float(group["mean_rh"].mean())
            for week, group in gfs_rh.groupby("week", sort=True)
        },
    }
    domain_rh["fold_member_weights"] = dict(fold_model.member_weights_)
    references = {
        "RH_to_RH_all_train": 64.5,
        "RH_to_RH_June_only": 57.7,
        "vapor_plus_T_all_train": 54.9,
    }
    domain_rh["user_provided_rough_reference_levels"] = references
    domain_rh["difference_from_references"] = {
        model_name: {
            reference_name: value - reference
            for reference_name, reference in references.items()
        }
        for model_name, value in {
            "fold_weighted": domain_rh["fold_weighted"]["overall"],
            "recency_s2": domain_rh["recency_s2"]["overall"],
            **{
                name: stats["overall"]
                for name, stats in domain_rh["fold_members"].items()
            },
        }.items()
    }

    result = {
        "comparison": "cached fold-weighted checkpoint minus recency seed-2 submission",
        "interpretation_limit": (
            "Prediction differences only; no WRF labels exist for test. "
            "The public-best Specialists e18 CSV/checkpoint was not present locally."
        ),
        "checkpoints": {
            label: {
                "based_on_run": model_metadata[label].get("based_on_run"),
                "config": model_metadata[label].get("config"),
                "public_score": model_metadata[label].get("public_score"),
            }
            for label, _, _ in model_specs
        },
        "recency_csv_reproduced_after_rounding": recency_exact_after_rounding,
        "test_submission_rows": int(len(sample)),
        "submission_timestamps": int(target_times.nunique()),
        "overall_by_channel": {
            channel: _prediction_metrics(
                fold_frame[channel].to_numpy(),
                recency_csv[channel].to_numpy(),
            )
            for channel in VARS
        },
        "weekly_by_channel": weekly,
        "domain_mean_rh": domain_rh,
        "missing_time_audit": {
            "train": _time_gaps(train.times),
            "test": _time_gaps(test.times),
            "test_submission_targets": lag_diagnostics,
            "prediction_delta_at_gap_targets_vs_others": gap_rows,
            "prediction_delta_by_affected_target_time": gap_timestamp_metrics,
        },
        "local_oof_context": {
            "specialists_seed0_run": "cnn_specialists/2026-12-01/01.41.59",
            "fold_ensemble_run": "cnn_specialists_fold_ensemble/2026-12-02/07.48.09",
            "description": (
                "See metrics in history: pooled 3-hour score is the mean of per-channel "
                "scores; F3 comparison is a separate June holdout."
            ),
        },
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"diagnostic JSON: {out}")
    print(json.dumps({
        "overall_by_channel": result["overall_by_channel"],
        "weekly_by_channel": result["weekly_by_channel"],
        "domain_mean_rh": domain_rh,
        "test_submission_targets": lag_diagnostics,
        "gap_delta_comparison": gap_rows,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
