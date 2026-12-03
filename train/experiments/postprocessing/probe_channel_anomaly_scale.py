"""Fit per-channel anomaly scales on earlier OOF folds and evaluate later folds."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from train.utils.data import VARS, climatology, hour_of_day, load_data, make_folds


ROOT = Path(__file__).resolve().parents[3]
HISTORY = ROOT / "train" / "history"
HOURS_3H = tuple(range(0, 24, 3))
FIT_FOLDS_BY_EVAL = {"F2": ("F1",), "F3": ("F1", "F2")}
MODEL_SERIES = {
    "cnn_specialists_recency60_w64_seed0": {
        "model": "cnn_specialists",
        "channels": VARS,
        "runs": {
            "F1": "cnn_specialists/2026-12-02/14.29.43",
            "F2": "cnn_specialists/2026-12-02/13.55.24",
            "F3": "cnn_specialists/2026-12-01/23.56.19",
        },
    },
    "cnn_uv_v2_div_vort_w64_seed0": {
        "model": "cnn_uv_v2",
        "channels": ("U", "V"),
        "runs": {
            fold: "cnn_uv_v2/2026-12-02/11.55.32"
            for fold in ("F1", "F2", "F3")
        },
    },
    "cnn_uv_v2_div_vort_advection_w64_seed0": {
        "model": "cnn_uv_v2",
        "channels": ("U", "V"),
        "runs": {
            fold: "cnn_uv_v2/2026-12-02/12.07.59"
            for fold in ("F1", "F2", "F3")
        },
    },
}
DEFAULT_OUTPUT = (
    ROOT
    / "train/experiments/postprocessing/results/2026-12-02/"
    "channel_anomaly_scale_prequential.json"
)


def _read_run_config(run_relative: str) -> tuple[dict, str]:
    run_dir = (HISTORY / run_relative).resolve()
    if HISTORY.resolve() not in run_dir.parents:
        raise ValueError(f"OOF run path escapes train/history: {run_relative}")
    path = run_dir / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing run config: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, str(path.relative_to(ROOT))


def _load_model_predictions(name: str, spec: dict, fold_data: dict) -> tuple[dict, dict]:
    predictions = {}
    source_configs = {}
    reference = None
    reference_model = None
    reference_seed = None
    for fold, run_relative in spec["runs"].items():
        config, config_path = _read_run_config(run_relative)
        if config["model"] != spec["model"]:
            raise ValueError(f"{name} {fold}: unexpected model {config['model']}")
        model_config = config["config"]
        if reference is None:
            reference = model_config
            reference_model = config["model"]
            reference_seed = config["seed"]
        elif (
            model_config != reference
            or config["model"] != reference_model
            or config["seed"] != reference_seed
        ):
            raise ValueError(f"{name}: model configuration/seed differs in {fold}")
        if fold not in config.get("folds", []):
            raise ValueError(f"{name}: run {run_relative} does not declare fold {fold}")
        if spec["model"] == "cnn_uv_v2":
            configured_channels = tuple(
                item.strip() for item in model_config.get("out_vars", "").split(",")
            )
            if configured_channels != tuple(spec["channels"]):
                raise ValueError(
                    f"{name}: configured outputs {configured_channels} do not match "
                    f"channels {spec['channels']}"
                )

        pred_path = HISTORY / run_relative / fold / "pred.npy"
        if not pred_path.is_file():
            raise FileNotFoundError(f"{name} {fold}: missing OOF prediction {pred_path}")
        pred = np.load(pred_path)
        if pred.shape != fold_data[fold]["truth"].shape:
            raise ValueError(
                f"{name} {fold}: prediction shape {pred.shape} does not match "
                f"target {fold_data[fold]['truth'].shape}"
            )
        if not np.isfinite(pred).all():
            raise ValueError(f"{name} {fold}: prediction contains non-finite values")
        predictions[fold] = pred
        source_configs[fold] = {
            "run": run_relative,
            "config_file": config_path,
            "model": config["model"],
            "seed": config["seed"],
            "config": model_config,
        }
    return predictions, source_configs


def _fit_scales(
    predictions: dict, fold_data: dict, fit_folds: tuple[str, ...], channels: tuple[str, ...]
) -> dict[str, float]:
    scales = {}
    for variable in channels:
        channel = VARS.index(variable)
        numerator = 0.0
        denominator = 0.0
        for fold in fit_folds:
            data = fold_data[fold]
            use = data["scored_mask"]
            base = data["clim_by_time"][use, ..., channel].astype(np.float64)
            pred_anomaly = (
                predictions[fold][use, ..., channel].astype(np.float64) - base
            )
            target_anomaly = data["truth"][use, ..., channel].astype(np.float64) - base
            numerator += float(np.sum(pred_anomaly * target_anomaly, dtype=np.float64))
            denominator += float(np.sum(pred_anomaly**2, dtype=np.float64))
        if denominator <= 0:
            raise ValueError(f"{variable}: zero predicted anomaly variance in fit folds")
        scales[variable] = numerator / denominator
    return scales


def _channel_metrics(
    prediction: np.ndarray,
    fold: str,
    variable: str,
    scale: float,
    fold_data: dict,
) -> dict:
    channel = VARS.index(variable)
    data = fold_data[fold]
    use = data["scored_mask"]
    base = data["clim_by_time"][use, ..., channel].astype(np.float64)
    truth = data["truth"][use, ..., channel].astype(np.float64)
    pred = prediction[use, ..., channel].astype(np.float64)
    scaled = base + scale * (pred - base)
    error = pred - truth
    scaled_error = scaled - truth
    clim_error = base - truth
    denom = int(truth.size)
    rmse_clim = float(np.sqrt(np.sum(clim_error**2, dtype=np.float64) / denom))
    rmse = float(np.sqrt(np.sum(error**2, dtype=np.float64) / denom))
    scaled_rmse = float(np.sqrt(np.sum(scaled_error**2, dtype=np.float64) / denom))
    return {
        "n_scored_hours": int(use.sum()),
        "n_grid_values": denom,
        "scale": float(scale),
        "rmse_climatology": rmse_clim,
        "rmse_unscaled": rmse,
        "score_unscaled": float(1 - rmse / rmse_clim),
        "bias_unscaled": float(error.mean()),
        "rmse_scaled": scaled_rmse,
        "score_scaled": float(1 - scaled_rmse / rmse_clim),
        "bias_scaled": float(scaled_error.mean()),
        "delta_score": float((rmse - scaled_rmse) / rmse_clim),
    }


def _pooled_forward_metrics(rows: list[dict], fold_data: dict) -> dict:
    result = {}
    for variable in rows[0]["channels"]:
        channel_rows = [
            row for row in rows
            if row["variable"] == variable and row["eval_fold"] in ("F2", "F3")
        ]
        sum_squared = {"base": 0.0, "scaled": 0.0, "clim": 0.0}
        sum_error = {"base": 0.0, "scaled": 0.0}
        count = 0
        scored_hours = 0
        for row in channel_rows:
            fold = row["eval_fold"]
            channel = VARS.index(variable)
            data = fold_data[fold]
            use = data["scored_mask"]
            base = data["clim_by_time"][use, ..., channel].astype(np.float64)
            pred = data["prediction"][use, ..., channel].astype(np.float64)
            truth = data["truth"][use, ..., channel].astype(np.float64)
            scaled = base + row["scale"] * (pred - base)
            for key, error in (
                ("base", pred - truth),
                ("scaled", scaled - truth),
                ("clim", base - truth),
            ):
                sum_squared[key] += float(np.sum(error**2, dtype=np.float64))
            sum_error["base"] += float(np.sum(pred - truth, dtype=np.float64))
            sum_error["scaled"] += float(np.sum(scaled - truth, dtype=np.float64))
            count += int(truth.size)
            scored_hours += int(use.sum())
        rmse_clim = float(np.sqrt(sum_squared["clim"] / count))
        rmse_base = float(np.sqrt(sum_squared["base"] / count))
        rmse_scaled = float(np.sqrt(sum_squared["scaled"] / count))
        result[variable] = {
            "eval_folds": [row["eval_fold"] for row in channel_rows],
            "n_scored_hours": scored_hours,
            "n_grid_values": count,
            "rmse_climatology": rmse_clim,
            "rmse_unscaled": rmse_base,
            "score_unscaled": float(1 - rmse_base / rmse_clim),
            "bias_unscaled": float(sum_error["base"] / count),
            "rmse_scaled": rmse_scaled,
            "score_scaled": float(1 - rmse_scaled / rmse_clim),
            "bias_scaled": float(sum_error["scaled"] / count),
            "delta_score": float((rmse_base - rmse_scaled) / rmse_clim),
        }
    result["mean_score_selected_channels_unscaled"] = float(
        np.mean([result[v]["score_unscaled"] for v in rows[0]["channels"]])
    )
    result["mean_score_selected_channels_scaled"] = float(
        np.mean([result[v]["score_scaled"] for v in rows[0]["channels"]])
    )
    result["delta_mean_score_selected_channels"] = (
        result["mean_score_selected_channels_scaled"]
        - result["mean_score_selected_channels_unscaled"]
    )
    return result


def _prepare_fold_data(train) -> dict:
    fold_data = {}
    for fold, split in make_folds(train, ["F1", "F2", "F3"]):
        eval_idx = split.eval_indices
        times = train.times[eval_idx]
        clim = climatology(
            train.Y[split.train_indices], train.times[split.train_indices]
        )
        hours = hour_of_day(times)
        scored_mask = np.isin(hours, HOURS_3H)
        fold_data[fold] = {
            "truth": train.Y[eval_idx],
            "times": times,
            "clim_by_time": clim[hours],
            "scored_mask": scored_mask,
            "n_train_hours": int(len(split.train_indices)),
            "n_eval_hours": int(len(eval_idx)),
        }
    return fold_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    train, _ = load_data()
    fold_data = _prepare_fold_data(train)
    model_results = {}
    for name, spec in MODEL_SERIES.items():
        predictions, source_configs = _load_model_predictions(name, spec, fold_data)
        forward_rows = []
        scale_by_eval_fold = {}
        for eval_fold, fit_folds in FIT_FOLDS_BY_EVAL.items():
            scales = _fit_scales(predictions, fold_data, fit_folds, spec["channels"])
            scale_by_eval_fold[eval_fold] = {
                "fit_folds": list(fit_folds),
                "scales": scales,
            }
            for variable in spec["channels"]:
                metrics = _channel_metrics(
                    predictions[eval_fold],
                    eval_fold,
                    variable,
                    scales[variable],
                    fold_data,
                )
                forward_rows.append({
                    "eval_fold": eval_fold,
                    "fit_folds": list(fit_folds),
                    "variable": variable,
                    "channels": list(spec["channels"]),
                    **metrics,
                })
        fold_predictions = {
            fold: predictions[fold] for fold in ("F2", "F3")
        }
        for fold, pred in fold_predictions.items():
            fold_data[fold]["prediction"] = pred
        model_results[name] = {
            "channels_evaluated": list(spec["channels"]),
            "source_runs": source_configs,
            "scales_fit_for_each_eval_fold": scale_by_eval_fold,
            "forward_validation": forward_rows,
            "pooled_F2_F3": _pooled_forward_metrics(forward_rows, fold_data),
            "fit_rule": (
                "Unconstrained least-squares scale s minimizing "
                "sum((clim + s*(pred-clim) - truth)^2) over scored hours."
            ),
        }
        for fold in ("F2", "F3"):
            del fold_data[fold]["prediction"]

    result = {
        "method": "prequential_per_channel_anomaly_scale",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "models_trained": False,
        "test_predictions_used": False,
        "submission_created": False,
        "metric": "Per-channel 3-hour score = 1 - RMSE(pred, truth) / RMSE(train climatology, truth).",
        "fold_protocol": {
            "F2": {"scale_fit_folds": ["F1"], "held_out_fold": "F2"},
            "F3": {"scale_fit_folds": ["F1", "F2"], "held_out_fold": "F3"},
            "note": (
                "Each scale is estimated only from earlier OOF folds. F1 is not "
                "reported as a calibrated evaluation because it has no earlier fold."
            ),
        },
        "models": model_results,
        "limitations": [
            "The available full-ensemble OOF cache is missing; results apply to the listed model series, not the public ensemble.",
            "CNN UV v2 was trained to predict only U/V; RH/T are intentionally excluded.",
            "F1/F2/F3 are consecutive, autocorrelated temporal folds, so the two forward evaluations are not independent replications.",
            "The scale is unconstrained and should not be applied to test unless forward-fold effects are stable.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Resultados: {args.out}")
    for name, details in model_results.items():
        for fold_row in details["forward_validation"]:
            print(
                f"{name} {fold_row['eval_fold']} {fold_row['variable']}: "
                f"s={fold_row['scale']:.3f}, "
                f"score {fold_row['score_unscaled']:.4f} -> "
                f"{fold_row['score_scaled']:.4f}"
            )


if __name__ == "__main__":
    main()
