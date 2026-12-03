"""Diagnóstico temporal de extrapolación en la entrada GFS U y predicciones CNN."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from train.models.cnn_specialists import CNNSpecialists
from train.models.cnn_uv_v2 import CNNUVV2
from train.utils.data import VARS, climatology, hour_of_day, load_data, make_folds


ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = Path(__file__).resolve().parent / "results"
U_INDEX = VARS.index("U")
HOURS_3H = tuple(range(0, 24, 3))
OOF_PREDICTIONS = {
    "cnn_uv_v2": {
        fold: ROOT / "train/history/cnn_uv_v2/2026-12-02/12.07.59" / fold / "pred.npy"
        for fold in ("F1", "F2", "F3")
    },
    "cnn_specialists_w80_seed0": {
        "F3": ROOT / "train/history/cnn_specialists/2026-12-02/17.45.34/F3/pred.npy"
    },
}
SPECIALIST_CHECKPOINTS = {
    f"cnn_specialists_w80_seed{seed}": (
        ROOT / "train/history/hybrid_ens_uv/width80_specialists" / f"seed{seed}.pt"
    )
    for seed in range(3)
}
UV2_CHECKPOINT = ROOT / "train/history/cnn_uv_v2/weights.pt"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def distribution(values: np.ndarray) -> dict:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    q01, q05, q50, q95, q99 = np.percentile(flat, [1, 5, 50, 95, 99])
    return {
        "count": int(flat.size),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "p01": float(q01),
        "p05": float(q05),
        "p50": float(q50),
        "p95": float(q95),
        "p99": float(q99),
        "min": float(flat.min()),
        "max": float(flat.max()),
    }


def hourly_shift_rows(
    name: str,
    times: np.ndarray,
    domain_means: np.ndarray,
    thresholds: np.ndarray,
) -> list[dict]:
    rows = []
    groups = [("all", np.ones(len(times), dtype=bool))]
    months = np.array([stamp[:6] for stamp in times])
    groups.extend((month, months == month) for month in sorted(set(months)))
    p01, p05, p95, p99 = thresholds
    for group, mask in groups:
        vals = domain_means[mask]
        rows.append({
            "partition": name,
            "period": group,
            **distribution(vals),
            "below_train_p01_pct": float(100 * np.mean(vals < p01)),
            "below_train_p05_pct": float(100 * np.mean(vals < p05)),
            "above_train_p95_pct": float(100 * np.mean(vals > p95)),
            "above_train_p99_pct": float(100 * np.mean(vals > p99)),
            "train_p01": float(p01),
            "train_p05": float(p05),
            "train_p95": float(p95),
            "train_p99": float(p99),
        })
    return rows


def cellwise_ood_rows(train_x: np.ndarray, test_x: np.ndarray, test_times: np.ndarray) -> list[dict]:
    train_u = train_x[..., U_INDEX]
    test_u = test_x[..., U_INDEX]
    lower, upper = np.percentile(train_u, [1, 99], axis=0)
    outside = (test_u < lower[None, ...]) | (test_u > upper[None, ...])
    months = np.array([stamp[:6] for stamp in test_times])
    rows = []
    for period, mask in [("all", np.ones(len(test_times), dtype=bool))] + [
        (month, months == month) for month in sorted(set(months))
    ]:
        vals = outside[mask]
        rows.append({
            "period": period,
            "cell_hours": int(vals.size),
            "outside_cellwise_train_p01_p99_pct": float(100 * vals.mean()),
        })
    return rows


def response_row(
    model: str, partition: str, input_domain_mean: np.ndarray, output_domain_mean: np.ndarray
) -> dict:
    slope = np.polyfit(input_domain_mean, output_domain_mean, 1)[0]
    correlation = np.corrcoef(input_domain_mean, output_domain_mean)[0, 1]
    return {
        "model": model,
        "partition": partition,
        "n_hours": int(len(input_domain_mean)),
        "input_mean": float(input_domain_mean.mean()),
        "output_mean": float(output_domain_mean.mean()),
        "ols_slope_output_vs_input": float(slope),
        "pearson_r": float(correlation),
    }


def tail_metric_rows(
    train,
    split,
    fold: str,
    model: str,
    prediction: np.ndarray,
    gfs_domain_mean: np.ndarray,
) -> list[dict]:
    fit_idx, eval_idx = split.train_indices, split.eval_indices
    if prediction.shape != split.Y[eval_idx].shape:
        raise ValueError(
            f"{model} {fold}: pred shape {prediction.shape} no coincide con "
            f"Y de validación {split.Y[eval_idx].shape}"
        )
    fit_mean = gfs_domain_mean[fit_idx]
    p01, p05, p95, p99 = np.percentile(fit_mean, [1, 5, 95, 99])
    val_mean = gfs_domain_mean[eval_idx]
    h = hour_of_day(train.times[eval_idx])
    official = np.isin(h, HOURS_3H)
    truth = split.Y[eval_idx, ..., U_INDEX]
    pred_u = prediction[..., U_INDEX]
    clim = climatology(split.Y[fit_idx], train.times[fit_idx])
    clim_u = clim[h, ..., U_INDEX]
    buckets = [
        ("all", np.ones(len(eval_idx), dtype=bool)),
        ("lower_p05", val_mean < p05),
        ("central_p05_p95", (val_mean >= p05) & (val_mean <= p95)),
        ("upper_p95", val_mean > p95),
        ("outside_p01_p99", (val_mean < p01) | (val_mean > p99)),
    ]
    rows = []
    for bucket, mask in buckets:
        use = mask & official
        n_hours = int(mask.sum())
        n_scored = int(use.sum())
        row = {
            "model": model,
            "fold": fold,
            "bucket": bucket,
            "n_hours": n_hours,
            "n_scored_hours_3h": n_scored,
            "train_domain_mean_p01": float(p01),
            "train_domain_mean_p05": float(p05),
            "train_domain_mean_p95": float(p95),
            "train_domain_mean_p99": float(p99),
            "validation_input_mean": float(val_mean[mask].mean()) if n_hours else None,
        }
        if n_scored:
            err = pred_u[use] - truth[use]
            clim_err = clim_u[use] - truth[use]
            rmse = float(np.sqrt(np.mean(np.square(err), dtype=np.float64)))
            rmse_clim = float(np.sqrt(np.mean(np.square(clim_err), dtype=np.float64)))
            row.update({
                "truth_mean": float(truth[use].mean()),
                "prediction_mean": float(pred_u[use].mean()),
                "bias": float(err.mean()),
                "rmse": rmse,
                "climatology_rmse": rmse_clim,
                "score_u_3h": float(1 - rmse / rmse_clim),
            })
        else:
            row.update({
                "truth_mean": None,
                "prediction_mean": None,
                "bias": None,
                "rmse": None,
                "climatology_rmse": None,
                "score_u_3h": None,
            })
        rows.append(row)
    return rows


def prediction_distribution_row(
    name: str, partition: str, values: np.ndarray, train_target: np.ndarray
) -> dict:
    result = {"model": name, "partition": partition, **distribution(values)}
    lower, upper = np.percentile(train_target, [1, 99])
    result["outside_train_wrf_u_p01_p99_pct"] = float(
        100 * np.mean((values < lower) | (values > upper))
    )
    result["train_wrf_u_p01"] = float(lower)
    result["train_wrf_u_p99"] = float(upper)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, help="Directorio de salida; por defecto, uno nuevo en results/")
    args = parser.parse_args()

    train, test = load_data()
    gfs_mean = train.X[..., U_INDEX].mean(axis=(1, 2))
    test_gfs_mean = test.X[..., U_INDEX].mean(axis=(1, 2))
    train_domain_thresholds = np.percentile(gfs_mean, [1, 5, 95, 99])
    shift_rows = hourly_shift_rows("train_full", train.times, gfs_mean, train_domain_thresholds)
    shift_rows.extend(hourly_shift_rows("test", test.times, test_gfs_mean, train_domain_thresholds))
    cell_ood_rows = cellwise_ood_rows(train.X, test.X, test.times)
    prediction_rows = []
    response_rows = []
    tail_rows = []
    oof_distributions = []

    folds = dict(make_folds(train, ["F1", "F2", "F3"]))
    for model_name, paths in OOF_PREDICTIONS.items():
        for fold, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Falta la predicción OOF requerida: {path}")
            prediction = np.load(path)
            split = folds[fold]
            tail_rows.extend(tail_metric_rows(train, split, fold, model_name, prediction, gfs_mean))
            oof_distributions.append(prediction_distribution_row(
                model_name, fold, prediction[..., U_INDEX], train.Y[split.train_indices, ..., U_INDEX]
            ))
            eval_idx = split.eval_indices
            response_rows.append(response_row(
                model_name,
                fold,
                gfs_mean[eval_idx],
                prediction[..., U_INDEX].mean(axis=(1, 2)),
            ))
            fold_thresholds = np.percentile(gfs_mean[split.train_indices], [1, 5, 95, 99])
            shift_rows.extend(hourly_shift_rows(
                f"{fold}_validation", train.times[eval_idx], gfs_mean[eval_idx], fold_thresholds
            ))
    prediction_rows.extend(oof_distributions)

    full_train_target = train.Y[..., U_INDEX]
    specialist_u = []
    for model_name, checkpoint in SPECIALIST_CHECKPOINTS.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Falta el checkpoint requerido: {checkpoint}")
        model = CNNSpecialists.load(checkpoint)
        pred_u = model.predict(test)[..., U_INDEX]
        del model
        specialist_u.append(pred_u)
        prediction_rows.append(prediction_distribution_row(
            model_name, "test", pred_u, full_train_target
        ))
        response_rows.append(response_row(
            model_name, "test", test_gfs_mean, pred_u.mean(axis=(1, 2))
        ))

    specialist_mean = np.mean(np.stack(specialist_u), axis=0)
    prediction_rows.append(prediction_distribution_row(
        "cnn_specialists_w80_mean_seeds0_2", "test", specialist_mean, full_train_target
    ))
    response_rows.append(response_row(
        "cnn_specialists_w80_mean_seeds0_2",
        "test",
        test_gfs_mean,
        specialist_mean.mean(axis=(1, 2)),
    ))

    if not UV2_CHECKPOINT.is_file():
        raise FileNotFoundError(f"Falta el checkpoint requerido: {UV2_CHECKPOINT}")
    uv2 = CNNUVV2.load(UV2_CHECKPOINT)
    uv2_u = uv2.predict(test)[..., U_INDEX]
    prediction_rows.append(prediction_distribution_row(
        "cnn_uv_v2", "test", uv2_u, full_train_target
    ))
    response_rows.append(response_row(
        "cnn_uv_v2", "test", test_gfs_mean, uv2_u.mean(axis=(1, 2))
    ))

    out_dir = args.out_dir or OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(out_dir / "gfs_domain_shift.csv", shift_rows)
    write_csv(out_dir / "cellwise_ood.csv", cell_ood_rows)
    write_csv(out_dir / "oof_tail_metrics.csv", tail_rows)
    write_csv(out_dir / "prediction_distributions.csv", prediction_rows)
    write_csv(out_dir / "domain_response.csv", response_rows)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "analysis_only": True,
        "models_trained": False,
        "test_predictions_generated_from_saved_checkpoints": True,
        "submission_created": False,
        "folds": ["F1", "F2", "F3"],
        "oof_prediction_sources": {
            model: {fold: str(path.relative_to(ROOT)) for fold, path in paths.items()}
            for model, paths in OOF_PREDICTIONS.items()
        },
        "test_checkpoint_sources": {
            **{name: str(path.relative_to(ROOT)) for name, path in SPECIALIST_CHECKPOINTS.items()},
            "cnn_uv_v2": str(UV2_CHECKPOINT.relative_to(ROOT)),
        },
        "tail_definition": (
            "Lower/upper p5 and p95 of hourly domain-mean GFS U, computed on each "
            "fold's training period; reported scores use only UTC hours 0,3,...,21."
        ),
        "cellwise_ood_definition": (
            "Test GFS U values outside p1-p99 per GFS grid cell, thresholds computed "
            "from all train hours; descriptive only."
        ),
        "note": (
            "Domain-mean OOD and cellwise OOD are different diagnostics. Test has no "
            "WRF targets; its prediction distributions are not accuracy metrics."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Diagnóstico guardado en: {out_dir}")


if __name__ == "__main__":
    main()
