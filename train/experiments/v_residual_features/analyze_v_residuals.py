"""Auditoría de anomalías V y features derivadas; no entrena modelos."""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from train.experiments.v_downscaling.analyze_v import (
    audit_arrays, build_geometry, climatology_matrix, extract_features,
    make_flow_fields, make_static_features, make_time_indices, pearson_columns,
    sample_rows, target_matrix, variable_correlations, write_csv,
)
from train.utils.data import hour_of_day, load_data, make_folds, make_windows
from train.utils.metrics import climatology

OUT_ROOT = Path(__file__).resolve().parent / "results"
LOG = logging.getLogger("analyze_v_residuals")
NAMES = ("RH", "T", "U", "V")
V = 3


def complete_lag_mask(times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parsed = pd.to_datetime(times, format="%Y%m%d%H")
    lookup = set(parsed)
    has1 = np.array([t - pd.Timedelta(hours=1) in lookup for t in parsed])
    has2 = np.array([t - pd.Timedelta(hours=2) in lookup for t in parsed])
    return has1 & has2, has1, has2


def gap_rows(label: str, times: np.ndarray) -> list[dict]:
    parsed = pd.DatetimeIndex(pd.to_datetime(times, format="%Y%m%d%H")).sort_values()
    rows = []
    for a, b in zip(parsed[:-1], parsed[1:]):
        dh = int((b - a) / pd.Timedelta(hours=1))
        if dh > 1:
            rows.append({"series": label, "previous": a.strftime("%Y%m%d%H"),
                         "next": b.strftime("%Y%m%d%H"), "gap_hours": dh - 1})
    return rows


def lag_coverage(label: str, times: np.ndarray, indices: np.ndarray) -> dict:
    complete, has1, has2 = complete_lag_mask(times)
    chosen = np.asarray(indices, dtype=np.int64)
    return {"partition": label, "hours": int(len(chosen)),
            "complete_lags": int(complete[chosen].sum()),
            "incomplete_lags": int((~complete[chosen]).sum()),
            "missing_t_minus_1": int((~has1[chosen]).sum()),
            "missing_t_minus_2": int((~has2[chosen]).sum()),
            "incomplete_pct": float(100 * (~complete[chosen]).mean()) if len(chosen) else 0.0}


def feature_hour_cell_climatology(train_ids: np.ndarray, times: np.ndarray, windows,
                                  time_indices, geometry, static_features, flow,
                                  n_cells: int, batch_size: int = 24):
    """Media X por hora/celda calculada exclusivamente con el train completo del fold."""
    cells = np.arange(n_cells, dtype=np.int64)
    sums = counts = names = groups = None
    complete, _, _ = complete_lag_mask(times)
    ids = np.asarray(train_ids, dtype=np.int64)
    ids = ids[complete[ids]]
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        rows = (batch[:, None] * n_cells + cells[None, :]).reshape(-1)
        matrix, names, groups = extract_features(
            windows, times, time_indices, geometry, static_features, flow, rows)
        values = matrix.reshape(len(batch), n_cells, -1).astype(np.float64)
        hours = hour_of_day(times[batch])
        if sums is None:
            sums = np.zeros((24, n_cells, values.shape[-1]), dtype=np.float64)
            counts = np.zeros(24, dtype=np.int64)
        for h in np.unique(hours):
            sel = hours == h
            sums[h] += values[sel].sum(axis=0)
            counts[h] += int(sel.sum())
    if sums is None:
        raise ValueError("No hay horas completas para estimar climatología de features")
    overall = sums.sum(axis=0) / max(int(counts.sum()), 1)
    means = np.empty_like(sums)
    for h in range(24):
        means[h] = sums[h] / counts[h] if counts[h] else overall
    return means.astype(np.float32), names, groups, int(len(ids))


def terrain_residual_rows(fold: str, Y: np.ndarray, train_ids: np.ndarray,
                          val_ids: np.ndarray, times: np.ndarray, static_features,
                          samples: int, seed: int) -> list[dict]:
    """Asociación espacial entre relieve y estadísticos de residuo V en validación."""
    n_cells = int(np.prod(Y.shape[1:3]))
    clim = climatology(Y[train_ids], times[train_ids])
    targets = Y[val_ids].reshape(len(val_ids), n_cells, 4)
    base = clim.reshape(24, n_cells, 4)[hour_of_day(times[val_ids])]
    residual = targets[..., V] - base[..., V]
    stats = {"mean_signed": residual.mean(axis=0), "mean_absolute": np.abs(residual).mean(axis=0),
             "rms": np.sqrt(np.mean(residual ** 2, axis=0))}
    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(n_cells, min(samples, n_cells), replace=False))
    names = ("latitude_norm", "longitude_norm", "dem_norm", "slope", "aspect_sin",
             "aspect_cos", "curvature", "dem_fine_minus_coarse", "local_relief")
    rows = []
    for stat_name, values in stats.items():
        corr = pearson_columns(static_features[take], values[take])
        rows.extend({"fold": fold, "residual_stat": stat_name, "terrain_feature": name,
                     "pearson": float(r), "n_cells": int(len(take)),
                     "validation_hours": int(len(val_ids))}
                    for name, r in zip(names, corr))
    return rows


def analyze_fold(fold, split, windows, time_indices, geometry, static_features, flow, args):
    train_ids, val_ids = split.train_indices, split.eval_indices
    complete, _, _ = complete_lag_mask(split.times)
    train_ok, val_ok = train_ids[complete[train_ids]], val_ids[complete[val_ids]]
    if not len(train_ok) or not len(val_ok):
        raise ValueError(f"{fold}: no hay horas completas para el análisis de anomalías")
    n_cells = int(np.prod(split.Y.shape[1:3]))
    x_clim, _, _, n_clim = feature_hour_cell_climatology(
        train_ids, split.times, windows, time_indices, geometry, static_features, flow, n_cells)
    y_clim = climatology(split.Y[train_ids], split.times[train_ids])
    result = {"feature_anomaly_correlations": [], "variable_correlations": [],
              "terrain_residual_correlations": []}
    for part, ids, seed in (("train", train_ok, args.seed + 11),
                            ("validation", val_ok, args.seed + 29)):
        rows = sample_rows(ids, n_cells, args.samples, seed + len(fold))
        features, names, groups = extract_features(
            windows, split.times, time_indices, geometry, static_features, flow, rows)
        t, cell = rows // n_cells, rows % n_cells
        x_anom = features - x_clim[hour_of_day(split.times[t]), cell]
        targets = target_matrix(split.Y, rows, n_cells)
        y_anom = targets - climatology_matrix(y_clim, split.times, rows, n_cells)
        raw_corr = pearson_columns(features, y_anom[:, V])
        anom_corr = pearson_columns(x_anom, y_anom[:, V])
        result["feature_anomaly_correlations"].extend(
            {"fold": fold, "partition": part, "feature": name, "group": group,
             "pearson_raw_feature_vs_v_anomaly": float(r),
             "pearson_feature_anomaly_vs_v_anomaly": float(a),
             "n_samples": int(len(rows)), "feature_climatology_train_hours": n_clim}
            for name, group, r, a in zip(names, groups, raw_corr, anom_corr))
        result["variable_correlations"].extend(
            variable_correlations(targets, y_anom, fold, part))
        LOG.info("%s %s: %d muestras; %d/%d horas completas train/val",
                 fold, part, len(rows), len(train_ok), len(val_ok))
    result["terrain_residual_correlations"] = terrain_residual_rows(
        fold, split.Y, train_ids, val_ids, split.times, static_features,
        args.terrain_cells, args.seed + len(fold))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", default="F1,F2,F3", help="F1,F2,F3; F4 es diagnóstico solapado")
    parser.add_argument("--samples", type=int, default=40_000, help="máx. filas hora-celda por partición")
    parser.add_argument("--terrain-cells", type=int, default=2450, help="celdas para asociación espacial")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    folds = [s.strip().upper() for s in args.folds.split(",") if s.strip()]
    out = args.out or OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train, test = load_data()
    write_csv(out / "data_audit.csv", audit_arrays(train, test))
    gaps = gap_rows("train", train.times) + gap_rows("test", test.times)
    write_csv(out / "time_gaps.csv", gaps)
    windows = make_windows(train.X, train.times)
    time_indices = make_time_indices(train.times)
    geometry = build_geometry(train.static)
    static_features = make_static_features(train.static)
    flow = make_flow_fields(train.X, train.static)
    collected = {"feature_anomaly_correlations": [], "variable_correlations": [],
                 "terrain_residual_correlations": []}
    coverage = []
    all_idx = np.arange(len(train.times))
    coverage.append(lag_coverage("train_all", train.times, all_idx))
    coverage.append(lag_coverage("test_all", test.times, np.arange(len(test.times))))
    for fold, split in make_folds(train, folds):
        LOG.info("Fold %s: train=%d validation=%d", fold, len(split.train_indices), len(split.eval_indices))
        coverage.extend((lag_coverage(f"{fold}_train", split.times, split.train_indices),
                         lag_coverage(f"{fold}_validation", split.times, split.eval_indices)))
        result = analyze_fold(fold, split, windows, time_indices, geometry, static_features, flow, args)
        for key in collected:
            collected[key].extend(result[key])
    write_csv(out / "lag_coverage.csv", coverage)
    for key, rows in collected.items():
        write_csv(out / f"{key}.csv", rows)
    manifest = {"analysis_only": True, "models_trained": False, "predictions_saved": False,
                "feature_climatology_fit_on": "complete-lag training hours only",
                "anomaly_correlations_use": "complete-lag rows only",
                "folds": folds, "samples_per_partition": args.samples,
                "terrain_cells": args.terrain_cells, "seed": args.seed,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "note": "Asociaciones descriptivas; las muestras espaciales/temporales no son independientes."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Análisis guardado en: {out}")
    for filename in ("feature_anomaly_correlations.csv", "terrain_residual_correlations.csv",
                     "variable_correlations.csv", "lag_coverage.csv", "time_gaps.csv"):
        print(f"{filename}: {out / filename}")


if __name__ == "__main__":
    main()
