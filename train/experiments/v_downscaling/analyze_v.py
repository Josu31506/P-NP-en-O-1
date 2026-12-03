"""Análisis descriptivo de datos y features relacionados con viento V.

No entrena modelos, no calcula scores de predicción y no guarda predicciones.
Produce auditoría, correlaciones y distribuciones para folds temporales.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from train.models.cnn_terrain import terrain_features
from train.utils.data import dayofyear_features, hour_of_day, load_data, make_folds, make_windows
from train.utils.metrics import climatology

OUT_ROOT = Path(__file__).resolve().parent / "results"
VARIABLES = ("RH", "T", "U", "V")
V_INDEX = VARIABLES.index("V")
LOG = logging.getLogger("analyze_v")
STATIC_NAMES = (
    "latitude_norm", "longitude_norm", "dem_norm", "slope", "aspect_sin", "aspect_cos",
    "curvature", "dem_fine_minus_coarse", "local_relief",
)
FLOW_NAMES = ("du_dx", "du_dy", "dv_dx", "dv_dy", "divergence", "vorticity")


def build_geometry(static) -> dict:
    lat = np.broadcast_to(static.wrf_lats[:, None], static.dem.shape)
    lon = np.broadcast_to(static.wrf_lons[None, :], static.dem.shape)
    gy = (lat - static.gfs_lats[0]) / (static.gfs_lats[-1] - static.gfs_lats[0])
    gx = (lon - static.gfs_lons[0]) / (static.gfs_lons[-1] - static.gfs_lons[0])
    gy = np.clip(gy * (len(static.gfs_lats) - 1), 0, len(static.gfs_lats) - 1).ravel()
    gx = np.clip(gx * (len(static.gfs_lons) - 1), 0, len(static.gfs_lons) - 1).ravel()
    r0, c0 = np.floor(gy).astype(np.intp), np.floor(gx).astype(np.intp)
    r1 = np.minimum(r0 + 1, len(static.gfs_lats) - 1)
    c1 = np.minimum(c0 + 1, len(static.gfs_lons) - 1)
    fy, fx = (gy - r0).astype(np.float32), (gx - c0).astype(np.float32)
    return {
        "r0": r0, "r1": r1, "c0": c0, "c1": c1,
        "weights": ((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx),
    }


def make_flow_fields(X: np.ndarray, static) -> np.ndarray:
    """Gradientes aproximados en m⁻¹, divergencia y vorticidad de GFS U/V."""
    radius = 6_371_000.0
    lat_rad = np.deg2rad(static.gfs_lats.astype(np.float64))
    dlat = np.gradient(lat_rad) * radius
    dlon = np.gradient(np.deg2rad(static.gfs_lons.astype(np.float64)))
    dx = radius * np.cos(lat_rad)[:, None] * dlon[None, :]
    u, v = X[..., 2].astype(np.float64), X[..., 3].astype(np.float64)
    du_dy = np.gradient(u, axis=1) / dlat[None, :, None]
    du_dx = np.gradient(u, axis=2) / dx[None, :, :]
    dv_dy = np.gradient(v, axis=1) / dlat[None, :, None]
    dv_dx = np.gradient(v, axis=2) / dx[None, :, :]
    fields = np.stack((du_dx, du_dy, dv_dx, dv_dy, du_dx + dv_dy, dv_dx - du_dy), axis=-1)
    return np.nan_to_num(fields, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_static_features(static) -> np.ndarray:
    lat, lon = np.meshgrid(static.wrf_lats, static.wrf_lons, indexing="ij")
    coords = np.stack(
        ((lat - lat.mean()) / (lat.std() + 1e-6), (lon - lon.mean()) / (lon.std() + 1e-6)), axis=-1
    )
    dem = ((static.dem - static.dem.mean()) / (static.dem.std() + 1e-6))[..., None]
    terrain = terrain_features(static)[0].transpose(1, 2, 0)
    return np.concatenate((coords, dem, terrain), axis=-1).reshape(-1, len(STATIC_NAMES)).astype(np.float32)


def make_time_indices(times: np.ndarray) -> np.ndarray:
    parsed = pd.to_datetime(times, format="%Y%m%d%H")
    lookup = {stamp: i for i, stamp in enumerate(parsed)}
    result = np.empty((len(times), 3), dtype=np.int32)
    for i, stamp in enumerate(parsed):
        for lag_i, lag in enumerate((2, 1, 0)):
            result[i, lag_i] = lookup.get(stamp - pd.Timedelta(hours=lag), i)
    return result


def extract_features(windows, times, time_indices, geometry, static_features, flow, row_ids):
    """Crea features tabulares descriptivas para hora-celda WRF."""
    n_cells = len(geometry["r0"])
    t = (row_ids // n_cells).astype(np.intp)
    cell = (row_ids % n_cells).astype(np.intp)
    r0, r1 = geometry["r0"][cell], geometry["r1"][cell]
    c0, c1 = geometry["c0"][cell], geometry["c1"][cell]
    w00, w01, w10, w11 = (weight[cell] for weight in geometry["weights"])
    cols, names, groups = [], [], []
    interpolated = np.empty((len(row_ids), 3, 4), dtype=np.float32)

    def add(name, group, values):
        cols.append(np.asarray(values, dtype=np.float32).reshape(-1))
        names.append(name)
        groups.append(group)

    for lag_i, lag_name in enumerate(("t_minus_2", "t_minus_1", "t")):
        source_t = time_indices[t, lag_i]
        for var_i, variable in enumerate(VARIABLES):
            vals = [windows[t, lag_i, rr, cc, var_i]
                    for rr, cc in ((r0, c0), (r0, c1), (r1, c0), (r1, c1))]
            bilinear = w00 * vals[0] + w01 * vals[1] + w10 * vals[2] + w11 * vals[3]
            interpolated[:, lag_i, var_i] = bilinear
            family = "v" if var_i == V_INDEX else "u" if var_i == 2 else "thermo"
            add(f"gfs_{lag_name}_{variable}_bilinear", f"{family}_interp", bilinear)
            for corner, value in zip(("00", "01", "10", "11"), vals):
                add(f"gfs_{lag_name}_{variable}_corner_{corner}", f"{family}_corners", value)

        u, v = interpolated[:, lag_i, 2], interpolated[:, lag_i, 3]
        speed = np.hypot(u, v)
        add(f"wind_{lag_name}_speed", "wind_vector", speed)
        add(f"wind_{lag_name}_unit_u", "wind_vector", u / np.maximum(speed, 1e-3))
        add(f"wind_{lag_name}_unit_v", "wind_vector", v / np.maximum(speed, 1e-3))
        aspect_sin, aspect_cos = static_features[cell, 4], static_features[cell, 5]
        add(f"wind_{lag_name}_downslope", "terrain_wind", u * aspect_sin + v * aspect_cos)
        add(f"wind_{lag_name}_cross_slope", "terrain_wind", u * aspect_cos - v * aspect_sin)

        for k, flow_name in enumerate(FLOW_NAMES):
            vals = [flow[source_t, rr, cc, k]
                    for rr, cc in ((r0, c0), (r0, c1), (r1, c0), (r1, c1))]
            value = w00 * vals[0] + w01 * vals[1] + w10 * vals[2] + w11 * vals[3]
            add(f"{flow_name}_{lag_name}", "flow_gradient", value)

    for var_i, variable in enumerate(VARIABLES):
        dnow = interpolated[:, 2, var_i] - interpolated[:, 1, var_i]
        dprev = interpolated[:, 1, var_i] - interpolated[:, 0, var_i]
        group = "temporal_v" if var_i == V_INDEX else "temporal_u" if var_i == 2 else "temporal_thermo"
        add(f"delta_1h_{variable}", group, dnow)
        add(f"delta_previous_1h_{variable}", group, dprev)
        add(f"acceleration_{variable}", group, dnow - dprev)
    add("wind_speed_change_1h", "wind_vector",
        np.hypot(interpolated[:, 2, 2], interpolated[:, 2, 3])
        - np.hypot(interpolated[:, 1, 2], interpolated[:, 1, 3]))

    for i, static_name in enumerate(STATIC_NAMES):
        add(static_name, "terrain", static_features[cell, i])
    hour = hour_of_day(times[t])
    angle = 2.0 * np.pi * hour / 24.0
    doy = dayofyear_features(times[t])
    add("hour_sin", "time", np.sin(angle))
    add("hour_cos", "time", np.cos(angle))
    add("doy_sin", "time", doy[:, 0])
    add("doy_cos", "time", doy[:, 1])
    matrix = np.column_stack(cols).astype(np.float32, copy=False)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0), names, groups


def sample_rows(time_ids, n_cells, limit, seed):
    total = len(time_ids) * n_cells
    rng = np.random.default_rng(seed)
    sampled = np.sort(rng.choice(total, size=min(total, limit), replace=False))
    return time_ids[sampled // n_cells].astype(np.int64) * n_cells + sampled % n_cells


def target_matrix(Y, rows, n_cells):
    t, cell = rows // n_cells, rows % n_cells
    return Y.reshape(len(Y), n_cells, 4)[t, cell]


def climatology_matrix(clim, times, rows, n_cells):
    t, cell = rows // n_cells, rows % n_cells
    h = hour_of_day(times[t])
    return clim.reshape(24, n_cells, 4)[h, cell]


def pearson_columns(X, y):
    X = X.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    xc, yc = X - X.mean(axis=0), y - y.mean()
    denom = np.sqrt(np.sum(xc * xc, axis=0) * np.sum(yc * yc))
    return np.divide(xc.T @ yc, denom, out=np.zeros(X.shape[1]), where=denom > 0)


def variable_correlations(targets, anomalies, fold, partition):
    rows = []
    for name, values in (("raw", targets), ("anomaly", anomalies)):
        corr = np.corrcoef(values, rowvar=False)
        for i, v1 in enumerate(VARIABLES):
            for j, v2 in enumerate(VARIABLES):
                rows.append({"fold": fold, "partition": partition, "kind": name,
                             "variable_x": v1, "variable_y": v2,
                             "pearson": float(corr[i, j]), "n_samples": int(len(values))})
    return rows


def audit_arrays(train, test):
    rows = []
    for array_name, array in (("train_X", train.X), ("test_X", test.X), ("train_Y", train.Y)):
        for i, variable in enumerate(VARIABLES):
            values = np.asarray(array[..., i]).reshape(-1)
            finite = values[np.isfinite(values)]
            q = np.percentile(finite, [1, 50, 99]) if len(finite) else [np.nan] * 3
            rows.append({"kind": "distribution", "array": array_name, "variable": variable,
                         "count": int(values.size), "nonfinite": int(values.size - finite.size),
                         "min": float(finite.min()) if len(finite) else np.nan,
                         "p01": float(q[0]), "median": float(q[1]), "p99": float(q[2]),
                         "max": float(finite.max()) if len(finite) else np.nan,
                         "mean": float(finite.mean()) if len(finite) else np.nan,
                         "std": float(finite.std()) if len(finite) else np.nan})
    dem = np.asarray(train.static.dem).reshape(-1)
    finite = dem[np.isfinite(dem)]
    q = np.percentile(finite, [1, 50, 99]) if len(finite) else [np.nan] * 3
    rows.append({"kind": "distribution", "array": "static_dem", "variable": "elevation_m",
                 "count": int(dem.size), "nonfinite": int(dem.size - finite.size),
                 "min": float(finite.min()) if len(finite) else np.nan,
                 "p01": float(q[0]), "median": float(q[1]), "p99": float(q[2]),
                 "max": float(finite.max()) if len(finite) else np.nan,
                 "mean": float(finite.mean()) if len(finite) else np.nan,
                 "std": float(finite.std()) if len(finite) else np.nan})
    for name, times in (("train", train.times), ("test", test.times)):
        parsed = pd.to_datetime(times, format="%Y%m%d%H").sort_values()
        delta = np.diff(parsed.values).astype("timedelta64[h]").astype(np.int64)
        rows.append({"kind": "time_axis", "array": f"{name}_times", "variable": "continuity",
                     "count": int(len(times)), "duplicates": int(len(times) - len(np.unique(times))),
                     "gaps_gt_1h": int(np.count_nonzero(delta > 1)),
                     "missing_hours": int(np.maximum(delta - 1, 0).sum()),
                     "max_gap_hours": int(delta.max()) if len(delta) else 0,
                     "start": parsed[0].strftime("%Y%m%d%H"),
                     "end": parsed[-1].strftime("%Y%m%d%H")})
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_fold(name, split, windows, time_indices, geometry, static_features, flow, args):
    train_idx, val_idx = split.train_indices, split.eval_indices
    n_cells = int(np.prod(split.Y.shape[1:3]))
    clim = climatology(split.Y[train_idx], split.times[train_idx])
    output = {"feature_correlations": [], "feature_distributions": [], "variable_correlations": []}
    for partition, time_ids, seed in (("train", train_idx, args.seed + 101),
                                      ("validation", val_idx, args.seed + 211)):
        rows = sample_rows(time_ids, n_cells, args.samples, seed + len(name))
        features, names, groups = extract_features(
            windows, split.times, time_indices, geometry, static_features, flow, rows
        )
        targets = target_matrix(split.Y, rows, n_cells)
        base = climatology_matrix(clim, split.times, rows, n_cells)
        anomalies = targets - base
        corr_raw = pearson_columns(features, targets[:, V_INDEX])
        corr_anom = pearson_columns(features, anomalies[:, V_INDEX])
        output["feature_correlations"].extend(
            {"fold": name, "partition": partition, "feature": feature, "group": group,
             "pearson_v_raw": float(raw), "pearson_v_anomaly": float(anom),
             "n_samples": int(len(rows))}
            for feature, group, raw, anom in zip(names, groups, corr_raw, corr_anom)
        )
        for col, feature in enumerate(names):
            finite = features[:, col][np.isfinite(features[:, col])]
            q = np.percentile(finite, [1, 50, 99]) if len(finite) else [np.nan] * 3
            output["feature_distributions"].append(
                {"fold": name, "partition": partition, "feature": feature, "group": groups[col],
                 "n_samples": int(len(rows)), "nonfinite": int(len(rows) - len(finite)),
                 "mean": float(finite.mean()) if len(finite) else np.nan,
                 "std": float(finite.std()) if len(finite) else np.nan,
                 "p01": float(q[0]), "median": float(q[1]), "p99": float(q[2])}
            )
        output["variable_correlations"].extend(
            variable_correlations(targets, anomalies, name, partition)
        )
        LOG.info("%s %s: %d muestras de correlación; features=%d", name, partition, len(rows), len(names))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", default="F1,F2,F3", help="F1,F2,F3; F4 es diagnóstico solapado")
    parser.add_argument("--samples", type=int, default=40_000,
                        help="máximo de filas hora-celda muestreadas por partición")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    fold_names = [part.strip().upper() for part in args.folds.split(",") if part.strip()]
    out_dir = args.out or OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    LOG.info("Cargando train/test y ejecutando auditoría descriptiva")
    train, test = load_data()
    write_csv(out_dir / "data_audit.csv", audit_arrays(train, test))
    windows = make_windows(train.X, train.times)
    time_indices = make_time_indices(train.times)
    geometry = build_geometry(train.static)
    static_features = make_static_features(train.static)
    flow = make_flow_fields(train.X, train.static)
    collected = {"feature_correlations": [], "feature_distributions": [], "variable_correlations": []}
    for fold, split in make_folds(train, fold_names):
        LOG.info("Fold %s: train=%d validation=%d", fold, len(split.train_indices), len(split.eval_indices))
        result = analyze_fold(fold, split, windows, time_indices, geometry, static_features, flow, args)
        for key in collected:
            collected[key].extend(result[key])
    write_csv(out_dir / "feature_correlations_v.csv", collected["feature_correlations"])
    write_csv(out_dir / "feature_distributions.csv", collected["feature_distributions"])
    write_csv(out_dir / "variable_correlations.csv", collected["variable_correlations"])
    manifest = {
        "analysis_only": True, "models_trained": False, "predictions_saved": False,
        "folds": fold_names, "samples_per_partition": args.samples, "seed": args.seed,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": "Correlaciones descriptivas: las filas y celdas tienen dependencia temporal y espacial.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Análisis guardado en: {out_dir}")
    print(f"Auditoría de arrays: {out_dir / 'data_audit.csv'}")
    print(f"Correlaciones de features con V: {out_dir / 'feature_correlations_v.csv'}")
    print(f"Correlaciones entre variables Y: {out_dir / 'variable_correlations.csv'}")
    print(f"Distribuciones de features: {out_dir / 'feature_distributions.csv'}")


if __name__ == "__main__":
    main()
