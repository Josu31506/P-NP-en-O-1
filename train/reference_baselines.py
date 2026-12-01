"""Non-neural fold-safe meteorological references (private metrics in outputs/)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from train.utils.data import load_data, make_folds
from train.utils.metrics import climatology, evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "outputs" / "reference_baselines"
VARIABLES = ("RH", "T", "U", "V")


def interpolate_sequence(x: np.ndarray, static) -> np.ndarray:
    """Bilinearly interpolate physical GFS input channels onto WRF coordinates."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:] != (len(static.gfs_lats), len(static.gfs_lons), 4):
        raise ValueError("x must have shape (time, GFS_lat, GFS_lon, 4)")
    lats, lons = np.asarray(static.gfs_lats), np.asarray(static.gfs_lons)
    values = x.transpose(1, 2, 0, 3)
    if lats[0] > lats[-1]:
        lats, values = lats[::-1], values[::-1]
    if lons[0] > lons[-1]:
        lons, values = lons[::-1], values[:, ::-1]
    lat_grid, lon_grid = np.meshgrid(static.wrf_lats, static.wrf_lons, indexing="ij")
    points = np.column_stack((lat_grid.ravel(), lon_grid.ravel()))
    interp = RegularGridInterpolator((lats, lons), values, method="linear", bounds_error=True)
    result = interp(points).transpose(1, 0, 2).reshape(
        len(x), len(static.wrf_lats), len(static.wrf_lons), 4)
    if not np.isfinite(result).all():
        raise ValueError("interpolated GFS baseline contains non-finite values")
    return result.astype(np.float32)


def fit_affine_calibration(gfs: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit one train-only affine map per channel; returns (4, slope/intercept)."""
    gfs, target = np.asarray(gfs, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if gfs.shape != target.shape or gfs.ndim != 4 or gfs.shape[-1] != 4:
        raise ValueError("gfs and target must have matching (time, y, x, 4) shapes")
    params = np.empty((4, 2), dtype=np.float64)
    for v in range(4):
        xv, yv = gfs[..., v].ravel(), target[..., v].ravel()
        if not np.isfinite(xv).all() or not np.isfinite(yv).all():
            raise ValueError("calibration inputs must be finite")
        if np.ptp(xv) <= np.finfo(np.float64).eps:
            params[v] = (0.0, float(yv.mean()))
        else:
            design = np.column_stack((xv, np.ones_like(xv)))
            params[v] = np.linalg.lstsq(design, yv, rcond=None)[0]
    return params


def apply_affine_calibration(gfs: np.ndarray, params: np.ndarray) -> np.ndarray:
    p = np.asarray(params, dtype=np.float64)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("params must be a finite (4,2) array")
    return (np.asarray(gfs, dtype=np.float64) * p[:, 0] + p[:, 1]).astype(np.float32)


def run() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data()
    gfs_wrf = interpolate_sequence(data.X, data.static)
    rows, fit_doc = [], {}
    for fold_name, split in make_folds(data, ["F1", "F2"]):
        tr, va = split.train_indices, split.eval_indices
        truth, times = split.Y[va], split.times[va]
        clim = climatology(split.Y[tr], split.times[tr])
        params = fit_affine_calibration(gfs_wrf[tr], split.Y[tr])
        predictions = {
            "climatology": clim[np.array([int(str(t)[-2:]) for t in times])],
            "gfs_bilinear": gfs_wrf[va],
            "gfs_affine_train_only": apply_affine_calibration(gfs_wrf[va], params),
        }
        fit_doc[fold_name] = {"calibration_scope": "training indices only", "channel_order": VARIABLES,
                              "affine_slope_intercept_private": params.tolist(),
                              "n_train": int(len(tr)), "n_eval": int(len(va))}
        for method, pred in predictions.items():
            met = evaluate(pred, truth, times, clim, hours=range(0, 24, 3))
            rows.append({"baseline": method, "fold": fold_name, "score_3h": met["score"],
                         **{f"rmse_3h_{k}": val for k, val in met["rmse"].items()},
                         **{f"ratio_3h_{k}": val for k, val in met["ratio"].items()}})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "baseline_metrics.csv", index=False)
    (OUT / "calibration_params_private.json").write_text(json.dumps(fit_doc, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(run().to_string(index=False))
