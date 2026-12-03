"""Prueba si la aceleración advectiva explica errores OOF de viento."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from train.experiments.postprocessing.run_correctors import upsample_gfs_inputs
from train.utils.data import VARS, climatology, load_data, make_folds, hour_of_day
from train.utils.metrics import evaluate


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "train" / "history" / "cnn_uv_v2" / "2026-12-02" / "11.55.32"
RESULTS = ROOT / "train" / "experiments" / "wind_dynamics" / "results"
HOURS_3H = tuple(range(0, 24, 3))
WIND = (VARS.index("U"), VARS.index("V"))
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)


def _advection(inputs: np.ndarray, static) -> np.ndarray:
    u, v = inputs[..., VARS.index("U")], inputs[..., VARS.index("V")]
    lat_km = (static.gfs_lats - static.gfs_lats[0]) * 111.2
    lon_km = (
        (static.gfs_lons - static.gfs_lons[0])
        * 111.2
        * np.cos(np.deg2rad(float(np.mean(static.gfs_lats))))
    )
    du_dy, du_dx = np.gradient(u, lat_km, lon_km, axis=(1, 2))
    dv_dy, dv_dx = np.gradient(v, lat_km, lon_km, axis=(1, 2))
    gfs_features = np.stack(
        [u * du_dx + v * du_dy, u * dv_dx + v * dv_dy],
        axis=-1,
    ).astype(np.float32)
    return upsample_gfs_inputs(gfs_features, static)


def _fit(x: np.ndarray, y: np.ndarray, alpha: float):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), np.float32(1e-6))
    target_mean = y.mean(axis=0)
    z = ((x - mean) / scale).astype(np.float32, copy=False)
    target = (y - target_mean).astype(np.float32, copy=False)
    covariance = z.T @ z / len(z)
    covariance.flat[:: len(covariance) + 1] += alpha
    beta = np.linalg.solve(covariance, z.T @ target / len(z))
    return mean, scale, target_mean, beta


def _correction(x, model):
    mean, scale, target_mean, beta = model
    z = (x - mean) / scale
    return (z @ beta + target_mean).astype(np.float32)


def _fit_cellwise(x: np.ndarray, y: np.ndarray, alpha: float):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), np.float32(1e-6))
    target_mean = y.mean(axis=0)
    z = ((x - mean) / scale).astype(np.float32, copy=False)
    target = (y - target_mean).astype(np.float32, copy=False)
    covariance = np.einsum("ncp,ncq->cpq", z, z) / len(z)
    covariance[:, range(2), range(2)] += alpha
    cross_covariance = np.einsum("ncp,nco->cpo", z, target) / len(z)
    beta = np.linalg.solve(covariance, cross_covariance)
    return mean, scale, target_mean, beta


def _cellwise_correction(x: np.ndarray, model):
    mean, scale, target_mean, beta = model
    z = (x - mean) / scale
    return (np.einsum("ncp,cpo->nco", z, beta) + target_mean).astype(np.float32)


def _score(base, correction, fold):
    pred = base.copy()
    pred[..., list(WIND)] += correction.reshape(len(base), *base.shape[1:3], len(WIND))
    return evaluate(
        pred,
        fold["true"],
        fold["times"],
        fold["clim"],
        hours=HOURS_3H,
    )


def main() -> None:
    if not RUN.is_dir():
        raise FileNotFoundError(f"no existe el run OOF base: {RUN}")
    train, _ = load_data()
    folds = dict(make_folds(train, ["F1", "F2", "F3"]))
    data = {}
    for name, split in folds.items():
        indices = split.eval_indices
        prediction = np.load(RUN / name / "pred.npy")
        if prediction.shape != split.Y[indices].shape:
            raise ValueError(f"{name}: forma OOF inesperada {prediction.shape}")
        data[name] = {
            "base": prediction,
            "features": _advection(split.X[indices], split.static),
            "true": split.Y[indices],
            "times": split.times[indices],
            "clim": climatology(
                split.Y[split.train_indices], split.times[split.train_indices]
            ),
        }

    f1, f2, f3 = (data[name] for name in ("F1", "F2", "F3"))
    selected_f1 = np.isin(hour_of_day(f1["times"]), HOURS_3H)
    selected_f2 = np.isin(hour_of_day(f2["times"]), HOURS_3H)
    x1 = f1["features"][selected_f1].reshape(-1, 2)
    y1 = (
        f1["true"][selected_f1] - f1["base"][selected_f1]
    )[..., list(WIND)].reshape(-1, 2)
    x2 = f2["features"][selected_f2].reshape(-1, 2)
    baseline_f2 = evaluate(
        f2["base"], f2["true"], f2["times"], f2["clim"], hours=HOURS_3H
    )

    selection = {}
    best_alpha = None
    best_value = -np.inf
    for alpha in ALPHAS:
        model = _fit(x1, y1, alpha)
        correction = _correction(f2["features"].reshape(-1, 2), model)
        metrics = _score(f2["base"], correction, f2)
        value = float(np.mean([metrics["score_by_variable"][v] for v in ("U", "V")]))
        selection[str(alpha)] = {
            "score_3h": metrics["score"],
            "score_3h_by_variable": metrics["score_by_variable"],
        }
        if value > best_value:
            best_alpha, best_value = alpha, value

    x12 = np.concatenate([x1, x2])
    y2 = (
        f2["true"][selected_f2] - f2["base"][selected_f2]
    )[..., list(WIND)].reshape(-1, 2)
    model = _fit(
        x12,
        np.concatenate([y1, y2]),
        float(best_alpha),
    )
    baseline_f3 = evaluate(
        f3["base"], f3["true"], f3["times"], f3["clim"], hours=HOURS_3H
    )
    correction_f3 = _correction(f3["features"].reshape(-1, 2), model)
    corrected_metrics_f3 = _score(f3["base"], correction_f3, f3)

    x1_cells = f1["features"][selected_f1].reshape(len(x1) // (70 * 35), 70 * 35, 2)
    y1_cells = (
        f1["true"][selected_f1] - f1["base"][selected_f1]
    )[..., list(WIND)].reshape(len(x1_cells), 70 * 35, 2)
    x2_cells = f2["features"][selected_f2].reshape(len(x2) // (70 * 35), 70 * 35, 2)
    y2_cells = (
        f2["true"][selected_f2] - f2["base"][selected_f2]
    )[..., list(WIND)].reshape(len(x2_cells), 70 * 35, 2)
    selection_cellwise = {}
    best_cellwise_alpha = None
    best_cellwise_value = -np.inf
    for alpha in ALPHAS:
        cell_model = _fit_cellwise(x1_cells, y1_cells, alpha)
        correction = _cellwise_correction(
            f2["features"][selected_f2].reshape(len(x2_cells), 70 * 35, 2),
            cell_model,
        )
        corrected = f2["base"][selected_f2].copy()
        corrected[..., list(WIND)] += correction.reshape(
            len(x2_cells), 70, 35, 2
        )
        metrics = evaluate(
            corrected,
            f2["true"][selected_f2],
            f2["times"][selected_f2],
            f2["clim"],
            hours=HOURS_3H,
        )
        value = float(np.mean([metrics["score_by_variable"][v] for v in ("U", "V")]))
        selection_cellwise[str(alpha)] = {
            "score_3h": metrics["score"],
            "score_3h_by_variable": metrics["score_by_variable"],
        }
        if value > best_cellwise_value:
            best_cellwise_alpha, best_cellwise_value = alpha, value

    cell_model = _fit_cellwise(
        np.concatenate([x1_cells, x2_cells]),
        np.concatenate([y1_cells, y2_cells]),
        float(best_cellwise_alpha),
    )
    f3_selected = np.isin(hour_of_day(f3["times"]), HOURS_3H)
    x3_cells = f3["features"][f3_selected].reshape(
        np.count_nonzero(f3_selected), 70 * 35, 2
    )
    correction = _cellwise_correction(x3_cells, cell_model)
    corrected = f3["base"][f3_selected].copy()
    corrected[..., list(WIND)] += correction.reshape(
        len(x3_cells), 70, 35, 2
    )
    cellwise_f3 = evaluate(
        corrected,
        f3["true"][f3_selected],
        f3["times"][f3_selected],
        f3["clim"],
        hours=HOURS_3H,
    )

    result = {
        "base_run": str(RUN),
        "features": ["GFS U advection", "GFS V advection"],
        "train_folds": ["F1", "F2"],
        "alpha_selected_on": "F2, after fitting F1",
        "selected_alpha": best_alpha,
        "F2_baseline": baseline_f2,
        "F2_alpha_selection": selection,
        "F3_baseline": baseline_f3,
        "F3_corrected": corrected_metrics_f3,
        "cellwise_alpha_selected_on": "F2, after fitting F1",
        "cellwise_selected_alpha": best_cellwise_alpha,
        "F2_cellwise_alpha_selection": selection_cellwise,
        "F3_cellwise_corrected": cellwise_f3,
        "note": (
            "One OOF base architecture only; transfer to the CrossArch "
            "submission is not established by this experiment."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "advective_residual_correction.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Resultados: {output}")


if __name__ == "__main__":
    main()
