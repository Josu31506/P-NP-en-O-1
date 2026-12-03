"""Compara correctores residuales sobre el OOF cacheado de `hybrid_ens`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.utils.data import Split, VARS, hour_of_day, load_data
from train.utils.metrics import evaluate


CACHE = Path("/tmp/opencode/ens_cache")
RESULTS = Path(__file__).parent / "results" / "2026-12-02"
FOLDS = ("F1", "F2", "F3")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
HOURS_3H = tuple(range(0, 24, 3))
MAX_ROWS_PER_FOLD = 150_000
N_JOBS = min(8, os.cpu_count() or 1)


def compose_hybrid_ens(fold: str) -> np.ndarray:
    """Reproduce la composición publicada: specialist para RH/U/V, CNN x3 para T."""
    spec = [
        np.load(CACHE / f"{fold}_spec{seed}.npy", mmap_mode="r")
        for seed in range(3)
    ]
    t_members = [
        np.load(CACHE / f"{fold}_{name}.npy", mmap_mode="r")
        for name in ("uv0", "rt0", "rt1")
    ]
    specialist_mean = np.mean(spec, axis=0)
    t_mean = np.mean([member[..., 1] for member in t_members], axis=0)
    return np.stack(
        [
            specialist_mean[..., 0],
            t_mean,
            specialist_mean[..., 2],
            specialist_mean[..., 3],
        ],
        axis=-1,
    ).astype(np.float32)


def upsample_gfs_inputs(inputs: np.ndarray, static) -> np.ndarray:
    """Interpola entradas GFS a la grilla WRF."""
    lat, lon = np.meshgrid(static.wrf_lats, static.wrf_lons, indexing="ij")
    gy = (lat - static.gfs_lats[0]) / (static.gfs_lats[-1] - static.gfs_lats[0]) * 2 - 1
    gx = (lon - static.gfs_lons[0]) / (static.gfs_lons[-1] - static.gfs_lons[0]) * 2 - 1
    grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
    output = []
    for start in range(0, len(inputs), 128):
        batch = torch.as_tensor(inputs[start:start + 128]).permute(0, 3, 1, 2)
        upsampled = F.grid_sample(
            batch,
            grid.expand(len(batch), -1, -1, -1),
            align_corners=True,
            mode="bilinear",
            padding_mode="border",
        )
        output.append(upsampled.permute(0, 2, 3, 1).numpy())
    return np.concatenate(output).astype(np.float32)


def upsample_gfs(train: Split, static, times: np.ndarray) -> np.ndarray:
    """Interpola GFS a la grilla WRF para las horas indicadas."""
    positions = {t: i for i, t in enumerate(train.times)}
    indices = np.asarray([positions[t] for t in times], dtype=np.int64)
    return upsample_gfs_inputs(train.X[indices], static)


def local_mean(pred: np.ndarray) -> np.ndarray:
    """Media 3x3 de las celdas vecinas, excluyendo el centro."""
    values = torch.as_tensor(pred).permute(0, 3, 1, 2)
    kernel = torch.ones((4, 1, 3, 3), dtype=values.dtype)
    neighbors = (
        F.conv2d(F.pad(values, (1, 1, 1, 1), mode="replicate"), kernel, groups=4)
        - values
    ) / 8
    return neighbors.permute(0, 2, 3, 1).numpy()


def build_features(pred, gfs, times, static) -> np.ndarray:
    n = len(times)
    dem = (static.dem - static.dem.mean()) / (static.dem.std() + 1e-6)
    lat, lon = np.meshgrid(static.wrf_lats, static.wrf_lons, indexing="ij")
    lat = (lat - lat.mean()) / (lat.std() + 1e-6)
    lon = (lon - lon.mean()) / (lon.std() + 1e-6)
    hour = hour_of_day(times)
    time_features = np.stack(
        [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)],
        axis=-1,
    ).astype(np.float32)
    static_features = np.stack([dem, lat, lon], axis=-1).astype(np.float32)
    return np.concatenate(
        [
            pred,
            local_mean(pred),
            gfs,
            np.broadcast_to(static_features, (n, 70, 35, 3)),
            np.broadcast_to(time_features[:, None, None, :], (n, 70, 35, 2)),
        ],
        axis=-1,
    ).astype(np.float32)


def load_folds(train: Split | None = None) -> dict:
    if train is None:
        train, _ = load_data()
    static = train.static
    data = {}
    for fold in FOLDS:
        pred = compose_hybrid_ens(fold)
        true = np.load(CACHE / f"{fold}_true.npy")
        times = np.load(CACHE / f"{fold}_times.npy")
        clim = np.load(CACHE / f"{fold}_clim.npy")
        gfs = upsample_gfs(train, static, times)
        data[fold] = {
            "pred": pred,
            "true": true,
            "residual": (true - pred).astype(np.float32),
            "times": times,
            "clim": clim,
            "features": build_features(pred, gfs, times, static),
        }
        print(f"{fold}: OOF listo, {len(times)} horas", flush=True)
    return data


def sample_rows(fold: dict, max_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    features = fold["features"].reshape(-1, fold["features"].shape[-1])
    residual = fold["residual"].reshape(-1, len(VARS))
    if len(features) > max_rows:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(features), max_rows, replace=False)
        features, residual = features[indices], residual[indices]
    return features, residual


def evaluate_prediction(pred, fold: dict) -> dict:
    metrics = evaluate(
        pred, fold["true"], fold["times"], fold["clim"], hours=HOURS_3H
    )
    return {
        "score_3h": float(metrics["score"]),
        "score_3h_by_variable": {
            key: float(value) for key, value in metrics["score_by_variable"].items()
        },
        "ratio_3h": {key: float(value) for key, value in metrics["ratio"].items()},
    }


def select_alpha(pred, correction, fold: dict) -> tuple[float, dict]:
    candidates = {}
    for alpha in ALPHAS:
        candidates[str(alpha)] = evaluate_prediction(
            pred + alpha * correction, fold
        )["score_3h"]
    best = max(ALPHAS, key=lambda alpha: candidates[str(alpha)])
    return best, candidates


def fit_ridge(x: np.ndarray, residual: np.ndarray, penalty: float) -> tuple:
    mean = x.mean(axis=0)
    scale = x.std(axis=0) + 1e-6
    target_mean = residual.mean(axis=0)
    z = (x - mean) / scale
    gram = z.T @ z / len(z) + penalty * np.eye(z.shape[1])
    rhs = z.T @ (residual - target_mean) / len(z)
    coefficients = np.linalg.solve(gram, rhs)
    return mean, scale, target_mean, coefficients


def predict_ridge(model: tuple, features: np.ndarray) -> np.ndarray:
    mean, scale, target_mean, coefficients = model
    x = features.reshape(-1, features.shape[-1])
    correction = (x - mean) / scale @ coefficients + target_mean
    return correction.reshape(features.shape[:-1] + (len(VARS),)).astype(np.float32)


def run_ridge(data: dict) -> dict:
    x1, r1 = sample_rows(data["F1"], MAX_ROWS_PER_FOLD, seed=101)
    x2, r2 = sample_rows(data["F2"], MAX_ROWS_PER_FOLD, seed=102)
    fold2 = data["F2"]
    best = None
    for penalty in (0.01, 0.1, 1.0, 10.0):
        model = fit_ridge(x1, r1, penalty)
        correction = predict_ridge(model, fold2["features"])
        alpha, scores = select_alpha(fold2["pred"], correction, fold2)
        score = scores[str(alpha)]
        if best is None or score > best["score"]:
            best = {
                "penalty": penalty,
                "alpha": alpha,
                "score": score,
                "alpha_scores": scores,
            }

    x_train = np.concatenate([x1, x2])
    r_train = np.concatenate([r1, r2])
    model = fit_ridge(x_train, r_train, best["penalty"])
    fold3 = data["F3"]
    correction = predict_ridge(model, fold3["features"])
    result = evaluate_prediction(
        fold3["pred"] + best["alpha"] * correction, fold3
    )
    return {"selected_on_F2": best, "F3": result}


def run_lightgbm(data: dict) -> dict:
    x1, r1 = sample_rows(data["F1"], MAX_ROWS_PER_FOLD, seed=201)
    x2, r2 = sample_rows(data["F2"], MAX_ROWS_PER_FOLD, seed=202)
    fold2 = data["F2"]
    flat_x2 = fold2["features"].reshape(-1, fold2["features"].shape[-1])
    fold2_correction = np.empty_like(fold2["residual"])
    best_iterations = {}
    for j, variable in enumerate(VARS):
        train_set = lgb.Dataset(x1, label=r1[:, j])
        validation_set = lgb.Dataset(
            x2, label=r2[:, j], reference=train_set
        )
        model = lgb.train(
            {
                "objective": "regression",
                "metric": "l2",
                "learning_rate": 0.03,
                "num_leaves": 31,
                "min_data_in_leaf": 100,
                "lambda_l2": 2.0,
                "num_threads": N_JOBS,
                "verbosity": -1,
                "seed": 300 + j,
            },
            train_set,
            num_boost_round=600,
            valid_sets=[validation_set],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        best_iterations[variable] = int(model.best_iteration or 600)
        fold2_correction[..., j] = model.predict(
            flat_x2, num_iteration=best_iterations[variable]
        ).reshape(fold2["residual"].shape[:-1])
        print(
            f"LightGBM F2 early-stop {variable}: "
            f"{best_iterations[variable]} trees",
            flush=True,
        )

    alpha, alpha_scores = select_alpha(
        fold2["pred"], fold2_correction, fold2
    )
    x_train = np.concatenate([x1, x2])
    r_train = np.concatenate([r1, r2])
    fold3 = data["F3"]
    flat_x3 = fold3["features"].reshape(-1, fold3["features"].shape[-1])
    fold3_correction = np.empty_like(fold3["residual"])
    for j, variable in enumerate(VARS):
        train_set = lgb.Dataset(x_train, label=r_train[:, j])
        model = lgb.train(
            {
                "objective": "regression",
                "learning_rate": 0.03,
                "num_leaves": 31,
                "min_data_in_leaf": 100,
                "lambda_l2": 2.0,
                "num_threads": N_JOBS,
                "verbosity": -1,
                "seed": 400 + j,
            },
            train_set,
            num_boost_round=best_iterations[variable],
        )
        fold3_correction[..., j] = model.predict(flat_x3).reshape(
            fold3["residual"].shape[:-1]
        )
    result = evaluate_prediction(
        fold3["pred"] + alpha * fold3_correction, fold3
    )
    return {
        "selected_on_F2": {
            "alpha": alpha,
            "alpha_scores": alpha_scores,
            "iterations": best_iterations,
        },
        "F3": result,
    }


class ResidualCNN(nn.Module):
    def __init__(self, n_features: int, width: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(n_features, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, 4, 1),
        )

    def forward(self, x):
        return self.net(x)


def prepare_cnn_arrays(folds: list[dict]) -> tuple:
    features = np.concatenate([fold["features"] for fold in folds])
    residual = np.concatenate([fold["residual"] for fold in folds])
    x_mean = features.mean(axis=(0, 1, 2), keepdims=True)
    x_scale = features.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    y_scale = residual.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    x = ((features - x_mean) / x_scale).transpose(0, 3, 1, 2).astype(np.float32)
    y = (residual / y_scale).transpose(0, 3, 1, 2).astype(np.float32)
    return x, y, x_mean, x_scale, y_scale


def train_residual_cnn(
    folds: list[dict], epochs: int, validation: dict | None = None
) -> tuple:
    x, y, x_mean, x_scale, y_scale = prepare_cnn_arrays(folds)
    if validation is not None:
        val_x = ((validation["features"] - x_mean) / x_scale)
        val_x = val_x.transpose(0, 3, 1, 2).astype(np.float32)
        val_y = (validation["residual"] / y_scale)
        val_y = val_y.transpose(0, 3, 1, 2).astype(np.float32)

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ResidualCNN(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batch_size = 16
    best_loss = float("inf")
    best_epoch = epochs
    best_state = None
    patience = 4
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(x))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            xb = torch.as_tensor(x[batch], device=device)
            yb = torch.as_tensor(y[batch], device=device)
            loss = F.mse_loss(model(xb), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        if validation is None:
            continue
        model.eval()
        total_loss = 0.0
        n_values = 0
        with torch.no_grad():
            for start in range(0, len(val_x), 32):
                xb = torch.as_tensor(val_x[start:start + 32], device=device)
                yb = torch.as_tensor(val_y[start:start + 32], device=device)
                total_loss += float(F.mse_loss(model(xb), yb, reduction="sum"))
                n_values += yb.numel()
        val_loss = total_loss / n_values
        print(
            f"ResidualCNN epoch={epoch}/{epochs} F2_mse={val_loss:.6f}",
            flush=True,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (x_mean, x_scale, y_scale), best_epoch, device


def predict_residual_cnn(model, norm, fold: dict, device: str) -> np.ndarray:
    x_mean, x_scale, y_scale = norm
    features = ((fold["features"] - x_mean) / x_scale)
    features = features.transpose(0, 3, 1, 2).astype(np.float32)
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(features), 32):
            batch = torch.as_tensor(features[start:start + 32], device=device)
            output.append(model(batch).cpu().numpy())
    correction = np.concatenate(output).transpose(0, 2, 3, 1) * y_scale
    return correction.astype(np.float32)


def run_cnn(data: dict) -> dict:
    selector, selector_norm, epochs, device = train_residual_cnn(
        [data["F1"]], epochs=12, validation=data["F2"]
    )
    correction2 = predict_residual_cnn(
        selector, selector_norm, data["F2"], device
    )
    alpha, alpha_scores = select_alpha(
        data["F2"]["pred"], correction2, data["F2"]
    )
    model, norm, _, device = train_residual_cnn(
        [data["F1"], data["F2"]], epochs=epochs
    )
    correction3 = predict_residual_cnn(model, norm, data["F3"], device)
    result = evaluate_prediction(
        data["F3"]["pred"] + alpha * correction3, data["F3"]
    )
    return {
        "selected_on_F2": {
            "epochs": epochs,
            "alpha": alpha,
            "alpha_scores": alpha_scores,
            "device": device,
        },
        "F3": result,
    }


def main() -> None:
    torch.set_num_threads(min(N_JOBS, torch.get_num_threads()))
    required = [
        CACHE / f"{fold}_{name}.npy"
        for fold in FOLDS
        for name in ("spec0", "spec1", "spec2", "uv0", "rt0", "rt1", "true", "times", "clim")
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"falta caché OOF de hybrid_ens en {CACHE}: "
            + ", ".join(str(path) for path in missing)
        )
    data = load_folds()
    baseline = evaluate_prediction(data["F3"]["pred"], data["F3"])
    print(f"F3 hybrid_ens base: {baseline}", flush=True)

    results = {
        "cache": str(CACHE),
        "base_composition": {
            "RH_U_V": "mean(spec0,spec1,spec2)",
            "T": "mean(uv0,rt0,rt1)",
        },
        "baseline_F3": baseline,
        "ridge": run_ridge(data),
        "lightgbm": run_lightgbm(data),
        "cnn_residual": run_cnn(data),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "correctors.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Resultados: {out}")


if __name__ == "__main__":
    main()
