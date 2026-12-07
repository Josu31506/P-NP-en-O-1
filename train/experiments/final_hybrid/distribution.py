"""Label-free GFS distribution diagnostics; test targets are never read."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from train.utils.data import climatology, hour_of_day


def _summary(values: np.ndarray) -> dict[str, object]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    q = np.quantile(x, [0.01, 0.05, .5, .95, .99])
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()),
            "q01": float(q[0]), "q05": float(q[1]), "median": float(q[2]),
            "q95": float(q[3]), "q99": float(q[4])}


def analyze_distribution(data_dir: Path, output: Path) -> dict[str, object]:
    """Compare train/test GFS distributions using no labels from test."""
    with np.load(data_dir / "train.npz", allow_pickle=False) as tr:
        train_x = np.asarray(tr["X"], dtype=np.float32)
        train_times = tr["times"].astype(str)
    with np.load(data_dir / "test.npz", allow_pickle=False) as te:
        test_x = np.asarray(te["X"], dtype=np.float32)
        test_times = te["times"].astype(str)
    if train_x.ndim != 4 or test_x.ndim != 4 or train_x.shape[1:] != test_x.shape[1:] or train_x.shape[-1] != 4:
        raise ValueError(f"GFS X shapes incompatibles: {train_x.shape} / {test_x.shape}")
    if len(train_times) != len(train_x) or len(test_times) != len(test_x):
        raise ValueError("timestamps no coinciden con la longitud de X")
    if not len(train_times) or not len(test_times):
        raise ValueError("train/test deben tener al menos un timestamp")
    if np.any(train_times[:-1] >= train_times[1:]) or np.any(test_times[:-1] >= test_times[1:]):
        raise ValueError("timestamps deben ser únicos y cronológicos")
    if not np.isfinite(train_x).all() or not np.isfinite(test_x).all():
        raise ValueError("GFS contiene NaN o infinitos")

    names = ("RH", "T", "U", "V")
    result: dict[str, object] = {
        "purpose": "diagnóstico de covariables GFS; no usa etiquetas desconocidas del test",
        "train_range": [str(train_times[0]), str(train_times[-1])],
        "test_range": [str(test_times[0]), str(test_times[-1])],
        "n_train": int(len(train_x)), "n_test": int(len(test_x)),
        "source_units": "El README local no especifica unidades; análisis físico asume RH %, T K, U/V m/s. Confirmar con el data dictionary de Kaggle.",
        "hours_train": {str(h): int((hour_of_day(train_times) == h).sum()) for h in range(24)},
        "hours_test": {str(h): int((hour_of_day(test_times) == h).sum()) for h in range(24)},
        "variables": {},
        "wind": {},
        "test_months": {},
    }
    train_hourly = climatology(train_x, train_times)
    for k, name in enumerate(names):
        train_values = train_x[..., k].reshape(-1)
        test_values = test_x[..., k].reshape(-1)
        mu, sd = float(train_values.mean()), float(train_values.std())
        train_q01, train_q99 = np.quantile(train_values, [.01, .99])
        anomaly_train = train_x[..., k] - train_hourly[hour_of_day(train_times), ..., k]
        anomaly_test = test_x[..., k] - train_hourly[hour_of_day(test_times), ..., k]
        result["variables"][name] = {
            "train": _summary(train_values),
            "test": _summary(test_values),
            "standardized_mean_shift": float((test_values.mean()-mu)/max(sd,1e-12)),
            "std_ratio_test_train": float(test_values.std()/max(sd,1e-12)),
            "test_fraction_outside_train_1_99pct": float(np.mean((test_values<train_q01)|(test_values>train_q99))),
            "train_hourly_anomaly": _summary(anomaly_train.reshape(-1)),
            "test_hourly_anomaly": _summary(anomaly_test.reshape(-1)),
            "test_anomaly_fraction_abs_gt_3_train_sd": float(np.mean(np.abs(anomaly_test)>max(float(anomaly_train.std()),1e-12)*3)),
        }

    for label, x, times in (("train", train_x, train_times), ("test", test_x, test_times)):
        u, v = x[..., 2], x[..., 3]
        speed = np.hypot(u, v)
        angle = np.arctan2(v, u)
        result["wind"][label] = {
            "speed": _summary(speed.reshape(-1)),
            "direction_unit_mean_u": float(np.cos(angle).mean()),
            "direction_unit_mean_v": float(np.sin(angle).mean()),
            "direction_resultant_length": float(np.hypot(np.cos(angle).mean(), np.sin(angle).mean())),
            "speed_by_hour": {str(h): _summary(speed[hour_of_day(times)==h].reshape(-1)) for h in range(24)},
        }

    months = np.asarray([t[:6] for t in test_times])
    for month in np.unique(months):
        selected = test_x[months == month]
        result["test_months"][str(month)] = {
            name: _summary(selected[..., k].reshape(-1)) for k, name in enumerate(names)
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_distribution(args.data_dir, args.output)
    print(f"diagnostics written: {args.output}; train={result['n_train']} test={result['n_test']}", flush=True)


if __name__ == "__main__":
    main()
