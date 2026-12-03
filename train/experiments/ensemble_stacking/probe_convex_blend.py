"""Fit convex per-channel blend weights on earlier folds and hold out a later fold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from train.utils.common import HISTORY_DIR
from train.utils.data import VARS, climatology, hour_of_day, load_data, make_folds
from train.utils.metrics import evaluate

HOURS_3H = tuple(range(0, 24, 3))
ROOT = Path(__file__).resolve().parents[3]


def _run_dir(relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"run path must be relative to train/history: {relative_path}")
    resolved = (HISTORY_DIR / path).resolve()
    if HISTORY_DIR.resolve() not in resolved.parents:
        raise ValueError(f"run path escapes history directory: {relative_path}")
    return resolved


def _normalized_config(config: dict) -> dict:
    normalized = dict(config)
    normalized.setdefault("recency_tau", None)
    normalized.setdefault("recency_floor", 0.0)
    normalized.setdefault("recency_vars", None)
    return normalized


def _load_member(name: str, f2_path: str, f3_path: str) -> dict:
    f2_dir, f3_dir = _run_dir(f2_path), _run_dir(f3_path)
    f2_config = json.loads((f2_dir / "config.json").read_text(encoding="utf-8"))
    f3_config = json.loads((f3_dir / "config.json").read_text(encoding="utf-8"))
    if _normalized_config(f2_config["config"]) != _normalized_config(f3_config["config"]):
        raise ValueError(f"{name}: F2/F3 model configurations differ")
    if f2_config["model"] != f3_config["model"] or f2_config["seed"] != f3_config["seed"]:
        raise ValueError(f"{name}: F2/F3 model or seed differs")

    predictions = {}
    for fold, run_dir in (("F2", f2_dir), ("F3", f3_dir)):
        path = run_dir / fold / "pred.npy"
        if not path.is_file():
            raise FileNotFoundError(f"{name}: missing saved prediction {path}")
        pred = np.load(path, mmap_mode="r")
        if not np.isfinite(pred).all():
            raise ValueError(f"{name}: non-finite prediction in {path}")
        predictions[fold] = pred

    return {
        "name": name,
        "model": f2_config["model"],
        "seed": f2_config["seed"],
        "config": f2_config["config"],
        "predictions": predictions,
    }


def _load_extra_prediction(member: dict, fold: str, run_path: str) -> np.ndarray:
    run_dir = _run_dir(run_path)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if _normalized_config(config["config"]) != _normalized_config(member["config"]):
        raise ValueError(f"{member['name']} {fold}: model configurations differ")
    if config["model"] != member["model"] or config["seed"] != member["seed"]:
        raise ValueError(f"{member['name']} {fold}: model or seed differs")
    if fold not in config["folds"]:
        raise ValueError(f"{member['name']}: {run_path} did not train {fold}")
    path = run_dir / fold / "pred.npy"
    if not path.is_file():
        raise FileNotFoundError(f"{member['name']}: missing saved prediction {path}")
    pred = np.load(path, mmap_mode="r")
    if not np.isfinite(pred).all():
        raise ValueError(f"{member['name']}: non-finite prediction in {path}")
    return pred


def _fold_data(train, fold_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    splits = dict(make_folds(train, [fold_name]))
    split = splits[fold_name]
    eval_times = split.times[split.eval_indices]
    y = split.Y[split.eval_indices]
    mask = np.isin(hour_of_day(eval_times), HOURS_3H)
    clim = climatology(split.Y[split.train_indices], split.times[split.train_indices])
    return y, eval_times, clim, mask


def _fit_simplex_weights(predictions: list[np.ndarray], target: np.ndarray) -> np.ndarray:
    """Minimize per-channel squared error subject to weights on the simplex."""
    n_models = len(predictions)
    x = np.stack(predictions, axis=-1)
    # x: (time, y, x, channel, model); target: (time, y, x, channel)
    weights = np.empty((target.shape[-1], n_models), dtype=np.float64)
    for channel in range(target.shape[-1]):
        design = x[..., channel, :].reshape(-1, n_models).astype(np.float64)
        truth = target[..., channel].reshape(-1).astype(np.float64)
        offset = truth.mean()
        design -= offset
        truth -= offset
        gram = design.T @ design / len(truth)
        cross = design.T @ truth / len(truth)

        def objective(w: np.ndarray) -> float:
            return float(w @ gram @ w - 2.0 * cross @ w)

        def gradient(w: np.ndarray) -> np.ndarray:
            return 2.0 * (gram @ w - cross)

        result = minimize(
            objective,
            np.full(n_models, 1.0 / n_models),
            jac=gradient,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints=[{
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1.0,
                "jac": lambda w: np.ones_like(w),
            }],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if not result.success:
            raise RuntimeError(f"blend optimization failed for {VARS[channel]}: {result.message}")
        weight = np.clip(result.x, 0.0, 1.0)
        weights[channel] = weight / weight.sum()
    return weights


def _blend(predictions: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    out = np.zeros_like(predictions[0], dtype=np.float32)
    for i, pred in enumerate(predictions):
        out += pred * weights[:, i].astype(np.float32)
    return out


def _metrics(pred: np.ndarray, target: np.ndarray, times: np.ndarray, clim: np.ndarray) -> dict:
    scores = evaluate(pred, target, times, clim)
    scores_3h = evaluate(pred, target, times, clim, hours=HOURS_3H)
    return {"all_hours": scores, "hours_3h": scores_3h}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--member",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "F2_RUN", "F3_RUN"),
        help="label and F2/F3 run paths relative to train/history",
    )
    parser.add_argument(
        "--fit-folds",
        default="F2",
        help="comma-separated earlier folds used to fit weights (F1 and/or F2)",
    )
    parser.add_argument(
        "--heldout-fold",
        choices=("F2", "F3"),
        default="F3",
        help="later fold evaluated without fitting its weights",
    )
    parser.add_argument(
        "--fit-member",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "FOLD", "RUN"),
        help="extra fit-fold prediction path, e.g. NAME F1 RUN",
    )
    parser.add_argument(
        "--out",
        default="train/experiments/ensemble_stacking/results/convex_blend_f2_to_f3.json",
    )
    args = parser.parse_args()
    if len(args.member) < 2:
        parser.error("at least two members are required")
    fit_folds = [fold.strip() for fold in args.fit_folds.split(",") if fold.strip()]
    if not fit_folds or len(set(fit_folds)) != len(fit_folds):
        parser.error("--fit-folds must contain unique fold names")
    fold_order = {"F1": 1, "F2": 2, "F3": 3}
    if any(fold not in ("F1", "F2") for fold in fit_folds):
        parser.error("only F1 and F2 can be used to fit weights")
    if max(fold_order[fold] for fold in fit_folds) >= fold_order[args.heldout_fold]:
        parser.error("all fit folds must precede the held-out fold")

    members = [_load_member(*values) for values in args.member]
    names = [member["name"] for member in members]
    if len(set(names)) != len(names):
        parser.error("member names must be unique")
    member_by_name = {member["name"]: member for member in members}
    extra_folds: dict[str, set[str]] = {name: set() for name in names}
    for name, fold, run_path in args.fit_member:
        if name not in member_by_name:
            parser.error(f"--fit-member references unknown member {name!r}")
        if fold not in fit_folds or fold == "F2":
            parser.error(f"--fit-member fold {fold!r} is not an extra requested fit fold")
        if fold in extra_folds[name]:
            parser.error(f"duplicate --fit-member for {name!r} and {fold}")
        member = member_by_name[name]
        member["predictions"][fold] = _load_extra_prediction(member, fold, run_path)
        extra_folds[name].add(fold)
    for name in names:
        for fold in fit_folds:
            if fold == "F1" and fold not in extra_folds[name]:
                parser.error(f"missing F1 prediction for member {name!r}")

    train, _ = load_data()
    fold_data = {
        fold: _fold_data(train, fold)
        for fold in set(fit_folds + [args.heldout_fold])
    }
    for member in members:
        for fold, (target, _, _, _) in fold_data.items():
            pred = member["predictions"].get(fold)
            if pred is None:
                raise ValueError(f"{member['name']}: no prediction available for {fold}")
            if pred.shape != target.shape:
                raise ValueError(
                    f"{member['name']} {fold}: prediction shape {pred.shape} "
                    f"does not match target {target.shape}"
                )
    fit_target = np.concatenate([
        fold_data[fold][0][fold_data[fold][3]]
        for fold in fit_folds
    ])
    fit_predictions = [
        np.concatenate([
            member["predictions"][fold][fold_data[fold][3]]
            for fold in fit_folds
        ])
        for member in members
    ]
    weights = _fit_simplex_weights(fit_predictions, fit_target)
    fit_rmse = np.array([
        [
            float(np.sqrt(np.mean((pred[..., channel] - fit_target[..., channel]) ** 2)))
            for pred in fit_predictions
        ]
        for channel in range(len(VARS))
    ])
    selected_member = np.argmin(fit_rmse, axis=1)
    selection_weights = np.zeros_like(fit_rmse)
    selection_weights[np.arange(len(VARS)), selected_member] = 1.0

    heldout_target, heldout_times, heldout_clim, _ = fold_data[args.heldout_fold]
    heldout_predictions = [member["predictions"][args.heldout_fold] for member in members]
    for member, pred in zip(members, heldout_predictions):
        if pred.shape != heldout_target.shape:
            raise ValueError(
                f"{member['name']}: prediction shape {pred.shape} "
                f"does not match held-out target {heldout_target.shape}"
            )

    equal_weights = np.full((len(VARS), len(members)), 1.0 / len(members))
    crossarch_weights = np.zeros_like(equal_weights)
    crossarch_weights[:, 0] = 0.5
    crossarch_weights[:, 1:] = 0.5 / (len(members) - 1)
    crossarch_weights[VARS.index("T")] = 0.0
    crossarch_weights[VARS.index("T"), 0] = 1.0
    fit_fold_metrics = {}
    for fold in fit_folds:
        target, times, clim, _ = fold_data[fold]
        fold_predictions = [member["predictions"][fold] for member in members]
        fit_fold_metrics[fold] = {
            "learned_weights": _metrics(
                _blend(fold_predictions, weights), target, times, clim
            ),
            "equal_weights": _metrics(
                _blend(fold_predictions, equal_weights), target, times, clim
            ),
            "crossarch_style_weights": _metrics(
                _blend(fold_predictions, crossarch_weights), target, times, clim
            ),
        }
    learned_heldout = _blend(heldout_predictions, weights)
    equal_heldout = _blend(heldout_predictions, equal_weights)
    crossarch_heldout = _blend(heldout_predictions, crossarch_weights)
    selected_heldout = _blend(heldout_predictions, selection_weights)

    result = {
        "method": "per_channel_nonnegative_simplex_least_squares",
        "fit_folds": fit_folds,
        "heldout_fold": args.heldout_fold,
        "hours_3h": list(HOURS_3H),
        "members": [
            {"name": m["name"], "model": m["model"], "seed": m["seed"], "config": m["config"]}
            for m in members
        ],
        "weights_by_variable": {
            var: {name: float(weights[i, j]) for j, name in enumerate(names)}
            for i, var in enumerate(VARS)
        },
        "crossarch_style_weights_by_variable": {
            var: {name: float(crossarch_weights[i, j]) for j, name in enumerate(names)}
            for i, var in enumerate(VARS)
        },
        "selected_member_by_variable": {
            var: names[int(selected_member[i])] for i, var in enumerate(VARS)
        },
        "fit_rmse_by_variable": {
            var: {name: float(fit_rmse[i, j]) for j, name in enumerate(names)}
            for i, var in enumerate(VARS)
        },
        "fit_folds_in_sample": fit_fold_metrics,
        "heldout": {
            "members": {
                member["name"]: _metrics(pred, heldout_target, heldout_times, heldout_clim)
                for member, pred in zip(members, heldout_predictions)
            },
            "learned_weights": _metrics(
                learned_heldout, heldout_target, heldout_times, heldout_clim
            ),
            "equal_weights": _metrics(
                equal_heldout, heldout_target, heldout_times, heldout_clim
            ),
            "crossarch_style_weights": _metrics(
                crossarch_heldout, heldout_target, heldout_times, heldout_clim
            ),
            "hard_channel_selection": _metrics(
                selected_heldout, heldout_target, heldout_times, heldout_clim
            ),
        },
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"weights fitted on {','.join(fit_folds)}, evaluated on {args.heldout_fold}: {out}")
    print(f"{args.heldout_fold} learned 3h:", json.dumps(
        result["heldout"]["learned_weights"]["hours_3h"]["score_by_variable"],
        sort_keys=True,
    ))
    print(f"{args.heldout_fold} equal 3h:", json.dumps(
        result["heldout"]["equal_weights"]["hours_3h"]["score_by_variable"],
        sort_keys=True,
    ))
    print(f"{args.heldout_fold} crossarch-style 3h:", json.dumps(
        result["heldout"]["crossarch_style_weights"]["hours_3h"]["score_by_variable"],
        sort_keys=True,
    ))
    print(f"{args.heldout_fold} hard channel selection 3h:", json.dumps(
        result["heldout"]["hard_channel_selection"]["hours_3h"]["score_by_variable"],
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
