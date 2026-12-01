"""Offline, private validation of temporal blends with frozen ensembles."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("TERRAIN_PHASE_OUTPUT", ROOT / "train" / "outputs" / "phase_6_1"))
ENSEMBLE = ROOT / "train" / "outputs" / "terrain_ensemble"
MULTISEED = ROOT / "train" / "outputs" / "multiseed_ensemble" / "predictions"
SPATIO = ROOT / "train" / "outputs" / "spatiotemporal" / "predictions"
TEMPORAL_WINDOWS = ROOT / "train" / "outputs" / "temporal_windows" / "predictions"
ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25)
MODEL_IDS = ("M1", "M2", "M3", "M4")
BASE_VARIANTS = ("E05", "S05", "S06")
TEMPORAL_VARIANTS = ("T01", "ST01")


def _m2m3_path(model_id: str, fold: str) -> Path:
    if fold in {"F1", "F2"}:
        names = {
            "M1": f"M1_geometry_40_{fold}_seed0_predictions.npz",
            "M2": f"M2_optuna_trial26_{fold}_seed0_predictions.npz",
            "M3": f"M3_resnet_hpo_trial11_{fold}_seed0_predictions.npz",
            "M4": f"M4_transformer_hpo_trial17_{fold}_seed0_predictions.npz",
        }
        roots = [ROOT / "train" / "outputs" / "advanced_terrain_comparison",
                 ENSEMBLE / "model_predictions"]
    else:
        names = {
            "M1": f"M1_geometry40_{fold}_seed0_predictions.npz",
            "M2": f"M2_geometry_hpo26_{fold}_seed0_predictions.npz",
            "M3": f"pred_trial11_{fold}_seed0.npz",
            "M4": f"pred_trial17_{fold}_seed0.npz",
        }
        roots = [ENSEMBLE / "model_predictions",
                 ROOT / "train" / "outputs" / "advanced_terrain_hpo" / "resnet",
                 ROOT / "train" / "outputs" / "advanced_terrain_hpo" / "transformer"]
    for root in roots:
        path = root / names[model_id]
        if path.is_file():
            return path
    raise FileNotFoundError(f"compatible seed-0 prediction missing for {model_id}/{fold}")


def _extra_seed_path(model_id: str, fold: str, seed: int) -> Path:
    """Resolve seed extensions, including archived HPO F3 finalists for M3/M4."""
    standard = MULTISEED / f"{model_id}_{fold}_seed{seed}_predictions.npz"
    if standard.is_file():
        return standard
    if fold == "F3" and model_id in {"M3", "M4"}:
        architecture = "resnet" if model_id == "M3" else "transformer"
        trial = 11 if model_id == "M3" else 17
        path = ROOT / "train" / "outputs" / "advanced_terrain_hpo" / architecture / f"pred_trial{trial}_F3_seed{seed}.npz"
        if path.is_file():
            return path
    raise FileNotFoundError(f"seed-{seed} prediction missing for {model_id}/{fold}")


def _read(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        prediction = archive["prediction"].astype(np.float32, copy=True)
        truth = archive["truth"].astype(np.float32, copy=True)
        times = archive["times"].astype(str)
    if prediction.shape != truth.shape or prediction.ndim != 4 or prediction.shape[-1] != 4:
        raise ValueError(f"invalid prediction artifact shape: {path}")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError(f"non-finite prediction artifact: {path}")
    return prediction, truth, times


def _mean_seed0_plus_extra(model_id: str, fold: str, seeds: tuple[int, ...]):
    paths = [_m2m3_path(model_id, fold)] + [_extra_seed_path(model_id, fold, s) for s in seeds]
    bundles = [_read(path) for path in paths]
    first = bundles[0]
    for bundle in bundles[1:]:
        if not np.array_equal(bundle[1], first[1]) or not np.array_equal(bundle[2], first[2]):
            raise ValueError(f"seed truth/timestamp mismatch: {model_id}/{fold}")
    return np.mean(np.stack([b[0] for b in bundles]).astype(np.float64), axis=0).astype(np.float32), first[1], first[2]


def _base_prediction(variant: str, fold: str, frozen_weights: np.ndarray):
    seed_map = {
        "E05": {"M1": (), "M2": (), "M3": (), "M4": ()},
        "S05": {"M1": (1, 2), "M2": (1, 2), "M3": (), "M4": ()},
        "S06": {model: (1, 2) for model in MODEL_IDS},
    }[variant]
    members = []
    reference = None
    for model in MODEL_IDS:
        pred, truth, times = _mean_seed0_plus_extra(model, fold, seed_map[model])
        if reference is None:
            reference = (truth, times)
        elif not np.array_equal(truth, reference[0]) or not np.array_equal(times, reference[1]):
            raise ValueError(f"model fold alignment mismatch: {variant}/{model}/{fold}")
        members.append(pred)
    result = np.empty_like(members[0], dtype=np.float64)
    for variable in range(4):
        result[..., variable] = np.einsum("m,mtyx->tyx", frozen_weights[variable],
                                          np.stack([p[..., variable] for p in members]))
    return result.astype(np.float32), reference[0], reference[1]


def _temporal_prediction(model_id: str, fold: str):
    if model_id == "T01":
        seeds = (0, 1, 2)
    else:
        # The archived ConvGRU seed-0 file predates the ST01 naming convention.
        seeds = (0, 1, 2)
    predictions = []
    reference = None
    for seed in seeds:
        if model_id == "ST01" and seed == 0:
            path = SPATIO / f"ConvGRU_{fold}_seed0.npz"
            if not path.is_file():
                path = SPATIO / f"ST01_{fold}_seed0.npz"
        elif model_id == "T01":
            path = TEMPORAL_WINDOWS / f"T01_{fold}_seed{seed}.npz"
        else:
            path = SPATIO / f"{model_id}_{fold}_seed{seed}.npz"
        bundle = _read(path)
        if reference is None:
            reference = bundle[1:]
        elif not np.array_equal(bundle[1], reference[0]) or not np.array_equal(bundle[2], reference[1]):
            raise ValueError(f"temporal seed alignment mismatch: {model_id}/{fold}")
        predictions.append(bundle[0])
    return np.mean(np.stack(predictions).astype(np.float64), axis=0).astype(np.float32), *reference


def _score(prediction: np.ndarray, truth: np.ndarray, times: np.ndarray, fold_split) -> dict:
    clim = climatology(fold_split.Y_train, fold_split.times_train)
    return evaluate(prediction, truth, times, clim, hours=range(0, 24, 3))


def run() -> pd.DataFrame:
    configs = json.loads((ENSEMBLE / "frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    frozen_weights = np.asarray(configs["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"], dtype=np.float64)
    if frozen_weights.shape != (4, 4) or not np.isfinite(frozen_weights).all():
        raise ValueError("frozen E05 coefficient matrix must be finite and 4 by 4")
    train, _ = load_data()
    fold_splits = {fold: split for fold, split in make_folds(train, ["F1", "F2", "F3"])}
    rows = []
    for base in BASE_VARIANTS:
        for temporal in TEMPORAL_VARIANTS:
            for direction in ("temporal_transfer", "ensemble_transfer"):
                fold_score_by_alpha = {fold: {} for fold in ("F1", "F2")}
                variable_fold_score_by_alpha = {fold: {v: {} for v in range(4)} for fold in ("F1", "F2")}
                for fold in ("F1", "F2"):
                    bp, truth, times = _base_prediction(base, fold, frozen_weights)
                    tp, tt, ttime = _temporal_prediction(temporal, fold)
                    if not np.array_equal(truth, tt) or not np.array_equal(times, ttime):
                        raise ValueError(f"base/temporal alignment mismatch: {base}/{temporal}/{fold}")
                    for alpha in ALPHAS:
                        pred = ((1-alpha)*bp + alpha*tp if direction == "temporal_transfer"
                                else (1-alpha)*tp + alpha*bp)
                        metrics = _score(pred, truth, times, fold_splits[fold])
                        fold_score_by_alpha[fold][alpha] = float(metrics["score"])
                        for variable, key in enumerate(("RH", "T", "U", "V")):
                            variable_fold_score_by_alpha[fold][variable][alpha] = float(metrics["rmse"][key])
                    del bp, tp, pred, truth, times
                score_by_alpha = {alpha: float(np.mean([fold_score_by_alpha[f][alpha] for f in ("F1", "F2")]))
                                  for alpha in ALPHAS}
                variable_score_by_alpha = {
                    variable: {alpha: float(np.mean([variable_fold_score_by_alpha[f][variable][alpha]
                                                     for f in ("F1", "F2")])) for alpha in ALPHAS}
                    for variable in range(4)
                }
                for fold in ("F1", "F2"):
                    for alpha in ALPHAS:
                        rows.append({"base": base, "temporal": temporal, "direction": direction,
                                     "alpha": alpha, "fold": fold, "selection": "grid_candidate",
                                     "score_3h": fold_score_by_alpha[fold][alpha]})
                for source_fold, target_fold in (("F1", "F2"), ("F2", "F1")):
                    transfer_alpha = max(ALPHAS, key=fold_score_by_alpha[source_fold].get)
                    bp, truth, times = _base_prediction(base, target_fold, frozen_weights)
                    tp, tt, ttime = _temporal_prediction(temporal, target_fold)
                    if not np.array_equal(truth, tt) or not np.array_equal(times, ttime):
                        raise ValueError(f"base/temporal alignment mismatch: {base}/{temporal}/{target_fold}")
                    transfer_pred = ((1-transfer_alpha)*bp + transfer_alpha*tp if direction == "temporal_transfer"
                                     else (1-transfer_alpha)*tp + transfer_alpha*bp)
                    transfer_metrics = _score(transfer_pred, truth, times, fold_splits[target_fold])
                    rows.append({"base": base, "temporal": temporal, "direction": direction,
                                 "alpha": transfer_alpha, "fold": target_fold,
                                 "selection": f"transfer_{source_fold}_to_{target_fold}",
                                 "score_3h": float(transfer_metrics["score"])})
                    variable_transfer = [max(ALPHAS, key=variable_fold_score_by_alpha[source_fold][v].get)
                                         for v in range(4)]
                    alpha_vec = np.asarray(variable_transfer)[None, None, None, :]
                    variable_pred = ((1-alpha_vec)*bp + alpha_vec*tp if direction == "temporal_transfer"
                                     else (1-alpha_vec)*tp + alpha_vec*bp)
                    variable_metrics = _score(variable_pred, truth, times, fold_splits[target_fold])
                    rows.append({"base": base, "temporal": temporal, "direction": direction,
                                 "alpha": json.dumps(variable_transfer), "fold": target_fold,
                                 "selection": f"per_variable_transfer_{source_fold}_to_{target_fold}",
                                 "score_3h": float(variable_metrics["score"])})
                    del bp, tp, pred, variable_pred, truth, times
                best_alpha = max(ALPHAS, key=score_by_alpha.get)
                variable_alpha = [max(ALPHAS, key=variable_score_by_alpha[v].get) for v in range(4)]
                bp, truth, times = _base_prediction(base, "F3", frozen_weights)
                tp, tt, ttime = _temporal_prediction(temporal, "F3")
                if not np.array_equal(truth, tt) or not np.array_equal(times, ttime):
                    raise ValueError(f"base/temporal alignment mismatch: {base}/{temporal}/F3")
                pred = ((1-best_alpha)*bp + best_alpha*tp if direction == "temporal_transfer"
                        else (1-best_alpha)*tp + best_alpha*bp)
                metrics = _score(pred, truth, times, fold_splits["F3"])
                rows.append({"base": base, "temporal": temporal, "direction": direction,
                             "alpha": best_alpha, "fold": "F3", "selection": "frozen_F1_F2_choice_diagnostic_F3",
                             "score_3h": float(metrics["score"])})
                if direction == "temporal_transfer":
                    pred = bp * (1-np.asarray(variable_alpha))[None, None, None, :] + tp * np.asarray(variable_alpha)[None, None, None, :]
                else:
                    pred = tp * (1-np.asarray(variable_alpha))[None, None, None, :] + bp * np.asarray(variable_alpha)[None, None, None, :]
                metrics = _score(pred, truth, times, fold_splits["F3"])
                rows.append({"base": base, "temporal": temporal, "direction": direction,
                             "alpha": json.dumps(variable_alpha), "fold": "F3", "selection": "per_variable_F1_F2_choice_diagnostic_F3",
                             "score_3h": float(metrics["score"])})
                del bp, tp, pred, truth, times
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "temporal_blend_grid.csv", index=False)
    (OUT / "temporal_blend_manifest.json").write_text(json.dumps({
        "base_strategies": list(BASE_VARIANTS), "temporal_models": list(TEMPORAL_VARIANTS),
        "alpha_grid": list(ALPHAS), "directions": ["temporal_transfer", "ensemble_transfer"],
        "weights_source": "private frozen E05 configuration (not exported)",
        "f3_role": "diagnostic only; alpha frozen using F1/F2",
        "uses_cell_independence": False,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    frame = run()
    print(f"Wrote private temporal blend analysis with {len(frame)} rows")
