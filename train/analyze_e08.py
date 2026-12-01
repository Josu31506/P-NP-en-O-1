"""Private E08 candidate evaluation using F1/F2 selection and F3 diagnosis."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from train.analyze_temporal_blends import (
    ENSEMBLE, MULTISEED, OUT as PHASE_OUT, ROOT, SPATIO, TEMPORAL_WINDOWS,
    _base_prediction, _extra_seed_path, _m2m3_path, _read, _temporal_prediction,
)
from train.utils.data import climatology, hour_of_day, load_data, make_folds

OUT = Path(os.environ.get("TERRAIN_PHASE_OUTPUT", PHASE_OUT)).resolve()
MODELS = ("E05", "S06", "T01", "T06", "ST01", "ConvLSTM", "Conv3D", "H02", "H03", "L02")
VARS = ("RH", "T", "U", "V")
ALPHAS = (0.0, 0.001, 0.01, 0.05)
ADD_ALPHAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def _seed_mean(paths: list[Path]):
    bundles = [_read(path) for path in paths]
    first = bundles[0]
    for item in bundles[1:]:
        if not np.array_equal(item[1], first[1]) or not np.array_equal(item[2], first[2]):
            raise ValueError(f"seed alignment mismatch: {paths[0].name}")
    prediction = np.mean(np.stack([item[0] for item in bundles]).astype(np.float64), axis=0).astype(np.float32)
    return prediction, first[1], first[2]


def _candidate(name: str, fold: str, weights: np.ndarray):
    if name in {"E05", "S06"}:
        return _base_prediction(name, fold, weights)
    if name in {"T01", "ST01"}:
        return _temporal_prediction(name, fold)
    if name == "T06":
        if fold == "F3":
            root = OUT / "f3_candidates"
            paths = [root / f"T06_F3_seed{s}.npz" for s in (0, 1, 2)]
        else:
            paths = [ROOT / "train" / "outputs" / "phase_6_1" / f"T06_{fold}_seed{s}_predictions.npz"
                     for s in (0, 1, 2)]
        return _seed_mean(paths)
    if name in {"ConvLSTM", "Conv3D"}:
        if fold != "F3":
            path = ROOT / "train" / "outputs" / "phase_6_1" / "temporal_architectures" / f"{name}_{fold}_seed0.npz"
        else:
            path = OUT / "f3_candidates" / f"{name}_F3_seed0.npz"
        return _read(path)
    if name in {"H02", "H03", "L02"}:
        if fold == "F3":
            path = OUT / "f3_candidates" / f"{name}_F3_seed0.npz"
            if name == "H03" and not path.is_file():
                path = ROOT / "train" / "outputs" / "phase_6_1" / "terrain_heads" / "H03_F3_seed0.npz"
        elif name == "L02":
            path = ROOT / "train" / "outputs" / "phase_6_1" / "loss_ablation" / f"L02_{fold}_seed0.npz"
        else:
            path = ROOT / "train" / "outputs" / "phase_6_1" / "terrain_heads" / f"{name}_{fold}_seed0.npz"
        return _read(path)
    raise KeyError(name)


def _aligned_predictions(fold: str, weights: np.ndarray):
    predictions = []
    truth = times = None
    for name in MODELS:
        pred, y, t = _candidate(name, fold, weights)
        if truth is None:
            truth, times = y, t
        elif not np.array_equal(y, truth) or not np.array_equal(t, times):
            raise ValueError(f"candidate alignment mismatch: {name}/{fold}")
        predictions.append(pred)
    return predictions, truth, times


def _moments(predictions: list[np.ndarray], truth: np.ndarray, times: np.ndarray,
             clim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    use = np.isin(hour_of_day(times), list(range(0, 24, 3)))
    if not use.any():
        raise ValueError("fold has no official 3-hour evaluation timestamps")
    matrix = np.empty((4, len(predictions), len(predictions)), dtype=np.float64)
    clim_mse = np.empty(4, dtype=np.float64)
    for variable in range(4):
        errors = np.stack([p[use, ..., variable] - truth[use, ..., variable] for p in predictions])
        flat = errors.reshape(len(predictions), -1).astype(np.float64)
        matrix[variable] = flat @ flat.T / flat.shape[1]
        baseline_error = clim[hour_of_day(times[use]), ..., variable] - truth[use, ..., variable]
        clim_mse[variable] = float(np.mean(np.asarray(baseline_error, dtype=np.float64) ** 2))
    return matrix, clim_mse


def _score(weights: np.ndarray, moments: np.ndarray, clim_mse: np.ndarray) -> float:
    ratios = [np.sqrt(max(0.0, float(weights[v] @ moments[v] @ weights[v])) / clim_mse[v])
              for v in range(4)]
    return float(1.0 - np.mean(ratios))


def _fit(moments, clim_mse, alpha: float,
         anchor: np.ndarray, variables=range(4)) -> np.ndarray:
    fold_keys = list(moments) if isinstance(moments, dict) else [None]
    moment_for = (lambda fold: moments[fold]) if isinstance(moments, dict) else (lambda fold: moments)
    clim_for = (lambda fold: clim_mse[fold]) if isinstance(clim_mse, dict) else (lambda fold: clim_mse)
    n = moment_for(fold_keys[0])[-1].shape[-1] if isinstance(moments, dict) else moments.shape[-1]
    result = np.tile(anchor, (4, 1))
    for variable in variables:
        def objective(weights):
            value = -float(np.mean([
                np.sqrt(max(0.0, float(weights @ moment_for(fold)[variable] @ weights))
                        / clim_for(fold)[variable]) for fold in fold_keys
            ]))
            return value + alpha * float(np.sum((weights - anchor) ** 2))
        optimum = minimize(objective, anchor.copy(), method="SLSQP", bounds=[(0.0, 1.0)] * n,
                           constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},),
                           options={"ftol": 1e-12, "maxiter": 800})
        if not optimum.success:
            raise RuntimeError(f"E08 simplex optimization failed ({variable=} {alpha=}): {optimum.message}")
        result[variable] = np.clip(optimum.x, 0, 1) / np.clip(optimum.x, 0, 1).sum()
    return result


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _input_paths() -> list[Path]:
    paths = set()
    for fold in ("F1", "F2", "F3"):
        for model in ("M1", "M2", "M3", "M4"):
            paths.add(_m2m3_path(model, fold))
            paths.update(_extra_seed_path(model, fold, seed) for seed in (1, 2))
        for seed in (0, 1, 2):
            paths.add(TEMPORAL_WINDOWS / f"T01_{fold}_seed{seed}.npz")
            if seed == 0 and (SPATIO / f"ConvGRU_{fold}_seed0.npz").is_file():
                paths.add(SPATIO / f"ConvGRU_{fold}_seed0.npz")
            else:
                paths.add(SPATIO / f"ST01_{fold}_seed{seed}.npz")
            if fold == "F3":
                paths.add(OUT / "f3_candidates" / f"T06_F3_seed{seed}.npz")
            else:
                paths.add(ROOT / "train" / "outputs" / "phase_6_1" / f"T06_{fold}_seed{seed}_predictions.npz")
        for model in ("ConvLSTM", "Conv3D"):
            if fold == "F3":
                paths.add(OUT / "f3_candidates" / f"{model}_F3_seed0.npz")
            else:
                paths.add(ROOT / "train" / "outputs" / "phase_6_1" / "temporal_architectures" / f"{model}_{fold}_seed0.npz")
        for model in ("H02", "H03"):
            path = (OUT / "f3_candidates" / f"{model}_F3_seed0.npz") if fold == "F3" else (
                ROOT / "train" / "outputs" / "phase_6_1" / "terrain_heads" / f"{model}_{fold}_seed0.npz")
            if model == "H03" and fold == "F3" and not path.is_file():
                path = ROOT / "train" / "outputs" / "phase_6_1" / "terrain_heads" / "H03_F3_seed0.npz"
            paths.add(path)
        if fold == "F3":
            paths.add(OUT / "f3_candidates" / "L02_F3_seed0.npz")
        else:
            paths.add(ROOT / "train" / "outputs" / "phase_6_1" / "loss_ablation" / f"L02_{fold}_seed0.npz")
    return sorted(paths)


def _write_diagnostics(prediction: np.ndarray, truth: np.ndarray, times: np.ndarray,
                       clim: np.ndarray, fold: str) -> pd.DataFrame:
    rows = []
    hours = hour_of_day(times)
    dem_path = ROOT / "data" / "static.npz"
    with np.load(dem_path, allow_pickle=False) as z:
        dem = z["dem"].astype(np.float64)
    terrain_path = ROOT / "feature_engineering" / "outputs" / "terrain_features.npz"
    with np.load(terrain_path, allow_pickle=False) as z:
        names = z["feature_names"].astype(str).tolist()
        raw = z["features_raw"].astype(np.float64)
    slope_idx = next((i for i, n in enumerate(names) if n.lower().startswith("slope")), None)
    slope = raw[..., slope_idx] if slope_idx is not None else np.zeros_like(dem)
    masks = [("hour_utc", str(h), hours == h) for h in sorted(np.unique(hours))]
    for axis, values in (("elevation", dem), ("slope", slope)):
        quantiles = np.unique(np.quantile(values[np.isfinite(values)], [0, .25, .5, .75, 1]))
        if len(quantiles) > 1:
            ids = np.digitize(values, quantiles[1:-1], right=True)
            masks.extend((axis, str(i), ids == i) for i in np.unique(ids))
    wind = np.hypot(truth[..., 2], truth[..., 3])
    wind_limits = np.unique(np.quantile(wind, [.0, .25, .5, .75, 1]))
    if len(wind_limits) > 1:
        wind_ids = np.digitize(wind, wind_limits[1:-1], right=True)
        for i in np.unique(wind_ids):
            masks.append(("wind_speed", str(i), wind_ids == i))
    for variable, name in enumerate(VARS):
        err = prediction[..., variable] - truth[..., variable]
        norm = float(np.sqrt(np.mean((clim[hours, ..., variable] - truth[..., variable]) ** 2)))
        for axis, label, mask in masks:
            if axis == "hour_utc":
                selected = mask[:, None, None]
            elif axis in {"elevation", "slope"}:
                selected = mask[None, ...]
            else:
                selected = mask
            selected = np.broadcast_to(selected, err.shape)
            count = int(selected.sum())
            if not count:
                continue
            rmse = float(np.sqrt(np.mean(np.square(err[selected]))))
            bias = float(np.mean(err[selected]))
            rows.append({"fold": fold, "variable": name, "group": axis, "bin": label,
                         "count": count, "normalized_rmse": rmse / max(norm, 1e-12), "bias": bias})
    return pd.DataFrame(rows)


def run() -> dict:
    config = json.loads((ENSEMBLE / "frozen_ensemble_configs.json").read_text(encoding="utf-8"))
    e05_weights = np.asarray(config["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"], dtype=np.float64)
    train, _ = load_data()
    splits = dict(make_folds(train, ["F1", "F2", "F3"]))
    moments, clim_mse, fold_context = {}, {}, {}
    for fold, split in splits.items():
        clim = climatology(split.Y_train, split.times_train)
        predictions, truth, times = _aligned_predictions(fold, e05_weights)
        moments[fold], clim_mse[fold] = _moments(predictions, truth, times, clim)
        fold_context[fold] = (truth, times, clim)
        del predictions

    records = []
    e05_anchor = np.zeros(len(MODELS)); e05_anchor[MODELS.index("E05")] = 1.0
    uniform = np.full(len(MODELS), 1.0 / len(MODELS))
    # E08-A/B: incremental additions on frozen E05 and corrected S06 baselines.
    for base_name in ("E05", "S06"):
        b = MODELS.index(base_name)
        for candidate in MODELS:
            if candidate == base_name:
                continue
            j = MODELS.index(candidate)
            scores_by_alpha = {}
            for alpha in ADD_ALPHAS:
                w = np.zeros(len(MODELS)); w[b] = 1.0-alpha; w[j] = alpha
                score_fit = np.mean([_score(np.tile(w, (4, 1)), moments[f], clim_mse[f]) for f in ("F1", "F2")])
                scores_by_alpha[alpha] = score_fit
                f3 = _score(np.tile(w, (4, 1)), moments["F3"], clim_mse["F3"])
                records.append({"strategy": f"incremental_{base_name}", "candidate": candidate,
                                "alpha": alpha, "fold": "F1_F2_mean", "score": score_fit})
                records.append({"strategy": f"incremental_{base_name}", "candidate": candidate,
                                "alpha": alpha, "fold": "F3_diagnostic", "score": f3})
            frozen_alpha = max(ADD_ALPHAS, key=scores_by_alpha.get)
            frozen_w = np.zeros(len(MODELS)); frozen_w[b] = 1.0-frozen_alpha; frozen_w[j] = frozen_alpha
            records.append({"strategy": f"incremental_{base_name}", "candidate": candidate,
                            "alpha": frozen_alpha, "fold": "F3_frozen_from_F1_F2",
                            "score": _score(np.tile(frozen_w, (4, 1)), moments["F3"], clim_mse["F3"])})

    # E08-C: greedy forward selection with the exact second-moment objective.
    selected = [MODELS.index("E05")]
    remaining = [i for i in range(len(MODELS)) if i not in selected]
    greedy_rows = []
    for step in range(1, len(MODELS)):
        trials = []
        for index in remaining:
            subset = selected + [index]
            fitted_scores = []
            for fold in ("F1", "F2"):
                sub_m = moments[fold][:, subset][:, :, subset]
                anchor = np.zeros(len(subset)); anchor[0] = 1.0
                weights = _fit(sub_m, clim_mse[fold], .01, anchor)
                fitted_scores.append(_score(weights, sub_m, clim_mse[fold]))
            trials.append((float(np.mean(fitted_scores)), index))
        gain, chosen = max(trials)
        selected.append(chosen); remaining.remove(chosen)
        greedy_rows.append({"step": step, "added": MODELS[chosen], "members": [MODELS[i] for i in selected],
                            "fit_f1_f2": gain})
        if step >= 4:
            break
    greedy_anchor = np.eye(1, len(selected), 0).ravel()
    greedy_weights = _fit(
        {fold: moments[fold][:, selected][:, :, selected] for fold in ("F1", "F2")},
        {fold: clim_mse[fold] for fold in ("F1", "F2")}, .01, greedy_anchor,
    )
    greedy_fit_score = float(np.mean([
        _score(greedy_weights, moments[fold][:, selected][:, :, selected], clim_mse[fold])
        for fold in ("F1", "F2")
    ]))
    greedy_f3_score = _score(greedy_weights, moments["F3"][:, selected][:, :, selected], clim_mse["F3"])
    records.extend([
        {"strategy": "E08_C_greedy", "candidate": "+".join(MODELS[i] for i in selected),
         "alpha": .01, "fold": "F1_F2_fit", "score": greedy_fit_score},
        {"strategy": "E08_C_greedy", "candidate": "+".join(MODELS[i] for i in selected),
         "alpha": .01, "fold": "F3_diagnostic", "score": greedy_f3_score},
    ])

    # E08-D: per-variable simplex fit, exact score objective, anchored to E05 or uniform.
    fitted_sets = {}
    for anchor_name, anchor_full in (("E05", e05_anchor), ("uniform", uniform)):
        for alpha in ALPHAS:
            for source, target in (("F1_F2", "F3"), ("F1", "F2"), ("F2", "F1")):
                fit_folds = ("F1", "F2") if source == "F1_F2" else (source,)
                fit_matrix = {f: moments[f] for f in fit_folds}
                fit_clim = {f: clim_mse[f] for f in fit_folds}
                weights = _fit(fit_matrix, fit_clim, alpha, anchor_full)
                key = f"{anchor_name}_alpha_{alpha:g}_{source}"
                fitted_sets[key] = weights
                eval_fold = target if source != "F1_F2" else "F3"
                score = _score(weights, moments[eval_fold], clim_mse[eval_fold])
                records.append({"strategy": "simplex_e08_d", "candidate": key, "alpha": alpha,
                                "fold": eval_fold, "score": score})
                if source == "F1_F2":
                    fit_score = float(np.mean([_score(weights, moments[f], clim_mse[f]) for f in ("F1", "F2")]))
                    records.append({"strategy": "simplex_e08_d", "candidate": key, "alpha": alpha,
                                    "fold": "F1_F2_fit", "score": fit_score})

    # E08-E: reduced, stability-oriented deployment candidate from transfer-fitted support.
    anchor_full = e05_anchor
    transfer_full = [
        _fit(moments[source], clim_mse[source], .01, anchor_full)
        for source in ("F1", "F2")
    ]
    stable_support = np.minimum(np.mean(transfer_full[0], axis=0),
                                np.mean(transfer_full[1], axis=0))
    stable_order = np.argsort(-stable_support)
    reduced = [MODELS.index("E05")] + [int(i) for i in stable_order if MODELS[int(i)] != "E05"][:3]
    reduced_scores = {}
    reduced_transfer_weights = {}
    for source, target in (("F1", "F2"), ("F2", "F1")):
        sub_m = moments[source][:, reduced][:, :, reduced]
        anchor = np.zeros(len(reduced)); anchor[0] = 1.0
        fitted = _fit(sub_m, clim_mse[source], .01, anchor)
        reduced_transfer_weights[f"{source}_to_{target}"] = fitted
        reduced_scores[target] = _score(fitted, moments[target][:, reduced][:, :, reduced], clim_mse[target])
    reduced_weights = _fit(
        {fold: moments[fold][:, reduced][:, :, reduced] for fold in ("F1", "F2")},
        {fold: clim_mse[fold] for fold in ("F1", "F2")},
        .01, np.eye(1, len(reduced), 0).ravel(),
    )
    sub3 = moments["F3"][:, reduced][:, :, reduced]
    reduced_f3 = _score(reduced_weights, sub3, clim_mse["F3"])
    records.append({"strategy": "E08_E_reduced", "candidate": "+".join(MODELS[i] for i in reduced),
                    "alpha": .01, "fold": "F3_diagnostic", "score": reduced_f3})

    OUT.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(records)
    result_frame.to_csv(OUT / "e08_candidate_results_private.csv", index=False)
    (OUT / "e08_greedy_path_private.json").write_text(json.dumps(greedy_rows, indent=2) + "\n", encoding="utf-8")
    (OUT / "e08_weights_private.json").write_text(json.dumps({
        "e08_c": {"members": [MODELS[i] for i in selected],
                  "alpha": .01, "weights_fit_F1_F2": greedy_weights.tolist(),
                  "fit_f1_f2_score": greedy_fit_score,
                  "f3_diagnostic_score": greedy_f3_score},
        "e08_d": {key: value.tolist() for key, value in fitted_sets.items()},
        "e08_e": {"members": [MODELS[i] for i in reduced],
                  "weights_fit_F1_F2": reduced_weights.tolist(),
                  "weights_transfer": {key: value.tolist() for key, value in reduced_transfer_weights.items()},
                  "transfer_scores": reduced_scores, "f3_diagnostic_score": reduced_f3},
    }, indent=2) + "\n", encoding="utf-8")

    # Per-variable, hour, terrain and wind-speed diagnostics for the reduced model.
    predictions3, truth3, times3 = _aligned_predictions("F3", e05_weights)
    final_prediction = np.einsum("vm,mtyxv->tyxv", reduced_weights,
                                 np.stack([predictions3[i] for i in reduced]).astype(np.float64)).astype(np.float32)
    diag = _write_diagnostics(final_prediction, truth3, times3, fold_context["F3"][2], "F3")
    diag.to_csv(OUT / "e08_diagnostics_private.csv", index=False)

    code_files = [ROOT / p for p in ("train/analyze_e08.py", "train/analyze_temporal_blends.py",
                                    "train/analyze_temporal_e07.py", "train/run_advanced_hpo.py",
                                    "train/models/temporal_cnn.py", "train/models/cnn_terrain.py",
                                    "train/models/temporal_architectures.py", "train/utils/data.py",
                                    "train/utils/metrics.py")]
    manifest = {"schema_version": 1, "selection_folds": ["F1", "F2"], "diagnostic_fold": "F3",
                "members": list(MODELS), "weight_regularizers": list(ALPHAS),
                "metric": "exact second-moment score: 1 - mean variable normalized RMSE",
                "E05_config_sha256": _hash_file(ENSEMBLE / "frozen_ensemble_configs.json"),
                "code_sha256": {str(p.relative_to(ROOT)): _hash_file(p) for p in code_files},
                "source_dataset_sha256": _hash_file(ROOT / "data" / "static.npz"),
                "terrain_feature_artifact_sha256": _hash_file(ROOT / "feature_engineering" / "outputs" / "terrain_features.npz"),
                "prediction_artifact_sha256": {str(p.relative_to(ROOT)): _hash_file(p) for p in _input_paths()}}
    reference_path = ROOT / "train" / "outputs" / "terrain_ensemble" / "f3_diagnostic_ensemble_predictions.npz"
    with np.load(reference_path, allow_pickle=False) as reference:
        reference_prediction = reference["E05_all_per_variable_simplex"]
        reference_truth = reference["truth"]
        reference_times = reference["times"].astype(str)
    reproduced, reproduced_truth, reproduced_times = _base_prediction("E05", "F3", e05_weights)
    manifest["E05_F3_reproducibility"] = {
        "reference_artifact_sha256": _hash_file(reference_path),
        "exact_tensor_equality": bool(np.array_equal(reproduced, reference_prediction)),
        "max_abs_difference": float(np.max(np.abs(reproduced.astype(np.float64)-reference_prediction.astype(np.float64)))),
        "truth_exact": bool(np.array_equal(reproduced_truth, reference_truth)),
        "timestamps_exact": bool(np.array_equal(reproduced_times, reference_times)),
    }
    first_s06, y0, t0 = _base_prediction("S06", "F3", e05_weights)
    second_s06, y1, t1 = _base_prediction("S06", "F3", e05_weights)
    manifest["S06_F3_reproducibility"] = {
        "deterministic_rebuild": bool(np.array_equal(first_s06, second_s06)),
        "max_abs_difference": float(np.max(np.abs(first_s06.astype(np.float64)-second_s06.astype(np.float64)))),
        "truth_exact": bool(np.array_equal(y0, y1)),
        "timestamps_exact": bool(np.array_equal(t0, t1)),
        "uses_seeds_0_1_2_for_each_member": True,
    }
    try:
        manifest["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                                capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        manifest["git_commit"] = None
    (OUT / "e08_manifest_private.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"candidate_rows": len(result_frame), "diagnostic_rows": len(diag),
            "reduced_members": [MODELS[i] for i in reduced], "output_dir": str(OUT)}


if __name__ == "__main__":
    result = run()
    print(f"Wrote private E08 analysis ({result['candidate_rows']} candidate rows; {len(result['reduced_members'])} reduced members)")
