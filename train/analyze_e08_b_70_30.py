"""Recover the frozen E08-B 70/30 results from already saved predictions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.analyze_e08 import _moments, _score
from train.analyze_temporal_blends import ENSEMBLE, ROOT, _base_prediction, _temporal_prediction
from train.bootstrap_temporal_blends import (
    BLOCK_DAYS, REPLICATES, RNG_SEED, _daily_squared_errors, _moving_block_sample,
)
from train.utils.data import climatology, load_data, make_folds
from train.utils.metrics import evaluate

OUT = ROOT / "train" / "outputs" / "phase_6_3"
ALPHA = 0.30
VARIABLES = ("RH", "T", "U", "V")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run() -> dict:
    config_path = ENSEMBLE / "frozen_ensemble_configs.json"
    configs = json.loads(config_path.read_text(encoding="utf-8"))
    internal_weights = np.asarray(
        configs["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"], dtype=np.float64
    )
    train, _ = load_data()
    splits = dict(make_folds(train, ["F1", "F2", "F3"]))
    fixed = {}
    for fold in ("F1", "F2", "F3"):
        base, truth, times = _base_prediction("S06", fold, internal_weights)
        temporal, temporal_truth, temporal_times = _temporal_prediction("ST01", fold)
        if not np.array_equal(truth, temporal_truth) or not np.array_equal(times, temporal_times):
            raise ValueError(f"S06/ST01 truth/timestamps mismatch in {fold}")
        prediction = ((1.0 - ALPHA) * base + ALPHA * temporal).astype(np.float32)
        clim = climatology(splits[fold].Y_train, splits[fold].times_train)
        moments, clim_mse = _moments([prediction], truth, times, clim)
        exact_score = _score(np.ones((4, 1), dtype=np.float64), moments, clim_mse)
        metrics = evaluate(prediction, truth, times, clim, hours=range(0, 24, 3))
        fixed[fold] = {"score_3h": float(exact_score),
                       "evaluate_float32_score_3h": float(metrics["score"]),
                       "rmse_3h": {k: float(v) for k, v in metrics["rmse"].items()},
                       "prediction": prediction, "truth": truth, "times": times}

    old_grid = pd.read_csv(ROOT / "train" / "outputs" / "phase_6_2" / "temporal_blend_grid.csv")
    transfer_rows = []
    for source, target in (("F1", "F2"), ("F2", "F1")):
        row = old_grid[(old_grid.base == "S06") & (old_grid.temporal == "ST01")
                       & (old_grid.direction == "temporal_transfer") & (old_grid.fold == target)
                       & (old_grid.selection == f"transfer_{source}_to_{target}")]
        if len(row) != 1:
            raise ValueError(f"saved transfer result missing for {source}->{target}")
        transfer_rows.append({"fit_fold": source, "eval_fold": target,
                              "grid_alpha": float(row.iloc[0].alpha),
                              "grid_score_3h": float(row.iloc[0].score_3h),
                              "fixed_alpha_0_30_score_3h": fixed[target]["score_3h"]})

    e05, e05_truth, e05_times = _base_prediction("E05", "F3", internal_weights)
    if not np.array_equal(e05_truth, fixed["F3"]["truth"]) or not np.array_equal(e05_times, fixed["F3"]["times"]):
        raise ValueError("E05 reference and E08-B F3 alignment mismatch")
    f3_split = splits["F3"]
    clim = climatology(f3_split.Y_train, f3_split.times_train)
    ref_days, ref_daily, clim_daily = _daily_squared_errors(e05, e05_truth, clim, e05_times)
    candidate_days, candidate_daily, candidate_clim = _daily_squared_errors(
        fixed["F3"]["prediction"], fixed["F3"]["truth"], clim, fixed["F3"]["times"]
    )
    if not np.array_equal(ref_days, candidate_days) or not np.array_equal(clim_daily, candidate_clim):
        raise ValueError("bootstrap day blocks or climatology differ")
    reference_moments, reference_clim_mse = _moments([e05], e05_truth, e05_times, clim)
    reference_exact_score = _score(np.ones((4, 1), dtype=np.float64), reference_moments, reference_clim_mse)
    bootstrap = []
    rng = np.random.default_rng(RNG_SEED)
    for block in BLOCK_DAYS:
        differences = np.empty(REPLICATES, dtype=np.float64)
        for replicate in range(REPLICATES):
            sample = _moving_block_sample(ref_days, block, rng)
            clim_rmse = np.sqrt(clim_daily[sample].sum(axis=0))
            candidate_rmse = np.sqrt(candidate_daily[sample].sum(axis=0))
            reference_rmse = np.sqrt(ref_daily[sample].sum(axis=0))
            differences[replicate] = np.mean((reference_rmse - candidate_rmse) / clim_rmse)
        observed = fixed["F3"]["score_3h"] - reference_exact_score
        bootstrap.append({"block_days": int(block), "replicates": REPLICATES, "seed": RNG_SEED,
                          "observed_delta_vs_E05": float(observed),
                          "ci95_low": float(np.quantile(differences, .025)),
                          "ci95_high": float(np.quantile(differences, .975)),
                          "fold_role": "F3 diagnostic only; previously inspected"})

    result = {
        "candidate": "E08-B",
        "base": "S06",
        "temporal": "ST01",
        "outer_weights": {"S06": 0.70, "ST01": 0.30},
        "inner_s06_weights_file": str(config_path.relative_to(ROOT)),
        "inner_s06_weights_sha256": _sha256(config_path),
        "seed_map": {"M1": [0, 1, 2], "M2": [0, 1, 2], "M3": [0, 1, 2], "M4": [0, 1, 2],
                     "ST01": [0, 1, 2]},
        "fold_scores": {fold: {"score_3h": fixed[fold]["score_3h"], "rmse_3h": fixed[fold]["rmse_3h"]}
                        for fold in ("F1", "F2", "F3")},
        "float32_evaluate_scores": {fold: fixed[fold]["evaluate_float32_score_3h"]
                                     for fold in ("F1", "F2", "F3")},
        "f1_f2_mean": float(np.mean([fixed["F1"]["score_3h"], fixed["F2"]["score_3h"]])),
        "transfer_grid_results_alpha_0_05_to_0_25": transfer_rows,
        "bootstrap_f3_alpha_0_30": bootstrap,
        "limit": "alpha 0.30 was the upper endpoint of the E08 incremental grid; no larger alpha was tested.",
        "kaggle_score": None,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e08_b_70_30_private.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = [
        "# E08-B 70/30 — informe local privado", "",
        "Selección fija: 70% S06 + 30% ST01. No se ajustó alpha con F3 ni con Kaggle.",
        "Score reportado usa el segundo-momento float64 del análisis E08. La métrica evaluate (reducción float32) se conserva en el JSON para comparación; su diferencia aquí es numérica, no de predicciones.", "",
        "| Fold | Score 3h |", "|---|---:|",
        *[f"| {fold} | {fixed[fold]['score_3h']:.6f} |" for fold in ("F1", "F2", "F3")],
        f"| Media F1/F2 | {result['f1_f2_mean']:.6f} |", "",
        "## Transferencias guardadas (rejilla previa 0.05–0.25)", "",
        "| Ajuste | Evaluación | Alpha rejilla | Score rejilla | Score con alpha 0.30 |",
        "|---|---|---:|---:|---:|",
        *[f"| {r['fit_fold']} | {r['eval_fold']} | {r['grid_alpha']:.2f} | {r['grid_score_3h']:.6f} | "
          f"{r['fixed_alpha_0_30_score_3h']:.6f} |"
          for r in transfer_rows], "",
        "## Bootstrap F3 para alpha 0.30", "",
        "| Bloque días | Réplicas | Delta vs E05 | IC 95% |", "|---:|---:|---:|---:|",
        *[f"| {r['block_days']} | {r['replicates']} | {r['observed_delta_vs_E05']:.6f} | "
          f"[{r['ci95_low']:.6f}, {r['ci95_high']:.6f}] |" for r in bootstrap], "",
        "F3 está previamente inspeccionado y es únicamente diagnóstico. El alpha 0.30 es el máximo de la rejilla evaluada.",
        "El score de Kaggle todavía no está disponible.", "",
    ]
    (OUT / "e08_b_70_30_private.md").write_text("\n".join(report), encoding="utf-8")
    print("Wrote private E08-B analysis: F1/F2/F3 scores, transfer, paired bootstrap")
    return result


if __name__ == "__main__":
    run()
