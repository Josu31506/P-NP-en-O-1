"""Economical, non-promotional audit of the existing H03/ST01 fold artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train.experiments.final_hybrid.metrics import evaluate_pooled
from train.experiments.final_hybrid.validation import paired_block_bootstrap
from train.utils.data import climatology, hour_of_day


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key].copy() for key in archive.files}
    required = {"prediction", "truth", "times"}
    if not required <= result.keys():
        raise ValueError(f"{path}: faltan claves {sorted(required-result.keys())}")
    if result["prediction"].shape != result["truth"].shape:
        raise ValueError(f"{path}: predicción y verdad con dimensiones distintas")
    return result


def _fold_climatology(data_dir: Path, times: np.ndarray, fold_start: str) -> np.ndarray:
    with np.load(data_dir / "train.npz", allow_pickle=False) as archive:
        source_times = archive["times"].astype(str)
        source_y = np.asarray(archive["Y"], dtype=np.float32)
    eligible = source_times < fold_start
    if not eligible.any():
        raise ValueError(f"sin etiquetas previas a {fold_start} para climatología")
    clim = climatology(source_y[eligible], source_times[eligible])
    return clim[hour_of_day(times)]


def run(outputs: Path, data_dir: Path, destination: Path, replicates: int = 500) -> dict[str, object]:
    h03_dir = outputs / "phase_8" / "h03_predictions"
    st_dir = outputs / "spatiotemporal" / "predictions"
    all_results: dict[str, object] = {
        "purpose": "validation-tooling pilot only; no candidate promotion",
        "fifteen_oof_available": False,
        "training_cutoff_verified": False,
        "historical_periods_potentially_exposed": True,
        "folds": {},
    }
    aligned_blocks: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {"ST01_seed1": [], "ST01_seed2": []}
    arrays_for_bootstrap: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {"ST01_seed1": [], "ST01_seed2": []}

    for fold, fold_start in (("F1", "2024040100"), ("F2", "2024050100")):
        base = _load(h03_dir / f"H03_{fold}_seed012_mean.npz")
        if not (np.all(base["times"][:-1] < base["times"][1:]) and np.isfinite(base["prediction"]).all()):
            raise ValueError(f"H03 {fold}: timestamps inválidos o predicciones no finitas")
        climate = _fold_climatology(data_dir, base["times"], fold_start)
        fold_result: dict[str, object] = {
            "H03_mean012": evaluate_pooled([(base["prediction"], base["truth"], climate, base["times"])]),
            "ST01": {},
        }
        for seed in (1, 2):
            candidate = _load(st_dir / f"ST01_{fold}_seed{seed}.npz")
            if not np.array_equal(base["times"], candidate["times"]):
                raise ValueError(f"ST01 seed{seed} {fold}: timestamps no coinciden con H03")
            if not np.array_equal(base["truth"], candidate["truth"]):
                raise ValueError(f"ST01 seed{seed} {fold}: verdad no coincide con H03")
            prediction = candidate["prediction"]
            fold_result["ST01"][f"seed{seed}"] = evaluate_pooled([(prediction, base["truth"], climate, base["times"])])
            aligned_blocks[f"ST01_seed{seed}"].append((prediction, base["truth"], climate, base["times"]))
            arrays_for_bootstrap[f"ST01_seed{seed}"].append((base["prediction"], prediction, base["truth"], base["times"]))
        all_results["folds"][fold] = fold_result

    for seed in (1, 2):
        key = f"ST01_seed{seed}"
        blocks = aligned_blocks[key]
        predictions = np.concatenate([x[0] for x in blocks])
        truth = np.concatenate([x[1] for x in blocks])
        climates = np.concatenate([x[2] for x in blocks])
        times = np.concatenate([x[3] for x in blocks])
        h03_predictions = np.concatenate([arrays_for_bootstrap[key][i][0] for i in range(2)])
        result = evaluate_pooled([(predictions, truth, climates, times)])
        normalized = {v: result["rmse"][v] / result["official_denominators"][v] for v in ("RH", "T", "U", "V")}
        correlation = {}
        for k, variable in enumerate(("RH", "T", "U", "V")):
            h03_error = h03_predictions[..., k].reshape(-1) - truth[..., k].reshape(-1)
            st_error = predictions[..., k].reshape(-1) - truth[..., k].reshape(-1)
            correlation[variable] = float(np.corrcoef(h03_error, st_error)[0, 1])
        bootstrap = {}
        for days in (1, 2, 4):
            by_fold = []
            for base, cand, y, fold_times in arrays_for_bootstrap[key]:
                by_fold.append(paired_block_bootstrap(base, cand, y, fold_times, block_days=days,
                                                      replicates=replicates, seed=900+days))
            bootstrap[str(days)] = by_fold
        all_results.setdefault("ST01_vs_H03_pilot", {})[key] = {
            "pooled_F1_F2": result,
            "normalized_rmse": normalized,
            "residual_error_correlation": correlation,
            "paired_bootstrap_by_fold": bootstrap,
            "interpretation": "exploratory only: H03 is not F15; training cutoffs are not recorded in prediction NPZs",
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=500)
    args = parser.parse_args()
    result = run(args.outputs, args.data_dir, args.output, args.replicates)
    print(f"audit complete -> {args.output}; F15 OOF available={result['fifteen_oof_available']}", flush=True)


if __name__ == "__main__":
    main()
