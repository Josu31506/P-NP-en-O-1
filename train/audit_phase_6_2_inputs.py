"""Validate private Phase 6.2 prediction inputs before F3 analysis.

The report contains local paths and SHA-256 values and is written only under the
ignored ``train/outputs`` tree. HPO finalist NPZ files predate embedded
provenance fields; their trial/seed identity is checked against the frozen
ranking, SQLite trial record, and the official finalist runner's filename
contract, while truth and timestamps are checked against the current fold.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.analyze_temporal_blends import (
    ENSEMBLE, MULTISEED, ROOT, _extra_seed_path, _m2m3_path, _read,
)
from train.utils.data import load_data, make_folds


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trial_is_frozen(architecture: str, trial_number: int) -> bool:
    directory = ROOT / "train" / "outputs" / "advanced_terrain_hpo" / architecture
    best = json.loads((directory / f"{architecture}_best_config.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(directory / f"{architecture}_hpo_trials.csv")
    match = rows.loc[rows["number"] == trial_number]
    if len(match) != 1 or int(best["trial_number"]) != trial_number:
        return False
    row = match.iloc[0]
    return row["state"] == "COMPLETE" and np.isclose(
        float(row["objective_mean_score_3h"]), float(best["objective_mean_score_3h_F1_F2"]),
        rtol=0.0, atol=1e-12,
    )


def audit(output_dir: Path | None = None) -> dict:
    train, _ = load_data()
    splits = dict(make_folds(train, ["F3"]))
    if "F3" not in splits:
        raise RuntimeError("official fold builder did not provide F3")
    split = splits["F3"]
    expected_truth = np.asarray(split.Y[split.eval_indices], dtype=np.float32)
    expected_times = np.asarray(split.times[split.eval_indices]).astype(str)
    records = []

    for model in ("M1", "M2", "M3", "M4"):
        path = _m2m3_path(model, "F3")
        prediction, truth, times = _read(path)
        if truth.shape != expected_truth.shape or not np.array_equal(truth, expected_truth):
            raise ValueError(f"official F3 truth mismatch: {path.name}")
        if not np.array_equal(times, expected_times):
            raise ValueError(f"official F3 timestamps mismatch: {path.name}")
        records.append({"model": model, "seed": 0, "path": str(path), "sha256": _sha256(path),
                        "shape": list(prediction.shape), "truth_match": True, "times_match": True})
        for seed in (1, 2):
            extra = _extra_seed_path(model, "F3", seed)
            pred_s, truth_s, times_s = _read(extra)
            if pred_s.shape != prediction.shape:
                raise ValueError(f"seed prediction shape mismatch: {extra.name}")
            if not np.array_equal(truth_s, expected_truth):
                raise ValueError(f"official F3 truth mismatch: {extra.name}")
            if not np.array_equal(times_s, expected_times):
                raise ValueError(f"official F3 timestamps mismatch: {extra.name}")
            if model in ("M1", "M2"):
                with np.load(extra, allow_pickle=False) as archive:
                    if str(archive["model_id"].item()) != model or str(archive["fold"].item()) != "F3":
                        raise ValueError(f"model/fold metadata mismatch: {extra.name}")
                    if int(archive["seed"].item()) != seed:
                        raise ValueError(f"seed metadata mismatch: {extra.name}")
            records.append({"model": model, "seed": seed, "path": str(extra), "sha256": _sha256(extra),
                            "shape": list(pred_s.shape), "truth_match": True, "times_match": True})

    finalist_artifacts = []
    for architecture in ("resnet", "transformer"):
        directory = ROOT / "train" / "outputs" / "advanced_terrain_hpo" / architecture
        ranking = json.loads((directory / "finalist_ranking.json").read_text(encoding="utf-8"))
        if ranking.get("ranking_frozen_before_F3") is not True or len(ranking.get("ranking", [])) != 5:
            raise ValueError(f"F3 finalist ranking is not a frozen top-five: {architecture}")
        trials = [int(row["trial_number"]) for row in ranking["ranking"]]
        trial_rows = pd.read_csv(directory / f"{architecture}_hpo_trials.csv")
        for trial in trials:
            row = trial_rows.loc[trial_rows.number == trial]
            if len(row) != 1 or row.iloc[0].state != "COMPLETE":
                raise ValueError(f"incomplete finalist HPO trial: {architecture}/{trial}")
            for seed in (0, 1, 2):
                path = directory / f"pred_trial{trial}_F3_seed{seed}.npz"
                prediction, truth, times = _read(path)
                if not np.array_equal(truth, expected_truth) or not np.array_equal(times, expected_times):
                    raise ValueError(f"official F3 truth/timestamp mismatch: {path.name}")
                with np.load(path, allow_pickle=False) as archive:
                    if {"model_id", "fold", "seed", "trial_number", "config_json"}.issubset(archive.files):
                        if (str(archive["model_id"].item()) != architecture
                                or str(archive["fold"].item()) != "F3"
                                or int(archive["seed"].item()) != seed
                                or int(archive["trial_number"].item()) != trial):
                            raise ValueError(f"embedded finalist identity mismatch: {path.name}")
                        provenance = "embedded_metadata_verified"
                    else:
                        provenance = "legacy_filename_and_HPO_record"
                finalist_artifacts.append({"architecture": architecture, "trial_number": trial,
                                           "seed": seed, "path": str(path), "sha256": _sha256(path),
                                           "shape": list(prediction.shape), "truth_match": True,
                                           "times_match": True, "identity_evidence": provenance})

    result = {
        "schema_version": 1,
        "status": "validated_with_legacy_provenance_limits",
        "fold": "F3",
        "expected_prediction_shape": list(expected_truth.shape),
        "hpo_trials": {"resnet": 11, "transformer": 17},
        "artifact_count": len(records),
        "members": records,
        "frozen_top_five_per_architecture": True,
        "finalist_artifact_count": len(finalist_artifacts),
        "finalist_artifacts": finalist_artifacts,
        "provenance_limit": (
            "M3/M4 HPO finalist NPZ files lack embedded model/fold/seed/config fields. "
            "Their identities are supported by the frozen HPO trial CSV/config, "
            "the run_advanced_hpo filename convention, and exact official F3 truth/timestamps; "
            "the NPZ itself does not cryptographically bind that metadata."
        ),
    }
    dest = output_dir or ROOT / "train" / "outputs" / "phase_6_2"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "f3_input_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    result = audit()
    print(f"Validated {result['artifact_count']} F3 member predictions; see private audit JSON")
