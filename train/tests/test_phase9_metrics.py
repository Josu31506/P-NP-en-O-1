from __future__ import annotations

import numpy as np
import pytest

from train.experiments.final_ensemble.build_from_models import _seed_paths
from train.experiments.final_hybrid.metrics import evaluate_pooled, validate_chronology
from train.experiments.final_hybrid.validation import (
    fit_scalar_blend,
    paired_block_bootstrap,
    plan_nested_expanding_folds,
    promotion_gates,
)
from train.experiments.final_hybrid.provenance import sha256_file, validate_reconstruction_manifest
import json


def test_pooled_rmse_uses_sse_and_fixed_official_denominators():
    y1 = np.zeros((1, 1, 1, 4))
    p1 = np.ones_like(y1)
    c1 = np.full_like(y1, 2.0)
    y2 = np.zeros((3, 1, 1, 4))
    p2 = np.full_like(y2, 3.0)
    c2 = np.full_like(y2, 4.0)
    result = evaluate_pooled([
        (p1, y1, c1, np.array(["2024030100"])),
        (p2, y2, c2, np.array(["2024030200", "2024030203", "2024030206"])),
    ])
    assert result["n_spatiotemporal"] == 4
    assert result["rmse"]["RH"] == pytest.approx(np.sqrt((1 + 27) / 4))
    assert result["fold_climatology_rmse"]["RH"] == pytest.approx(np.sqrt((4 + 48) / 4))
    expected = np.mean([result["rmse"][v] / d for v, d in zip(("RH", "T", "U", "V"), (25.360, 2.0652, 2.6776, 2.0876))])
    assert result["score_official"] == pytest.approx(1.0 - expected)


def test_pooled_metric_rejects_nonfinite_arrays_and_empty_blocks():
    y = np.zeros((1, 2, 2, 4))
    bad = y.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="no finitos"):
        evaluate_pooled([(bad, y, y, np.array(["2024030100"]))])
    with pytest.raises(ValueError, match="al menos un bloque"):
        evaluate_pooled([])


def test_pooled_official_metric_filters_non_three_hour_samples():
    y = np.zeros((2, 1, 1, 4))
    p = np.stack([np.ones((1, 1, 4)), np.full((1, 1, 4), 100.0)])
    c = np.ones_like(p)
    result = evaluate_pooled([(p, y, c, np.array(["2024030100", "2024030101"]))])
    assert result["n_spatiotemporal"] == 1
    assert result["rmse"]["RH"] == pytest.approx(1.0)


def test_temporal_validation_rejects_future_leakage_and_accepts_strict_split():
    validate_chronology(np.array(["2024040100", "2024040103"]), np.array(["2024050100"]))
    with pytest.raises(ValueError, match="fuga temporal"):
        validate_chronology(np.array(["2024050100"]), np.array(["2024050100"]))
    with pytest.raises(ValueError, match="cronológicos"):
        validate_chronology(np.array(["2024040103", "2024040100"]), np.array(["2024050100"]))


def test_seed_loader_requires_exactly_three_seed_files(tmp_path):
    for seed in (0, 1, 2):
        (tmp_path / f"seed{seed}.pt").write_bytes(b"x")
    assert [p.name for p in _seed_paths(tmp_path, "pt", "synthetic")] == ["seed0.pt", "seed1.pt", "seed2.pt"]
    (tmp_path / "seed2.pt").unlink()
    with pytest.raises(SystemExit, match="exactamente las seeds"):
        _seed_paths(tmp_path, "pt", "synthetic")


def test_nested_expanding_folds_keep_inner_data_before_outer_block():
    dates = np.arange(
        np.datetime64("2024-02-01T00"), np.datetime64("2024-04-10T00"), np.timedelta64(24, "h")
    ).astype("datetime64[h]")
    times = np.array([np.datetime_as_string(x, unit="h").replace("-", "").replace("T", "").replace(":", "") for x in dates])
    folds = plan_nested_expanding_folds(
        times, [("2024040100", "2024040800")], inner_days=7, n_inner=3, min_inner_train_days=21
    )
    assert len(folds) == 1
    fold = folds[0]
    assert len(fold.inner) == 3
    assert np.max(fold.outer.train_idx) < np.min(fold.outer.validation_idx)
    assert all(np.max(x.validation_idx) < np.min(fold.outer.validation_idx) for x in fold.inner)


def test_scalar_blend_fit_uses_inner_only_and_shrinks_to_baseline():
    truth = np.zeros((8, 2, 2, 4), dtype=float)
    base = np.ones_like(truth)
    candidate = np.full_like(truth, .2)
    climate = np.full_like(truth, 2.0)
    times = np.array([f"202403{i:02d}00" for i in range(1, 9)])
    fitted = fit_scalar_blend([(base, candidate, truth, climate, times)], outer_start="2024040100", regularization=.02)
    assert 0 < fitted["alpha"] <= 1
    future_times = np.array([f"202404{i:02d}00" for i in range(1, 9)])
    with pytest.raises(ValueError, match="fuga temporal"):
        fit_scalar_blend([(base, candidate, truth, climate, future_times)], outer_start="2024040500")


def test_paired_bootstrap_is_reproducible_and_promotion_gates_are_frozen():
    truth = np.zeros((8, 1, 1, 4), dtype=float)
    base = np.ones_like(truth)
    candidate = np.full_like(truth, .5)
    times = np.array([f"202403{i:02d}00" for i in range(1, 9)])
    a = paired_block_bootstrap(base, candidate, truth, times, block_days=2, replicates=50, seed=17)
    b = paired_block_bootstrap(base, candidate, truth, times, block_days=2, replicates=50, seed=17)
    assert a == b
    assert a["observed_delta"] > 0
    accepted = promotion_gates(
        official_oof_gain=.002, improved_external_blocks=2, total_external_blocks=3,
        bootstrap_2d_lower=.001, bootstrap_4d_lower=.0001,
        no_important_variable_regression=True, stable_across_seeds=True,
        leakage_free=True, reproducible=True,
    )
    assert accepted["promote"]
    rejected = promotion_gates(
        official_oof_gain=.001, improved_external_blocks=1, total_external_blocks=3,
        bootstrap_2d_lower=-.001, bootstrap_4d_lower=.0001,
        no_important_variable_regression=True, stable_across_seeds=True,
        leakage_free=True, reproducible=True,
    )
    assert not rejected["promote"]


def _synthetic_provenance(tmp_path):
    root = tmp_path / "repo"
    data_dir = root / "data"
    prediction_dir = root / "train" / "artifacts" / "preds" / "f15"
    checkpoint = root / "models" / "base" / "x" / "seed0.pt"
    model_manifest = root / "models" / "manifest.json"
    for path in (data_dir, prediction_dir, checkpoint.parent, model_manifest.parent):
        path.mkdir(parents=True, exist_ok=True)
    for name in ("static.npz", "train.npz", "test.npz", "sample_submission.csv"):
        (data_dir / name).write_bytes(name.encode())
    checkpoint.write_bytes(b"checkpoint")
    model_manifest.write_text("{}", encoding="utf-8")
    artifact = prediction_dir / "seed.npz"
    artifact.write_bytes(b"prediction")
    submission = prediction_dir / "submission.csv"
    submission.write_bytes(b"id,RH\n1,1\n")
    config = {"variables": ["RH", "T", "U", "V"], "weights": [0.5, 0.5]}
    config_sha = __import__("hashlib").sha256(
        json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": 1,
        "variables": ["RH", "T", "U", "V"],
        "configuration": config,
        "configuration_sha256": config_sha,
        "generator": {"module": "train.experiments.final_ensemble.build_from_models", "algorithm_version": "test"},
        "dataset_sha256": {name: sha256_file(data_dir / name) for name in ("static.npz", "train.npz", "test.npz", "sample_submission.csv")},
        "model_manifest_sha256": sha256_file(model_manifest),
        "checkpoint_sha256": {"models/base/x/seed0.pt": {"bytes": checkpoint.stat().st_size, "sha256": sha256_file(checkpoint)}},
        "prediction_artifacts": {"seed.npz": {"bytes": artifact.stat().st_size, "sha256": sha256_file(artifact)}},
        "prediction_shape": [1, 1, 1, 4],
        "submission_csv": {"path": "train/artifacts/preds/f15/submission.csv", "bytes": (prediction_dir / "submission.csv").stat().st_size,
                           "sha256": sha256_file(prediction_dir / "submission.csv")},
    }
    manifest_path = prediction_dir / "manifest_private.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return root, data_dir, prediction_dir, manifest_path, manifest


def test_private_manifest_validates_configuration_dataset_and_artifacts(tmp_path):
    root, data, predictions, manifest_path, manifest = _synthetic_provenance(tmp_path)
    result = validate_reconstruction_manifest(manifest_path, repo_root=root, data_dir=data, prediction_dir=predictions)
    assert result["valid"] and result["n_prediction_artifacts"] == 1

    (data / "test.npz").write_bytes(b"changed source")
    result = validate_reconstruction_manifest(manifest_path, repo_root=root, data_dir=data, prediction_dir=predictions)
    assert not result["valid"] and result["checks"]["dataset_sha256"]["test.npz"] is False
    (data / "test.npz").write_bytes(b"test.npz")

    (predictions / "seed.npz").write_bytes(b"modified prediction")
    result = validate_reconstruction_manifest(manifest_path, repo_root=root, data_dir=data, prediction_dir=predictions)
    assert not result["valid"] and result["checks"]["prediction_artifacts"]["seed.npz"] is False

    (predictions / "seed.npz").write_bytes(b"prediction")
    (predictions / "submission.csv").write_bytes(b"changed submission")
    result = validate_reconstruction_manifest(manifest_path, repo_root=root, data_dir=data, prediction_dir=predictions)
    assert not result["valid"] and result["checks"]["submission_csv"]["train/artifacts/preds/f15/submission.csv"] is False

    manifest["configuration"]["weights"][0] = .75
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="hash de configuración"):
        validate_reconstruction_manifest(manifest_path, repo_root=root, data_dir=data, prediction_dir=predictions)


def test_private_manifest_rejects_wrong_schema_and_extra_prediction_artifact(tmp_path):
    root, data, predictions, manifest_path, manifest = _synthetic_provenance(tmp_path)
    manifest["schema_version"] = 99
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        validate_reconstruction_manifest(manifest_path, repo_root=root, data_dir=data, prediction_dir=predictions)

    manifest["schema_version"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (predictions / "extra.npz").write_bytes(b"extra")
    with pytest.raises(ValueError, match="inventario"):
        validate_reconstruction_manifest(manifest_path, repo_root=root, data_dir=data, prediction_dir=predictions)
