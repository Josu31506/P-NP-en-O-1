from __future__ import annotations

import hashlib
import inspect
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from train.experiments.final_hybrid.audit import canonical_sha, sha256, validate_oof_manifest
from train.experiments.final_hybrid.h03_oof_runner import (
    CONFIG,
    _training_only_split,
    _write_dependency_manifest,
    audit_historical_configuration,
)


class _TinySplit:
    def __init__(self, X, times, static, Y):
        self.X, self.times, self.static, self.Y = X, times, static, Y
        self.train_idx = self.eval_idx = None


def test_h03_frozen_config_audits_legacy_files_before_training(tmp_path):
    legacy = tmp_path / "legacy"
    for relative, seed in (
        ("phase_6_1/terrain_heads/H03_F1_seed0.npz", 0),
        ("phase_6_1/terrain_heads/H03_F2_seed0.npz", 0),
        ("phase_8/h03_predictions/H03_F1_seed1.npz", 1),
        ("phase_8/h03_predictions/H03_F1_seed2.npz", 2),
        ("phase_8/h03_predictions/H03_F2_seed1.npz", 1),
        ("phase_8/h03_predictions/H03_F2_seed2.npz", 2),
    ):
        path = legacy / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        config = {**CONFIG, "seed": seed}
        np.savez(path, config_json=np.asarray(json.dumps(config)))
    f3 = legacy / "phase_6_1/terrain_heads/H03_F3_seed0.npz"
    f3.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f3, prediction=np.zeros((1, 1, 1, 4), dtype=np.float32))
    report = audit_historical_configuration(legacy, tmp_path / "audit.json")
    assert len(report["checked"]) == 6
    assert not report["discrepancies"]
    assert report["config_absent_or_unavailable"] == [
        "phase_6_1/terrain_heads/H03_F3_seed0.npz:config_json absent"
    ]


def test_h03_historical_config_mismatch_fails_before_training(tmp_path):
    path = tmp_path / "phase_6_1/terrain_heads/H03_F1_seed0.npz"
    path.parent.mkdir(parents=True)
    config = {**CONFIG, "seed": 0, "lr": 0.001}
    np.savez(path, config_json=np.asarray(json.dumps(config)))
    with pytest.raises(ValueError, match="configuration mismatch"):
        audit_historical_configuration(tmp_path, tmp_path / "audit.json")


def test_h03_fit_receives_only_pre_cutoff_arrays():
    times = np.asarray(["2024033121", "2024040100", "2024040103"])
    X = np.arange(3 * 2, dtype=np.float32).reshape(3, 1, 1, 2)
    Y = np.arange(3 * 4, dtype=np.float32).reshape(3, 1, 1, 4)
    source = SimpleNamespace(X=X, Y=Y, times=times, static=object(), train_indices=np.asarray([0]), eval_indices=np.asarray([1, 2]))
    isolated, isolated_times = _training_only_split(source, _TinySplit)
    assert isolated_times.tolist() == ["2024033121"]
    assert isolated.X.shape[0] == isolated.Y.shape[0] == len(isolated.times) == 1
    assert not hasattr(isolated, "eval_idx") or isolated.eval_idx is None
    np.testing.assert_array_equal(isolated.Y, Y[:1])


def test_h03_dependency_manifest_hash_is_stable_with_explicit_utf8_newlines(tmp_path):
    doc = {"schema_version": 1, "dependency": "synthetic", "value": 3}
    result = _write_dependency_manifest(tmp_path, doc)
    actual = hashlib.sha256((tmp_path / "dependency_manifest.json").read_bytes()).hexdigest()
    assert result["sha256"] == actual


def _write_external_h03_manifest(tmp_path: Path):
    repo = tmp_path / "repo"
    data = repo / "data"
    exp = repo / "train/outputs/phase_9_2/h03/test"
    for directory in (data, exp, repo / "train/models", repo / "train/experiments/final_hybrid"):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(inspect.getfile(__import__("train.models.cnn_terrain", fromlist=["CNNTerrain"]).CNNTerrain)), repo / "train/models/cnn_terrain.py")
    runner_source = Path("train/experiments/final_hybrid/h03_oof_runner.py")
    metric_source = Path("train/experiments/final_hybrid/metrics.py")
    shutil.copy2(runner_source, repo / runner_source)
    shutil.copy2(metric_source, repo / metric_source)
    times = np.asarray(["2024033121", "2024040100", "2024040103"])
    truth_all = np.ones((3, 1, 1, 4), dtype=np.float32)
    np.savez(data / "train.npz", times=times, Y=truth_all)
    np.savez(data / "static.npz", stub=np.asarray([1], dtype=np.int8))
    train_times, valid_times = times[:1], times[1:]
    truth = truth_all[1:]
    prediction = truth + np.float32(.1)
    climate = truth + np.float32(2)
    config = {**CONFIG, "seed": 0}
    source_commit = "1cb7e7a9f16a21b4d2dcd6535798fd87e538c205"
    model_rel = "train/models/cnn_terrain.py"
    runner_rel = "train/experiments/final_hybrid/h03_oof_runner.py"
    metric_rel = "train/experiments/final_hybrid/metrics.py"
    revisions = {p: {"commit": source_commit, "sha256": sha256(repo / p)} for p in (model_rel, runner_rel, metric_rel)}
    (exp / "dependency_manifest.json").write_text("{}", encoding="utf-8")
    model_manifest_hash = sha256(exp / "dependency_manifest.json")
    dataset = {name: sha256(data / name) for name in ("static.npz", "train.npz")}
    identity = {"proxy": "H03-ORIGINAL-CAUSAL", "component": "h03:terrain_geometry", "fold": "F1",
                "seed": 0, "config": config, "dataset_sha256": dataset,
                "model_manifest_sha256": model_manifest_hash, "template_checkpoint_config_source_sha256": "a"*64,
                "model_source_sha256": revisions[model_rel]["sha256"], "runner_source_sha256": revisions[runner_rel]["sha256"],
                "metrics_source_sha256": revisions[metric_rel]["sha256"], "git_commit": source_commit}
    eid = canonical_sha(identity)
    predpath = exp / "prediction.npz"
    np.savez_compressed(predpath, prediction=prediction, truth=truth, times=valid_times,
        variables=np.asarray(("RH", "T", "U", "V")), climatology=climate, experiment_id=np.asarray(eid))
    checkpoint = exp / "model.pt"
    checkpoint.write_bytes(b"synthetic")
    manifest = {"schema_version": 1, "kind": "causal_oof_training", "proxy": "H03-ORIGINAL-CAUSAL",
        "identity": identity, "identity_sha256": eid, "source_dataset_sha256": dataset,
        "model_manifest_sha256": model_manifest_hash,
        "model_manifest": {"path": "dependency_manifest.json", "sha256": model_manifest_hash},
        "source_commit": source_commit, "source_revisions": revisions,
        "model_source_sha256": revisions[model_rel]["sha256"], "runner_source_sha256": revisions[runner_rel]["sha256"],
        "metric_source_sha256": revisions[metric_rel]["sha256"], "configuration": config,
        "model_registry_name": "cnn_terrain_h03", "fold": "F1", "seed": 0,
        "train_time_count": 1, "train_time_start": train_times[0], "train_time_end": train_times[-1],
        "train_times_sha256": canonical_sha(train_times.tolist()), "validation_times": valid_times.tolist(),
        "validation_truth_sha256": hashlib.sha256(truth.tobytes()).hexdigest(),
        "validation_start": valid_times[0], "validation_end": valid_times[-1],
        "official_variable_order": ["RH", "T", "U", "V"], "prediction_shape": list(prediction.shape),
        "prediction": {"path": predpath.name, "sha256": sha256(predpath)},
        "checkpoint": {"path": checkpoint.name, "sha256": sha256(checkpoint)}}
    mpath = exp / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    return repo, data, mpath, revisions


def test_auditor_accepts_external_pinned_h03_sources_and_detects_changes(tmp_path):
    repo, data, manifest, revisions = _write_external_h03_manifest(tmp_path)
    assert validate_oof_manifest(manifest, repo_root=repo, data_dir=data, expected_fold="F1")["manifest"]["model_registry_name"] == "cnn_terrain_h03"
    path = repo / "train/models/cnn_terrain.py"
    path.write_text(path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source fingerprint mismatch"):
        validate_oof_manifest(manifest, repo_root=repo, data_dir=data)
