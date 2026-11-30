from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import optuna
import pandas as pd

from train import run_hpo
from train.models.cnn_terrain import clear_terrain_cache, prepare_terrain_cache


def test_search_space_and_reference_configs_are_explicit():
    assert run_hpo.EPOCH_CHOICES == (20, 21, *range(30, 121, 10))
    assert run_hpo.WIDTH_CHOICES == (32, 48, 64, 96, 128)
    assert run_hpo.BATCH_CHOICES == (16, 32, 64)
    assert run_hpo.REFERENCE_21["epochs"] == 21
    assert run_hpo.REFERENCE_40["epochs"] == 40
    assert run_hpo.REFERENCE_21["width"] == run_hpo.REFERENCE_40["width"] == 64
    assert run_hpo.TERRAIN_SET == "terrain_geometry"


def test_tpe_sampler_repeats_suggestions_for_same_seed():
    def run(seed):
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(lambda t: t.suggest_float("x", 1e-4, 5e-3, log=True), n_trials=5)
        return [t.params["x"] for t in study.trials]
    assert run(0) == run(0)


def test_interrupted_running_trial_is_marked_failed_for_resume():
    study = optuna.create_study(direction="maximize")
    running = study.ask()
    running.suggest_float("x", 0.0, 1.0)
    abandoned = run_hpo._recover_interrupted_trials(study)
    assert abandoned == [running.number]
    assert study.trials[0].state == optuna.trial.TrialState.FAIL


def test_static_feature_cache_reuses_identical_set(monkeypatch):
    split = SimpleNamespace(static=SimpleNamespace(
        dem=__import__("numpy").zeros((2, 2), dtype="float32"),
        wrf_lats=__import__("numpy").array([1, 2], dtype="float32"),
        wrf_lons=__import__("numpy").array([3, 4], dtype="float32"),
        gfs_lats=__import__("numpy").array([1, 2], dtype="float32"),
        gfs_lons=__import__("numpy").array([3, 4], dtype="float32"),
    ))
    calls = []
    def fake_compute(value, name):
        calls.append(name)
        return __import__("numpy").zeros((1, 2, 2), dtype="float32"), ["elevation"]
    clear_terrain_cache()
    monkeypatch.setattr("train.models.cnn_terrain._compute_terrain_bundle", fake_compute)
    prepare_terrain_cache(split, ("terrain_geometry", "terrain_geometry"))
    assert calls == ["terrain_geometry"]
    clear_terrain_cache()


def test_search_runs_queued_reference_trials_and_exports(monkeypatch, tmp_path):
    monkeypatch.setattr(run_hpo, "load_data", lambda: (object(), None))
    monkeypatch.setattr(run_hpo, "make_folds", lambda train, names: [(n, object()) for n in names])
    monkeypatch.setattr(run_hpo, "prepare_terrain_cache", lambda *args: None)
    monkeypatch.setattr(run_hpo, "clear_terrain_cache", lambda: None)
    monkeypatch.setattr(run_hpo, "_cleanup", lambda: None)

    def fake_metrics(model, split, device):
        return ({"score_3h": .2 + model.epochs / 1000, "score": .2,
                 "rmse": {}, "fit_seconds": .01}, 3)
    monkeypatch.setattr(run_hpo, "_fold_metrics", fake_metrics)
    args = SimpleNamespace(
        device="cpu", output_dir=tmp_path, storage=tmp_path / "study.sqlite3",
        study_name="synthetic", search_seed=0, train_seed=0, folds=["F1"], trials=2,
    )
    study = run_hpo.run_search(args)
    assert len(study.trials) == 2
    assert all(t.value is not None for t in study.trials)
    assert {t.params["epochs"] for t in study.trials} == {21, 40}
    assert (tmp_path / "hpo_trials.csv").is_file()
    assert (tmp_path / "best_config.json").is_file()
    assert (tmp_path / "optimization_history.png").is_file()
    assert (tmp_path / "hyperparameter_importance.json").is_file()
    assert (tmp_path / "search_summary.json").is_file()
    assert (tmp_path / "study.sqlite3").is_file()
    frame = pd.read_csv(tmp_path / "hpo_trials.csv")
    assert len(frame) == 2 and set(frame.status) == {"complete"}
