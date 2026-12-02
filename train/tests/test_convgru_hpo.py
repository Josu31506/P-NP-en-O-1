from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import optuna

from train import run_convgru_hpo as hpo


def test_search_space_is_active_and_contains_reference_categories():
    values = {
        "window_hours": 12, "width": 128, "epochs": 100, "batch_size": 64,
        "lr": 0.0001, "weight_decay": 0.01, "recurrent_layers": 3,
        "dropout": 0.25, "terrain_set": "terrain_morphology",
    }
    sampled = hpo._suggest(optuna.trial.FixedTrial(values))
    assert sampled == values
    assert hpo.CONTROL == {
        "window_hours": 3, "width": 64, "epochs": 40, "batch_size": 32,
        "lr": 0.002, "weight_decay": 0.0001, "recurrent_layers": 1,
        "dropout": 0.0, "terrain_set": "terrain_geometry",
    }


def test_st01_control_reuses_cached_predictions_and_records_metrics(monkeypatch):
    calls = []

    def cached(fold, split):
        calls.append(fold)
        return np.zeros((2, 1, 1, 4), dtype=np.float32), {
            "score_3h": 0.0, "fit_seconds": 2.0, "parameter_count": 17,
            "peak_vram_bytes": 128,
        }

    monkeypatch.setattr(hpo, "_control_prediction", cached)
    monkeypatch.setattr(hpo, "climatology", lambda values, times: np.zeros((24, 1, 1, 4)))
    monkeypatch.setattr(hpo, "evaluate", lambda *args, **kwargs: {"score": 0.25, "rmse": {"RH": 1.0}})
    folds = {
        fold: SimpleNamespace(Y=np.zeros((4, 1, 1, 4)), eval_indices=np.array([2, 3]),
                              train_indices=np.array([0, 1]), times=np.asarray(["a", "b", "c", "d"]))
        for fold in ("F1", "F2")
    }

    class Trial:
        def __init__(self):
            self.user_attrs = {"use_saved_st01_control": True}

        def set_user_attr(self, name, value):
            self.user_attrs[name] = value

    trial = Trial()
    value = hpo._evaluate_control(trial, folds)
    assert value == 0.25
    assert calls == ["F1", "F2"]
    assert trial.user_attrs["reused_existing_st01_control"] is True
    assert trial.user_attrs["fit_seconds_total_reused"] == 4.0
    assert trial.user_attrs["parameter_count"] == 17
