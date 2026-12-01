import numpy as np
import pytest

from train import analyze_temporal_blends as blends
from train.analyze_e08 import _fit, _score


def test_f3_hpo_seed_fallback_resolves_archived_member(monkeypatch, tmp_path):
    monkeypatch.setattr(blends, "MULTISEED", tmp_path / "multiseed")
    monkeypatch.setattr(blends, "ROOT", tmp_path)
    path = tmp_path / "train" / "outputs" / "advanced_terrain_hpo" / "resnet" / "pred_trial11_F3_seed2.npz"
    path.parent.mkdir(parents=True)
    path.touch()

    assert blends._extra_seed_path("M3", "F3", 2) == path


def test_missing_f3_seed_is_an_error_not_a_seed_zero_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(blends, "MULTISEED", tmp_path / "multiseed")
    monkeypatch.setattr(blends, "ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="seed-2 prediction missing for M4/F3"):
        blends._extra_seed_path("M4", "F3", 2)


def test_s06_f3_requests_all_three_seeds_for_each_spatial_member(monkeypatch):
    requests = []

    def fake(model, fold, seeds):
        requests.append((model, fold, seeds))
        return np.zeros((1, 1, 1, 4), dtype=np.float32), np.zeros((1, 1, 1, 4), dtype=np.float32), np.array(["t"])

    monkeypatch.setattr(blends, "_mean_seed0_plus_extra", fake)
    blends._base_prediction("S06", "F3", np.full((4, 4), 0.25))

    assert requests == [(model, "F3", (1, 2)) for model in ("M1", "M2", "M3", "M4")]


def test_e08_second_moment_score_and_simplex_fit_are_valid():
    moments = np.zeros((4, 2, 2), dtype=np.float64)
    for variable in range(4):
        moments[variable] = np.array([[0.25, 0.20], [0.20, 0.36]])
    clim = np.ones(4, dtype=np.float64)
    anchor = np.array([1.0, 0.0])
    weights = _fit(moments, clim, 0.01, anchor)

    assert weights.shape == (4, 2)
    assert np.all(weights >= 0) and np.all(weights <= 1)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-10)
    assert np.isfinite(_score(weights, moments, clim))


def test_e08_joint_fold_fit_uses_each_fold_objective():
    first = np.tile(np.array([[[0.25, 0.20], [0.20, 0.36]]]), (4, 1, 1))
    second = np.tile(np.array([[[0.36, 0.30], [0.30, 0.25]]]), (4, 1, 1))
    moments = {"F1": first, "F2": second}
    clim = {"F1": np.ones(4), "F2": np.ones(4)}
    anchor = np.array([1.0, 0.0])
    weights = _fit(moments, clim, 0.05, anchor)

    assert weights.shape == (4, 2)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-10)
    assert np.isfinite(np.stack([_score(weights, moments[f], clim[f]) for f in moments])).all()
