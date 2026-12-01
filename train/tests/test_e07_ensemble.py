import numpy as np
import pytest

from train.analyze_ensemble_e07 import (
    MODELS,
    build_error_moments,
    score_from_moments,
    validate_weights,
)
from train.utils.metrics import evaluate


def test_per_variable_simplex_weights_validate():
    weights = np.full((4, len(MODELS)), 1 / len(MODELS))
    assert validate_weights(weights, n_models=len(MODELS)).shape == (4, 4)


@pytest.mark.parametrize("weights", [
    np.full((4, 4), np.nan),
    np.full((4, 4), -0.01),
    np.full((4, 4), 0.2),
    np.ones((3, 4)) / 4,
])
def test_invalid_simplex_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        validate_weights(weights, n_models=4)


def test_second_moment_score_matches_official_score():
    rng = np.random.default_rng(1405)
    truth = rng.normal(size=(8, 2, 3, 4))
    predictions = truth[None] + rng.normal(scale=0.4, size=(4, 8, 2, 3, 4))
    times = np.asarray([f"2020-01-01T{hour:02d}:00:00" for hour in range(8)])
    clim = rng.normal(size=(24, 2, 3, 4))
    moments, clim_mse = build_error_moments(predictions, truth, times, clim)
    weights = np.full((4, 4), 0.25)
    blended = np.stack([np.einsum("m,mthw->thw", weights[v], predictions[..., v])
                        for v in range(4)], axis=-1)
    expected = evaluate(blended, truth, times, clim, hours=range(0, 24, 3))["score"]
    assert score_from_moments(weights, moments, clim_mse) == pytest.approx(expected, abs=1e-12)
