import numpy as np
import pytest

from train.multiseed_ensemble import average_seeds, combine_architectures, validate_weights
from train.run_multiseed_predictions import model_config


def test_seed_average_happens_within_architecture_before_model_weights():
    model0 = np.ones((2, 3, 4, 4), dtype=np.float32)
    model1 = np.full_like(model0, 3.0)
    averaged = average_seeds([model0, model1])
    result = combine_architectures([averaged, model0, model1, model0], np.full((4, 4), .25))
    assert np.allclose(averaged, 2.0)
    assert np.allclose(result, 1.75)


@pytest.mark.parametrize("weights", [
    np.array([[.5, .5, .5, .5]] * 4),
    np.array([[.25, .25, .25, .25]] * 3),
    np.array([[np.nan, .3, .3, .4]] * 4),
    np.array([[-.1, .4, .3, .4]] * 4),
])
def test_invalid_per_variable_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        validate_weights(weights)


def test_prediction_shape_and_seed_alignment_are_checked():
    first = np.zeros((2, 3, 4, 4), dtype=np.float32)
    second = np.zeros((1, 3, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="equal shapes"):
        average_seeds([first, second])
    with pytest.raises(ValueError, match="share shape"):
        combine_architectures([first, first, second, first], np.full((4, 4), .25))


def test_hpo_member_keeps_the_frozen_trial_26_configuration():
    _, config = model_config("M2", 2, "cpu")
    assert config["epochs"] == 100
    assert config["width"] == 128
    assert config["batch_size"] == 64
    assert config["seed"] == 2
    assert config["terrain_set"] == "terrain_geometry"
