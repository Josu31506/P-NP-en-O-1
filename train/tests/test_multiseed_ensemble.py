import numpy as np
import pytest

from train.multiseed_ensemble import average_seeds, combine_architectures, validate_weights, validate_seed_map
from train.run_multiseed_predictions import model_config


def test_seed_average_happens_within_architecture_before_model_weights():
    model0 = np.ones((2, 3, 4, 4), dtype=np.float32)
    model1 = np.full_like(model0, 3.0)
    averaged = average_seeds([model0, model1])
    result = combine_architectures([averaged, model0, model1, model0], np.full((4, 4), .25))
    assert np.allclose(averaged, 2.0)
    assert np.allclose(result, 1.75)


def test_shared_and_per_variable_weights_are_supported_in_RHTUV_order():
    shared = validate_weights(np.array([.1, .2, .3, .4]))
    assert shared.shape == (4, 4)
    assert np.allclose(shared, np.broadcast_to([.1, .2, .3, .4], (4, 4)))
    per_variable = validate_weights(np.array([[1., 0., 0., 0.], [0., 1., 0., 0.],
                                               [0., 0., 1., 0.], [0., 0., 0., 1.]]))
    members = [np.full((2, 3, 4, 4), i, dtype=np.float32) for i in range(4)]
    combined = combine_architectures(members, per_variable)
    assert np.allclose(combined[..., 0], 0)
    assert np.allclose(combined[..., 1], 1)
    assert np.allclose(combined[..., 2], 2)
    assert np.allclose(combined[..., 3], 3)


def test_seed_map_is_explicit_and_deterministic():
    config = {"M1": [0, 1, 2], "M2": [0], "M3": [0, 1], "M4": [0]}
    assert validate_seed_map(config) == {k: tuple(v) for k, v in config.items()}
    with pytest.raises(ValueError, match="order"):
        validate_seed_map({"M2": [0], "M1": [0], "M3": [0], "M4": [0]})
    with pytest.raises(ValueError, match="unique"):
        validate_seed_map({"M1": [0, 0], "M2": [0], "M3": [0], "M4": [0]})
    with pytest.raises(ValueError, match="integers"):
        validate_seed_map({"M1": [1.5], "M2": [0], "M3": [0], "M4": [0]})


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
