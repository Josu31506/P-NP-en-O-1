import numpy as np
import pytest

from train.reference_baselines import apply_affine_calibration, fit_affine_calibration


def test_affine_calibration_recovers_channelwise_map():
    rng = np.random.default_rng(121)
    x = rng.normal(size=(7, 2, 3, 4))
    slopes = np.array([0.5, 1.2, -0.3, 2.0])
    intercepts = np.array([2.0, -1.0, 0.4, 3.0])
    y = x * slopes + intercepts
    params = fit_affine_calibration(x, y)
    np.testing.assert_allclose(params[:, 0], slopes, atol=1e-12)
    np.testing.assert_allclose(params[:, 1], intercepts, atol=1e-12)
    np.testing.assert_allclose(apply_affine_calibration(x, params), y, atol=1e-6)


def test_affine_calibration_handles_constant_predictor_and_rejects_nonfinite():
    x = np.ones((3, 2, 2, 4))
    y = np.full_like(x, 4.0)
    params = fit_affine_calibration(x, y)
    assert np.all(params[:, 0] == 0)
    assert np.all(params[:, 1] == 4)
    x[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_affine_calibration(x, y)
