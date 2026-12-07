from datetime import datetime, timedelta

import numpy as np
import pytest

from train.experiments.final_hybrid.inference_context import prepare_f15_context
from train.utils.data import make_windows


def _history(n):
    X = np.stack([
        np.full((17, 13, 4), i, dtype=np.float32) for i in range(n)
    ])
    start = datetime(2024, 1, 1)
    times = np.asarray([(start + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(n)])
    return X, times


def test_context_uses_latest_n_hourly_samples_in_chronological_order():
    X, times = _history(4)
    result = prepare_f15_context(X, times, n_lags=3)

    assert result["window"].shape == (1, 3, 17, 13, 4)
    assert result["window"].dtype == np.float32
    assert result["target_time"] == times[-1]
    assert result["padded_lags"] == 0
    assert np.array_equal(result["window"][0, :, 0, 0, 0], (1, 2, 3))
    assert np.array_equal(result["window"][0], make_windows(X, times, n_lags=3)[-1])


def test_context_allows_the_full_24_hour_expert_window():
    X, times = _history(24)
    result = prepare_f15_context(X, times, n_lags=24)

    assert result["window"].shape == (1, 24, 17, 13, 4)
    assert result["padded_lags"] == 0
    assert np.array_equal(result["window"][0, :, 0, 0, 0], np.arange(24))


def test_context_matches_training_padding_for_insufficient_prehistory():
    X, times = _history(2)
    result = prepare_f15_context(X, times, n_lags=4)

    assert result["padded_lags"] == 2
    assert np.array_equal(result["window"][0, :, 0, 0, 0], (1, 1, 0, 1))


@pytest.mark.parametrize("bad_times", [
    np.asarray(("2024010100", "2024010102")),
    np.asarray(("2024010101", "2024010100")),
])
def test_context_rejects_nonconsecutive_or_reversed_history(bad_times):
    X, _ = _history(2)
    with pytest.raises(ValueError, match="exactly hourly"):
        prepare_f15_context(X, bad_times, n_lags=2)


def test_context_rejects_nonfinite_data_and_invalid_lag_count():
    X, times = _history(1)
    X[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_f15_context(X, times, n_lags=1)
    X[0, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="between 1 and 24"):
        prepare_f15_context(X, times, n_lags=25)


def test_context_rejects_wrong_variable_order():
    X, times = _history(1)
    with pytest.raises(ValueError, match="RH,T,U,V"):
        prepare_f15_context(X, times, n_lags=1, variables=("T", "RH", "U", "V"))
