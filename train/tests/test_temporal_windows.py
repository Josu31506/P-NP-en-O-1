import numpy as np
import pandas as pd
import pytest

from train.utils.data import make_windows
from train.utils.temporal_windows import build_temporal_windows


def _times(hours):
    origin = pd.Timestamp("2024-01-01")
    return np.asarray([(origin + pd.Timedelta(hours=int(hour))).strftime("%Y%m%d%H") for hour in hours])


def test_contiguous_three_hour_window_matches_historical_builder():
    x = np.arange(5 * 17 * 13 * 4, dtype=np.float32).reshape(5, 17, 13, 4)
    times = _times(range(5))
    batch = build_temporal_windows(x, times, 3)
    historical = make_windows(x, times)
    assert np.array_equal(batch.values[2:], historical[2:])
    assert batch.available[2:].all()


@pytest.mark.parametrize("length", [1, 3, 6, 12, 24])
def test_supported_window_lengths_are_causal_and_have_expected_shape(length):
    x = np.ones((30, 17, 13, 4), dtype=np.float32)
    times = _times(range(30))
    batch = build_temporal_windows(x, times, length)
    assert batch.values.shape == (30, length, 17, 13, 4)
    assert batch.available.shape == (30, length)
    assert batch.available[:, -1].all()
    assert np.all(np.diff(batch.window_times, axis=1) == np.timedelta64(1, "h"))


def test_missing_hours_are_zero_masked_and_not_repeated_or_interpolated():
    times = _times([0, 2, 3])
    x = np.stack([np.full((17, 13, 4), i + 1, dtype=np.float32) for i in range(3)])
    batch = build_temporal_windows(x, times, 3)
    assert batch.available[2].tolist() == [False, True, True]
    assert np.all(batch.values[2, 0] == 0)
    assert np.all(batch.values[2, 1] == 2)
    assert np.all(batch.values[2, 2] == 3)
    assert batch.source_indices[2].tolist() == [-1, 1, 2]


def test_future_change_cannot_affect_earlier_window():
    times = _times(range(6))
    original = np.arange(6 * 17 * 13 * 4, dtype=np.float32).reshape(6, 17, 13, 4)
    changed = original.copy(); changed[5] += 100000
    a = build_temporal_windows(original, times, 4)
    b = build_temporal_windows(changed, times, 4)
    assert np.array_equal(a.values[:5], b.values[:5])
    assert np.array_equal(a.available, b.available)


def test_train_history_is_available_across_boundary_without_targets():
    hist_times = _times([0, 1, 2])
    target_times = _times([4])
    history = np.stack([np.full((17, 13, 4), i + 1, dtype=np.float32) for i in range(3)])
    target = np.full((1, 17, 13, 4), 9, dtype=np.float32)
    result = build_temporal_windows(target, target_times, 3, history_X=history, history_times=hist_times)
    assert result.available.tolist() == [[True, False, True]]
    assert result.source_indices.tolist() == [[2, -1, 3]]
    assert np.all(result.values[0, 0] == 3)
    assert np.all(result.values[0, 1] == 0)
    assert np.all(result.values[0, 2] == 9)


@pytest.mark.parametrize("times", [
    ["2024010100", "2024010101", "2024010101"],
    ["2024010101", "2024010100", "2024010102"],
])
def test_duplicate_or_unsorted_timestamps_are_rejected(times):
    x = np.zeros((len(times), 17, 13, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="duplicate|ordered"):
        build_temporal_windows(x, np.asarray(times), 3)
