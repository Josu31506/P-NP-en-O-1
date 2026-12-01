import numpy as np

from train.bootstrap_temporal_blends import _moving_block_sample


def test_moving_blocks_do_not_cross_timestamp_gaps():
    days = np.asarray(["2020-01-01", "2020-01-02", "2020-01-03",
                       "2020-01-05", "2020-01-06"], dtype="datetime64[D]")
    indices = _moving_block_sample(days, 2, np.random.default_rng(0))
    for start in range(0, len(indices) - 1, 2):
        assert days[indices[start + 1]] - days[indices[start]] == np.timedelta64(1, "D")


def test_moving_block_bootstrap_is_reproducible():
    days = np.arange("2020-01-01", "2020-01-10", dtype="datetime64[D]")
    first = _moving_block_sample(days, 3, np.random.default_rng(42))
    second = _moving_block_sample(days, 3, np.random.default_rng(42))
    assert np.array_equal(first, second)
