import unittest

import numpy as np

from train.utils.data import make_windows


class MakeWindowsTest(unittest.TestCase):
    def test_missing_timestamp_lags_fall_back_to_current_sample(self):
        times = np.array(["2024010100", "2024010101", "2024010103", "2024010104"])
        values = np.arange(4, dtype=np.float32).reshape(4, 1)

        windows = make_windows(values, times)

        np.testing.assert_array_equal(windows[:, :, 0], np.array([
            [0, 0, 0],
            [1, 0, 1],
            [1, 2, 2],
            [3, 2, 3],
        ], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
