"""Tests de la métrica oficial con denominadores fijos de Kaggle."""

from __future__ import annotations

import unittest

import numpy as np

from train.utils.metrics import (
    OFFICIAL_CLIM_RMSE,
    OFFICIAL_HOURS,
    evaluate,
    evaluate_official,
)
from train.utils.data import VARS


def _times(n_hours: int) -> np.ndarray:
    """Timestamps sintéticos consecutivos, uno por hora."""
    return np.array([f"20240702{h:02d}" for h in range(n_hours)])


class OfficialMetricTest(unittest.TestCase):
    def test_perfect_prediction_scores_one(self):
        true = np.random.default_rng(0).normal(size=(24, 4, 3, 4)).astype(np.float64)
        met = evaluate_official(true.copy(), true, _times(24), hours=None)
        self.assertAlmostEqual(met["score"], 1.0)
        self.assertEqual(met["n"], 24)

    def test_error_equal_to_constant_scores_zero(self):
        true = np.zeros((24, 4, 3, 4), dtype=np.float64)
        pred = np.zeros_like(true)
        for i, var in enumerate(VARS):
            pred[..., i] = OFFICIAL_CLIM_RMSE[var]
        met = evaluate_official(pred, true, _times(24))
        self.assertAlmostEqual(met["score"], 0.0, places=12)
        for var in VARS:
            self.assertAlmostEqual(met["rmse"][var], OFFICIAL_CLIM_RMSE[var])

    def test_uses_fixed_denominator_not_fold_climatology(self):
        # La misma predicción debe dar el mismo score aunque la "climatología
        # del fold" sea arbitraria: evaluate_official no la usa.
        true = np.zeros((24, 4, 3, 4), dtype=np.float64)
        pred = np.zeros_like(true)
        for i, var in enumerate(VARS):
            pred[..., i] = 0.5 * OFFICIAL_CLIM_RMSE[var]
        met = evaluate_official(pred, true, _times(24))
        self.assertAlmostEqual(met["score"], 0.5, places=12)

    def test_hours_filter(self):
        true = np.zeros((24, 2, 2, 4), dtype=np.float64)
        pred = np.zeros_like(true)
        for i, var in enumerate(VARS):
            pred[..., i] = OFFICIAL_CLIM_RMSE[var]
        # Solo horas 00 y 12: dos muestras.
        met = evaluate_official(pred, true, _times(24), hours=(0, 12))
        self.assertEqual(met["n"], 2)
        self.assertEqual(met["hours"], (0, 12))
        self.assertAlmostEqual(met["score"], 0.0, places=12)

    def test_default_hours_match_kaggle(self):
        self.assertEqual(OFFICIAL_HOURS, (0, 3, 6, 9, 12, 15, 18, 21))

    def test_missing_constants_raises(self):
        true = np.zeros((2, 2, 2, 4), dtype=np.float64)
        with self.assertRaises(ValueError):
            evaluate_official(true, true, _times(2), constants={"RH": 1.0})

    def test_fold_metric_still_available(self):
        true = np.zeros((24, 2, 2, 4), dtype=np.float64)
        clim = np.ones((24, 2, 2, 4), dtype=np.float64)
        met = evaluate(true, true, _times(24), clim)
        self.assertAlmostEqual(met["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
