import unittest

import numpy as np

from train.models.cnn_specialists_fold_ensemble import (
    _member_train_indices,
    _normalize_available_weights,
)
from train.utils.data import Split


class _ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, split):
        return np.full((len(split), 70, 35, 4), self.value, dtype=np.float32)


class FoldEnsembleHelpersTest(unittest.TestCase):
    def test_only_eligible_expanding_windows_are_selected(self):
        times = np.array([
            "2024033123",
            "2024043023",
            "2024053123",
            "2024063023",
        ])

        f1 = _member_train_indices(times, np.array([0]))
        f2 = _member_train_indices(times, np.array([0, 1]))
        f3 = _member_train_indices(times, np.array([0, 1, 2]))

        self.assertEqual(list(f1), ["F1", "CURRENT"])
        self.assertEqual(list(f2), ["F1", "F2", "CURRENT"])
        self.assertEqual(list(f3), ["F1", "F2", "F3", "CURRENT"])
        np.testing.assert_array_equal(f2["F2"], np.array([0, 1]))
        np.testing.assert_array_equal(f3["F3"], np.array([0, 1, 2]))

    def test_weights_are_renormalized_over_available_members(self):
        weights = {"F1": 0.1, "F2": 0.15, "F3": 0.25, "CURRENT": 0.5}

        actual = _normalize_available_weights(weights, ["F1", "F2", "CURRENT"])

        self.assertAlmostEqual(sum(actual.values()), 1.0)
        self.assertAlmostEqual(actual["F1"], 0.1 / 0.75)
        self.assertAlmostEqual(actual["F2"], 0.15 / 0.75)
        self.assertAlmostEqual(actual["CURRENT"], 0.5 / 0.75)

    def test_prediction_is_weighted_mean(self):
        from train.models.cnn_specialists_fold_ensemble import (
            CNNSpecialistsFoldEnsemble,
        )

        ensemble = CNNSpecialistsFoldEnsemble()
        ensemble.members_ = {
            "F1": _ConstantModel(1.0),
            "CURRENT": _ConstantModel(3.0),
        }
        ensemble.member_weights_ = {"F1": 0.25, "CURRENT": 0.75}
        split = Split(
            X=np.zeros((1, 1), dtype=np.float32),
            times=np.array(["2024070100"]),
            static=None,
        )

        prediction = ensemble.predict(split)

        self.assertEqual(prediction.shape, (1, 70, 35, 4))
        np.testing.assert_allclose(prediction, 2.5)


if __name__ == "__main__":
    unittest.main()
