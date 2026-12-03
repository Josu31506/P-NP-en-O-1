import unittest
from unittest.mock import patch

import numpy as np

from train.models.vae_per_var import VAEPerVar
from train.utils.data import Split


class _FakeVAE:
    def __init__(self, **config):
        self.config = config
        self.seed = config["seed"]
        self.n_out = config["n_out"]

    def fit(self, split):
        self.target = split.Y
        self.best_epoch_ = self.seed + 1
        self.best_updates_ = (self.seed + 1) * 10
        self.best_internal_score_ = float(self.seed)

    def predict(self, split):
        return np.full(
            (len(split.eval_indices), 70, 35, self.n_out),
            self.seed,
            dtype=np.float32,
        )


class VAEPerVarTest(unittest.TestCase):
    def _split(self):
        return Split(
            X=np.zeros((2, 1), dtype=np.float32),
            times=np.array(["2024010100", "2024010101"]),
            static=None,
            Y=np.arange(8, dtype=np.float32).reshape(2, 1, 1, 4),
            train_idx=np.array([0]),
            eval_idx=np.array([1]),
        )

    def test_joint_wind_trains_one_two_channel_vae_with_extra_capacity(self):
        model = VAEPerVar(joint_wind=True)
        with patch("train.models.vae_per_var.VAE", _FakeVAE):
            model.fit(self._split())
            prediction = model.predict(self._split())

        self.assertEqual(model.groups_, ((0,), (1,), (2, 3)))
        self.assertEqual([m.n_out for m in model.models_], [1, 1, 2])
        self.assertEqual(
            [m.config["width"] for m in model.models_], [32, 32, 48]
        )
        self.assertEqual(
            [m.config["latent"] for m in model.models_], [8, 8, 16]
        )
        np.testing.assert_array_equal(
            model.models_[2].target, self._split().Y[..., 2:4]
        )
        self.assertEqual(model.best_updates_["U"], model.best_updates_["V"])
        self.assertEqual(prediction.shape, (1, 70, 35, 4))
        np.testing.assert_array_equal(
            prediction[0, 0, 0], np.array([0, 1, 2, 2], dtype=np.float32)
        )

    def test_default_configuration_keeps_four_independent_models(self):
        model = VAEPerVar()

        self.assertFalse(model.joint_wind)
        self.assertEqual(model._groups(), ((0,), (1,), (2,), (3,)))

    def test_wind_capacity_can_increase_without_coupling_channels(self):
        model = VAEPerVar(wind_width=48, wind_latent=16)
        with patch("train.models.vae_per_var.VAE", _FakeVAE):
            model.fit(self._split())
            prediction = model.predict(self._split())

        self.assertEqual(model.groups_, ((0,), (1,), (2,), (3,)))
        self.assertEqual(
            [m.config["width"] for m in model.models_], [32, 32, 48, 48]
        )
        self.assertEqual(
            [m.config["latent"] for m in model.models_], [8, 8, 16, 16]
        )
        np.testing.assert_array_equal(
            prediction[0, 0, 0], np.array([0, 1, 2, 3], dtype=np.float32)
        )


if __name__ == "__main__":
    unittest.main()
