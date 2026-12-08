"""Tests de la pérdida y selección alineadas con el score oficial."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from train.models import MODELS
from train.utils.data import VARS
from train.utils.metrics import OFFICIAL_CLIM_RMSE


class OfficialWeightedTrainingTest(unittest.TestCase):
    def test_channel_weights_are_inverse_constants(self):
        model = MODELS["cnn_uv_v2"](official_metric=True)
        expected = np.array([1.0 / OFFICIAL_CLIM_RMSE[v] for v in VARS])
        expected = expected / expected.mean()
        np.testing.assert_allclose(model._channel_weights(), expected, rtol=1e-6)

    def test_official_flag_disabled_by_default(self):
        self.assertIsNone(MODELS["cnn_uv_v2"]()._channel_weights())

    def test_specialist_expert_uses_its_two_variables(self):
        model = MODELS["cnn_specialists"](official_metric=True)
        rh_t = model._new_expert(0)
        uv = model._new_expert(1)
        expected_rt = np.array([1 / OFFICIAL_CLIM_RMSE["RH"], 1 / OFFICIAL_CLIM_RMSE["T"]])
        expected_rt = expected_rt / expected_rt.mean()
        np.testing.assert_allclose(rh_t._channel_weights(), expected_rt, rtol=1e-6)
        self.assertGreater(uv._channel_weights()[1], uv._channel_weights()[0])

    def test_official_loss_penalizes_t_more_than_uniform(self):
        pred = torch.zeros(1, 2, 2, 2)
        target = torch.zeros(1, 2, 2, 2)
        target[..., 1] = 1.0  # solo T se equivoca
        uniform = MODELS["cnn_uv_v2"](out_vars=("RH", "T"))
        official = MODELS["cnn_uv_v2"](out_vars=("RH", "T"), official_metric=True)
        self.assertGreater(
            float(official._loss(pred, target)), float(uniform._loss(pred, target))
        )

    def test_config_roundtrip_keeps_flag(self):
        model = MODELS["cnn_uv_v2"](official_metric=True, width=8, val_frac=0.0)
        self.assertTrue(model.config["official_metric"])
        self.assertTrue(MODELS["cnn_rt_anomaly"](official_metric=True).config["official_metric"])
        self.assertTrue(MODELS["cnn_specialists"](official_metric=True).config["official_metric"])


if __name__ == "__main__":
    unittest.main()
