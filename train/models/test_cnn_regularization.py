import unittest

import numpy as np
import torch
from torch import nn

from train.models.cnn import CNN, _mixup_batch, _same_hour_permutation
from train.models.cnn_specialists import CNNSpecialists


class CNNRegularizationTest(unittest.TestCase):
    def test_default_network_keeps_legacy_state_dict_layer_names(self):
        state_keys = set(CNN()._make_net().state_dict())

        self.assertIn("enc.2.weight", state_keys)
        self.assertIn("dec.4.weight", state_keys)
        self.assertNotIn("enc.3.weight", state_keys)

    def test_regularization_parameters_reject_non_finite_values(self):
        for kwargs in (
            {"input_noise_std": float("nan")},
            {"mixup_alpha": float("inf")},
            {"dropout": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CNN(**kwargs)

    def test_regularization_options_reach_specialist_network(self):
        specialists = CNNSpecialists(
            input_noise_std=0.03, dropout=0.2, mixup_alpha=0.3
        )

        expert = specialists._new_expert(0)
        dropout_layers = [
            layer.p for layer in expert._make_net().modules()
            if isinstance(layer, nn.Dropout2d)
        ]

        self.assertEqual(expert.input_noise_std, 0.03)
        self.assertEqual(expert.mixup_alpha, 0.3)
        self.assertEqual(dropout_layers, [0.2] * 4)

    def test_mixup_partners_share_hour_and_singletons_stay_unchanged(self):
        hours = np.array([0, 0, 1, 1, 1, 2])

        partners = _same_hour_permutation(hours)

        np.testing.assert_array_equal(hours, hours[partners])
        self.assertEqual(partners[-1], len(hours) - 1)
        self.assertTrue(np.all(partners[:2] != np.arange(2)))
        self.assertTrue(np.all(partners[2:5] != np.arange(2, 5)))

    def test_mixup_blends_inputs_targets_and_weights_but_not_time_features(self):
        hours = np.array([0, 0, 1, 1, 2])
        x = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1, 1)
        y = 2 * x
        tf = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        weights = torch.arange(1, 6, dtype=torch.float32)

        mixed_x, mixed_y, mixed_tf, mixed_weights = _mixup_batch(
            x, y, tf, hours, alpha=0.2, sample_weights=weights
        )

        torch.testing.assert_close(mixed_y, 2 * mixed_x)
        torch.testing.assert_close(mixed_tf, tf)
        self.assertGreaterEqual(mixed_weights.min().item(), weights.min().item())
        self.assertLessEqual(mixed_weights.max().item(), weights.max().item())
        self.assertEqual(mixed_x[-1].item(), x[-1].item())
        self.assertAlmostEqual(mixed_weights[-1].item(), weights[-1].item(), places=6)


if __name__ == "__main__":
    unittest.main()
