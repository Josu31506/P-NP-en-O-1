import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.models.cnn_uv_v2 import CNNUVV2


class CNNUVV2CheckpointTest(unittest.TestCase):
    def test_default_recency_config_checkpoint_roundtrip(self):
        model = CNNUVV2(width=8, n_lags=1)
        model.net_ = model._make_net()
        model.mu_x_ = np.zeros(model._in_channels(), dtype=np.float32)
        model.sd_x_ = np.ones(model._in_channels(), dtype=np.float32)
        model.clim_ = np.zeros((24, 70, 35, 4), dtype=np.float32)
        model.anom_sd_ = np.ones((24, 4), dtype=np.float32)
        model.gfs_clim_ = np.zeros((24, 17, 13, 4), dtype=np.float32)
        model.clim_full_ = np.zeros((24, 70, 35, 4), dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "uv2.pt"
            model.save(checkpoint)
            loaded = CNNUVV2.load(checkpoint)

        self.assertEqual(loaded.config, model.config)

    def test_recency_weighting_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "recencia"):
            CNNUVV2(recency_tau=60)


if __name__ == "__main__":
    unittest.main()
