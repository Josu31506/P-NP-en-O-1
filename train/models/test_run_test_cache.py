import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.run_test import build_cache_signature, load_cached_model
from train.utils.data import Split, Static


class _FakeModel:
    @classmethod
    def load(cls, path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return cls()


class RunTestCacheTest(unittest.TestCase):
    def _split(self):
        static = Static(
            dem=np.array([1.0], dtype=np.float32),
            gfs_lats=np.array([2.0], dtype=np.float32),
            gfs_lons=np.array([3.0], dtype=np.float32),
            wrf_lats=np.array([4.0], dtype=np.float32),
            wrf_lons=np.array([5.0], dtype=np.float32),
        )
        return Split(
            X=np.array([[[[1.0]]]], dtype=np.float32),
            Y=np.array([[[[2.0]]]], dtype=np.float32),
            times=np.array(["2024010100"]),
            static=static,
        )

    def test_signature_changes_when_config_or_training_data_changes(self):
        train = self._split()
        signature = build_cache_signature(
            "cnn", "2026-12-02/12.00.00", {"width": 64}, {"epochs": 10}, train
        )

        same = build_cache_signature(
            "cnn", "2026-12-02/12.00.00", {"width": 64}, {"epochs": 10}, train
        )
        changed_config = build_cache_signature(
            "cnn", "2026-12-02/12.00.00", {"width": 80}, {"epochs": 10}, train
        )
        changed_data = self._split()
        changed_data.Y[0, 0, 0, 0] += 1
        changed_data_signature = build_cache_signature(
            "cnn", "2026-12-02/12.00.00", {"width": 64}, {"epochs": 10}, changed_data
        )

        self.assertEqual(signature, same)
        self.assertNotEqual(signature, changed_config)
        self.assertNotEqual(signature, changed_data_signature)

    def test_matching_checkpoint_is_loaded_but_mismatching_one_is_not(self):
        signature = {"model": "cnn", "config": {"width": 64}}
        with tempfile.TemporaryDirectory() as temp_dir:
            weights = Path(temp_dir) / "weights.pt"
            weights.write_bytes(b"checkpoint")
            weights.with_suffix(".json").write_text(
                json.dumps({"cache_signature": signature}), encoding="utf-8"
            )

            model, metadata = load_cached_model(_FakeModel, weights, signature)
            self.assertIsInstance(model, _FakeModel)
            self.assertEqual(metadata["cache_signature"], signature)

            mismatched_model, _ = load_cached_model(
                _FakeModel, weights, {"model": "cnn", "config": {"width": 80}}
            )
            self.assertIsNone(mismatched_model)


if __name__ == "__main__":
    unittest.main()
