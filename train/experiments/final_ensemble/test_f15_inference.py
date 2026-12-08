from __future__ import annotations

import numpy as np
import pytest

from train.experiments.final_ensemble.f15_inference import _utc_times, _validate_static
from train.utils.data import Static


def test_utc_time_normalization_supports_dataset_format_and_iso_utc():
    assert _utc_times(["2024070200", "2024-07-02T01:00:00Z"]).tolist() == [
        "2024070200", "2024070201"
    ]


def test_utc_time_rejects_non_hourly_or_naive_times():
    with pytest.raises(ValueError):
        _utc_times(["2024-07-02T00:30:00Z"])
    with pytest.raises(ValueError):
        _utc_times(["2024-07-02T00:00:00"])


def test_static_requires_official_shapes_order_and_finite_values():
    static = Static(
        dem=np.zeros((70, 35), np.float32),
        gfs_lats=np.arange(17, dtype=np.float32)[::-1].copy(),
        gfs_lons=np.arange(13, dtype=np.float32),
        wrf_lats=np.arange(70, dtype=np.float32),
        wrf_lons=np.arange(35, dtype=np.float32),
    )
    _validate_static(static)
    with pytest.raises(ValueError, match="variable order"):
        _validate_static(Static(**{**static.__dict__, "vars": ("T", "RH", "U", "V")}))


def test_prediction_rejects_declared_wrong_input_channel_order():
    from train.experiments.final_ensemble.f15_inference import F15Inference

    runner = object.__new__(F15Inference)
    with pytest.raises(ValueError, match="must be ordered"):
        runner.predict(np.zeros((1, 17, 13, 4), np.float32), ["2024070200"], None,
                       variables=("T", "RH", "U", "V"))


def test_auto_device_does_not_silently_fall_back_to_cpu(monkeypatch):
    import torch
    from train.experiments.final_ensemble.f15_inference import F15Inference

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Automatic device selection requires CUDA"):
        F15Inference(device="auto")


def test_f15_training_revision_is_distinct_from_runtime_revision():
    from train.experiments.final_ensemble.prepare_safe_bundle import TRAINING_REVISION

    assert TRAINING_REVISION == "a39cea9ffee1cf3fa80b2fec204986aea01fbb63"
