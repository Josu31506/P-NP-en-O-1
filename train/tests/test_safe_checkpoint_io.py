from __future__ import annotations

import numpy as np
import torch

from train.models.checkpoint_io import convert_checkpoint_to_safe, load_model_checkpoint


def test_safe_checkpoint_roundtrip_restores_numpy_stats_and_uses_weights_only(tmp_path, monkeypatch):
    source = tmp_path / "trusted.pt"
    safe = tmp_path / "seed0.safe.pt"
    expected = np.arange(12, dtype=np.float32).reshape(3, 4)
    torch.save({"config": {"width": 4, "seeds": (0, 1, 2)},
                "stats": expected, "state_dict": {"w": torch.ones(2)}}, source)

    result = convert_checkpoint_to_safe(source, safe)
    assert result["arrays_restored"] == 1
    calls = []
    original_load = torch.load

    def checked_load(*args, **kwargs):
        calls.append(kwargs.copy())
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    restored = load_model_checkpoint(safe)
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    assert restored["stats"].dtype == expected.dtype
    assert np.array_equal(restored["stats"], expected)
    assert torch.equal(restored["state_dict"]["w"], torch.ones(2))
    assert restored["config"]["seeds"] == (0, 1, 2)
    assert source.exists()
