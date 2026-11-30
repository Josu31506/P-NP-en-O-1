from __future__ import annotations

import numpy as np
import pytest
import torch

from train.models.cnn import Net as CNNNet
from train.models.cnn_terrain import CNNTerrain, TerrainNet, load_cnn_weights_for_basic
from train.utils.data import Split, Static


@pytest.fixture
def static():
    lats = np.linspace(-10, -9, 70, dtype=np.float32)
    lons = np.linspace(-78, -77, 35, dtype=np.float32)
    dem = np.add.outer(np.arange(70, dtype=np.float32) * 10,
                       np.arange(35, dtype=np.float32) * 3)
    return Static(dem, np.linspace(-10, -9, 17, dtype=np.float32),
                  np.linspace(-78, -77, 13, dtype=np.float32), lats, lons)


@pytest.mark.parametrize("terrain_set,count", [
    ("terrain_basic", 1), ("terrain_geometry", 7), ("terrain_morphology", 16),
    ("terrain_full", 32), ("terrain_full_landforms", 41), ("terrain_morphology_experimental", 30),
    ("terrain_full_experimental", 55),
    ("terrain_boundary", 10), ("terrain_hessian", 4), ("terrain_experimental", 14),
])
def test_decoder_input_channels_for_feature_sets(terrain_set, count):
    net = TerrainNet(64, np.zeros((count, 70, 35), np.float32))
    assert net.dec[0].in_channels == 64 + count + 8


def test_forward_shape_static_buffers_and_spatial_orientation(static):
    maps = np.stack([static.dem, np.flipud(static.dem)], axis=0)
    net = TerrainNet(16, maps)
    assert "terrain" not in dict(net.named_parameters())
    assert "terrain" in dict(net.named_buffers())
    assert torch.equal(net.terrain[0, 0], torch.as_tensor(static.dem))
    out = net(torch.zeros(2, 3, 17, 13, 4), torch.tensor([0.0, 12.0]))
    assert out.shape == (2, 70, 35, 4)


def test_basic_forward_matches_original_cnn(static):
    dem = (static.dem - static.dem.mean()) / (static.dem.std() + 1e-6)
    base, terrain = CNNNet(8), TerrainNet(8, dem[None])
    with torch.no_grad():
        base.dem.copy_(torch.as_tensor(dem[None, None]))
        load_cnn_weights_for_basic(terrain, base.state_dict())
    x = torch.randn(3, 3, 17, 13, 4)
    h = torch.tensor([0.0, 7.0, 23.0])
    torch.testing.assert_close(base(x, h), terrain(x, h), rtol=0, atol=0)


def _small_split(static):
    n = 5
    times = np.array([f"20240201{h:02d}" for h in range(n)])
    x = np.random.default_rng(8).normal(size=(n, 17, 13, 4)).astype(np.float32)
    y = np.random.default_rng(9).normal(size=(n, 70, 35, 4)).astype(np.float32)
    return Split(x, times, static, y)


def test_fit_save_load_prediction_roundtrip(static, tmp_path):
    split = _small_split(static)
    model = CNNTerrain(width=4, epochs=1, batch_size=2, val_frac=0.0,
                       device="cpu", terrain_set="terrain_basic")
    model.fit(split)
    pred = model.predict(split)
    assert pred.shape == (5, 70, 35, 4)
    path = tmp_path / "terrain.pt"
    model.save(path)
    restored = CNNTerrain.load(path)
    np.testing.assert_allclose(pred, restored.predict(split), rtol=2e-7, atol=2e-7)
    assert restored.feature_names_ == ["elevation"]


def test_submission_builder_preserves_sample_order(tmp_path, monkeypatch):
    import pandas as pd
    from train.run_test import build_submission
    from train.utils import data

    sample = pd.DataFrame({"id": ["2024020100_0_0", "2024020101_69_34"]})
    monkeypatch.setattr("train.run_test.DATA_DIR", tmp_path)
    sample.to_csv(tmp_path / "sample_submission.csv", index=False)
    pred = np.zeros((2, 70, 35, 4), dtype=np.float32)
    pred[1, 69, 34] = [45.0, 280.0, 1.5, -2.0]
    sub = build_submission(pred, np.array(["2024020100", "2024020101"]), tmp_path / "out.csv")
    assert sub.columns.tolist() == ["id", "RH", "T", "U", "V"]
    assert sub["id"].tolist() == sample["id"].tolist()
    assert sub.iloc[1, 1:].tolist() == [45.0, 280.0, 1.5, -2.0]
