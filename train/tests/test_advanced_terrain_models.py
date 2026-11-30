from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from train.models import MODELS
from train.models.resnet_terrain import ResNetTerrain, ResNetTerrainNet
from train.models.terrain_advanced import ResidualBlock2d, geospatial_coordinates
from train.models.terrain_transformer import TerrainTransformer, TerrainTransformerNet
from train.utils.data import Split, Static


@pytest.fixture
def static():
    return Static(
        dem=np.zeros((70, 35), dtype=np.float32),
        gfs_lats=np.linspace(-7.0, -11.0, 17, dtype=np.float32),
        gfs_lons=np.linspace(-79.0, -76.0, 13, dtype=np.float32),
        wrf_lats=np.linspace(-10.0, -8.0, 70, dtype=np.float32),
        wrf_lons=np.linspace(-78.0, -77.0, 35, dtype=np.float32),
    )


def _inputs(batch=2):
    rng = np.random.default_rng(44)
    x = torch.tensor(rng.normal(size=(batch, 3, 17, 13, 4)), dtype=torch.float32)
    hour = torch.arange(batch, dtype=torch.float32) * 5
    return x, hour


def _network_inputs(static):
    grid, positions = geospatial_coordinates(static)
    return np.zeros((7, 70, 35), dtype=np.float32), grid, positions


def test_registry_keeps_existing_models_and_registers_advanced_architectures():
    assert MODELS["resnet_terrain"] is ResNetTerrain
    assert MODELS["terrain_transformer"] is TerrainTransformer
    for existing in ("cnn", "cnn_terrain", "unet", "vae", "vae_cnn"):
        assert existing in MODELS


def test_residual_block_preserves_identity_shape_and_finite_gradients():
    block = ResidualBlock2d(8, normalization="none")
    with torch.no_grad():
        block.conv1.weight.zero_(); block.conv1.bias.zero_()
        block.conv2.weight.zero_(); block.conv2.bias.zero_()
    x = torch.randn(2, 8, 9, 7, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    torch.testing.assert_close(y, F.gelu(x))
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in block.parameters())


@pytest.mark.parametrize("position", ["geographic", "learned_2d"])
def test_transformer_forward_backward_and_positional_encodings(static, position):
    terrain, grid, coords = _network_inputs(static)
    model = TerrainTransformerNet(16, 4, 1, 2, 8, 1, 0.0, position,
                                  terrain, grid, coords)
    x, hour = _inputs()
    y = model(x, hour)
    assert y.shape == (2, 70, 35, 4)
    assert torch.isfinite(y).all()
    y.mean().backward()
    assert model.spatial.grad is not None and torch.isfinite(model.spatial.grad).all()
    assert model.transformer.layers[0].self_attn.in_proj_weight.grad is not None


def test_transformer_rejects_non_divisible_embedding(static):
    terrain, grid, coords = _network_inputs(static)
    with pytest.raises(ValueError, match="divisible"):
        TerrainTransformerNet(15, 4, 1, 2, 8, 1, 0.0, "geographic", terrain, grid, coords)


def test_resnet_forward_backward_and_geographic_grid_orientation(static):
    terrain, grid, coords = _network_inputs(static)
    model = ResNetTerrainNet(8, 1, 1, "groupnorm", 0.0, terrain, grid, coords)
    x, hour = _inputs()
    y = model(x, hour)
    assert y.shape == (2, 70, 35, 4) and torch.isfinite(y).all()
    y.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())

    # grid_sample coordinate direction follows the stored row order: GFS latitude descends.
    field = torch.arange(17, dtype=torch.float32).view(1, 1, 17, 1).expand(1, 1, 17, 13)
    sampled = F.grid_sample(field, torch.as_tensor(grid), align_corners=True, padding_mode="border")
    assert sampled[0, 0, 0, 0] > sampled[0, 0, -1, 0]


@pytest.mark.parametrize("model_cls,kwargs", [
    (ResNetTerrain, {"width": 4, "encoder_blocks": 1, "decoder_blocks": 1}),
    (TerrainTransformer, {"embedding_dim": 8, "attention_heads": 2,
                          "transformer_layers": 1, "decoder_width": 4, "decoder_blocks": 1}),
])
def test_synthetic_training_checkpoint_and_physical_prediction_roundtrip(
        static, monkeypatch, tmp_path, model_cls, kwargs):
    from train.models import terrain_advanced

    monkeypatch.setattr(terrain_advanced, "_terrain_bundle",
                        lambda split, name: (np.zeros((7, 70, 35), dtype=np.float32),
                                             [f"f{i}" for i in range(7)]))
    rng = np.random.default_rng(12)
    n = 4
    times = np.array([f"20240201{h:02d}" for h in range(n)])
    split = Split(rng.normal(size=(n, 17, 13, 4)).astype(np.float32), times, static,
                  rng.normal(loc=270, scale=3, size=(n, 70, 35, 4)).astype(np.float32))
    model = model_cls(**kwargs, epochs=1, batch_size=2, val_frac=0.0, seed=3, device="cpu")
    model.fit(split)
    prediction = model.predict(split)
    assert prediction.shape == (n, 70, 35, 4) and np.isfinite(prediction).all()
    path = tmp_path / "model.pt"
    model.save(path)
    restored = model_cls.load(path)
    np.testing.assert_array_equal(prediction, restored.predict(split))


def test_training_transforms_use_only_train_indices(static, monkeypatch):
    from train.models import terrain_advanced

    monkeypatch.setattr(terrain_advanced, "_terrain_bundle",
                        lambda split, name: (np.zeros((7, 70, 35), dtype=np.float32),
                                             [f"f{i}" for i in range(7)]))
    rng=np.random.default_rng(2); n=4
    times=np.array([f"20240201{h:02d}" for h in range(n)])
    x=rng.normal(size=(n,17,13,4)).astype(np.float32)
    y=rng.normal(size=(n,70,35,4)).astype(np.float32)
    x[2:]=1e6; y[2:]=1e6
    split=Split(x,times,static,y,train_idx=np.array([0,1]),eval_idx=np.array([2,3]))
    model=ResNetTerrain(width=4,encoder_blocks=1,decoder_blocks=1,epochs=1,
                        batch_size=2,val_frac=0.0,seed=1,device="cpu")
    model.fit(split)
    np.testing.assert_allclose(model.mu_x_,x[:2].mean(axis=(0,1,2)))
    assert np.max(model.clim_) < 1e5


def test_seeded_initial_fit_is_reproducible(static, monkeypatch):
    from train.models import terrain_advanced

    monkeypatch.setattr(terrain_advanced, "_terrain_bundle",
                        lambda split, name: (np.zeros((7, 70, 35), dtype=np.float32),
                                             [f"f{i}" for i in range(7)]))
    rng=np.random.default_rng(1); n=3
    split=Split(rng.normal(size=(n,17,13,4)).astype(np.float32),
                np.array([f"20240201{h:02d}" for h in range(n)]), static,
                rng.normal(size=(n,70,35,4)).astype(np.float32))
    cfg=dict(width=4,encoder_blocks=1,decoder_blocks=1,epochs=1,batch_size=2,
             val_frac=0.0,seed=19,device="cpu")
    first=ResNetTerrain(**cfg); first.fit(split); a=first.predict(split)
    second=ResNetTerrain(**cfg); second.fit(split); b=second.predict(split)
    np.testing.assert_array_equal(a,b)
