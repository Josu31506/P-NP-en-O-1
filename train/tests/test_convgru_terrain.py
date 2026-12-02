import numpy as np
import pytest
import torch

from train.models import temporal_cnn
from train.models.convgru_terrain import ConvGRUCell, ConvGRUTerrain, ConvGRUTerrainNet
from train.utils.data import Split, Static


def test_convgru_cell_updates_spatial_state_and_backpropagates():
    cell = ConvGRUCell(4, 6)
    x = torch.randn(2, 4, 5, 7, requires_grad=True)
    hidden = torch.zeros(2, 6, 5, 7)
    out = cell(x, hidden)
    out.square().mean().backward()
    assert out.shape == hidden.shape
    assert torch.isfinite(out).all() and torch.isfinite(x.grad).all()


def test_missing_steps_do_not_advance_state_and_output_shape():
    net = ConvGRUTerrainNet(8, np.zeros((7, 70, 35), np.float32), window_hours=3)
    values = torch.randn(2, 3, 17, 13, 4)
    mask = torch.tensor([[True, False, True], [True, True, True]])
    changed = values.clone(); changed[0, 1] = 1000
    hour = torch.tensor([0., 9.])
    out1, out2 = net(values, mask, hour), net(changed, mask, hour)
    assert out1.shape == (2, 70, 35, 4)
    assert torch.allclose(out1[0], out2[0])
    assert torch.isfinite(out1).all()


def test_multilayer_convgru_preserves_missing_step_mask_and_uses_dropout():
    torch.manual_seed(7)
    net = ConvGRUTerrainNet(8, np.zeros((7, 70, 35), np.float32), window_hours=3,
                            recurrent_layers=2, dropout=0.2)
    values = torch.randn(2, 3, 17, 13, 4)
    mask = torch.tensor([[True, False, True], [True, True, True]])
    changed = values.clone(); changed[0, 1] = 1000
    hour = torch.tensor([0., 9.])
    net.eval()
    out1, out2 = net(values, mask, hour), net(changed, mask, hour)
    assert len(net.cells) == 2 and net.dropout.p == 0.2
    assert torch.allclose(out1[0], out2[0])
    assert out1.shape == (2, 70, 35, 4) and torch.isfinite(out1).all()


def test_single_layer_defaults_keep_legacy_st01_cell_layout():
    net = ConvGRUTerrainNet(8, np.zeros((7, 70, 35), np.float32), window_hours=3)
    assert hasattr(net, "cell") and not hasattr(net, "cells")
    assert not any(key.startswith("cells.") for key in net.state_dict())
    assert net.dropout.p == 0.0


def test_convgru_rejects_inactive_or_invalid_architecture_values():
    terrain = np.zeros((7, 70, 35), np.float32)
    with pytest.raises(ValueError, match="recurrent_layers"):
        ConvGRUTerrainNet(8, terrain, window_hours=3, recurrent_layers=4)
    with pytest.raises(ValueError, match="dropout"):
        ConvGRUTerrainNet(8, terrain, window_hours=3, dropout=0.5)


def test_one_epoch_fit_predict_checkpoint_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(temporal_cnn, "_terrain_bundle",
                        lambda split, terrain_set: (np.zeros((7, 70, 35), np.float32), [f"g{i}" for i in range(7)]))
    n=12; rng=np.random.default_rng(19)
    x=rng.normal(size=(n,17,13,4)).astype(np.float32); y=rng.normal(size=(n,70,35,4)).astype(np.float32)
    times=np.asarray([f"202404{i//24+1:02d}{i%24:02d}" for i in range(n)])
    static=Static(np.zeros((70,35),np.float32),np.arange(17,dtype=np.float32),np.arange(13,dtype=np.float32),
                  np.linspace(-5,5,70,dtype=np.float32),np.linspace(-5,5,35,dtype=np.float32))
    split=Split(x,times,static,y,np.arange(10),np.arange(10,12))
    model=ConvGRUTerrain(width=4,epochs=1,batch_size=5,val_frac=0,seed=1,device="cpu",window_hours=3)
    model.fit(split); pred=model.predict(split)
    path=tmp_path/"convgru.pt"; model.save(path); restored=ConvGRUTerrain.load(path)
    assert pred.shape==(2,70,35,4) and np.isfinite(pred).all()
    assert np.allclose(restored.predict(split),pred,atol=1e-6)
