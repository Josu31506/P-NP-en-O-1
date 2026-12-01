import numpy as np
import torch

from train.models import temporal_cnn
from train.models.temporal_cnn import TemporalCNN, TemporalTerrainNet
from train.utils.data import Split, Static


def test_temporal_network_forward_backward_and_parameter_scaling():
    terrain = np.zeros((7, 70, 35), dtype=np.float32)
    three = TemporalTerrainNet(8, 3, terrain, use_availability_mask=True)
    six = TemporalTerrainNet(8, 6, terrain, use_availability_mask=True)
    values = torch.randn(2, 3, 17, 13, 4, requires_grad=True)
    mask = torch.tensor([[1, 0, 1], [1, 1, 1]], dtype=torch.bool)
    output = three(values, mask, torch.tensor([0., 12.]))
    output.square().mean().backward()
    assert output.shape == (2, 70, 35, 4)
    assert torch.isfinite(output).all() and torch.isfinite(values.grad).all()
    assert sum(p.numel() for p in six.parameters()) > sum(p.numel() for p in three.parameters())


def test_one_epoch_fit_predict_save_load_uses_train_only_statistics(monkeypatch, tmp_path):
    monkeypatch.setattr(temporal_cnn, "_terrain_bundle",
                        lambda split, terrain_set: (np.zeros((7, 70, 35), dtype=np.float32), [f"g{i}" for i in range(7)]))
    n = 12
    rng = np.random.default_rng(9)
    x = rng.normal(size=(n, 17, 13, 4)).astype(np.float32)
    y = rng.normal(size=(n, 70, 35, 4)).astype(np.float32)
    times = np.asarray([f"202404{i//24+1:02d}{i%24:02d}" for i in range(n)])
    static = Static(np.zeros((70,35),np.float32),np.arange(17,dtype=np.float32),np.arange(13,dtype=np.float32),
                    np.linspace(-5,5,70,dtype=np.float32),np.linspace(-5,5,35,dtype=np.float32))
    split = Split(x, times, static, y, np.arange(10), np.arange(10,12))
    model = TemporalCNN(width=4, epochs=1, batch_size=5, val_frac=0, seed=2, device="cpu", window_hours=3)
    model.fit(split)
    assert np.array_equal(model.mu_x_, x[:10].mean(axis=(0,1,2)).astype(np.float32))
    prediction = model.predict(split)
    assert prediction.shape == (2,70,35,4) and np.isfinite(prediction).all()
    path = tmp_path / "temporal.pt"; model.save(path)
    restored = TemporalCNN.load(path)
    assert np.allclose(restored.predict(split), prediction, atol=1e-6)
