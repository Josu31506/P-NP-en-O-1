import numpy as np
import torch

from train.models.temporal_architectures import Conv3DTerrain, ConvLSTMTerrain


def test_conv_lstm_and_conv3d_use_same_causal_window_and_wrapped_grid(tmp_path):
    terrain = np.zeros((7, 70, 35), dtype=np.float32)
    values = torch.randn(2, 3, 17, 13, 4)
    availability = torch.tensor([[True, True, True], [False, True, True]])
    hour = torch.tensor([0.0, 3.0])
    for model_type in (ConvLSTMTerrain, Conv3DTerrain):
        model = model_type(width=8, epochs=1, batch_size=2, window_hours=3,
                           device="cpu", terrain_set="terrain_geometry")
        network = model._build_network(terrain)
        assert tuple(network.grid.shape) == (1, 70, 35, 2)
        result = network(values, availability, hour)
        assert tuple(result.shape) == (2, 70, 35, 4)
        assert torch.isfinite(result).all()
        model.net_ = network
        model.feature_names_ = [f"feature_{index}" for index in range(7)]
        model.mu_x_, model.sd_x_ = np.zeros(4, np.float32), np.ones(4, np.float32)
        model.clim_, model.anom_sd_ = np.zeros((24, 70, 35, 4), np.float32), np.ones(4, np.float32)
        model.clim_scale_ = np.ones(4, np.float32)
        model.history_X_ = np.zeros((1, 17, 13, 4), np.float32)
        model.history_times_ = np.array(["2024010100"])
        model.training_history_ = []
        checkpoint = tmp_path / f"{model_type.__name__}.pt"
        model.save(checkpoint)
        restored = model_type.load(checkpoint)
        assert tuple(restored.net_.grid.shape) == (1, 70, 35, 2)
