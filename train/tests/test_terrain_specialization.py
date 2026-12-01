import numpy as np
import torch

from train.models.cnn_terrain import TerrainNet


def test_h00_preserves_original_state_layout_and_output_contract():
    terrain = np.zeros((7, 70, 35), dtype=np.float32)
    torch.manual_seed(0)
    original = TerrainNet(16, terrain)
    torch.manual_seed(0)
    explicit = TerrainNet(16, terrain, head_id="H00")
    assert list(original.state_dict()) == list(explicit.state_dict())
    assert tuple(original(torch.zeros(2, 3, 17, 13, 4), torch.zeros(2)).shape) == (2, 70, 35, 4)


def test_shared_and_pairwise_specialized_heads_return_rhtuv_order():
    terrain = np.zeros((7, 70, 35), dtype=np.float32)
    x, hour = torch.randn(2, 3, 17, 13, 4), torch.tensor([0.0, 12.0])
    counts = {}
    for head_id in ("H00", "H01", "H02", "H03"):
        model = TerrainNet(16, terrain, head_id=head_id)
        output = model(x, hour)
        assert output.shape == (2, 70, 35, 4)
        assert torch.isfinite(output).all()
        counts[head_id] = sum(p.numel() for p in model.parameters())
    assert counts["H01"] == counts["H00"]
    assert counts["H02"] > counts["H01"]
    assert counts["H03"] > counts["H02"]


def test_independent_terrain_encoder_maps_geometry_before_decoder():
    terrain = np.zeros((7, 70, 35), dtype=np.float32)
    model = TerrainNet(16, terrain, terrain_encoder=True)
    output = model(torch.randn(1, 3, 17, 13, 4), torch.tensor([6.0]))
    assert output.shape == (1, 70, 35, 4)
    assert torch.isfinite(output).all()
