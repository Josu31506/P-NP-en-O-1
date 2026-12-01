import numpy as np
import torch

from train.models.cnn_terrain import TerrainNet
from train.models.physics_guided_cnn import PhysicsGuidedCNN, PhysicsGuidedNet, build_network_for_mode


def test_none_mode_network_is_terrain_net_and_exact_forward():
    terrain=np.random.default_rng(2).normal(size=(7,70,35)).astype(np.float32)
    torch.manual_seed(9)
    baseline=TerrainNet(8,terrain)
    torch.manual_seed(9)
    candidate=build_network_for_mode(8,terrain,0)
    assert isinstance(candidate,TerrainNet)
    x=torch.randn(2,3,17,13,4)
    h=torch.tensor([0.,12.])
    assert torch.equal(candidate(x,h),baseline(x,h))


def test_dynamic_network_forward_backward_finite():
    terrain=np.random.default_rng(3).normal(size=(7,70,35)).astype(np.float32)
    model=build_network_for_mode(8,terrain,3)
    assert isinstance(model,PhysicsGuidedNet)
    x=torch.randn(2,3,17,13,4,requires_grad=True)
    dynamic=torch.randn(2,3,17,13,3,requires_grad=True)
    out=model(x,torch.tensor([0.,6.]),dynamic)
    assert out.shape==(2,70,35,4)
    loss=out.square().mean(); loss.backward()
    assert torch.isfinite(out).all() and torch.isfinite(x.grad).all() and torch.isfinite(dynamic.grad).all()


def test_orographic_decoder_channels_forward():
    terrain=np.zeros((7,70,35),dtype=np.float32)
    model=build_network_for_mode(8,terrain,0,dynamic_wrf_channels=5)
    x=torch.randn(1,3,17,13,4)
    dynamic=torch.empty(1,3,17,13,0)
    wrf=torch.randn(1,3,70,35,5)
    assert model(x,torch.tensor([12.]),dynamic,wrf).shape==(1,70,35,4)


def test_dynamic_checkpoint_roundtrip(tmp_path):
    model=PhysicsGuidedCNN(width=8,epochs=1,batch_size=2,device="cpu",dynamic_features="wind")
    terrain=np.zeros((7,70,35),dtype=np.float32)
    model.net_=PhysicsGuidedNet(8,terrain,7)
    model.feature_names_=[f"terrain_{i}" for i in range(7)]
    model.mu_x_=np.zeros(4,dtype=np.float32);model.sd_x_=np.ones(4,dtype=np.float32)
    model.clim_=np.zeros((24,70,35,4),dtype=np.float32);model.anom_sd_=np.ones(4,dtype=np.float32)
    model.dynamic_mean_=np.zeros(7,dtype=np.float32);model.dynamic_scale_=np.ones(7,dtype=np.float32)
    path=tmp_path/"model.pt";model.save(path)
    loaded=PhysicsGuidedCNN.load(path)
    assert isinstance(loaded.net_,PhysicsGuidedNet)
    for name,value in model.net_.state_dict().items(): assert torch.equal(value.cpu(),loaded.net_.state_dict()[name].cpu())
