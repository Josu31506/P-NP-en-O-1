import numpy as np
import pytest
import torch

from train.models.temporal_cnn import TemporalCNN


@pytest.mark.parametrize("loss_id", ["L00", "L01", "L02", "L03"])
def test_loss_variants_are_finite_and_differentiable(loss_id):
    model = TemporalCNN(loss_id=loss_id, device="cpu")
    model.anom_sd_ = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    model.clim_scale_ = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    prediction = torch.randn(2, 3, 4, 4, requires_grad=True)
    target = torch.zeros_like(prediction)
    loss = model._training_loss(prediction, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()


def test_unknown_loss_id_is_rejected():
    with pytest.raises(ValueError, match="loss_id"):
        TemporalCNN(loss_id="L99")
