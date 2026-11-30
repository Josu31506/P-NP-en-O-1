"""Registro de modelos: nombre -> clase."""

from train.models.base import Model
from train.models.climatology import Climatology
from train.models.cnn import CNN
from train.models.unet import UNetModel
from train.models.vae import VAE
from train.models.vae_cnn import VAECNN

MODELS = {
    "climatology": Climatology,
    "cnn": CNN,
    "unet": UNetModel,
    "vae": VAE,
    "vae_cnn": VAECNN,
}

__all__ = ["Model", "Climatology", "CNN", "UNetModel", "VAE", "VAECNN", "MODELS"]
