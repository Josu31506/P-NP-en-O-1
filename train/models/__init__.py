"""Registro de modelos: nombre -> clase."""

from train.models.base import Model
from train.models.climatology import Climatology
from train.models.cnn import CNN
from train.models.cnn_terrain import CNNTerrain
from train.models.resnet_terrain import ResNetTerrain
from train.models.terrain_transformer import TerrainTransformer
from train.models.unet import UNetModel
from train.models.vae import VAE
from train.models.vae_cnn import VAECNN

MODELS = {
    "climatology": Climatology,
    "cnn": CNN,
    "cnn_terrain": CNNTerrain,
    "resnet_terrain": ResNetTerrain,
    "terrain_transformer": TerrainTransformer,
    "unet": UNetModel,
    "vae": VAE,
    "vae_cnn": VAECNN,
}

__all__ = ["Model", "Climatology", "CNN", "CNNTerrain", "ResNetTerrain",
           "TerrainTransformer", "UNetModel", "VAE", "VAECNN", "MODELS"]
