"""Registro de modelos: nombre -> clase."""

from train.models.base import Model
from train.models.climatology import Climatology
from train.models.cnn import CNN
from train.models.cnn_terrain import CNNTerrain
from train.models.cnn_terrain_season import CNNTerrainSeason
from train.models.cnn_terrain_doy import CNNTerrainDOY
from train.models.unet import UNetModel
from train.models.vae import VAE
from train.models.vae_cnn import VAECNN
from train.models.vae_per_var import VAEPerVar
from train.models.lightgbm_downscaler import LightGBMDownscaler
from train.models.convlstm import ConvLSTM
from train.models.fno import FNO

MODELS = {
    "climatology": Climatology,
    "cnn": CNN,
    "cnn_terrain": CNNTerrain,
    "cnn_terrain_season": CNNTerrainSeason,
    "cnn_terrain_doy": CNNTerrainDOY,
    "unet": UNetModel,
    "vae": VAE,
    "vae_cnn": VAECNN,
    "vae_per_var": VAEPerVar,
    "lightgbm": LightGBMDownscaler,
    "convlstm": ConvLSTM,
    "fno": FNO,
}

__all__ = [
    "Model", "Climatology", "CNN", "CNNTerrain", "CNNTerrainSeason", "CNNTerrainDOY",
    "UNetModel", "VAE", "VAECNN", "VAEPerVar", "LightGBMDownscaler",
    "ConvLSTM", "FNO", "MODELS",
]
