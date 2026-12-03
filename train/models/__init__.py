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
from train.models.lightgbm_v_anomaly import LightGBMVAnomaly
from train.models.convlstm import ConvLSTM
from train.models.fno import FNO
from train.models.cnn_specialists import CNNSpecialists
from train.models.cnn_specialists_fold_ensemble import CNNSpecialistsFoldEnsemble
from train.models.cnn_single_var import CNNSingleVar
from train.models.v_anomaly_cnn import VAnomalyCNN
from train.models.cnn_specialists_v_focus import CNNSpecialistsVFocus
from train.models.cnn_uv_v2 import CNNUVV2
from train.models.cnn_rt_anomaly import CNNRTAnomaly
from train.models.cnn_uv_longlag import CNNUVLongLag
from train.models.cnn_sr import CNNSR
from train.models.cnn_deep_sr import CNNDeepSR
from train.models.cnn_wind_fine import CNNWindFine
from train.models.cnn_affine import CNNAffine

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
    "lightgbm_v_anomaly": LightGBMVAnomaly,
    "convlstm": ConvLSTM,
    "fno": FNO,
    "cnn_specialists": CNNSpecialists,
    "cnn_specialists_fold_ensemble": CNNSpecialistsFoldEnsemble,
    "cnn_single_var": CNNSingleVar,
    "v_anomaly_cnn": VAnomalyCNN,
    "cnn_specialists_v_focus": CNNSpecialistsVFocus,
    "cnn_uv_v2": CNNUVV2,
    "cnn_rt_anomaly": CNNRTAnomaly,
    "cnn_uv_longlag": CNNUVLongLag,
    "cnn_sr": CNNSR,
    "cnn_deep_sr": CNNDeepSR,
    "cnn_wind_fine": CNNWindFine,
    "cnn_affine": CNNAffine,
}

__all__ = [
    "Model", "Climatology", "CNN", "CNNTerrain", "CNNTerrainSeason", "CNNTerrainDOY",
    "UNetModel", "VAE", "VAECNN", "VAEPerVar", "LightGBMDownscaler", "LightGBMVAnomaly",
    "ConvLSTM", "FNO", "CNNSpecialists", "CNNSpecialistsVFocus", "CNNSingleVar",
    "CNNSpecialistsFoldEnsemble", "VAnomalyCNN", "CNNUVV2", "CNNRTAnomaly",
    "CNNUVLongLag", "CNNSR", "CNNDeepSR", "CNNWindFine", "CNNAffine", "MODELS",
]
