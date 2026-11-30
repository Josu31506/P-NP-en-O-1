"""Feature engineering topográfico independiente del modelo meteorológico."""
from .config import TerrainConfig
from .terrain_features import load_static, compute_terrain_features
from .landform_classifier import classify_landforms, CLASS_DEFINITIONS


def calculate_features(*args, **kwargs):
    from .build_features import calculate_features as calculate
    return calculate(*args, **kwargs)


def load_features(*args, **kwargs):
    from .build_features import load_features as load
    return load(*args, **kwargs)


__all__ = ['TerrainConfig', 'load_static', 'compute_terrain_features',
           'classify_landforms', 'CLASS_DEFINITIONS', 'calculate_features', 'load_features']
