"""Referencia geomorfológica heurística, exhaustiva y mutuamente excluyente."""
import numpy as np
from .config import TerrainConfig
from .terrain_features import standardize

CLASS_DEFINITIONS = {
    0: {'name': 'Terreno plano', 'description': 'Posición neutra, baja pendiente y TRI local bajo.'},
    1: {'name': 'Fondo de valle', 'description': 'Posición regional baja sin prominencia local.'},
    2: {'name': 'Depresión local', 'description': 'Posición local baja dentro de entorno regional no bajo.'},
    3: {'name': 'Ladera inferior', 'description': 'Prominencia local dentro de posición regional baja.'},
    4: {'name': 'Ladera intermedia', 'description': 'Posición neutra con pendiente o rugosidad.'},
    5: {'name': 'Ladera superior', 'description': 'Posición regional alta sin cresta ni meseta.'},
    6: {'name': 'Cresta', 'description': 'Prominencia local sin cumplir regla de cima.'},
    7: {'name': 'Cima', 'description': 'Prominencia local y regional, laplaciano negativo.'},
    8: {'name': 'Meseta', 'description': 'Posición regional alta, local neutra y superficie suave.'},
}


def classify_landforms(maps, config=TerrainConfig()):
    """TPI estandarizado espacialmente; ver tabla de decisión en README."""
    keys = [f'tpi_{config.local_window}', f'tpi_{config.regional_window}',
            'slope_degrees', f'tri_{config.local_window}', 'laplacian']
    arrays = [np.asarray(maps[k]) for k in keys]
    if any(a.ndim != 2 or a.shape != arrays[0].shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Mapas deben ser matrices finitas de igual dimensión')
    local = standardize(arrays[0], config.normalization_epsilon)[0]
    regional = standardize(arrays[1], config.normalization_epsilon)[0]
    t = config.tpi_threshold
    lo, hi = local < -t, local > t
    rlo, rhi = regional < -t, regional > t
    neutral = ~(lo | hi)
    smooth = (arrays[2] <= config.slope_flat_degrees) & (arrays[3] <= config.tri_flat_m)
    result = np.full(local.shape, 4, dtype=np.uint8)
    masks = {
        0: ~(rlo | rhi) & neutral & smooth,
        1: rlo & ~hi,
        2: ~rlo & lo,
        3: rlo & hi,
        5: rhi & neutral & ~smooth,
        6: ~rlo & hi & ~(rhi & (arrays[4] < config.summit_laplacian)),
        7: rhi & hi & (arrays[4] < config.summit_laplacian),
        8: rhi & neutral & smooth,
    }
    for label, mask in masks.items():
        result[mask] = label
    onehot = np.eye(9, dtype=np.uint8)[result]
    counts = np.bincount(result.ravel(), minlength=9)
    distribution = [dict(class_id=i, **CLASS_DEFINITIONS[i], count=int(counts[i]),
                         percentage=float(100 * counts[i] / result.size)) for i in range(9)]
    return result, onehot, distribution
