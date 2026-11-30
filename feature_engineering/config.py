"""Configuración reproducible; umbrales heurísticos, no calibrados para los Andes."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class TerrainConfig:
    windows: tuple[int, ...] = (3, 5, 9, 15)
    local_window: int = 3
    regional_window: int = 15
    earth_radius_m: float = 6_371_008.8
    flat_gradient: float = 1e-8
    tpi_threshold: float = 1.0
    slope_flat_degrees: float = 2.0
    tri_flat_m: float = 50.0
    summit_laplacian: float = 0.0
    normalization_epsilon: float = 1e-12

    def __post_init__(self):
        if not self.windows or len(set(self.windows)) != len(self.windows):
            raise ValueError('windows debe contener tamaños únicos')
        for w in self.windows:
            if not isinstance(w, int) or isinstance(w, bool) or w < 3 or w % 2 != 1:
                raise ValueError('Las ventanas deben ser enteros impares >= 3')
        if self.local_window not in self.windows or self.regional_window not in self.windows:
            raise ValueError('Ventanas local y regional deben estar en windows')
        if self.local_window >= self.regional_window:
            raise ValueError('local_window debe ser menor que regional_window')
        for key, value in asdict(self).items():
            if isinstance(value, (float, int)) and not math.isfinite(value):
                raise ValueError(f'{key} debe ser finito')
        if min(self.earth_radius_m, self.tpi_threshold, self.normalization_epsilon) <= 0:
            raise ValueError('Radio, umbral TPI y epsilon deben ser positivos')
        if not 0 <= self.slope_flat_degrees < 90 or self.tri_flat_m < 0 or self.flat_gradient < 0:
            raise ValueError('Umbrales de pendiente, rugosidad o gradiente inválidos')
