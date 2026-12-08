"""CNN con features derivadas del relieve.

Misma CNN del starter, pero el decoder recibe, además del DEM normalizado y
los 8 canales `static` aprendidos, seis canales físicos calculados desde el
DEM: pendiente, orientación (sin/cos), curvatura, diferencia fino−grueso y
relieve local. La idea viene del diagnóstico: U/V empeoran en valles y laderas
empinadas, donde un DEM escalar no alcanza a describir la geometría.

El contrato y los hiperparámetros son idénticos a `CNN`; hereda su loop de
entrenamiento y solo cambia la red y la inicialización de los buffers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn import CNN

if TYPE_CHECKING:
    from train.utils.data import Split

TERRAIN_FEATURES = (
    "slope",
    "aspect_sin",
    "aspect_cos",
    "curvature",
    "dem_diff",
    "local_relief",
)
N_TERRAIN = len(TERRAIN_FEATURES)

M_PER_DEG_LAT = 110_540.0
M_PER_DEG_LON = 111_320.0


def _standardize(a: np.ndarray) -> np.ndarray:
    """Estandariza y recorta colas para que un pico no domine el entrenamiento."""
    a = np.asarray(a, dtype=np.float64)
    sd = float(a.std()) + 1e-6
    return np.clip((a - float(a.mean())) / sd, -4.0, 4.0).astype(np.float32)


def terrain_features(static) -> np.ndarray:
    """Devuelve (1, 6, 70, 35) con las features derivadas del DEM."""
    dem = np.asarray(static.dem, dtype=np.float64)
    lats = np.asarray(static.wrf_lats, dtype=np.float64)
    lons = np.asarray(static.wrf_lons, dtype=np.float64)

    gy_deg, gx_deg = np.gradient(dem, lats, lons)
    m_per_deg_lon = M_PER_DEG_LON * np.cos(np.radians(lats))[:, None]
    gy = gy_deg / M_PER_DEG_LAT
    gx = gx_deg / m_per_deg_lon

    slope = np.hypot(gx, gy)
    aspect = (np.degrees(np.arctan2(-gx, -gy)) + 360.0) % 360.0
    aspect_rad = np.radians(aspect)

    d2y, _ = np.gradient(gy, lats, lons)
    _, d2x = np.gradient(gx, lats, lons)
    curvature = d2y + d2x

    pad = np.pad(dem, 1, mode="edge")
    local_max = np.full_like(dem, -np.inf)
    local_min = np.full_like(dem, np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = pad[1 + dy:1 + dy + dem.shape[0], 1 + dx:1 + dx + dem.shape[1]]
            local_max = np.maximum(local_max, w)
            local_min = np.minimum(local_min, w)
    local_relief = local_max - local_min

    # DEM grueso re-muestreado a la grilla fina, para medir el detalle que falta.
    lat_g, lon_g = np.meshgrid(
        np.asarray(static.gfs_lats, dtype=np.float64),
        np.asarray(static.gfs_lons, dtype=np.float64),
        indexing="ij",
    )
    gy_g = (lat_g - lats[0]) / (lats[-1] - lats[0]) * 2.0 - 1.0
    gx_g = (lon_g - lons[0]) / (lons[-1] - lons[0]) * 2.0 - 1.0
    grid_g = torch.tensor(np.stack([gx_g, gy_g], -1)[None], dtype=torch.float32)

    lat_f, lon_f = np.meshgrid(lats, lons, indexing="ij")
    gfs_lats = np.asarray(static.gfs_lats, dtype=np.float64)
    gfs_lons = np.asarray(static.gfs_lons, dtype=np.float64)
    gy_f = (lat_f - gfs_lats[0]) / (gfs_lats[-1] - gfs_lats[0]) * 2.0 - 1.0
    gx_f = (lon_f - gfs_lons[0]) / (gfs_lons[-1] - gfs_lons[0]) * 2.0 - 1.0
    grid_f = torch.tensor(np.stack([gx_f, gy_f], -1)[None], dtype=torch.float32)

    dem_t = torch.as_tensor(dem, dtype=torch.float32)[None, None]
    with torch.no_grad():
        dem_g = F.grid_sample(
            dem_t, grid_g, mode="bilinear", align_corners=True, padding_mode="border"
        )
        dem_g_fine = F.grid_sample(
            dem_g, grid_f, mode="bilinear", align_corners=True, padding_mode="border"
        )
    dem_diff = dem - dem_g_fine.numpy()[0, 0]

    feats = np.stack(
        [
            _standardize(slope),
            np.sin(aspect_rad).astype(np.float32),
            np.cos(aspect_rad).astype(np.float32),
            _standardize(curvature),
            _standardize(dem_diff),
            _standardize(local_relief),
        ],
        axis=0,
    ).astype(np.float32)
    return feats[None]


class Net(nn.Module):
    """Igual que la CNN, con `terrain` concatenado antes del decoder."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(14, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.register_buffer("terrain", torch.zeros(1, N_TERRAIN, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(width + 9 + N_TERRAIN, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 4, 1),
        )

    def forward(self, x: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        hh = tf[..., None, None].expand(b, tf.shape[1], 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(b, -1, -1, -1), align_corners=True)
        f = torch.cat(
            [
                f,
                self.dem.expand(b, -1, -1, -1),
                self.static.expand(b, -1, -1, -1),
                self.terrain.expand(b, -1, -1, -1),
            ],
            1,
        )
        return self.dec(f).permute(0, 2, 3, 1)


class CNNTerrain(CNN):
    """CNN con relieve derivado; mismos hiperparámetros que `CNN`."""

    PROGRESS_NAME = "cnn_terrain"

    def _make_net(self) -> Net:
        return Net(self.width)

    def _set_static(self, split: "Split", dev: str) -> None:
        super()._set_static(split, dev)
        feats = terrain_features(split.static)
        self.net_.terrain.copy_(torch.as_tensor(feats, dtype=torch.float32, device=dev))
