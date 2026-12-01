"""CNN con relieve derivado + día del año, sin anomalía GFS.

Aísla la señal estacional de `cnn_terrain_season`: mantiene la entrada GFS y
el decoder de `cnn_terrain`, y solo añade `sin/cos` del día del año a las
features temporales que ya tenía la CNN.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn_terrain import CNNTerrain
from train.utils.data import dayofyear_features

N_TIME = 4  # hora sin/cos + día del año sin/cos


class Net(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(12 + N_TIME, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.register_buffer("terrain", torch.zeros(1, 6, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(width + 9 + 6, width, 3, padding=1), nn.GELU(),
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


class CNNTerrainDOY(CNNTerrain):
    """Mismos hiperparámetros que `CNN`; solo cambian las features temporales."""

    PROGRESS_NAME = "cnn_terrain_doy"

    def _time_features(self, times: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [super()._time_features(times), dayofyear_features(times)], 1
        )

    def _make_net(self) -> Net:
        return Net(self.width)
