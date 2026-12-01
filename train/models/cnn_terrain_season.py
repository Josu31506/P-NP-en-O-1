"""CNN con relieve derivado + señal estacional y anomalía GFS explícita.

Sobre `cnn_terrain` añade dos cosas para el salto feb–jun → jul–ago:

- día del año codificado como `sin/cos` junto a la hora del día;
- cada variable GFS, además de su valor estandarizado, entra como anomalía
  respecto a la climatología horaria de GFS calculada solo con el train.

La arquitectura y los hiperparámetros son los mismos; cambia el ancho de la
primera convolución y las features de entrada.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn_terrain import CNNTerrain
from train.utils.data import climatology, dayofyear_features, hour_of_day

if TYPE_CHECKING:
    from train.utils.data import Split

N_TIME = 4  # hora sin/cos + día del año sin/cos
N_X = 8     # 4 GFS estandarizados + 4 anomalías GFS


class Net(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3 * N_X + N_TIME, width, 3, padding=1), nn.GELU(),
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
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 3 * N_X, 17, 13)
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


class CNNTerrainSeason(CNNTerrain):
    """Mismos hiperparámetros que `CNN`; entrada enriquecida."""

    PROGRESS_NAME = "cnn_terrain_season"

    def _time_features(self, times: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [super()._time_features(times), dayofyear_features(times)], 1
        )

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNNTerrainSeason necesita Y para entrenar")
        idx = split.train_indices
        n = len(idx)
        n_val = max(1, int(round(n * self.val_frac))) if self.val_frac > 0 and n >= 30 else 0
        fit_idx = idx[:n - n_val] if n_val else idx
        t = split.times[fit_idx]
        x_fit = split.X[fit_idx]
        self.clim_x_ = climatology(x_fit, t)
        anom_x = x_fit - self.clim_x_[hour_of_day(t)]
        self.sd_xa_ = anom_x.std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        super().fit(split)

    def _x(self, W: np.ndarray, dev: str, h: np.ndarray | None = None) -> torch.Tensor:
        if h is None:
            raise ValueError("CNNTerrainSeason necesita la hora para la anomalía GFS")
        raw = (W - self.mu_x_) / self.sd_x_
        anom = (W - self.clim_x_[h][:, None]) / self.sd_xa_
        both = np.concatenate([raw, anom], axis=-1).astype(np.float32)
        return torch.as_tensor(both, dtype=torch.float32, device=dev)

    def _extra_state(self) -> dict:
        return {"clim_x": self.clim_x_, "sd_xa": self.sd_xa_}

    def _restore_extra_state(self, ckpt: dict) -> None:
        self.clim_x_ = ckpt["clim_x"]
        self.sd_xa_ = ckpt["sd_xa"]

    def _make_net(self) -> Net:
        return Net(self.width)
