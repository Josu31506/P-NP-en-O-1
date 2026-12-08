"""Modelo de viento a escala fina con target de incremento (WRF - GFS).

Motivación (diagnóstico estructural de U/V):

* El error de viento del ensamble es de *patrón* (corr ~0.82), no de escala:
  recalibrar apenas mejora, así que el techo está en la información.
* El GFS crudo remuestreado es peor que la climatología (ratio U 1.45, V 1.84)
  por el sesgo de altura/grilla. La red debe aprender ese sesgo usando el
  terreno.
* La CNN base codifica el GFS a 17x13 y solo ve el terreno al decodificar, así
  que la interacción viento×terreno a escala fina es indirecta.

`NetWindFine` trabaja **a 70x35 desde la entrada**: remuestrea los 3 lags de
GFS (12 canales) y concatena DEM + derivadas de terreno + hora, y predice el
incremento `WRF - GFS_up` (normalizado). Al predecir se reañade el baseline
GFS remuestreado. El target de incremento es más estacionario entre estaciones
que la anomalía absoluta, lo que debería transferir mejor al período de test.

Contrato idéntico a `CNN` (fit/predict/save/load). Se reutiliza todo el loop de
entrenamiento sustituyendo `split.Y` por el incremento en `fit`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn import CNN
from train.models.cnn_terrain import N_TERRAIN, terrain_features

if TYPE_CHECKING:
    from train.utils.data import Split


def _gfs_up(x: np.ndarray) -> np.ndarray:
    """(n,17,13,4) -> (n,70,35,4) por interpolación bilineal."""
    t = torch.as_tensor(np.asarray(x, dtype=np.float32)).permute(0, 3, 1, 2)
    t = F.interpolate(t, size=(70, 35), mode="bilinear", align_corners=True)
    return t.permute(0, 2, 3, 1).numpy()


class NetWindFine(nn.Module):
    """GFS 3 lags (70x35) + DEM + terreno + hora -> incremento normalizado."""

    def __init__(self, width: int = 48, n_out: int = 4, dropout: float = 0.0):
        super().__init__()
        self.width = int(width)
        cin = 12 + 1 + N_TERRAIN + 2  # GFS lags + DEM + terreno + hora
        layers = [nn.Conv2d(cin, self.width, 3, padding=1), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout2d(float(dropout)))
        layers += [nn.Conv2d(self.width, self.width, 3, padding=1), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout2d(float(dropout)))
        layers += [nn.Conv2d(self.width, self.width, 3, padding=1), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout2d(float(dropout)))
        layers.append(nn.Conv2d(self.width, n_out, 1))
        self.body = nn.Sequential(*layers)
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.register_buffer("terrain", torch.zeros(1, N_TERRAIN, 70, 35))

    def forward(self, x: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        # x: (B, n_lags, 17, 13, 4) normalizado -> (B, 12, 17, 13)
        g = x.permute(0, 1, 4, 2, 3).reshape(b, -1, 17, 13)
        g = F.interpolate(g, size=(70, 35), mode="bilinear", align_corners=True)
        hh = tf[..., None, None].expand(b, tf.shape[1], 70, 35)
        f = torch.cat(
            [g, self.dem.expand(b, -1, -1, -1), self.terrain.expand(b, -1, -1, -1), hh],
            dim=1,
        )
        return self.body(f).permute(0, 2, 3, 1)


class CNNWindFine(CNN):
    """CNN con target de incremento WRF-GFS y procesamiento a escala fina."""

    PROGRESS_NAME = "cnn_wind_fine"

    def __init__(
        self,
        width: int = 48,
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
        increment_base: str = "gfs",
        dropout: float = 0.0,
        input_noise_std: float = 0.0,
        mixup_alpha: float = 0.0,
        recency_tau: float | None = None,
        recency_floor: float = 0.0,
        recency_vars: tuple[str, ...] | None = None,
    ):
        super().__init__(
            width=width,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            val_frac=val_frac,
            seed=seed,
            device=device,
            recency_tau=recency_tau,
            recency_floor=recency_floor,
            recency_vars=recency_vars,
            input_noise_std=input_noise_std,
            dropout=dropout,
            mixup_alpha=mixup_alpha,
        )
        if increment_base not in ("gfs", "clim", "mix"):
            raise ValueError("increment_base debe ser gfs, clim o mix")
        self.increment_base = increment_base
        self.config["increment_base"] = self.increment_base

    def _make_net(self) -> NetWindFine:
        return NetWindFine(self.width, n_out=4, dropout=self.dropout)

    def _set_static(self, split: "Split", dev: str) -> None:
        st = split.static
        dem = (st.dem - st.dem.mean()) / (st.dem.std() + 1e-6)
        self.net_.dem.copy_(
            torch.tensor(dem, dtype=torch.float32, device=dev)[None, None]
        )
        terr = torch.as_tensor(terrain_features(st), dtype=torch.float32, device=dev)
        self.net_.terrain.copy_(terr)

    def _baseline(self, X: np.ndarray, clim_h: np.ndarray | None = None) -> np.ndarray:
        """Baseline del incremento: GFS_up, climatología o mezcla 50/50."""
        gfs = _gfs_up(X)
        if self.increment_base == "gfs":
            return gfs
        if self.increment_base == "clim":
            if clim_h is None:
                raise ValueError("increment_base=clim requiere climatología por hora")
            return clim_h.astype(np.float32)
        if clim_h is None:
            raise ValueError("increment_base=mix requiere climatología por hora")
        return (0.5 * gfs + 0.5 * clim_h).astype(np.float32)

    def fit(self, split: "Split") -> None:
        if split.Y is None:
            raise ValueError("CNNWindFine necesita Y para entrenar")
        # Baseline por muestra. Para 'clim'/'mix' se usa la climatología del
        # train del fold (nunca el período evaluado).
        from train.utils.data import climatology, hour_of_day

        idx = split.train_indices
        clim_train = climatology(split.Y[idx], split.times[idx])
        h_all = hour_of_day(split.times)
        if self.increment_base == "gfs":
            base = _gfs_up(split.X)
        elif self.increment_base == "clim":
            base = clim_train[h_all].astype(np.float32)
        else:
            base = (0.5 * _gfs_up(split.X) + 0.5 * clim_train[h_all]).astype(np.float32)
        split_inc = replace(split, Y=(split.Y - base).astype(np.float32))
        super().fit(split_inc)

    def predict(self, split: "Split") -> np.ndarray:
        inc = super().predict(split)  # incremento predicho (no absoluto)
        idx = split.eval_indices
        if self.increment_base == "gfs":
            base = _gfs_up(split.X[idx])
        else:
            from train.utils.data import climatology, hour_of_day

            clim_train = climatology(split.Y[split.train_indices], split.times[split.train_indices])
            h_eval = hour_of_day(split.times[idx])
            if self.increment_base == "clim":
                base = clim_train[h_eval]
            else:
                base = 0.5 * _gfs_up(split.X[idx]) + 0.5 * clim_train[h_eval]
        return (inc + base).astype(np.float32)
