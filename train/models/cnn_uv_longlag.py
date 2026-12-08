"""Experto U/V con contexto temporal largo (más de 3 lags de GFS).

Hipótesis: el viento responde a forzamiento sinóptico de varias horas; los 3
lags actuales (3 h) pueden ser demasiado cortos. Este modelo es `CNNUVV2` con
las features GFS crudas y `n_lags` lags horarios, para aislar el efecto del
contexto temporal sobre U/V.
"""

from __future__ import annotations

import numpy as np

from train.models.cnn_uv_v2 import CNNUVV2


class CNNUVLongLag(CNNUVV2):
    PROGRESS_NAME = "cnn_uv_longlag"

    def __init__(
        self,
        width: int = 64,
        epochs: int = 25,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
        v_loss_weight: float = 1.0,
        use_div_vort: bool = False,
        n_lags: int = 6,
        out_vars: tuple[str, ...] | str = ("U", "V"),
    ):
        if use_div_vort:
            raise ValueError("CNNUVLongLag usa GFS crudo; use_div_vort no aplica")
        super().__init__(
            width=width, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, val_frac=val_frac, seed=seed, device=device,
            v_loss_weight=v_loss_weight, use_div_vort=False,
            n_lags=n_lags, out_vars=out_vars,
        )

    def _features(self, X: np.ndarray, times: np.ndarray, static) -> np.ndarray:
        """GFS crudo (4 canales por lag); sin anomalías ni dirección."""
        return X.astype(np.float32)

    def _in_channels(self) -> int:
        return self.n_lags * 4
