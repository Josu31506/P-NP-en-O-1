"""CNN con cabeza afín por celda y canal (estilo DeepESD / González-Abad).

La red base predice la anomalía normalizada `a` (b,70,35,4); esta cabeza aprende
una escala y un sesgo propios por celda y variable:

    a_out = scale[1,70,35,4] * a + bias[1,70,35,4]

Inicializada en identidad (scale=1, bias=0), así arranca idéntica al CNN base.
Hipótesis: una capa afín por punto mejora la extrapolación a extremos respecto a
una convolución pura, a coste mínimo.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from train.models.cnn import CNN, Net


class AffineNet(Net):
    def __init__(self, width: int = 64, n_out: int = 4, dropout: float = 0.0):
        super().__init__(width=width, n_out=n_out, dropout=dropout)
        self.affine_scale = nn.Parameter(torch.ones(1, 70, 35, n_out))
        self.affine_bias = nn.Parameter(torch.zeros(1, 70, 35, n_out))

    def forward(self, x: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        a = super().forward(x, tf)
        return a * self.affine_scale + self.affine_bias


class CNNAffine(CNN):
    """CNN base + cabeza afín por celda/canal (opcional vía `affine_head`)."""

    PROGRESS_NAME = "cnn_affine"

    def __init__(self, *args, affine_head: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.affine_head = bool(affine_head)
        self.config["affine_head"] = self.affine_head

    def _make_net(self):
        if self.affine_head:
            return AffineNet(self.width, dropout=self.dropout)
        return Net(self.width, dropout=self.dropout)
