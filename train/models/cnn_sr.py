"""CNN de super-resolución con contexto dilatado a 70x35.

Motivación arquitectónica (diagnóstico sobre el cache del ensamble):

* El `Net` base codifica a 17x13, sube a 70x35 con `grid_sample` bilineal y
  refina con solo 3 convoluciones. Su campo receptivo efectivo a resolución
  fina es de ~5 celdas más lo que aporte el encoder en 17x13 (~20 celdas).
* El residuo del ensamble tiene autocorrelación espacial 0.80-0.89 y se
  concentra en horas concretas (U/V a las 20-22 UTC), lo que sugiere
  estructura no local: canalización del viento por valles.
* Un corrector *lineal* no puede tocar U/V (lo empeora), así que la mejora,
  si existe, tiene que venir de interacciones no lineales de mayor alcance.

`NetSR` conserva el encoder 17x13 del `Net` pero sustituye la cabeza rasa por
una pila de bloques residuales con convoluciones dilatadas a 70x35. Las
dilataciones crecen el campo receptivo sin bajar resolución ni usar un grafo.

Contrato idéntico al de `CNN`: `forward(x, tf)` con `x` (B,n_lags,17,13,4) y
`tf` (B,2), devuelve (B,70,35,n_out). Reusa el entrenamiento de `CNN`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn import CNN


class NetSR(nn.Module):
    """GFS (t-2,t-1,t) + hora + DEM -> anomalía WRF (B,70,35,n_out)."""

    def __init__(
        self,
        width: int = 64,
        n_out: int = 4,
        full_width: int | None = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ):
        super().__init__()
        self.width = int(width)
        self.full_width = int(full_width) if full_width else int(width)
        self.dilations = tuple(int(d) for d in dilations)

        # Buffers que `CNN._set_static` rellena durante fit.
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))

        # Encoder a 17x13 (mismo tamaño de entrada que el Net base).
        self.enc = nn.Sequential(
            nn.Conv2d(14, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )

        # Upsample a 70x35 + mezcla, luego fusión con DEM.
        fw = self.full_width
        self.up_conv = nn.Conv2d(width, fw, 3, padding=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(fw + 1, fw, 3, padding=1), nn.GELU(),
        )

        # Bloques residuales dilatados: campo receptivo largo a 70x35.
        self.blocks = nn.ModuleList()
        for d in self.dilations:
            self.blocks.append(
                nn.Sequential(
                    nn.Conv2d(fw, fw, 3, padding=d, dilation=d), nn.GELU(),
                    nn.Conv2d(fw, fw, 3, padding=1), nn.GELU(),
                )
            )

        self.out = nn.Conv2d(fw, n_out, 1)

    def forward(self, x: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        hh = tf[..., None, None].expand(b, tf.shape[1], 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.interpolate(f, size=(70, 35), mode="bilinear", align_corners=False)
        f = self.up_conv(f)
        f = self.fuse(torch.cat([f, self.dem.expand(b, -1, -1, -1)], 1))
        for block in self.blocks:
            f = f + block(f)
        return self.out(f).permute(0, 2, 3, 1)


class CNNSR(CNN):
    """CNN con cabeza de super-resolución dilatada (mismo contrato que CNN)."""

    PROGRESS_NAME = "cnn_sr"

    def __init__(
        self,
        width: int = 64,
        full_width: int | None = 48,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        epochs: int = 25,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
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
        )
        self.full_width = int(full_width) if full_width else None
        self.dilations = tuple(int(d) for d in dilations)
        self.config.update({"full_width": self.full_width, "dilations": list(self.dilations)})

    def _make_net(self) -> NetSR:
        return NetSR(self.width, n_out=4, full_width=self.full_width, dilations=self.dilations)
