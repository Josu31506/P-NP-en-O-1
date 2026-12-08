"""Backbone de super-resolución profundo con camino base + refinamiento residual.

Motivación (diagnóstico de `cnn_sr`): un cabezal profundo a 70x35 con
dilataciones grandes mejoró la pérdida de entrenamiento pero **empeoró todas las
variables** (T sobre todo), porque destruyó la componente de gran escala que la
CNN base sí captura.

Diseño de `NetDeepSR`:

* **Camino base** idéntico al `Net` de la CNN (encoder 17x13 -> grid_sample ->
  decoder con DEM + campo estático aprendido). Es el que ya funciona y preserva
  T / gran escala.
* **Rama de refinamiento** a 70x35: convoluciones residuales con dilataciones
  moderadas (1, 2), sin salto brusco a 8. La última capa está inicializada en
  cero, así que al inicio `salida = base` y el refinamiento solo puede sumar si
  reduce la pérdida.

Contrato idéntico a `CNN`: `forward(x, tf)` con `x` (B,n_lags,17,13,4) y `tf`
(B,2). Reusa todo el entrenamiento de `CNN`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn import CNN


def _parse_dilations(v) -> tuple[int, ...]:
    if isinstance(v, str):
        return tuple(int(x.strip()) for x in v.split(",") if x.strip())
    return tuple(int(x) for x in v)


class _ResBlock(nn.Module):
    """Bloque residual con dilatación moderada a resolución completa."""

    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class NetDeepSR(nn.Module):
    """GFS (t-2,t-1,t) + hora + DEM -> anomalía WRF (B,70,35,n_out)."""

    def __init__(
        self,
        width: int = 64,
        n_out: int = 4,
        refine_width: int = 48,
        dilations: tuple[int, ...] = (1, 2, 1, 2),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.width = int(width)
        self.refine_width = int(refine_width)
        self.dilations = _parse_dilations(dilations)

        # Buffers que `CNN._set_static` rellena durante fit.
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))

        enc = [nn.Conv2d(14, self.width, 3, padding=1), nn.GELU()]
        if dropout > 0:
            enc.append(nn.Dropout2d(float(dropout)))
        enc += [nn.Conv2d(self.width, self.width, 3, padding=1), nn.GELU()]
        if dropout > 0:
            enc.append(nn.Dropout2d(float(dropout)))
        self.enc = nn.Sequential(*enc)

        dec = [nn.Conv2d(self.width + 9, self.width, 3, padding=1), nn.GELU()]
        if dropout > 0:
            dec.append(nn.Dropout2d(float(dropout)))
        dec += [nn.Conv2d(self.width, self.width, 3, padding=1), nn.GELU()]
        if dropout > 0:
            dec.append(nn.Dropout2d(float(dropout)))
        dec.append(nn.Conv2d(self.width, n_out, 1))
        self.dec = nn.Sequential(*dec)

        # Rama de refinamiento a resolución completa.
        self.refine_in = nn.Conv2d(self.width + 9, self.refine_width, 3, padding=1)
        self.refine_blocks = nn.ModuleList(
            [_ResBlock(self.refine_width, d) for d in self.dilations]
        )
        self.refine_out = nn.Conv2d(self.refine_width, n_out, 1)
        nn.init.zeros_(self.refine_out.weight)
        nn.init.zeros_(self.refine_out.bias)

    def forward(self, x: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        hh = tf[..., None, None].expand(b, tf.shape[1], 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(b, -1, -1, -1), align_corners=True)
        f = torch.cat(
            [f, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], 1
        )
        base = self.dec(f)
        r = self.refine_in(f)
        for block in self.refine_blocks:
            r = block(r)
        r = self.refine_out(r)
        return (base + r).permute(0, 2, 3, 1)


class CNNDeepSR(CNN):
    """CNN con camino base + refinamiento residual a 70x35 (mismo contrato)."""

    PROGRESS_NAME = "cnn_deep_sr"

    def __init__(
        self,
        width: int = 64,
        epochs: int = 40,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
        refine_width: int = 48,
        dilations: tuple[int, ...] | str = (1, 2, 1, 2),
        dropout: float = 0.0,
        recency_tau: float | None = None,
        recency_floor: float = 0.0,
        recency_vars: tuple[str, ...] | None = None,
        input_noise_std: float = 0.0,
        mixup_alpha: float = 0.0,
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
        self.refine_width = int(refine_width)
        self.dilations = _parse_dilations(dilations)
        self.config.update(
            {"refine_width": self.refine_width, "dilations": list(self.dilations)}
        )

    def _make_net(self) -> NetDeepSR:
        return NetDeepSR(
            self.width,
            n_out=4,
            refine_width=self.refine_width,
            dilations=self.dilations,
            dropout=self.dropout,
        )
