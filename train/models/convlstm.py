"""ConvLSTM para modelar explícitamente la secuencia GFS t-2, t-1, t."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn import CNN


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.gates = nn.Conv2d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMNet(nn.Module):
    """Encoder recurrente en GFS y decoder condicionado por DEM en WRF."""

    def __init__(self, width: int = 64, n_lags: int = 3):
        super().__init__()
        self.width = int(width)
        self.n_lags = int(n_lags)
        self.cell = ConvLSTMCell(input_channels=6, hidden_channels=self.width)
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.decoder = nn.Sequential(
            nn.Conv2d(self.width + 11, self.width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.width, self.width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.width, 4, 1),
        )

    def forward(self, x: torch.Tensor, time_features: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_lags, 17, 13, 4), orden temporal t-(n_lags-1) ... t.
        b = x.shape[0]
        seq = x.permute(0, 1, 4, 2, 3)
        h = x.new_zeros((b, self.width, 17, 13))
        c = x.new_zeros((b, self.width, 17, 13))
        sin_t, cos_t = time_features[:, 0], time_features[:, 1]
        for step in range(self.n_lags):
            lag = self.n_lags - 1 - step
            angle = 2.0 * math.pi * lag / 24.0
            sin_lag = sin_t * math.cos(angle) - cos_t * math.sin(angle)
            cos_lag = cos_t * math.cos(angle) + sin_t * math.sin(angle)
            tf = torch.stack([sin_lag, cos_lag], dim=1)[:, :, None, None]
            tf = tf.expand(b, 2, 17, 13)
            frame = torch.cat([seq[:, step], tf], dim=1)
            h, c = self.cell(frame, (h, c))

        f = F.grid_sample(
            h, self.grid.expand(b, -1, -1, -1), align_corners=True
        )
        coords = self.grid.permute(0, 3, 1, 2).expand(b, -1, -1, -1)
        f = torch.cat(
            [f, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1), coords],
            dim=1,
        )
        return self.decoder(f).permute(0, 2, 3, 1)


class ConvLSTM(CNN):
    """Modelo modular que reutiliza evaluación/refit de CNN con encoder temporal."""

    PROGRESS_NAME = "convlstm"

    def __init__(self, width: int = 64, n_lags: int = 3, **kwargs):
        super().__init__(width=width, **kwargs)
        self.n_lags = int(n_lags)
        self.config["n_lags"] = self.n_lags

    def _make_net(self) -> ConvLSTMNet:
        return ConvLSTMNet(self.width, self.n_lags)
