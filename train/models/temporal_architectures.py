"""Recurrent and 3-D temporal encoders on the same causal GFS window."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.temporal_cnn import TemporalCNN


class ConvLSTMCell(nn.Module):
    """Convolutional LSTM cell with a shared 3x3 gate projection."""

    def __init__(self, input_channels: int, hidden_channels: int):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.gates = nn.Conv2d(input_channels + hidden_channels, 4 * hidden_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor):
        input_gate, forget_gate, output_gate, candidate = self.gates(
            torch.cat((x, hidden), dim=1)
        ).chunk(4, dim=1)
        input_gate, forget_gate, output_gate = (
            torch.sigmoid(input_gate), torch.sigmoid(forget_gate), torch.sigmoid(output_gate)
        )
        cell = forget_gate * cell + input_gate * torch.tanh(candidate)
        hidden = output_gate * torch.tanh(cell)
        return hidden, cell


class _TemporalDecoder(nn.Module):
    """Shared terrain decoder for recurrent and 3-D temporal encoders."""

    def __init__(self, width: int, terrain: np.ndarray):
        super().__init__()
        terrain = np.asarray(terrain, dtype=np.float32)
        self.register_buffer("terrain", torch.as_tensor(terrain[None]))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.decoder = nn.Sequential(
            nn.Conv2d(width + terrain.shape[0] + 10, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 4, 1),
        )

    def forward(self, features: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        features = F.grid_sample(features, self.grid.expand(batch, -1, -1, -1), align_corners=True)
        angle = 2.0 * math.pi * hour / 24.0
        time_planes = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)[..., None, None]
        time_planes = time_planes.expand(-1, -1, 70, 35)
        terrain = self.terrain.expand(batch, -1, -1, -1)
        learned = self.static.expand(batch, -1, -1, -1)
        return self.decoder(torch.cat((features, terrain, learned, time_planes), dim=1)).permute(0, 2, 3, 1)


class ConvLSTMTerrainNet(nn.Module):
    """Encode each coarse GFS hour with ConvLSTM, then sample onto WRF."""

    def __init__(self, width: int, window_hours: int, terrain: np.ndarray):
        super().__init__()
        self.window_hours = int(window_hours)
        self.encoder = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.cell = ConvLSTMCell(width, width)
        self.decoder = _TemporalDecoder(width, terrain)

    @property
    def grid(self) -> torch.Tensor:
        return self.decoder.grid

    def forward(self, values: torch.Tensor, availability: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch, length = values.shape[:2]
        if length != self.window_hours or availability.shape != (batch, length):
            raise ValueError("ConvLSTM temporal input or availability mask shape mismatch")
        hidden = values.new_zeros((batch, self.cell.hidden_channels, 17, 13))
        cell = torch.zeros_like(hidden)
        for step in range(length):
            encoded = self.encoder(values[:, step].permute(0, 3, 1, 2))
            next_hidden, next_cell = self.cell(encoded, hidden, cell)
            present = availability[:, step, None, None, None]
            hidden = torch.where(present, next_hidden, hidden)
            cell = torch.where(present, next_cell, cell)
        return self.decoder(hidden, hour)


class Conv3DTerrainNet(nn.Module):
    """3-D convolution over the causal temporal axis and coarse GFS grid."""

    def __init__(self, width: int, window_hours: int, terrain: np.ndarray):
        super().__init__()
        self.window_hours = int(window_hours)
        self.encoder = nn.Sequential(
            nn.Conv3d(5, width, kernel_size=(3, 3, 3), padding=(1, 1, 1)), nn.GELU(),
            nn.Conv3d(width, width, kernel_size=(3, 3, 3), padding=(1, 1, 1)), nn.GELU(),
        )
        self.decoder = _TemporalDecoder(width, terrain)

    @property
    def grid(self) -> torch.Tensor:
        return self.decoder.grid

    def forward(self, values: torch.Tensor, availability: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch, length = values.shape[:2]
        if length != self.window_hours or availability.shape != (batch, length):
            raise ValueError("Conv3D temporal input or availability mask shape mismatch")
        fields = values.permute(0, 4, 1, 2, 3)
        mask = availability[:, None, :, None, None].to(values.dtype).expand(-1, -1, -1, 17, 13)
        features = self.encoder(torch.cat((fields, mask), dim=1))[:, :, -1]
        return self.decoder(features, hour)


class ConvLSTMTerrain(TemporalCNN):
    """ConvLSTM replacement under TemporalCNN's matching loss and window policy."""

    def _build_network(self, terrain: np.ndarray) -> nn.Module:
        return ConvLSTMTerrainNet(self.width, self.window_hours, terrain)


class Conv3DTerrain(TemporalCNN):
    """Conv3D replacement under TemporalCNN's matching loss and window policy."""

    def _build_network(self, terrain: np.ndarray) -> nn.Module:
        return Conv3DTerrainNet(self.width, self.window_hours, terrain)
