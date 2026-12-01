"""ConvGRU variant using the existing causal TemporalCNN training protocol."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.temporal_cnn import TemporalCNN


class ConvGRUCell(nn.Module):
    """Spatial ConvGRU with 3x3 gates and hidden-state updates."""

    def __init__(self, input_channels: int, hidden_channels: int):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.gates = nn.Conv2d(input_channels + hidden_channels, 2 * hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(input_channels + hidden_channels, hidden_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        reset, update = torch.sigmoid(self.gates(torch.cat((x, hidden), dim=1))).chunk(2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat((x, reset * hidden), dim=1)))
        return (1.0 - update) * hidden + update * candidate


class ConvGRUTerrainNet(nn.Module):
    def __init__(self, width: int, terrain: np.ndarray, *, window_hours: int):
        super().__init__()
        self.window_hours = int(window_hours)
        terrain = np.asarray(terrain, dtype=np.float32)
        self.encoder = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.cell = ConvGRUCell(width, width)
        self.register_buffer("terrain", torch.as_tensor(terrain[None]))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.decoder = nn.Sequential(nn.Conv2d(width + terrain.shape[0] + 10, width, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 4, 1))

    def forward(self, values: torch.Tensor, availability: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch, length = values.shape[:2]
        if length != self.window_hours or availability.shape != (batch, length):
            raise ValueError("ConvGRU temporal input or mask shape mismatch")
        hidden = values.new_zeros((batch, self.cell.hidden_channels, 17, 13))
        for step in range(length):
            encoded = self.encoder(values[:, step].permute(0, 3, 1, 2))
            candidate = self.cell(encoded, hidden)
            # A missing timestamp must not advance recurrent state.
            hidden = torch.where(availability[:, step, None, None, None], candidate, hidden)
        hidden = F.grid_sample(hidden, self.grid.expand(batch, -1, -1, -1), align_corners=True)
        angle = 2.0 * math.pi * hour / 24.0
        time_planes = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)[..., None, None].expand(-1, -1, 70, 35)
        terrain = self.terrain.expand(batch, -1, -1, -1)
        learned = self.static.expand(batch, -1, -1, -1)
        return self.decoder(torch.cat((hidden, terrain, learned, time_planes), dim=1)).permute(0, 2, 3, 1)


class ConvGRUTerrain(TemporalCNN):
    """ConvGRU over the coarse GFS grid; output and loss match TemporalCNN."""

    def _build_network(self, terrain: np.ndarray) -> nn.Module:
        return ConvGRUTerrainNet(self.width, terrain, window_hours=self.window_hours)
