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
    def __init__(self, width: int, terrain: np.ndarray, *, window_hours: int,
                 recurrent_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        if recurrent_layers not in {1, 2, 3}:
            raise ValueError("recurrent_layers must be 1, 2, or 3")
        if not 0.0 <= float(dropout) <= 0.25:
            raise ValueError("dropout must be in [0, 0.25]")
        self.window_hours = int(window_hours)
        self.recurrent_layers = int(recurrent_layers)
        self.dropout_rate = float(dropout)
        terrain = np.asarray(terrain, dtype=np.float32)
        self.encoder = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        if self.recurrent_layers == 1:
            # Preserve the original ST01 module names and default computation.
            self.cell = ConvGRUCell(width, width)
        else:
            self.cells = nn.ModuleList([ConvGRUCell(width, width) for _ in range(self.recurrent_layers)])
        self.dropout = nn.Dropout2d(self.dropout_rate)
        self.register_buffer("terrain", torch.as_tensor(terrain[None]))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.decoder = nn.Sequential(nn.Conv2d(width + terrain.shape[0] + 10, width, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 4, 1))

    def forward(self, values: torch.Tensor, availability: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch, length = values.shape[:2]
        if length != self.window_hours or availability.shape != (batch, length):
            raise ValueError("ConvGRU temporal input or mask shape mismatch")
        hidden_states = [values.new_zeros((batch, self.encoder[0].out_channels, 17, 13))
                         for _ in range(self.recurrent_layers)]
        for step in range(length):
            recurrent_input = self.encoder(values[:, step].permute(0, 3, 1, 2))
            for layer in range(self.recurrent_layers):
                cell = self.cell if self.recurrent_layers == 1 else self.cells[layer]
                candidate = cell(recurrent_input, hidden_states[layer])
                # Missing timestamps leave every layer's recurrent state unchanged.
                hidden_states[layer] = torch.where(
                    availability[:, step, None, None, None], candidate, hidden_states[layer]
                )
                recurrent_input = self.dropout(hidden_states[layer]) if layer < self.recurrent_layers - 1 else hidden_states[layer]
        hidden = self.dropout(hidden_states[-1])
        hidden = F.grid_sample(hidden, self.grid.expand(batch, -1, -1, -1), align_corners=True)
        angle = 2.0 * math.pi * hour / 24.0
        time_planes = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)[..., None, None].expand(-1, -1, 70, 35)
        terrain = self.terrain.expand(batch, -1, -1, -1)
        learned = self.static.expand(batch, -1, -1, -1)
        return self.decoder(torch.cat((hidden, terrain, learned, time_planes), dim=1)).permute(0, 2, 3, 1)


class ConvGRUTerrain(TemporalCNN):
    """ConvGRU over the coarse GFS grid; output and loss match TemporalCNN."""

    def __init__(self, *args, recurrent_layers: int = 1, dropout: float = 0.0, **kwargs):
        if recurrent_layers not in {1, 2, 3}:
            raise ValueError("recurrent_layers must be 1, 2, or 3")
        if not 0.0 <= float(dropout) <= 0.25:
            raise ValueError("dropout must be in [0, 0.25]")
        super().__init__(*args, **kwargs)
        self.recurrent_layers = int(recurrent_layers)
        self.dropout = float(dropout)
        # Keep ST01's serialized default configuration unchanged.
        if self.recurrent_layers != 1:
            self.config["recurrent_layers"] = self.recurrent_layers
        if self.dropout != 0.0:
            self.config["dropout"] = self.dropout

    def _build_network(self, terrain: np.ndarray) -> nn.Module:
        return ConvGRUTerrainNet(self.width, terrain, window_hours=self.window_hours,
                                 recurrent_layers=self.recurrent_layers, dropout=self.dropout)
