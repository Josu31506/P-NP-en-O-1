"""ResNet para downscaling meteorológico condicionado por topografía."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.terrain_advanced import ResidualBlock2d, TerrainArchitectureModel


class ResNetTerrainNet(nn.Module):
    def __init__(self, width: int, encoder_blocks: int, decoder_blocks: int,
                 normalization: str, dropout: float, terrain: np.ndarray,
                 grid: np.ndarray, positions: np.ndarray):
        super().__init__()
        if width < 1 or encoder_blocks < 1 or decoder_blocks < 1:
            raise ValueError("width y cantidades de bloques deben ser positivas")
        if normalization not in {"none", "groupnorm"}:
            raise ValueError("normalization debe ser none o groupnorm")
        if not 0.0 <= dropout <= 0.2:
            raise ValueError("dropout debe estar en [0, 0.2]")
        terrain = np.asarray(terrain, dtype=np.float32)
        if terrain.shape != (7, 70, 35) or not np.isfinite(terrain).all():
            raise ValueError(f"terrain_geometry debe ser (7,70,35), recibido {terrain.shape}")
        self.input_projection = nn.Conv2d(14, width, 3, padding=1)
        self.input_activation = nn.GELU()
        self.encoder = nn.Sequential(*[
            ResidualBlock2d(width, normalization=normalization, dropout=dropout)
            for _ in range(encoder_blocks)
        ])
        self.register_buffer("grid", torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer("terrain", torch.as_tensor(terrain[None], dtype=torch.float32))
        self.register_buffer("position_coords", torch.as_tensor(positions, dtype=torch.float32))
        self.spatial = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.fusion = nn.Sequential(nn.Conv2d(width + 15, width, 3, padding=1), nn.GELU())
        self.decoder = nn.Sequential(*[
            ResidualBlock2d(width, normalization=normalization, dropout=dropout)
            for _ in range(decoder_blocks)
        ])
        self.output = nn.Conv2d(width, 4, 1)

    def forward(self, windows: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch = windows.shape[0]
        if windows.shape[1:] != (3, 17, 13, 4):
            raise ValueError(f"windows debe ser (B,3,17,13,4), recibido {tuple(windows.shape)}")
        meteorology = windows.permute(0, 1, 4, 2, 3).reshape(batch, 12, 17, 13)
        angle = 2.0 * math.pi * hour / 24.0
        cyclic_hour = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
        cyclic_hour = cyclic_hour[:, :, None, None].expand(-1, -1, 17, 13)
        encoded = self.encoder(self.input_activation(self.input_projection(
            torch.cat((meteorology, cyclic_hour), dim=1))))
        mapped = F.grid_sample(encoded, self.grid.expand(batch, -1, -1, -1),
                               mode="bilinear", padding_mode="border", align_corners=True)
        terrain = self.terrain.expand(batch, -1, -1, -1)
        spatial = self.spatial.expand(batch, -1, -1, -1)
        decoded = self.decoder(self.fusion(torch.cat((mapped, terrain, spatial), dim=1)))
        return self.output(decoded).permute(0, 2, 3, 1)


class ResNetTerrain(TerrainArchitectureModel):
    architecture_name = "resnet_terrain"

    def __init__(self, width: int = 64, encoder_blocks: int = 2, decoder_blocks: int = 2,
                 normalization: str = "none", dropout: float = 0.0, epochs: int = 40,
                 batch_size: int = 32, lr: float = 2e-3, weight_decay: float = 1e-4,
                 val_frac: float = 0.0, seed: int = 0, device: str = "auto"):
        super().__init__(epochs=epochs, batch_size=batch_size, lr=lr,
                         weight_decay=weight_decay, val_frac=val_frac, seed=seed, device=device)
        if width < 1 or encoder_blocks < 1 or decoder_blocks < 1:
            raise ValueError("width y cantidades de bloques deben ser positivas")
        if normalization not in {"none", "groupnorm"}:
            raise ValueError("normalization debe ser none o groupnorm")
        if not 0.0 <= float(dropout) <= 0.2:
            raise ValueError("dropout debe estar en [0, 0.2]")
        self.width, self.encoder_blocks, self.decoder_blocks = int(width), int(encoder_blocks), int(decoder_blocks)
        self.normalization, self.dropout = str(normalization), float(dropout)
        self.config.update(width=self.width, encoder_blocks=self.encoder_blocks,
                           decoder_blocks=self.decoder_blocks, normalization=self.normalization,
                           dropout=self.dropout)

    def _make_network(self, terrain, grid, positions):
        return ResNetTerrainNet(self.width, self.encoder_blocks, self.decoder_blocks,
                                self.normalization, self.dropout, terrain, grid, positions)

    @classmethod
    def load(cls, path):
        return cls._load_checkpoint(path)
