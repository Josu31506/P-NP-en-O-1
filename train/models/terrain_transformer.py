"""CNN-Transformer con atención sobre los 221 nodos de la grilla GFS."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.terrain_advanced import ResidualBlock2d, TerrainArchitectureModel


class TerrainTransformerNet(nn.Module):
    def __init__(self, embedding_dim: int, attention_heads: int, transformer_layers: int,
                 mlp_ratio: int, decoder_width: int, decoder_blocks: int, dropout: float,
                 positional_encoding: str, terrain: np.ndarray, grid: np.ndarray,
                 positions: np.ndarray):
        super().__init__()
        if embedding_dim < 1 or attention_heads < 1 or embedding_dim % attention_heads:
            raise ValueError("embedding_dim debe ser divisible por attention_heads")
        if transformer_layers < 1 or mlp_ratio not in {2, 4} or decoder_width < 1 or decoder_blocks < 1:
            raise ValueError("Configuración inválida del Transformer/decoder")
        if not 0.0 <= dropout <= 0.2:
            raise ValueError("dropout debe estar en [0, 0.2]")
        if positional_encoding not in {"geographic", "learned_2d"}:
            raise ValueError("positional_encoding debe ser geographic o learned_2d")
        terrain = np.asarray(terrain, dtype=np.float32)
        if terrain.shape != (7, 70, 35) or not np.isfinite(terrain).all():
            raise ValueError(f"terrain_geometry debe ser (7,70,35), recibido {terrain.shape}")
        self.embedding_dim, self.positional_encoding = int(embedding_dim), positional_encoding
        self.input_projection = nn.Sequential(nn.Conv2d(14, embedding_dim, 3, padding=1), nn.GELU())
        self.register_buffer("grid", torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer("terrain", torch.as_tensor(terrain[None], dtype=torch.float32))
        self.register_buffer("position_coords", torch.as_tensor(positions, dtype=torch.float32))
        self.spatial = nn.Parameter(torch.zeros(1, 8, 70, 35))
        if positional_encoding == "geographic":
            self.geographic_projection = nn.Sequential(
                nn.Linear(2, embedding_dim), nn.GELU(), nn.Linear(embedding_dim, embedding_dim))
            self.register_parameter("learned_position", None)
        else:
            self.learned_position = nn.Parameter(torch.empty(1, embedding_dim, 17, 13))
            nn.init.trunc_normal_(self.learned_position, std=0.02)
            self.geographic_projection = None
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=attention_heads, dim_feedforward=embedding_dim * mlp_ratio,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers,
                                                 enable_nested_tensor=False)
        self.fusion = nn.Sequential(nn.Conv2d(embedding_dim + 15, decoder_width, 3, padding=1), nn.GELU())
        self.decoder = nn.Sequential(*[
            ResidualBlock2d(decoder_width, normalization="groupnorm", dropout=dropout)
            for _ in range(decoder_blocks)
        ])
        self.output = nn.Conv2d(decoder_width, 4, 1)

    def forward(self, windows: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch = windows.shape[0]
        if windows.shape[1:] != (3, 17, 13, 4):
            raise ValueError(f"windows debe ser (B,3,17,13,4), recibido {tuple(windows.shape)}")
        meteorology = windows.permute(0, 1, 4, 2, 3).reshape(batch, 12, 17, 13)
        angle = 2.0 * math.pi * hour / 24.0
        cyclic_hour = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
        cyclic_hour = cyclic_hour[:, :, None, None].expand(-1, -1, 17, 13)
        embedded = self.input_projection(torch.cat((meteorology, cyclic_hour), dim=1))
        if self.positional_encoding == "geographic":
            position = self.geographic_projection(self.position_coords.reshape(1, 221, 2))
        else:
            position = self.learned_position.flatten(2).transpose(1, 2)
        tokens = embedded.flatten(2).transpose(1, 2) + position
        tokens = self.transformer(tokens)
        latent = tokens.transpose(1, 2).reshape(batch, self.embedding_dim, 17, 13)
        mapped = F.grid_sample(latent, self.grid.expand(batch, -1, -1, -1),
                               mode="bilinear", padding_mode="border", align_corners=True)
        terrain = self.terrain.expand(batch, -1, -1, -1)
        spatial = self.spatial.expand(batch, -1, -1, -1)
        decoded = self.decoder(self.fusion(torch.cat((mapped, terrain, spatial), dim=1)))
        return self.output(decoded).permute(0, 2, 3, 1)

class TerrainTransformer(TerrainArchitectureModel):
    architecture_name = "terrain_transformer"

    def __init__(self, embedding_dim: int = 64, attention_heads: int = 4,
                 transformer_layers: int = 2, mlp_ratio: int = 2,
                 decoder_width: int = 64, decoder_blocks: int = 2, dropout: float = 0.0,
                 positional_encoding: str = "geographic", epochs: int = 40,
                 batch_size: int = 32, lr: float = 2e-3, weight_decay: float = 1e-4,
                 val_frac: float = 0.0, seed: int = 0, device: str = "auto"):
        super().__init__(epochs=epochs, batch_size=batch_size, lr=lr,
                         weight_decay=weight_decay, val_frac=val_frac, seed=seed, device=device)
        if embedding_dim < 1 or attention_heads < 1 or embedding_dim % attention_heads:
            raise ValueError("embedding_dim debe ser divisible por attention_heads")
        if transformer_layers < 1 or mlp_ratio not in {2, 4} or decoder_width < 1 or decoder_blocks < 1:
            raise ValueError("Configuración inválida del Transformer/decoder")
        if not 0.0 <= float(dropout) <= 0.2:
            raise ValueError("dropout debe estar en [0, 0.2]")
        if positional_encoding not in {"geographic", "learned_2d"}:
            raise ValueError("positional_encoding debe ser geographic o learned_2d")
        self.embedding_dim, self.attention_heads = int(embedding_dim), int(attention_heads)
        self.transformer_layers, self.mlp_ratio = int(transformer_layers), int(mlp_ratio)
        self.decoder_width, self.decoder_blocks = int(decoder_width), int(decoder_blocks)
        self.dropout, self.positional_encoding = float(dropout), str(positional_encoding)
        self.config.update(embedding_dim=self.embedding_dim, attention_heads=self.attention_heads,
                           transformer_layers=self.transformer_layers, mlp_ratio=self.mlp_ratio,
                           decoder_width=self.decoder_width, decoder_blocks=self.decoder_blocks,
                           dropout=self.dropout, positional_encoding=self.positional_encoding)

    def _make_network(self, terrain, grid, positions):
        return TerrainTransformerNet(self.embedding_dim, self.attention_heads,
                                    self.transformer_layers, self.mlp_ratio,
                                    self.decoder_width, self.decoder_blocks, self.dropout,
                                    self.positional_encoding, terrain, grid, positions)

    @classmethod
    def load(cls, path):
        return cls._load_checkpoint(path)
