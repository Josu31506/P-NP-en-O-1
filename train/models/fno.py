"""Fourier Neural Operator condicionado por topografía para downscaling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn import CNN


class SpectralConv2d(nn.Module):
    """Convolución espectral con modos positivos y negativos en latitud."""

    def __init__(self, channels: int, modes_x: int, modes_y: int):
        super().__init__()
        self.modes_x = int(modes_x)
        self.modes_y = int(modes_y)
        scale = 1.0 / max(1, channels * channels)
        shape = (channels, channels, self.modes_x, self.modes_y, 2)
        self.weight_pos = nn.Parameter(scale * torch.randn(*shape))
        self.weight_neg = nn.Parameter(scale * torch.randn(*shape))

    @staticmethod
    def _mix(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, torch.view_as_complex(weight.contiguous()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if self.modes_x > h // 2 or self.modes_y > w // 2 + 1:
            raise ValueError(
                f"modos espectrales ({self.modes_x}, {self.modes_y}) exceden la grilla {(h, w)}"
            )
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            b, x.shape[1], h, w // 2 + 1,
            dtype=x_ft.dtype,
            device=x.device,
        )
        out_ft[:, :, :self.modes_x, :self.modes_y] = self._mix(
            x_ft[:, :, :self.modes_x, :self.modes_y], self.weight_pos
        )
        out_ft[:, :, -self.modes_x:, :self.modes_y] = self._mix(
            x_ft[:, :, -self.modes_x:, :self.modes_y], self.weight_neg
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNOBlock(nn.Module):
    def __init__(self, channels: int, modes_x: int, modes_y: int):
        super().__init__()
        self.spectral = SpectralConv2d(channels, modes_x, modes_y)
        self.local = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(x) + self.local(x))


class FNONet(nn.Module):
    """Operador de campos GFS a WRF, con DEM y coordenadas en el decoder."""

    def __init__(
        self,
        width: int = 32,
        modes_x: int = 8,
        modes_y: int = 6,
        spectral_layers: int = 4,
    ):
        super().__init__()
        self.width = int(width)
        self.modes_x = int(modes_x)
        self.modes_y = int(modes_y)
        self.lift = nn.Conv2d(17, self.width, kernel_size=1)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, 17), torch.linspace(-1, 1, 13), indexing="ij"
        )
        self.register_buffer("coarse_coords", torch.stack([xx, yy], dim=0)[None])
        self.blocks = nn.ModuleList(
            [
                FNOBlock(self.width, self.modes_x, self.modes_y)
                for _ in range(int(spectral_layers))
            ]
        )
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
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        tf = time_features[:, :, None, None].expand(b, 2, 17, 13)
        coarse_dem = F.interpolate(self.dem, size=(17, 13), mode="bilinear", align_corners=True)
        coarse_dem = coarse_dem.expand(b, -1, -1, -1)
        coarse_coords = self.coarse_coords.expand(b, -1, -1, -1)
        f = self.lift(torch.cat([x, tf, coarse_dem, coarse_coords], dim=1))
        for block in self.blocks:
            f = block(f)
        f = F.grid_sample(
            f, self.grid.expand(b, -1, -1, -1), align_corners=True
        )
        coords = self.grid.permute(0, 3, 1, 2).expand(b, -1, -1, -1)
        f = torch.cat(
            [f, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1), coords],
            dim=1,
        )
        return self.decoder(f).permute(0, 2, 3, 1)


class FNO(CNN):
    """FNO con el mismo ciclo de ajuste, score y refit que los modelos CNN."""

    PROGRESS_NAME = "fno"

    def __init__(
        self,
        width: int = 32,
        epochs: int = 25,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
        modes_x: int = 8,
        modes_y: int = 6,
        spectral_layers: int = 4,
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
        self.modes_x = int(modes_x)
        self.modes_y = int(modes_y)
        self.spectral_layers = int(spectral_layers)
        self.config.update(
            {
                "modes_x": self.modes_x,
                "modes_y": self.modes_y,
                "spectral_layers": self.spectral_layers,
            }
        )

    def _make_net(self) -> FNONet:
        return FNONet(
            self.width,
            modes_x=self.modes_x,
            modes_y=self.modes_y,
            spectral_layers=self.spectral_layers,
        )
