"""Infraestructura compartida para arquitecturas topográficas nuevas."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.base import Model
from train.models.cnn_terrain import _terrain_bundle
from train.utils.data import Split, hour_of_day, make_windows
from train.utils.metrics import climatology, rmse

log = logging.getLogger(__name__)


def geospatial_coordinates(static) -> tuple[np.ndarray, np.ndarray]:
    """Return grid_sample coordinates and normalized GFS geographic positions.

    Coordinate endpoints preserve each grid's stored row orientation. With the
    official grids this maps the first (northern) GFS row to y=-1 and the first
    (southern) WRF row to the corresponding southern edge of the GFS grid.
    """
    gfs_lats = np.asarray(static.gfs_lats, dtype=np.float64)
    gfs_lons = np.asarray(static.gfs_lons, dtype=np.float64)
    wrf_lats = np.asarray(static.wrf_lats, dtype=np.float64)
    wrf_lons = np.asarray(static.wrf_lons, dtype=np.float64)
    for name, values in (("GFS latitude", gfs_lats), ("GFS longitude", gfs_lons),
                         ("WRF latitude", wrf_lats), ("WRF longitude", wrf_lons)):
        if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
            raise ValueError(f"{name} debe ser un vector finito con al menos dos coordenadas")
        if np.any(np.diff(values) == 0):
            raise ValueError(f"{name} contiene coordenadas repetidas")
    if gfs_lats[0] == gfs_lats[-1] or gfs_lons[0] == gfs_lons[-1]:
        raise ValueError("La grilla GFS tiene extensión nula")

    lat_wrf, lon_wrf = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
    gx = 2.0 * (lon_wrf - gfs_lons[0]) / (gfs_lons[-1] - gfs_lons[0]) - 1.0
    gy = 2.0 * (lat_wrf - gfs_lats[0]) / (gfs_lats[-1] - gfs_lats[0]) - 1.0
    grid = np.stack((gx, gy), axis=-1)[None].astype(np.float32)

    lat_gfs, lon_gfs = np.meshgrid(gfs_lats, gfs_lons, indexing="ij")
    lat_pos = 2.0 * (lat_gfs - gfs_lats[0]) / (gfs_lats[-1] - gfs_lats[0]) - 1.0
    lon_pos = 2.0 * (lon_gfs - gfs_lons[0]) / (gfs_lons[-1] - gfs_lons[0]) - 1.0
    positions = np.stack((lon_pos, lat_pos), axis=-1)[None].astype(np.float32)
    return grid, positions


def normalization_layer(kind: str, channels: int) -> nn.Module:
    if kind == "none":
        return nn.Identity()
    if kind == "groupnorm":
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError("normalization debe ser 'none' o 'groupnorm'")


class ResidualBlock2d(nn.Module):
    """Two 3x3 convolutions with an identity/projection skip connection."""

    def __init__(self, channels: int, normalization: str = "none", dropout: float = 0.0,
                 out_channels: int | None = None):
        super().__init__()
        out_channels = channels if out_channels is None else int(out_channels)
        if channels < 1 or out_channels < 1:
            raise ValueError("Residual block channels must be positive")
        if not 0.0 <= dropout <= 0.2:
            raise ValueError("dropout debe estar en [0, 0.2]")
        self.conv1 = nn.Conv2d(channels, out_channels, kernel_size=3, padding=1, bias=normalization == "none")
        self.norm1 = normalization_layer(normalization, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=normalization == "none")
        self.norm2 = normalization_layer(normalization, out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout else nn.Identity()
        self.skip = nn.Identity() if channels == out_channels else nn.Conv2d(channels, out_channels, 1)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        y = self.activation(self.norm1(self.conv1(x)))
        y = self.dropout(y)
        y = self.norm2(self.conv2(y))
        return self.activation(residual + y)


class TerrainArchitectureModel(Model):
    """Fit/predict/save contract with train-only weather transforms."""

    architecture_name = "abstract"

    def __init__(self, *, epochs: int = 40, batch_size: int = 32, lr: float = 2e-3,
                 weight_decay: float = 1e-4, val_frac: float = 0.0, seed: int = 0,
                 device: str = "auto"):
        if int(epochs) < 1 or int(batch_size) < 1:
            raise ValueError("epochs y batch_size deben ser positivos")
        if float(lr) <= 0 or float(weight_decay) < 0 or not 0 <= float(val_frac) < 1:
            raise ValueError("lr, weight_decay o val_frac inválidos")
        self.epochs, self.batch_size = int(epochs), int(batch_size)
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        self.val_frac, self.seed, self.device = float(val_frac), int(seed), str(device)
        self.config = {"epochs": self.epochs, "batch_size": self.batch_size, "lr": self.lr,
                       "weight_decay": self.weight_decay, "val_frac": self.val_frac,
                       "seed": self.seed, "device": self.device}

    def _dev(self) -> str:
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Se solicitó CUDA pero torch.cuda.is_available() es False")
        return dev

    def _seed_everything(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _make_network(self, terrain: np.ndarray, grid: np.ndarray,
                      positions: np.ndarray) -> nn.Module:
        raise NotImplementedError

    def _x(self, windows: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((windows - self.mu_x_) / self.sd_x_, dtype=torch.float32, device=dev)

    def _y(self, target: np.ndarray, hours: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((target - self.clim_[hours]) / self.anom_sd_, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _predict_windows(self, windows: np.ndarray, hours: np.ndarray) -> np.ndarray:
        self.net_.eval()
        dev, outputs = self._dev(), []
        for start in range(0, len(windows), 128):
            batch_x = self._x(windows[start:start + 128], dev)
            batch_hours = hours[start:start + 128]
            normalized = self.net_(batch_x, torch.as_tensor(batch_hours, dtype=torch.float32, device=dev))
            physical = self.clim_[batch_hours] + normalized.cpu().numpy() * self.anom_sd_
            outputs.append(physical.astype(np.float32))
        if not outputs:
            return np.empty((0, 70, 35, 4), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def _internal_score(self, windows: np.ndarray, target: np.ndarray, hours: np.ndarray) -> float:
        prediction = self._predict_windows(windows, hours)
        return float(1.0 - (rmse(prediction, target) / rmse(self.clim_[hours], target)).mean())

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError(f"{self.__class__.__name__} necesita Y para entrenar")
        if len(split.train_indices) == 0:
            raise ValueError("El fold no contiene muestras de entrenamiento")
        self._seed_everything()
        dev, train_idx = self._dev(), split.train_indices
        all_windows = make_windows(split.X, split.times)
        windows, target, times = all_windows[train_idx], split.Y[train_idx], split.times[train_idx]
        hours = hour_of_day(times)
        if not np.isfinite(windows).all() or not np.isfinite(target).all():
            raise ValueError("Los datos de entrenamiento contienen NaN o Inf")

        self.mu_x_ = split.X[train_idx].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = split.X[train_idx].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        self.clim_ = climatology(target, times)
        self.anom_sd_ = (target - self.clim_[hours]).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6

        terrain, self.feature_names_ = _terrain_bundle(split, "terrain_geometry")
        grid, positions = geospatial_coordinates(split.static)
        self.net_ = self._make_network(terrain, grid, positions).to(dev)

        n = len(train_idx)
        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac)))
            train_pos, val_pos = np.arange(n - n_val), np.arange(n - n_val, n)
        else:
            train_pos, val_pos = np.arange(n), None
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps_per_epoch = max(1, int(np.ceil(len(train_pos) / self.batch_size)))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, total_steps=self.epochs * steps_per_epoch)

        best_score, best_state, best_epoch = -np.inf, None, 0
        self.training_history_ = []
        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            order, total_loss = np.random.permutation(train_pos), 0.0
            started = time.perf_counter()
            for start in range(0, len(order), self.batch_size):
                batch_idx = order[start:start + self.batch_size]
                x = self._x(windows[batch_idx], dev)
                batch_hours = hours[batch_idx]
                y = self._y(target[batch_idx], batch_hours, dev)
                prediction = self.net_(x, torch.as_tensor(batch_hours, dtype=torch.float32, device=dev))
                loss = F.mse_loss(prediction, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Loss no finita en época {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net_.parameters()):
                    raise FloatingPointError(f"Gradiente no finito en época {epoch}")
                optimizer.step()
                scheduler.step()
                total_loss += float(loss.detach()) * len(batch_idx)

            val_score = None
            if val_pos is not None:
                val_score = self._internal_score(windows[val_pos], target[val_pos], hours[val_pos])
                if val_score > best_score:
                    best_score, best_epoch = val_score, epoch
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            record = {"epoch": epoch, "loss": total_loss / max(1, len(order)),
                      "validation_score": val_score, "elapsed_seconds": time.perf_counter() - started}
            self.training_history_.append(record)
            log.info("%s epoch %d/%d loss=%.5f%s %.1fs", self.architecture_name, epoch,
                     self.epochs, record["loss"], "" if val_score is None else f" val={val_score:.5f}",
                     record["elapsed_seconds"])
            print(f"[train] {self.architecture_name} epoch {epoch}/{self.epochs} "
                  f"loss={record['loss']:.6f} elapsed={record['elapsed_seconds']:.1f}s", flush=True)

        if best_state is not None:
            self.net_.load_state_dict(best_state)
            self.best_internal_score_, self.best_epoch_ = float(best_score), int(best_epoch)
        else:
            self.best_internal_score_, self.best_epoch_ = None, self.epochs
        self.net_.eval()

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("llama a fit() antes de predict()")
        idx = split.eval_indices
        windows = make_windows(split.X, split.times)[idx]
        return self._predict_windows(windows, hour_of_day(split.times[idx]))

    def _checkpoint(self) -> dict:
        if not hasattr(self, "net_"):
            raise RuntimeError("No se puede guardar un modelo sin entrenar")
        return {"architecture": self.architecture_name, "config": self.config,
                "feature_names": self.feature_names_, "state_dict": self.net_.state_dict(),
                "mu_x": self.mu_x_, "sd_x": self.sd_x_, "clim": self.clim_,
                "anom_sd": self.anom_sd_, "training_history": self.training_history_,
                "best_epoch": self.best_epoch_, "best_internal_score": self.best_internal_score_}

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint(), out)

    @classmethod
    def _load_checkpoint(cls, path: str | Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = {**checkpoint["config"], "device": "auto"}
        obj = cls(**config)
        state = checkpoint["state_dict"]
        terrain = state["terrain"][0].cpu().numpy()
        grid = state["grid"].cpu().numpy()
        positions = state["position_coords"].cpu().numpy()
        obj.net_ = obj._make_network(terrain, grid, positions).to(obj._dev())
        obj.net_.load_state_dict(state)
        obj.feature_names_ = list(checkpoint["feature_names"])
        obj.mu_x_, obj.sd_x_ = checkpoint["mu_x"], checkpoint["sd_x"]
        obj.clim_, obj.anom_sd_ = checkpoint["clim"], checkpoint["anom_sd"]
        obj.training_history_ = checkpoint.get("training_history", [])
        obj.best_epoch_ = checkpoint.get("best_epoch")
        obj.best_internal_score_ = checkpoint.get("best_internal_score")
        obj.net_.eval()
        return obj
