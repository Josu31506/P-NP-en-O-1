"""Timestamp-causal temporal CNN with optional per-hour availability channels."""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.base import Model
from train.models.cnn_terrain import _terrain_bundle
from train.utils.data import Split, hour_of_day
from train.utils.metrics import climatology, rmse
from train.utils.temporal_windows import build_temporal_windows

log = logging.getLogger(__name__)


class TemporalTerrainNet(nn.Module):
    def __init__(self, width: int, window_hours: int, terrain: np.ndarray,
                 *, use_availability_mask: bool):
        super().__init__()
        self.window_hours = int(window_hours)
        self.use_availability_mask = bool(use_availability_mask)
        channels = 4 * self.window_hours + (self.window_hours if self.use_availability_mask else 0) + 2
        self.enc = nn.Sequential(nn.Conv2d(channels, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        terrain = np.asarray(terrain, dtype=np.float32)
        self.register_buffer("terrain", torch.as_tensor(terrain[None]))
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.dec = nn.Sequential(nn.Conv2d(width + terrain.shape[0] + 8, width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 4, 1))

    def forward(self, values: torch.Tensor, availability: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        batch, length = values.shape[:2]
        if length != self.window_hours or availability.shape != (batch, length):
            raise ValueError("temporal input or availability mask shape mismatch")
        fields = values.permute(0, 1, 4, 2, 3).reshape(batch, 4 * length, 17, 13)
        channels = [fields]
        if self.use_availability_mask:
            mask = availability.to(values.dtype)[:, :, None, None].expand(-1, -1, 17, 13)
            channels.append(mask)
        angle = 2.0 * math.pi * hour / 24.0
        hour_maps = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)[..., None, None].expand(-1, -1, 17, 13)
        channels.append(hour_maps)
        features = self.enc(torch.cat(channels, dim=1))
        features = F.grid_sample(features, self.grid.expand(batch, -1, -1, -1), align_corners=True)
        terrain = self.terrain.expand(batch, -1, -1, -1)
        learned = self.static.expand(batch, -1, -1, -1)
        return self.dec(torch.cat((features, terrain, learned), dim=1)).permute(0, 2, 3, 1)


class TemporalCNN(Model):
    """The CNNTerrain training objective with configurable causal GFS history."""

    def __init__(self, width: int = 64, epochs: int = 40, batch_size: int = 32,
                 lr: float = 0.002, weight_decay: float = 0.0001, val_frac: float = 0.0,
                 seed: int = 0, device: str = "auto", terrain_set: str = "terrain_geometry",
                 window_hours: int = 3, use_availability_mask: bool = True,
                 loss_id: str = "L00"):
        if window_hours < 1 or window_hours > 24:
            raise ValueError("window_hours must be between 1 and 24")
        self.width, self.epochs, self.batch_size = int(width), int(epochs), int(batch_size)
        self.lr, self.weight_decay, self.val_frac = float(lr), float(weight_decay), float(val_frac)
        self.seed, self.device, self.terrain_set = int(seed), str(device), str(terrain_set)
        self.window_hours, self.use_availability_mask = int(window_hours), bool(use_availability_mask)
        if loss_id not in {"L00", "L01", "L02", "L03"}:
            raise ValueError("loss_id must be L00, L01, L02 or L03")
        self.loss_id = str(loss_id)
        self.config = {"width": self.width, "epochs": self.epochs, "batch_size": self.batch_size,
                       "lr": self.lr, "weight_decay": self.weight_decay, "val_frac": self.val_frac,
                       "seed": self.seed, "device": self.device, "terrain_set": self.terrain_set,
                       "window_hours": self.window_hours, "use_availability_mask": self.use_availability_mask,
                       "loss_id": self.loss_id}

    def _dev(self) -> str:
        return ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device

    def _build_network(self, terrain: np.ndarray) -> nn.Module:
        """Factory hook for controlled temporal encoder variants."""
        return TemporalTerrainNet(self.width, self.window_hours, terrain,
                                  use_availability_mask=self.use_availability_mask)

    def _windows(self, split: Split, target_indices: np.ndarray):
        target_indices = np.asarray(target_indices, dtype=np.int64)
        if not len(target_indices):
            return (np.empty((0, self.window_hours) + split.X.shape[1:], dtype=np.float32),
                    np.empty((0, self.window_hours), dtype=bool))
        first_time = split.times[target_indices[0]]
        prefix = np.flatnonzero(split.times < first_time)
        if len(prefix):
            history_x, history_times = split.X[prefix], split.times[prefix]
        elif split.train_idx is None and split.Y is None and hasattr(self, "history_X_"):
            history_x, history_times = self.history_X_, self.history_times_
        else:
            history_x = history_times = None
        batch = build_temporal_windows(split.X[target_indices], split.times[target_indices], self.window_hours,
                                       history_X=history_x, history_times=history_times)
        return batch.values, batch.available

    def _normalized(self, values: np.ndarray, available: np.ndarray) -> np.ndarray:
        normalized = (values - self.mu_x_) / self.sd_x_
        normalized = np.where(available[..., None, None, None], normalized, 0.0)
        return normalized.astype(np.float32, copy=False)

    def _training_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute one configured objective using train-fold climatology scales."""
        if self.loss_id == "L00":
            return F.mse_loss(prediction, target)
        physical_error = (prediction - target) * torch.as_tensor(
            self.anom_sd_, device=prediction.device, dtype=prediction.dtype
        )
        scales = torch.as_tensor(self.clim_scale_, device=prediction.device, dtype=prediction.dtype)
        if self.loss_id == "L01":
            return torch.mean((physical_error / scales) ** 2)
        rmse_normalized = torch.sqrt(
            torch.mean(physical_error ** 2, dim=(0, 1, 2)) + 1e-12
        ) / scales
        if self.loss_id == "L02":
            return rmse_normalized.mean()
        # L03 balances the original normalized MSE with minibatch normalized RMSE.
        return 0.5 * F.mse_loss(prediction, target) + 0.5 * rmse_normalized.mean()

    def _set_grid(self, split: Split, device: str) -> None:
        st = split.static
        lat, lon = np.meshgrid(st.wrf_lats, st.wrf_lons, indexing="ij")
        gy = (lat - st.gfs_lats[0]) / (st.gfs_lats[-1] - st.gfs_lats[0]) * 2 - 1
        gx = (lon - st.gfs_lons[0]) / (st.gfs_lons[-1] - st.gfs_lons[0]) * 2 - 1
        self.net_.grid.copy_(torch.as_tensor(np.stack((gx, gy), -1)[None], dtype=torch.float32, device=device))

    @torch.no_grad()
    def _predict_windows(self, values: np.ndarray, available: np.ndarray, hours: np.ndarray) -> np.ndarray:
        self.net_.eval(); device = self._dev(); outputs = []
        values = self._normalized(values, available)
        for start in range(0, len(values), 256):
            end = start + 256
            pred = self.net_(torch.as_tensor(values[start:end], device=device),
                             torch.as_tensor(available[start:end], device=device),
                             torch.as_tensor(hours[start:end], dtype=torch.float32, device=device))
            outputs.append((self.clim_[hours[start:end]] + pred.cpu().numpy() * self.anom_sd_).astype(np.float32))
        return np.concatenate(outputs, axis=0)

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("TemporalCNN necesita Y para entrenar")
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(self.seed)
        device, indices = self._dev(), split.train_indices
        if not len(indices):
            raise ValueError("fold sin índices de entrenamiento")
        prefix = np.flatnonzero(split.times < split.times[indices[0]])
        batch = build_temporal_windows(split.X[indices], split.times[indices], self.window_hours,
                                       history_X=split.X[prefix] if len(prefix) else None,
                                       history_times=split.times[prefix] if len(prefix) else None)
        values, available = batch.values, batch.available
        y, timestamps = split.Y[indices], split.times[indices]
        hours = hour_of_day(timestamps)
        self.mu_x_ = split.X[indices].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = split.X[indices].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        self.clim_ = climatology(y, timestamps)
        self.anom_sd_ = (y - self.clim_[hours]).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        train_clim_error = y - self.clim_[hours]
        self.clim_scale_ = np.maximum(
            np.sqrt(np.mean(train_clim_error ** 2, axis=(0, 1, 2))), 1e-6
        ).astype(np.float32)
        terrain, self.feature_names_ = _terrain_bundle(split, self.terrain_set)
        self.net_ = self._build_network(terrain).to(device)
        self._set_grid(split, device)
        self.history_X_ = split.X[indices].copy(); self.history_times_ = split.times[indices].copy()
        n = len(indices)
        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac))); train_pos, val_pos = np.arange(n-n_val), np.arange(n-n_val, n)
        else:
            train_pos, val_pos = np.arange(n), None
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(train_pos) / self.batch_size)))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.lr, total_steps=self.epochs * steps)
        best, best_state = -np.inf, None; self.training_history_ = []
        norm_values = self._normalized(values, available)
        targets = ((y - self.clim_[hours]) / self.anom_sd_).astype(np.float32)
        for epoch in range(1, self.epochs + 1):
            self.net_.train(); order = np.random.permutation(train_pos); total = 0.0; started = time.perf_counter()
            output_gradient_norms = np.zeros(4, dtype=np.float64); n_batches = 0
            for begin in range(0, len(order), self.batch_size):
                batch = order[begin:begin + self.batch_size]
                x = torch.as_tensor(norm_values[batch], device=device)
                mask = torch.as_tensor(available[batch], device=device)
                hb = hours[batch]
                prediction = self.net_(x, mask, torch.as_tensor(hb, dtype=torch.float32, device=device))
                target = torch.as_tensor(targets[batch], device=device)
                prediction.retain_grad()
                loss = self._training_loss(prediction, target)
                optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); scheduler.step()
                output_gradient_norms += prediction.grad.detach().square().sum(dim=(0, 1, 2)).sqrt().cpu().numpy()
                n_batches += 1
                total += float(loss.item()) * len(batch)
            self.training_history_.append({"epoch": epoch, "loss": total / max(1, len(order)),
                                           "output_gradient_norms_RHTUV": (output_gradient_norms / max(1, n_batches)).tolist(),
                                           "elapsed_seconds": time.perf_counter() - started})
            record = self.training_history_[-1]
            print(f"[train] {self.__class__.__name__} seed={self.seed} epoch {epoch}/{self.epochs} "
                  f"loss={record['loss']:.6f} elapsed={record['elapsed_seconds']:.1f}s", flush=True)
            if val_pos is not None:
                pred = self._predict_windows(values[val_pos], available[val_pos], hours[val_pos])
                score = float(1 - (rmse(pred, y[val_pos]) / rmse(self.clim_[hours[val_pos]], y[val_pos])).mean())
                if score > best:
                    best, best_state = score, {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
        self.best_epoch_ = self.epochs
        if best_state is not None:
            self.net_.load_state_dict(best_state); self.best_epoch_ = len(self.training_history_)
        self.net_.eval()

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("fit() must be called before predict()")
        indices = split.eval_indices
        values, available = self._windows(split, indices)
        return self._predict_windows(values, available, hour_of_day(split.times[indices]))

    def save(self, path: str | Path) -> None:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "feature_names": self.feature_names_,
                    "state_dict": self.net_.state_dict(), "mu_x": self.mu_x_, "sd_x": self.sd_x_,
                    "clim": self.clim_, "anom_sd": self.anom_sd_, "history_X": self.history_X_,
                    "clim_scale": self.clim_scale_,
                    "history_times": self.history_times_, "training_history": self.training_history_}, path)

    @classmethod
    def load(cls, path: str | Path) -> "TemporalCNN":
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**{**checkpoint["config"], "device": "auto"})
        model.feature_names_ = list(checkpoint["feature_names"])
        terrain_key = next((key for key in checkpoint["state_dict"]
                            if key == "terrain" or key.endswith(".terrain")), None)
        if terrain_key is None:
            raise ValueError("checkpoint lacks its terrain input tensor")
        terrain = checkpoint["state_dict"][terrain_key][0].cpu().numpy()
        model.net_ = model._build_network(terrain).to(model._dev())
        model.net_.load_state_dict(checkpoint["state_dict"])
        model.mu_x_, model.sd_x_ = checkpoint["mu_x"], checkpoint["sd_x"]
        model.clim_, model.anom_sd_ = checkpoint["clim"], checkpoint["anom_sd"]
        model.clim_scale_ = checkpoint.get("clim_scale", np.ones(4, dtype=np.float32))
        model.history_X_, model.history_times_ = checkpoint["history_X"], checkpoint["history_times"]
        model.training_history_ = checkpoint["training_history"]
        model.net_.eval()
        return model
