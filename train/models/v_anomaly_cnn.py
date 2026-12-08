"""CNN de V que aprende anomalías GFS horarias y predice residuo WRF V."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.base import Model
from train.utils.common import log_fit_progress
from train.utils.data import Split, hour_of_day, make_windows
from train.utils.metrics import climatology

log = logging.getLogger(__name__)


class _VAnomalyNet(nn.Module):
    """Encoder GFS temporal (6 canales x 3 lags) y decoder WRF condicionado."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(20, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.register_buffer("coords", torch.zeros(1, 2, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(width + 11, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 1, 1),
        )

    def forward(self, x: torch.Tensor, time_features: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        # x: (batch, 3, 17, 13, 6) -> seis predictores por cada uno de 3 lags.
        x = x.permute(0, 1, 4, 2, 3).reshape(batch, 18, 17, 13)
        temporal = time_features[..., None, None].expand(batch, 2, 17, 13)
        encoded = self.enc(torch.cat([x, temporal], dim=1))
        encoded = F.grid_sample(
            encoded, self.grid.expand(batch, -1, -1, -1),
            mode="bilinear", padding_mode="border", align_corners=True,
        )
        decoded = torch.cat([
            encoded, self.dem.expand(batch, -1, -1, -1),
            self.coords.expand(batch, -1, -1, -1),
            self.static.expand(batch, -1, -1, -1),
        ], dim=1)
        return self.dec(decoded).permute(0, 2, 3, 1)[..., 0]


class VAnomalyCNN(Model):
    """Predice solo V WRF como climatología horaria + residuo CNN.

    Los cuatro campos GFS se expresan como anomalías horarias por celda coarse.
    Se añaden componentes unitarias U/V para representar dirección del viento,
    y se conservan los tres lags. Las estadísticas de entrada y salida se ajustan
    solo en el segmento que aporta gradiente en la selección interna del fold.
    Las otras variables de salida permanecen en su climatología WRF.
    """

    PROGRESS_NAME = "v_anomaly_cnn"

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
    ):
        self.width = int(width)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.device = str(device)
        self.config = {
            "width": self.width, "epochs": self.epochs,
            "batch_size": self.batch_size, "lr": self.lr,
            "weight_decay": self.weight_decay, "val_frac": self.val_frac,
            "seed": self.seed, "device": self.device,
        }

    def _dev(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _seed(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    @staticmethod
    def _time_features(times: np.ndarray) -> np.ndarray:
        hour = hour_of_day(times)
        angle = 2 * np.pi * hour / 24.0
        return np.stack((np.sin(angle), np.cos(angle)), axis=1).astype(np.float32)

    @staticmethod
    def _hourly_mean(values: np.ndarray, times: np.ndarray) -> np.ndarray:
        hours = hour_of_day(times)
        out = np.empty((24,) + values.shape[1:], dtype=np.float32)
        overall = values.mean(axis=0)
        for hour in range(24):
            selected = values[hours == hour]
            out[hour] = selected.mean(axis=0) if len(selected) else overall
        return out

    @staticmethod
    def _features(X: np.ndarray, times: np.ndarray, gfs_clim: np.ndarray) -> np.ndarray:
        """Anomalías GFS + dirección unitaria del viento en la grilla coarse."""
        hours = hour_of_day(times)
        anomaly = X - gfs_clim[hours]
        u, v = X[..., 2], X[..., 3]
        speed = np.maximum(np.hypot(u, v), 1e-3)
        unit_u, unit_v = u / speed, v / speed
        return np.concatenate((anomaly, unit_u[..., None], unit_v[..., None]), axis=-1).astype(np.float32)

    def _set_static(self, split: Split) -> None:
        st = split.static
        lat, lon = np.meshgrid(st.wrf_lats, st.wrf_lons, indexing="ij")
        gy = (lat - st.gfs_lats[0]) / (st.gfs_lats[-1] - st.gfs_lats[0]) * 2 - 1
        gx = (lon - st.gfs_lons[0]) / (st.gfs_lons[-1] - st.gfs_lons[0]) * 2 - 1
        grid = np.stack((gx, gy), axis=-1)[None]
        dem = (st.dem - st.dem.mean()) / (st.dem.std() + 1e-6)
        coords = np.stack(
            ((lat - lat.mean()) / (lat.std() + 1e-6),
             (lon - lon.mean()) / (lon.std() + 1e-6)), axis=0,
        )
        dev = self._dev()
        self.net_.grid.copy_(torch.as_tensor(grid, dtype=torch.float32, device=dev))
        self.net_.dem.copy_(torch.as_tensor(dem[None, None], dtype=torch.float32, device=dev))
        self.net_.coords.copy_(torch.as_tensor(coords[None], dtype=torch.float32, device=dev))

    def _normalized_windows(self, split: Split, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        features = self._features(split.X, split.times, self.gfs_clim_)
        windows = make_windows(features, split.times)[ids]
        windows = (windows - self.mu_x_) / self.sd_x_
        return windows.astype(np.float32), self._time_features(split.times[ids])

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("VAnomalyCNN necesita Y para entrenar")
        self._seed()
        dev = self._dev()
        idx = np.asarray(split.train_indices, dtype=np.int64)
        parsed = pd.to_datetime(split.times, format="%Y%m%d%H")
        timestamps = set(parsed)
        complete_lags = np.array([
            stamp - pd.Timedelta(hours=1) in timestamps
            and stamp - pd.Timedelta(hours=2) in timestamps
            for stamp in parsed
        ])
        original_n = len(idx)
        idx = idx[complete_lags[idx]]
        if not len(idx):
            raise ValueError("VAnomalyCNN no tiene horas de entrenamiento con lags completos")
        if len(idx) != original_n:
            log.info("%s omite %d/%d horas de train sin lags t-1/t-2 completos",
                     self.PROGRESS_NAME, original_n - len(idx), original_n)
        n = len(idx)
        n_val = max(1, int(round(n * self.val_frac))) if self.val_frac > 0 and n >= 30 else 0
        tr_pos = np.arange(n - n_val)
        va_pos = np.arange(n - n_val, n) if n_val else None
        fit_ids = idx[tr_pos]
        self.gfs_clim_ = self._hourly_mean(split.X[fit_ids], split.times[fit_ids])
        features = self._features(split.X, split.times, self.gfs_clim_)
        self.mu_x_ = features[fit_ids].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = features[fit_ids].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        windows_all = make_windows(features, split.times)
        W = (windows_all[idx] - self.mu_x_) / self.sd_x_
        del windows_all, features
        tf = self._time_features(split.times[idx])

        self.clim_ = climatology(split.Y[fit_ids], split.times[fit_ids])
        h = hour_of_day(split.times[idx])
        residual = split.Y[idx, ..., 3] - self.clim_[h, ..., 3]
        self.anom_sd_ = float(residual[tr_pos].std() + 1e-6)
        target = residual / self.anom_sd_

        self.net_ = _VAnomalyNet(self.width).to(dev)
        self._set_static(split)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(tr_pos) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * steps)
        best_score, best_state, best_epoch, updates = -np.inf, None, 0, 0
        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            order = np.random.permutation(tr_pos)
            t0, total_loss = time.time(), 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                xb = torch.as_tensor(W[batch], dtype=torch.float32, device=dev)
                tb = torch.as_tensor(tf[batch], dtype=torch.float32, device=dev)
                yb = torch.as_tensor(target[batch], dtype=torch.float32, device=dev)
                pred = self.net_(xb, tb)
                loss = F.mse_loss(pred, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                updates += 1
                total_loss += float(loss.item()) * len(batch)

            val_score = None
            if va_pos is not None:
                self.net_.eval()
                val_pred = []
                with torch.no_grad():
                    for start in range(0, len(va_pos), 64):
                        b = va_pos[start:start + 64]
                        xb = torch.as_tensor(W[b], dtype=torch.float32, device=dev)
                        tb = torch.as_tensor(tf[b], dtype=torch.float32, device=dev)
                        val_pred.append(self.net_(xb, tb).cpu().numpy())
                pred_residual = np.concatenate(val_pred) * self.anom_sd_
                val_base = self.clim_[h[va_pos], ..., 3]
                rmse_model = float(np.sqrt(np.mean((val_base + pred_residual - split.Y[idx[va_pos], ..., 3]) ** 2)))
                rmse_base = float(np.sqrt(np.mean((val_base - split.Y[idx[va_pos], ..., 3]) ** 2)))
                val_score = 1.0 - rmse_model / max(rmse_base, 1e-8)
                if val_score > best_score:
                    best_score = val_score
                    best_epoch = epoch
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}

            log_fit_progress(
                log, model=self.PROGRESS_NAME, variable="V", stage="fit",
                iteration=epoch, total_iterations=self.epochs,
                loss=total_loss / max(1, len(order)), val_score=val_score,
                elapsed_s=time.time() - t0,
            )

        if best_state is not None:
            self.net_.load_state_dict(best_state)
            self.best_internal_score_ = float(best_score)
            self.best_epoch_ = int(best_epoch)
            self.best_updates_ = int(best_epoch * steps)
        else:
            self.best_internal_score_ = None
            self.best_epoch_ = self.epochs
            self.best_updates_ = int(updates)
        self.net_.eval()

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("llama a fit() antes de predict()")
        ids = np.asarray(split.eval_indices, dtype=np.int64)
        W, tf = self._normalized_windows(split, ids)
        h = hour_of_day(split.times[ids])
        dev = self._dev()
        residuals = []
        self.net_.eval()
        with torch.no_grad():
            for start in range(0, len(W), 64):
                xb = torch.as_tensor(W[start:start + 64], dtype=torch.float32, device=dev)
                tb = torch.as_tensor(tf[start:start + 64], dtype=torch.float32, device=dev)
                residuals.append(self.net_(xb, tb).cpu().numpy())
        residual = np.concatenate(residuals, axis=0) * self.anom_sd_
        pred = self.clim_[h].copy()
        pred[..., 3] += residual
        return pred.astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": self.config,
            "state_dict": {k: v.detach().cpu() for k, v in self.net_.state_dict().items()},
            "gfs_clim": self.gfs_clim_, "mu_x": self.mu_x_, "sd_x": self.sd_x_,
            "clim": self.clim_, "anom_sd": self.anom_sd_,
            "best_epoch": getattr(self, "best_epoch_", None),
            "best_internal_score": getattr(self, "best_internal_score_", None),
            "best_updates": getattr(self, "best_updates_", None),
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "VAnomalyCNN":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = dict(ckpt["config"])
        config["device"] = "auto"
        obj = cls(**config)
        obj.gfs_clim_ = ckpt["gfs_clim"]
        obj.mu_x_, obj.sd_x_ = ckpt["mu_x"], ckpt["sd_x"]
        obj.clim_, obj.anom_sd_ = ckpt["clim"], ckpt["anom_sd"]
        obj.best_epoch_ = ckpt.get("best_epoch")
        obj.best_internal_score_ = ckpt.get("best_internal_score")
        obj.best_updates_ = ckpt.get("best_updates")
        obj.net_ = _VAnomalyNet(obj.width).to(obj._dev())
        obj.net_.load_state_dict(ckpt["state_dict"])
        obj.net_.eval()
        return obj
