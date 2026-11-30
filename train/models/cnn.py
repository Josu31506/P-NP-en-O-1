"""CNN naive del starter, adaptada al contrato Model."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.utils.data import Split, hour_of_day, make_windows
from train.utils.metrics import climatology, rmse
from train.models.base import Model

log = logging.getLogger(__name__)


class Net(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(14, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(width + 9, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 4, 1),
        )

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        ang = 2 * math.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(b, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(b, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


class CNN(Model):
    def __init__(
        self,
        width: int = 64,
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
            "width": self.width,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "device": self.device,
        }

    # ------------------------------------------------------------------ utils
    def _dev(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _seed_everything(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _set_static(self, split: Split, dev: str) -> None:
        st = split.static
        lat, lon = np.meshgrid(st.wrf_lats, st.wrf_lons, indexing="ij")
        gy = (lat - st.gfs_lats[0]) / (st.gfs_lats[-1] - st.gfs_lats[0]) * 2 - 1
        gx = (lon - st.gfs_lons[0]) / (st.gfs_lons[-1] - st.gfs_lons[0]) * 2 - 1
        grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
        dem = (st.dem - st.dem.mean()) / (st.dem.std() + 1e-6)
        dem = torch.tensor(dem, dtype=torch.float32, device=dev)[None, None]
        self.net_.grid.copy_(grid)
        self.net_.dem.copy_(dem)

    def _x(self, W: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((W - self.mu_x_) / self.sd_x_, dtype=torch.float32, device=dev)

    def _y(self, Y: np.ndarray, h: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((Y - self.clim_[h]) / self.anom_sd_, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _predict(self, W: np.ndarray, h: np.ndarray) -> np.ndarray:
        self.net_.eval()
        dev = self._dev()
        out = []
        for s in range(0, len(W), 256):
            x = self._x(W[s:s + 256], dev)
            hb = h[s:s + 256]
            a = self.net_(x, torch.as_tensor(hb, dtype=torch.float32, device=dev))
            out.append((self.clim_[hb] + a.cpu().numpy() * self.anom_sd_).astype(np.float32))
        return np.concatenate(out, axis=0)

    def _internal_score(self, W: np.ndarray, Y: np.ndarray, h: np.ndarray) -> float:
        pred = self._predict(W, h)
        r = rmse(pred, Y)
        rc = rmse(self.clim_[h], Y)
        return float(1.0 - (r / rc).mean())

    # ------------------------------------------------------------------- API
    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNN necesita Y para entrenar")
        self._seed_everything()
        dev = self._dev()
        idx = split.train_indices

        W = make_windows(split.X, split.times)[idx]
        Y = split.Y[idx]
        t = split.times[idx]
        h = hour_of_day(t)

        self.mu_x_ = split.X[idx].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = split.X[idx].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        self.clim_ = climatology(Y, t)
        self.anom_sd_ = (Y - self.clim_[h]).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6

        self.net_ = Net(self.width).to(dev)
        self._set_static(split, dev)

        n = len(idx)
        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac)))
            tr_pos = np.arange(n - n_val)
            va_pos = np.arange(n - n_val, n)
        else:
            tr_pos = np.arange(n)
            va_pos = None

        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(tr_pos) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * steps)

        best = -np.inf
        best_state = None
        best_epoch = 0

        for ep in range(1, self.epochs + 1):
            self.net_.train()
            order = np.random.permutation(tr_pos)
            t0 = time.time()
            total = 0.0
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                x = self._x(W[b], dev)
                hb = h[b]
                y = self._y(Y[b], hb, dev)
                pred = self.net_(x, torch.as_tensor(hb, dtype=torch.float32, device=dev))
                loss = F.mse_loss(pred, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                total += float(loss.item()) * len(b)
            msg = f"epoch {ep:02d}/{self.epochs} loss={total / max(1, len(order)):.4f}"
            if va_pos is not None:
                sc = self._internal_score(W[va_pos], Y[va_pos], h[va_pos])
                msg += f" val={sc:.4f}"
                if sc > best:
                    best = sc
                    best_epoch = ep
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            msg += f" {time.time() - t0:.1f}s"
            log.info(msg)

        if best_state is not None:
            self.net_.load_state_dict(best_state)
            self.best_internal_score_ = float(best)
            self.best_epoch_ = int(best_epoch)
        else:
            self.best_internal_score_ = None
            self.best_epoch_ = int(self.epochs)
        self.net_.eval()

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("llama a fit() antes de predict()")
        idx = split.eval_indices
        W = make_windows(split.X, split.times)[idx]
        h = hour_of_day(split.times[idx])
        return self._predict(W, h)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config,
                "state_dict": self.net_.state_dict(),
                "mu_x": self.mu_x_,
                "sd_x": self.sd_x_,
                "clim": self.clim_,
                "anom_sd": self.anom_sd_,
                "best_epoch": getattr(self, "best_epoch_", None),
                "best_internal_score": getattr(self, "best_internal_score_", None),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CNN":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"])
        cfg["device"] = "auto"  # portable entre GPU y CPU
        obj = cls(**cfg)
        obj.mu_x_ = ckpt["mu_x"]
        obj.sd_x_ = ckpt["sd_x"]
        obj.clim_ = ckpt["clim"]
        obj.anom_sd_ = ckpt["anom_sd"]
        obj.best_epoch_ = ckpt.get("best_epoch")
        obj.best_internal_score_ = ckpt.get("best_internal_score")
        obj.net_ = Net(obj.width).to(obj._dev())
        obj.net_.load_state_dict(ckpt["state_dict"])
        obj.net_.eval()
        return obj
