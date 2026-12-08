"""VAE + CNN (experimento histórico): VAE sobre Y y CNN GFS -> latente.

El VAE condicional puro está en `train/models/vae.py`. Este archivo se conserva
para poder comparar las corridas antiguas con el mismo nombre de modelo.

Dos etapas:

1. Un VAE comprime la anomalía WRF (70x35x4) en un mapa latente espacial
   `(latent, 9, 5)`, condicionado por el relieve.
2. Una CNN predice ese mapa desde las ventanas GFS + hora + relieve, y se
   entrena de forma conjunta con el decoder optimizando directamente la
   anomalía final (además del profesor forzado sobre el mapa latente).

En inferencia se usa la media del decoder, porque RMSE premia la media
condicional. Con `samples > 1` se promedian realizaciones con ruido en el
mapa latente (ensamble barato).
"""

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
from train.utils.common import log_fit_progress

log = logging.getLogger(__name__)

BOT = (9, 5)  # cuello de botella: 70x35 -> 35x18 -> 18x9 -> 9x5


class Autoencoder(nn.Module):
    """Comprime (B,4,70,35) a (B,latent,9,5) y reconstruye de vuelta."""

    def __init__(self, width: int = 32, latent: int = 32, use_dem: bool = True):
        super().__init__()
        self.width = int(width)
        self.latent = int(latent)
        self.use_dem = bool(use_dem)
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))

        cin = 4 + int(self.use_dem)
        self.enc = nn.Sequential(
            nn.Conv2d(cin, width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
        )
        self.to_mu = nn.Conv2d(2 * width, latent, 1)
        self.to_logvar = nn.Conv2d(2 * width, latent, 1)

        self.from_z = nn.Conv2d(latent + int(self.use_dem), 2 * width, 1)
        self.dec1 = nn.Sequential(nn.Conv2d(2 * width + int(self.use_dem), width, 3, padding=1), nn.GELU())
        self.dec2 = nn.Sequential(nn.Conv2d(width + int(self.use_dem), width, 3, padding=1), nn.GELU())
        self.dec3 = nn.Conv2d(width + int(self.use_dem), 4, 1)

    def _with_dem(self, f: torch.Tensor) -> torch.Tensor:
        if not self.use_dem:
            return f
        d = F.interpolate(self.dem, size=f.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f, d.expand(f.shape[0], -1, -1, -1)], 1)

    def encode(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.enc(self._with_dem(y))
        return self.to_mu(f), self.to_logvar(f)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        f = self.from_z(self._with_dem(z))
        f = self.dec1(self._with_dem(F.interpolate(f, size=(18, 10), mode="nearest")))
        f = self.dec2(self._with_dem(F.interpolate(f, size=(36, 20), mode="nearest")))
        return self.dec3(self._with_dem(F.interpolate(f, size=(70, 35), mode="nearest")))

    def forward(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(y)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar

    def decoder_parameters(self) -> list[torch.nn.Parameter]:
        return (list(self.from_z.parameters()) + list(self.dec1.parameters())
                + list(self.dec2.parameters()) + list(self.dec3.parameters()))


class Predictor(nn.Module):
    """GFS (t-2, t-1, t) + hora + relieve -> mapa latente (B,latent,9,5)."""

    def __init__(self, width: int = 32, latent: int = 32, use_dem: bool = True):
        super().__init__()
        self.use_dem = bool(use_dem)
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        self.enc = nn.Sequential(
            nn.Conv2d(14 + int(use_dem), width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.to_z = nn.Sequential(nn.Conv2d(width, latent, 1), nn.GELU())

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        ang = 2 * math.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(b, 2, 17, 13)
        f = torch.cat([x, hh], 1)
        if self.use_dem:
            d = F.interpolate(self.dem, size=(17, 13), mode="bilinear", align_corners=False)
            f = torch.cat([f, d.expand(b, -1, -1, -1)], 1)
        f = self.enc(f)
        return self.to_z(F.interpolate(f, size=BOT, mode="bilinear", align_corners=False))


class VAECNN(Model):
    PROGRESS_NAME = "vae_cnn"

    def __init__(
        self,
        width: int = 32,
        latent: int = 32,
        epochs: int = 25,
        vae_epochs: int = 12,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        beta: float = 1e-3,
        joint_weight: float = 1.0,
        use_dem: bool = True,
        samples: int = 1,
        sample_scale: float = 0.25,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
    ):
        self.width = int(width)
        self.latent = int(latent)
        self.epochs = int(epochs)
        self.vae_epochs = int(vae_epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta = float(beta)
        self.joint_weight = float(joint_weight)
        self.use_dem = bool(use_dem)
        self.samples = max(1, int(samples))
        self.sample_scale = float(sample_scale)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.device = str(device)
        self.config = {
            "width": self.width,
            "latent": self.latent,
            "epochs": self.epochs,
            "vae_epochs": self.vae_epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "beta": self.beta,
            "joint_weight": self.joint_weight,
            "use_dem": self.use_dem,
            "samples": self.samples,
            "sample_scale": self.sample_scale,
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

    def _x(self, W: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((W - self.mu_x_) / self.sd_x_, dtype=torch.float32, device=dev)

    def _y(self, Y: np.ndarray, h: np.ndarray, dev: str) -> torch.Tensor:
        a = (Y - self.clim_[h]) / self.anom_sd_
        return torch.as_tensor(a, dtype=torch.float32, device=dev).permute(0, 3, 1, 2)

    @torch.no_grad()
    def _predict(
        self,
        W: np.ndarray,
        h: np.ndarray,
        clim: np.ndarray | None = None,
        anom_sd: np.ndarray | None = None,
    ) -> np.ndarray:
        self.ae_.eval()
        self.pred_.eval()
        dev = self._dev()
        clim_ = self.clim_ if clim is None else clim
        sd_ = self.anom_sd_ if anom_sd is None else anom_sd
        out = []
        for s in range(0, len(W), 256):
            x = self._x(W[s:s + 256], dev)
            hb = h[s:s + 256]
            z = self.pred_(x, torch.as_tensor(hb, dtype=torch.float32, device=dev))
            if self.samples == 1:
                a = self.ae_.decode(z)
            else:
                draws = [
                    self.ae_.decode(z + torch.randn_like(z) * self.sample_scale)
                    for _ in range(self.samples)
                ]
                a = torch.stack(draws).mean(0)
            out.append((clim_[hb] + a.permute(0, 2, 3, 1).cpu().numpy() * sd_).astype(np.float32))
        return np.concatenate(out, axis=0)

    def _internal_score(
        self,
        W: np.ndarray,
        Y: np.ndarray,
        h: np.ndarray,
        clim: np.ndarray | None = None,
        anom_sd: np.ndarray | None = None,
    ) -> float:
        clim_ = self.clim_ if clim is None else clim
        pred = self._predict(W, h, clim=clim_, anom_sd=anom_sd)
        r = rmse(pred, Y)
        rc = rmse(clim_[h], Y)
        return float(1.0 - (r / rc).mean())

    # ------------------------------------------------------------------- API
    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("VAECNN necesita Y para entrenar")
        self._seed_everything()
        dev = self._dev()
        idx = split.train_indices

        W = make_windows(split.X, split.times)[idx]
        Y = split.Y[idx]
        h = hour_of_day(split.times[idx])

        n = len(idx)
        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac)))
            tr_pos = np.arange(n - n_val)
            va_pos = np.arange(n - n_val, n)
        else:
            tr_pos = np.arange(n)
            va_pos = None

        fit_idx = idx[tr_pos]
        fit_y = Y[tr_pos]
        fit_h = h[tr_pos]
        self.mu_x_ = split.X[fit_idx].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = split.X[fit_idx].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        self.clim_ = climatology(fit_y, split.times[fit_idx])
        self.anom_sd_ = (fit_y - self.clim_[fit_h]).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        val_clim = self.clim_ if va_pos is not None else None
        val_sd = self.anom_sd_ if va_pos is not None else None

        self.ae_ = Autoencoder(self.width, self.latent, self.use_dem).to(dev)
        self.pred_ = Predictor(self.width, self.latent, self.use_dem).to(dev)
        if self.use_dem:
            dem = split.static.dem
            dem = (dem - dem.mean()) / (dem.std() + 1e-6)
            d = torch.as_tensor(dem, dtype=torch.float32, device=dev)[None, None]
            self.ae_.dem.copy_(d)
            self.pred_.dem.copy_(d)

        # ----- etapa 1: VAE sobre la anomalía de alta resolución
        opt_ae = torch.optim.AdamW(self.ae_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps_ae = max(1, int(np.ceil(len(tr_pos) / self.batch_size)))
        sched_ae = torch.optim.lr_scheduler.OneCycleLR(
            opt_ae, max_lr=self.lr, total_steps=self.vae_epochs * steps_ae,
        )
        updates_ae = 0
        for ep in range(1, self.vae_epochs + 1):
            self.ae_.train()
            order = np.random.permutation(tr_pos)
            t0 = time.time()
            total = 0.0
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                yb = self._y(Y[b], h[b], dev)
                mu, logvar = self.ae_.encode(yb)
                recon = self.ae_.decode(self.ae_.reparameterize(mu, logvar))
                mse = F.mse_loss(recon, yb)
                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
                loss = mse + self.beta * kl
                opt_ae.zero_grad(set_to_none=True)
                loss.backward()
                opt_ae.step()
                sched_ae.step()
                updates_ae += 1
                total += float(loss.item()) * len(b)
            log_fit_progress(
                log,
                model=self.PROGRESS_NAME,
                stage="vae_pretrain",
                iteration=ep,
                total_iterations=self.vae_epochs,
                loss=total / max(1, len(order)),
                elapsed_s=time.time() - t0,
            )

        # ----- etapa 2: GFS -> mapa latente, conjunta con el decoder
        with torch.no_grad():
            self.ae_.eval()
            z_all = []
            for s in range(0, n, 256):
                yb = self._y(Y[s:s + 256], h[s:s + 256], dev)
                z_all.append(self.ae_.encode(yb)[0].cpu().numpy())
            z_target = torch.as_tensor(np.concatenate(z_all), dtype=torch.float32, device=dev)

        params = list(self.pred_.parameters()) + self.ae_.decoder_parameters()
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(tr_pos) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * steps)
        best = -np.inf
        best_state = None
        best_epoch = 0
        updates = updates_ae
        for ep in range(1, self.epochs + 1):
            self.pred_.train()
            order = np.random.permutation(tr_pos)
            t0 = time.time()
            total = 0.0
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                x = self._x(W[b], dev)
                yb = self._y(Y[b], h[b], dev)
                z = self.pred_(x, torch.as_tensor(h[b], dtype=torch.float32, device=dev))
                loss_z = F.mse_loss(z, z_target[b])
                loss_y = F.mse_loss(self.ae_.decode(z), yb)
                loss = loss_z + self.joint_weight * loss_y
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                updates += 1
                total += float(loss.item()) * len(b)
            val_score = None
            if va_pos is not None:
                sc = self._internal_score(
                    W[va_pos], Y[va_pos], h[va_pos],
                    clim=val_clim, anom_sd=val_sd,
                )
                val_score = sc
                if sc > best:
                    best = sc
                    best_epoch = ep
                    best_state = {
                        "pred": {k: v.detach().clone() for k, v in self.pred_.state_dict().items()},
                        "ae": {k: v.detach().clone() for k, v in self.ae_.state_dict().items()},
                    }
            log_fit_progress(
                log,
                model=self.PROGRESS_NAME,
                stage="latent_predictor",
                iteration=ep,
                total_iterations=self.epochs,
                loss=total / max(1, len(order)),
                val_score=val_score,
                elapsed_s=time.time() - t0,
            )

        if best_state is not None:
            self.pred_.load_state_dict(best_state["pred"])
            self.ae_.load_state_dict(best_state["ae"])
            self.best_internal_score_ = float(best)
            self.best_epoch_ = int(best_epoch)
            self.best_updates_ = int(updates_ae + best_epoch * steps)
        else:
            self.best_internal_score_ = None
            self.best_epoch_ = int(self.epochs)
            self.best_updates_ = int(updates)
        self.ae_.eval()
        self.pred_.eval()

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "ae_") or not hasattr(self, "pred_"):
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
                "ae": self.ae_.state_dict(),
                "pred": self.pred_.state_dict(),
                "mu_x": self.mu_x_,
                "sd_x": self.sd_x_,
                "clim": self.clim_,
                "anom_sd": self.anom_sd_,
                "best_epoch": getattr(self, "best_epoch_", None),
                "best_internal_score": getattr(self, "best_internal_score_", None),
                "best_updates": getattr(self, "best_updates_", None),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "VAECNN":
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
        obj.best_updates_ = ckpt.get("best_updates")
        dev = obj._dev()
        obj.ae_ = Autoencoder(obj.width, obj.latent, obj.use_dem).to(dev)
        obj.pred_ = Predictor(obj.width, obj.latent, obj.use_dem).to(dev)
        obj.ae_.load_state_dict(ckpt["ae"])
        obj.pred_.load_state_dict(ckpt["pred"])
        obj.ae_.eval()
        obj.pred_.eval()
        return obj
