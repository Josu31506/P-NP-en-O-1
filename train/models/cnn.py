"""CNN naive del starter, adaptada al contrato Model."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.utils.data import Split, VARS, hour_of_day, make_windows
from train.utils.metrics import OFFICIAL_CLIM_RMSE, climatology, rmse
from train.models.base import Model
from train.models.checkpoint_io import load_model_checkpoint
from train.utils.common import log_fit_progress

log = logging.getLogger(__name__)


def _parse_vars(v) -> tuple[str, ...] | None:
    """Acepta None, 'RH,U,V' o una secuencia; devuelve tupla de nombres."""
    if v is None:
        return None
    if isinstance(v, str):
        parts = [x.strip() for x in v.split(",") if x.strip()]
    else:
        parts = [str(x) for x in v]
    return tuple(parts) if parts else None


class Net(nn.Module):
    def __init__(self, width: int = 64, n_out: int = 4, dropout: float = 0.0):
        super().__init__()
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout debe estar en [0, 1)")
        enc_layers = [
            nn.Conv2d(14, width, 3, padding=1), nn.GELU(),
        ]
        if dropout > 0:
            enc_layers.append(nn.Dropout2d(float(dropout)))
        enc_layers.extend([nn.Conv2d(width, width, 3, padding=1), nn.GELU()])
        if dropout > 0:
            enc_layers.append(nn.Dropout2d(float(dropout)))
        self.enc = nn.Sequential(*enc_layers)
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        dec_layers = [
            nn.Conv2d(width + 9, width, 3, padding=1), nn.GELU(),
        ]
        if dropout > 0:
            dec_layers.append(nn.Dropout2d(float(dropout)))
        dec_layers.extend([nn.Conv2d(width, width, 3, padding=1), nn.GELU()])
        if dropout > 0:
            dec_layers.append(nn.Dropout2d(float(dropout)))
        dec_layers.append(nn.Conv2d(width, n_out, 1))
        self.dec = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        hh = tf[..., None, None].expand(b, tf.shape[1], 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(b, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


def _same_hour_permutation(hours: np.ndarray) -> np.ndarray:
    """Permuta muestras dentro de cada hora UTC y deja intactos los grupos unitarios."""
    hours = np.asarray(hours)
    partners = np.arange(len(hours), dtype=np.int64)
    for hour in np.unique(hours):
        positions = np.flatnonzero(hours == hour)
        if len(positions) > 1:
            shuffled = np.random.permutation(positions)
            partners[shuffled] = np.roll(shuffled, 1)
    return partners


def _mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    tf: torch.Tensor,
    hours: np.ndarray,
    alpha: float,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Mezcla muestras completas con igual hora UTC para conservar los features de reloj."""
    if alpha <= 0 or len(hours) < 2:
        return x, y, tf, sample_weights
    partners = _same_hour_permutation(hours)
    partner_idx = torch.as_tensor(partners, dtype=torch.long, device=x.device)
    lam_np = np.random.beta(alpha, alpha, size=len(hours)).astype(np.float32)
    lam = torch.as_tensor(lam_np, dtype=x.dtype, device=x.device)

    def blend(batch: torch.Tensor) -> torch.Tensor:
        shape = (len(hours),) + (1,) * (batch.ndim - 1)
        weight = lam.view(shape)
        return weight * batch + (1.0 - weight) * batch.index_select(0, partner_idx)

    mixed_weights = None
    if sample_weights is not None:
        weight = lam.to(dtype=sample_weights.dtype)
        mixed_weights = (
            weight * sample_weights
            + (1.0 - weight) * sample_weights.index_select(0, partner_idx)
        )
    return blend(x), blend(y), tf, mixed_weights


class CNN(Model):
    PROGRESS_NAME = "cnn"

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
        recency_tau: float | None = None,
        recency_floor: float = 0.0,
        recency_vars: tuple[str, ...] | None = None,
        input_noise_std: float = 0.0,
        dropout: float = 0.0,
        mixup_alpha: float = 0.0,
        official_metric: bool = False,
    ):
        self.width = int(width)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.device = str(device)
        # Peso por recencia: w = exp(-edad_dias / recency_tau), normalizado a
        # media 1. None = entrenamiento uniforme (comportamiento histórico).
        # `recency_vars` limita la recencia a esas variables de salida (el resto
        # se entrena uniforme). None = todas.
        self.recency_tau = None if recency_tau is None else float(recency_tau)
        self.recency_floor = float(recency_floor)
        self.recency_vars = _parse_vars(recency_vars)
        self.input_noise_std = float(input_noise_std)
        self.dropout = float(dropout)
        self.mixup_alpha = float(mixup_alpha)
        self.official_metric = bool(official_metric)
        if not np.isfinite(self.input_noise_std) or self.input_noise_std < 0:
            raise ValueError("input_noise_std debe ser finito y >= 0")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout debe estar en [0, 1)")
        if not np.isfinite(self.mixup_alpha) or self.mixup_alpha < 0:
            raise ValueError("mixup_alpha debe ser finito y >= 0")
        self.config = {
            "width": self.width,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "device": self.device,
            "recency_tau": self.recency_tau,
            "recency_floor": self.recency_floor,
            "recency_vars": list(self.recency_vars) if self.recency_vars else None,
            "input_noise_std": self.input_noise_std,
            "dropout": self.dropout,
            "mixup_alpha": self.mixup_alpha,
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

    def _time_features(self, times: np.ndarray) -> np.ndarray:
        """Features temporales por muestra: hora del día (sin, cos)."""
        h = hour_of_day(times)
        ang = 2.0 * np.pi * h / 24.0
        return np.stack([np.sin(ang), np.cos(ang)], 1).astype(np.float32)

    def _x(self, W: np.ndarray, dev: str, h: np.ndarray | None = None) -> torch.Tensor:
        return torch.as_tensor((W - self.mu_x_) / self.sd_x_, dtype=torch.float32, device=dev)

    def _extra_state(self) -> dict:
        return {}

    def _restore_extra_state(self, ckpt: dict) -> None:
        pass

    def _y(self, Y: np.ndarray, h: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((Y - self.clim_[h]) / self.anom_sd_, dtype=torch.float32, device=dev)

    def _channel_weights(self) -> np.ndarray | None:
        """Pesos por variable para alinear la pérdida con el score oficial.

        El score divide cada RMSE por una constante fija; variables con
        constante pequeña (T, V) pesan más por unidad de error. Se normaliza a
        media 1 para conservar la escala de la pérdida.
        """
        if not self.official_metric:
            return None
        out_vars = self._out_vars()
        w = np.array([1.0 / OFFICIAL_CLIM_RMSE[v] for v in out_vars], dtype=np.float32)
        return w / w.mean()

    def _loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Pérdida supervisada; subclases pueden ponderar canales específicos."""
        w = self._channel_weights()
        if w is None:
            return F.mse_loss(pred, target)
        weights = pred.new_tensor(w).view(1, 1, 1, -1)
        return ((pred - target).square() * weights).mean()

    def _out_vars(self) -> tuple[str, ...]:
        """Nombres de las variables de salida, en el orden de los canales."""
        return VARS

    def _sample_weights(self, times: np.ndarray) -> np.ndarray | None:
        """Peso por recencia (media 1) o None si el entrenamiento es uniforme.

        `times` son las horas de entrenamiento del fold. Las muestras más
        recientes pesan más, para acercar la pérdida a la estación del test.
        """
        if self.recency_tau is None:
            return None
        ts = pd.to_datetime(times, format="%Y%m%d%H")
        age_days = ((ts.max() - ts).total_seconds() / 86400.0)
        age_days = np.asarray(age_days, dtype=np.float64)
        w = np.exp(-age_days / self.recency_tau)
        if self.recency_floor > 0:
            w = np.maximum(w, self.recency_floor)
        return (w / w.mean()).astype(np.float32)

    def _recency_channels(self, n_out: int) -> list[int]:
        """Canales de salida a los que se aplica recencia."""
        if self.recency_tau is None:
            return []
        out_vars = self._out_vars()
        if self.recency_vars is None:
            return list(range(n_out))
        return [i for i, v in enumerate(out_vars) if v in self.recency_vars]

    def _weighted_loss(
        self, pred: torch.Tensor, target: torch.Tensor,
        sw: np.ndarray | torch.Tensor, channels: list[int],
    ) -> torch.Tensor:
        """MSE ponderada: recencia solo en `channels`, uniforme en el resto."""
        se = (pred - target) ** 2
        cw = self._channel_weights()
        if cw is not None:
            se = se * pred.new_tensor(cw).view(1, 1, 1, -1)
        n_out = pred.shape[-1]
        w = torch.as_tensor(sw, dtype=pred.dtype, device=pred.device).view(-1, 1, 1, 1)
        if len(channels) < n_out:
            ch = torch.ones(1, 1, 1, n_out, dtype=pred.dtype, device=pred.device)
            ch[..., channels] = 0.0
            # canal recencia: multiplica por w; canal uniforme: deja 1
            w = w * (1.0 - ch) + ch
        return (se * w).sum() / (w.sum() * pred[0, ..., 0].numel())

    @torch.no_grad()
    def _predict(
        self,
        W: np.ndarray,
        h: np.ndarray,
        tf: np.ndarray,
        clim: np.ndarray | None = None,
        anom_sd: np.ndarray | None = None,
    ) -> np.ndarray:
        self.net_.eval()
        dev = self._dev()
        clim_ = self.clim_ if clim is None else clim
        sd_ = self.anom_sd_ if anom_sd is None else anom_sd
        out = []
        for s in range(0, len(W), 256):
            hb = h[s:s + 256]
            x = self._x(W[s:s + 256], dev, hb)
            tfb = torch.as_tensor(tf[s:s + 256], dtype=torch.float32, device=dev)
            a = self.net_(x, tfb)
            out.append((clim_[hb] + a.cpu().numpy() * sd_).astype(np.float32))
        return np.concatenate(out, axis=0)

    def _internal_score(
        self,
        W: np.ndarray,
        Y: np.ndarray,
        h: np.ndarray,
        tf: np.ndarray,
        clim: np.ndarray | None = None,
        anom_sd: np.ndarray | None = None,
    ) -> float:
        clim_ = self.clim_ if clim is None else clim
        pred = self._predict(W, h, tf, clim=clim_, anom_sd=anom_sd)
        r = rmse(pred, Y)
        if self.official_metric:
            denom = np.array([OFFICIAL_CLIM_RMSE[v] for v in self._out_vars()])
            return float(1.0 - (r / denom).mean())
        rc = rmse(clim_[h], Y)
        return float(1.0 - (r / rc).mean())

    # ------------------------------------------------------------------- API
    def _make_net(self) -> Net:
        return Net(self.width, dropout=self.dropout)

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNN necesita Y para entrenar")
        self._seed_everything()
        dev = self._dev()
        idx = split.train_indices

        W = make_windows(split.X, split.times, getattr(self, "n_lags", 3))[idx]
        Y = split.Y[idx]
        t = split.times[idx]
        h = hour_of_day(t)
        tf = self._time_features(t)
        sw = self._sample_weights(t)
        recency_channels = self._recency_channels(len(self._out_vars()))

        n = len(idx)
        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac)))
            tr_pos = np.arange(n - n_val)
            va_pos = np.arange(n - n_val, n)
        else:
            tr_pos = np.arange(n)
            va_pos = None

        # Todos los normalizadores se ajustan solo con las muestras que
        # participan en el gradiente. La validación interna no puede aportar
        # estadísticas de X ni de Y al entrenamiento.
        fit_idx = idx[tr_pos]
        fit_y = Y[tr_pos]
        fit_h = h[tr_pos]
        self.mu_x_ = split.X[fit_idx].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = split.X[fit_idx].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        self.clim_ = climatology(fit_y, t[tr_pos])
        self.anom_sd_ = (fit_y - self.clim_[fit_h]).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        val_clim = self.clim_ if va_pos is not None else None
        val_sd = self.anom_sd_ if va_pos is not None else None

        self.net_ = self._make_net().to(dev)
        self._set_static(split, dev)

        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(tr_pos) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * steps)

        best = -np.inf
        best_state = None
        best_epoch = 0
        updates = 0

        for ep in range(1, self.epochs + 1):
            self.net_.train()
            order = np.random.permutation(tr_pos)
            t0 = time.time()
            total = 0.0
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                hb = h[b]
                x = self._x(W[b], dev, hb)
                y = self._y(Y[b], hb, dev)
                tfb = torch.as_tensor(tf[b], dtype=torch.float32, device=dev)
                sw_batch = sw[b] if sw is not None else None
                if self.mixup_alpha > 0:
                    if sw_batch is not None:
                        sw_batch = torch.as_tensor(sw_batch, dtype=torch.float32, device=dev)
                    x, y, tfb, sw_batch = _mixup_batch(
                        x, y, tfb, hb, self.mixup_alpha, sw_batch
                    )
                if self.input_noise_std > 0:
                    x = x + torch.randn_like(x) * self.input_noise_std
                pred = self.net_(x, tfb)
                if sw is None:
                    loss = self._loss(pred, y)
                else:
                    loss = self._weighted_loss(pred, y, sw_batch, recency_channels)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                updates += 1
                total += float(loss.item()) * len(b)
            val_score = None
            if va_pos is not None:
                sc = self._internal_score(
                    W[va_pos], Y[va_pos], h[va_pos], tf[va_pos],
                    clim=val_clim, anom_sd=val_sd,
                )
                val_score = sc
                if sc > best:
                    best = sc
                    best_epoch = ep
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            log_fit_progress(
                log,
                model=getattr(self, "_progress_model", self.PROGRESS_NAME),
                variable=getattr(self, "_progress_variable", "all"),
                stage="fit",
                iteration=ep,
                total_iterations=self.epochs,
                loss=total / max(1, len(order)),
                val_score=val_score,
                elapsed_s=time.time() - t0,
            )

        if best_state is not None:
            self.net_.load_state_dict(best_state)
            self.best_internal_score_ = float(best)
            self.best_epoch_ = int(best_epoch)
            self.best_updates_ = int(best_epoch * steps)
        else:
            self.best_internal_score_ = None
            self.best_epoch_ = int(self.epochs)
            self.best_updates_ = int(updates)
        self.net_.eval()

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("llama a fit() antes de predict()")
        idx = split.eval_indices
        W = make_windows(split.X, split.times, getattr(self, "n_lags", 3))[idx]
        times = split.times[idx]
        h = hour_of_day(times)
        return self._predict(W, h, self._time_features(times))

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
                "best_updates": getattr(self, "best_updates_", None),
                **self._extra_state(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CNN":
        ckpt = load_model_checkpoint(path)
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
        obj._restore_extra_state(ckpt)
        obj.net_ = obj._make_net().to(obj._dev())
        obj.net_.load_state_dict(ckpt["state_dict"])
        obj.net_.eval()
        return obj
