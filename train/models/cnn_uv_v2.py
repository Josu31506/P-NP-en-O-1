"""CNN con features enriquecidas para el par U/V.

Hipótesis (de `train/experiments/v_residual_features`): la señal lineal útil
para V está en la anomalía GFS respecto a su climatología horaria (0.21–0.25),
no en el nivel crudo (0.03–0.08); la dirección unitaria del viento aporta una
señal secundaria (0.15–0.19) y U anómala otra menor (0.09–0.12).

Este modelo conserva las 4 salidas (para ser un candidato directo y comparable
con `score_3h_mean`), pero alimenta la red con:

- GFS crudo (4 canales)
- anomalía GFS vs climatología horaria (4 canales)
- rapidez y dirección unitaria del viento (3 canales)
- opcionalmente divergencia y vorticidad (2 canales)

y aplica una pérdida MSE con peso configurable sobre V. La selección de época
usa el score 3h agregado, igual que el resto de modelos.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.cnn import CNN
from train.utils.common import log_fit_progress
from train.utils.data import VARS, Split, climatology, hour_of_day, make_windows
from train.utils.metrics import OFFICIAL_CLIM_RMSE, rmse

log = logging.getLogger(__name__)

HOURS_3H = (0, 3, 6, 9, 12, 15, 18, 21)
N_TERRAIN = 7


def terrain_features(dem: np.ndarray, static) -> np.ndarray:
    """(N_TERRAIN, 70, 35) features de relieve derivadas del DEM de alta resolución.

    Pendiente, orientación (sin/cos), laplaciano y TPI a dos escalas. Cada canal
    se estandariza para estabilizar el entrenamiento.
    """
    from scipy.ndimage import gaussian_filter

    z = np.asarray(dem, dtype=np.float64)
    lat = np.asarray(static.wrf_lats, dtype=np.float64)
    lon = np.asarray(static.wrf_lons, dtype=np.float64)
    dy = 111.2e3 * abs(float(np.mean(np.diff(lat))))
    dx = 111.2e3 * abs(float(np.mean(np.diff(lon)))) * np.cos(np.deg2rad(lat.mean()))
    dz_dy, dz_dx = np.gradient(z, dy, dx)
    slope = np.hypot(dz_dx, dz_dy)
    floor = 1e-3
    aspect_sin = dz_dy / (slope + floor)
    aspect_cos = -dz_dx / (slope + floor)
    lap = np.gradient(dz_dx, dx, axis=1) + np.gradient(dz_dy, dy, axis=0)
    tpi_small = z - gaussian_filter(z, 1.5, mode="nearest")
    tpi_large = z - gaussian_filter(z, 4.0, mode="nearest")
    feats = np.stack(
        [z, slope, aspect_sin, aspect_cos, lap, tpi_small, tpi_large], axis=0
    ).astype(np.float32)
    for c in range(feats.shape[0]):
        x = feats[c]
        feats[c] = (x - x.mean()) / (x.std() + 1e-6)
    return feats


class UVNet(nn.Module):
    """Encoder GFS -> WRF con decodificador condicionado por DEM y coordenadas."""

    def __init__(self, in_ch: int, width: int = 64, n_out: int = 4, n_terrain: int = 0):
        super().__init__()
        self.n_terrain = int(n_terrain)
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch + 2, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("dem", torch.zeros(1, 1, 70, 35))
        if self.n_terrain > 0:
            self.register_buffer("terrain", torch.zeros(1, self.n_terrain, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(width + 9 + self.n_terrain, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, n_out, 1),
        )

    def forward(self, x: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        hh = tf[..., None, None].expand(b, tf.shape[1], 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(b, -1, -1, -1), align_corners=True)
        parts = [f, self.dem.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)]
        if self.n_terrain > 0:
            parts.append(self.terrain.expand(b, -1, -1, -1))
        return self.dec(torch.cat(parts, 1)).permute(0, 2, 3, 1)


def _divergence_vorticity(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divergencia y vorticidad en diferencias finitas sobre la grilla coarse."""
    du_dy, du_dx = np.gradient(u, axis=(0, 1))
    dv_dy, dv_dx = np.gradient(v, axis=(0, 1))
    return (du_dx + dv_dy).astype(np.float32), (dv_dx - du_dy).astype(np.float32)


def _base_features(
    X: np.ndarray,
    times: np.ndarray,
    gfs_clim: np.ndarray,
    use_div_vort: bool = False,
    use_advection: bool = False,
    static=None,
) -> np.ndarray:
    """(n, 17, 13, F): niveles, anomalías, rapidez, dirección y (opcional) div/vort."""
    hours = hour_of_day(times)
    anomaly = X - gfs_clim[hours]
    u, v = X[..., 2], X[..., 3]
    speed = np.maximum(np.hypot(u, v), 1e-3)
    unit_u, unit_v = u / speed, v / speed
    parts = [X, anomaly, speed[..., None], unit_u[..., None], unit_v[..., None]]
    if use_div_vort:
        div = np.empty_like(u)
        vort = np.empty_like(v)
        for i in range(len(X)):
            div[i], vort[i] = _divergence_vorticity(u[i], v[i])
        parts.extend([div[..., None], vort[..., None]])
    if use_advection:
        if static is None:
            raise ValueError("use_advection requiere coordenadas de la grilla GFS")
        lat_km = (static.gfs_lats - static.gfs_lats[0]) * 111.2
        lon_km = (
            (static.gfs_lons - static.gfs_lons[0])
            * 111.2
            * np.cos(np.deg2rad(float(np.mean(static.gfs_lats))))
        )
        du_dy, du_dx = np.gradient(u, lat_km, lon_km, axis=(1, 2))
        dv_dy, dv_dx = np.gradient(v, lat_km, lon_km, axis=(1, 2))
        adv_u = u * du_dx + v * du_dy
        adv_v = u * dv_dx + v * dv_dy
        parts.extend([adv_u[..., None], adv_v[..., None]])
    return np.concatenate(parts, axis=-1).astype(np.float32)


def _windowed(
    base: np.ndarray, times: np.ndarray, idx: np.ndarray, n_lags: int = 3
) -> np.ndarray:
    """(n, n_lags*F, 17, 13): lags de las features base, aplanados por canal.

    `make_windows` devuelve (n, n_lags, 17, 13, F); se reordena a lag-major
    para que el orden de canales sea estable entre train y test.
    """
    windows = make_windows(base, times, n_lags)[idx]
    return windows.transpose(0, 1, 4, 2, 3).reshape(
        len(idx), -1, 17, 13
    ).astype(np.float32)


class CNNUVV2(CNN):
    """CNN con anomalías GFS, dirección del viento y pérdida ponderada en V."""

    PROGRESS_NAME = "cnn_uv_v2"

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
        v_loss_weight: float = 1.25,
        use_div_vort: bool = False,
        use_advection: bool = False,
        n_lags: int = 3,
        out_vars: tuple[str, ...] | str = ("RH", "T", "U", "V"),
        recency_tau: float | None = None,
        recency_floor: float = 0.0,
        recency_vars: tuple[str, ...] | list[str] | str | None = None,
        input_noise_std: float = 0.0,
        dropout: float = 0.0,
        mixup_alpha: float = 0.0,
        official_metric: bool = False,
        use_terrain: bool = False,
    ):
        super().__init__(
            width=width, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, val_frac=val_frac, seed=seed, device=device,
            recency_tau=recency_tau, recency_floor=recency_floor,
            recency_vars=recency_vars, input_noise_std=input_noise_std,
            dropout=dropout, mixup_alpha=mixup_alpha, official_metric=official_metric,
        )
        if (
            self.recency_tau is not None
            or self.recency_floor != 0.0
            or self.recency_vars is not None
        ):
            raise ValueError("CNNUVV2 no implementa ponderación por recencia")
        if isinstance(out_vars, str):
            out_vars = tuple(x.strip() for x in out_vars.split(",") if x.strip())
        out_vars = tuple(out_vars)
        bad = set(out_vars) - set(VARS)
        if bad or not out_vars or len(set(out_vars)) != len(out_vars):
            raise ValueError(f"out_vars inválidas: {out_vars}; válidas: {VARS}")
        self.out_vars = out_vars
        self.out_idx = [VARS.index(v) for v in out_vars]
        self.v_loss_weight = float(v_loss_weight)
        self.use_div_vort = bool(use_div_vort)
        self.use_advection = bool(use_advection)
        self.use_terrain = bool(use_terrain)
        self.n_lags = int(n_lags)
        if self.n_lags < 1:
            raise ValueError("n_lags debe ser >= 1")
        self.config.update({
            "v_loss_weight": self.v_loss_weight,
            "use_div_vort": self.use_div_vort,
            "use_advection": self.use_advection,
            "n_lags": self.n_lags,
            "out_vars": self.out_vars,
            "official_metric": self.official_metric,
            "use_terrain": self.use_terrain,
        })

    # ------------------------------------------------------------------ red
    def _in_channels(self) -> int:
        return self.n_lags * (
            11 + 2 * self.use_div_vort + 2 * self.use_advection
        )

    def _features(self, X: np.ndarray, times: np.ndarray, static) -> np.ndarray:
        """Features base por hora; las subclases pueden reducir el conjunto."""
        return _base_features(
            X,
            times,
            self.gfs_clim_,
            use_div_vort=self.use_div_vort,
            use_advection=self.use_advection,
            static=static,
        )

    def _make_net(self) -> UVNet:
        return UVNet(
            in_ch=self._in_channels(), width=self.width, n_out=len(self.out_idx),
            n_terrain=N_TERRAIN if self.use_terrain else 0,
        )

    def _set_static(self, split: Split, dev: str) -> None:
        super()._set_static(split, dev)
        if self.use_terrain:
            import torch as _torch

            t = terrain_features(split.static.dem, split.static)
            self.net_.terrain.copy_(
                _torch.tensor(t[None], dtype=_torch.float32, device=dev)
            )

    # -------------------------------------------------------------- pérdida
    def _loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weights = np.ones(len(self.out_vars), dtype=np.float32)
        if "V" in self.out_vars:
            weights = np.array(
                [self.v_loss_weight if v == "V" else 1.0 for v in self.out_vars],
                dtype=np.float32,
            )
        if self.official_metric:
            weights = weights * np.array(
                [1.0 / OFFICIAL_CLIM_RMSE[v] for v in self.out_vars], dtype=np.float32
            )
        if np.allclose(weights, 1.0):
            return F.mse_loss(pred, target)
        w = pred.new_tensor(weights)
        w = w / w.mean()
        return ((pred - target).square() * w.view(1, 1, 1, -1)).mean()

    # ------------------------------------------------------------ predicción
    @torch.no_grad()
    def _predict_uv(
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
            x = torch.as_tensor(
                (W[s:s + 256] - self.mu_x_[None, :, None, None])
                / self.sd_x_[None, :, None, None],
                dtype=torch.float32, device=dev,
            )
            tfb = torch.as_tensor(tf[s:s + 256], dtype=torch.float32, device=dev)
            a = self.net_(x, tfb).cpu().numpy()
            out.append((clim_[hb] + a * sd_).astype(np.float32))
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
        """Score 3h agregado: la métrica con la que decide Kaggle."""
        clim_ = self.clim_ if clim is None else clim
        pred = self._predict_uv(W, h, tf, clim=clim_, anom_sd=anom_sd)
        mask = np.isin(h, HOURS_3H)
        if mask.sum() < 8:
            mask = np.ones(len(h), dtype=bool)
        r = rmse(pred[mask], Y[mask])
        if self.official_metric:
            denom = np.array([OFFICIAL_CLIM_RMSE[v] for v in self.out_vars])
            return float(1.0 - (r / denom).mean())
        rc = rmse(clim_[h[mask]], Y[mask])
        return float(1.0 - (r / np.maximum(rc, 1e-8)).mean())

    # ------------------------------------------------------------------ fit
    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNNUVV2 necesita Y para entrenar")
        self._seed_everything()
        dev = self._dev()
        idx = np.asarray(split.train_indices, dtype=np.int64)
        t = split.times[idx]
        h = hour_of_day(t)
        tf = self._time_features(t)
        n = len(idx)

        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac)))
            tr_pos = np.arange(n - n_val)
            va_pos = np.arange(n - n_val, n)
        else:
            tr_pos = np.arange(n)
            va_pos = None
        fit_idx = idx[tr_pos]

        # La climatología de GFS se ajusta solo con las filas que dan gradiente.
        self.gfs_clim_ = climatology(split.X[fit_idx], split.times[fit_idx])
        base = self._features(split.X, split.times, split.static)
        W = _windowed(base, split.times, idx, self.n_lags)
        del base
        if W.shape[1] != self._in_channels():
            raise RuntimeError(
                f"canales inesperados: {W.shape[1]} vs {self._in_channels()}"
            )

        self.mu_x_ = W[tr_pos].mean(axis=(0, 2, 3)).astype(np.float32)
        self.sd_x_ = (W[tr_pos].std(axis=(0, 2, 3)) + 1e-6).astype(np.float32)

        Y = split.Y[idx][..., self.out_idx].astype(np.float32)
        self.clim_full_ = climatology(split.Y[fit_idx], split.times[fit_idx])
        self.clim_ = self.clim_full_[..., self.out_idx].copy()
        self.anom_sd_ = (
            Y[tr_pos] - self.clim_[h[tr_pos]]
        ).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6

        self.net_ = self._make_net().to(dev)
        self._set_static(split, dev)

        opt = torch.optim.AdamW(
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        steps = max(1, int(np.ceil(len(tr_pos) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=self.epochs * steps
        )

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
                x = torch.as_tensor(
                    (W[b] - self.mu_x_[None, :, None, None])
                    / self.sd_x_[None, :, None, None],
                    dtype=torch.float32, device=dev,
                )
                y = torch.as_tensor(
                    (Y[b] - self.clim_[hb]) / self.anom_sd_,
                    dtype=torch.float32, device=dev,
                )
                pred = self.net_(
                    x, torch.as_tensor(tf[b], dtype=torch.float32, device=dev)
                )
                loss = self._loss(pred, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                updates += 1
                total += float(loss.item()) * len(b)

            val_score = None
            if va_pos is not None:
                val_score = self._internal_score(
                    W[va_pos], Y[va_pos], h[va_pos], tf[va_pos],
                    clim=self.clim_, anom_sd=self.anom_sd_,
                )
                if val_score > best:
                    best = val_score
                    best_epoch = ep
                    best_state = {
                        k: v.detach().clone() for k, v in self.net_.state_dict().items()
                    }
            log_fit_progress(
                log, model=self.PROGRESS_NAME, variable="all", stage="fit",
                iteration=ep, total_iterations=self.epochs,
                loss=total / max(1, len(order)), val_score=val_score,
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

    # ------------------------------------------------------------- predicción
    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("llama a fit() antes de predict()")
        idx = np.asarray(split.eval_indices, dtype=np.int64)
        base = self._features(split.X, split.times, split.static)
        W = _windowed(base, split.times, idx, self.n_lags)
        del base
        times = split.times[idx]
        h = hour_of_day(times)
        selected = self._predict_uv(W, h, self._time_features(times))
        out = self.clim_full_[h].copy()
        out[..., self.out_idx] = selected
        return out.astype(np.float32)

    # -------------------------------------------------------------- estado
    def _extra_state(self) -> dict:
        return {"gfs_clim": self.gfs_clim_, "clim_full": self.clim_full_}

    def _restore_extra_state(self, ckpt: dict) -> None:
        self.gfs_clim_ = ckpt["gfs_clim"]
        self.clim_full_ = ckpt["clim_full"]
