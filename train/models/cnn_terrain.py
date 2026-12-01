"""CNN de downscaling con canales topográficos estáticos seleccionables."""

from __future__ import annotations

import logging
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.base import Model
from train.utils.data import Split, hour_of_day, make_windows
from train.utils.metrics import climatology, rmse

log = logging.getLogger(__name__)


class TerrainNet(nn.Module):
    """Misma estructura encoder/decoder que CNN; el DEM se generaliza a C mapas."""

    def __init__(self, width: int, terrain: np.ndarray, grid: np.ndarray | None = None,
                 *, head_id: str = "H00", terrain_encoder: bool = False):
        super().__init__()
        terrain = np.asarray(terrain, dtype=np.float32)
        if terrain.ndim != 3 or terrain.shape[1:] != (70, 35) or terrain.shape[0] < 1:
            raise ValueError(f"terrain debe ser (C,70,35), se recibió {terrain.shape}")
        if not np.isfinite(terrain).all():
            raise ValueError("terrain contiene valores no finitos")
        self.enc = nn.Sequential(
            nn.Conv2d(14, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("terrain", torch.as_tensor(terrain[None]))
        if head_id not in {"H00", "H01", "H02", "H03"}:
            raise ValueError("head_id must be H00, H01, H02 or H03")
        self.head_id = head_id
        self.use_terrain_encoder = bool(terrain_encoder)
        if self.use_terrain_encoder:
            self.terrain_encoder = nn.Sequential(
                nn.Conv2d(terrain.shape[0], 8, 3, padding=1), nn.GELU(),
                nn.Conv2d(8, 4, 3, padding=1), nn.GELU(),
            )
            terrain_channels = 4
        else:
            terrain_channels = terrain.shape[0]
        if grid is not None:
            self.grid.copy_(torch.as_tensor(grid, dtype=torch.float32).reshape(1, 70, 35, 2))
        decoder_channels = width + terrain_channels + 8
        if head_id == "H00":
            self.dec = nn.Sequential(
                nn.Conv2d(decoder_channels, width, 3, padding=1), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                nn.Conv2d(width, 4, 1),
            )
        elif head_id == "H01":
            self.shared_decoder = nn.Sequential(
                nn.Conv2d(decoder_channels, width, 3, padding=1), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            )
            self.head_rt = nn.Conv2d(width, 2, 1)
            self.head_uv = nn.Conv2d(width, 2, 1)
        else:
            channels_out = 2 if head_id == "H02" else 1
            self.specialized_decoders = nn.ModuleList([
                nn.Sequential(nn.Conv2d(decoder_channels, width, 3, padding=1), nn.GELU(),
                              nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                              nn.Conv2d(width, channels_out, 1))
                for _ in range(2 if head_id == "H02" else 4)
            ])

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        ang = 2 * math.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(b, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(b, -1, -1, -1), align_corners=True)
        terrain = self.terrain.expand(b, -1, -1, -1)
        if self.use_terrain_encoder:
            terrain = self.terrain_encoder(terrain)
        f = torch.cat([f, terrain, self.static.expand(b, -1, -1, -1)], 1)
        if self.head_id == "H00":
            output = self.dec(f)
        elif self.head_id == "H01":
            shared = self.shared_decoder(f)
            output = torch.cat((self.head_rt(shared), self.head_uv(shared)), dim=1)
        else:
            heads = [decoder(f) for decoder in self.specialized_decoders]
            output = torch.cat(heads, dim=1)
        return output.permute(0, 2, 3, 1)


def _compute_terrain_bundle(split: Split, terrain_set: str) -> tuple[np.ndarray, list[str]]:
    """Calcula canales desde el static del split; no depende de outputs persistidos."""
    from feature_engineering.build_features import calculate_features
    from feature_engineering.config import TerrainConfig
    from feature_engineering.feature_sets import select_bundle

    st = split.static
    payload, _ = calculate_features(st.dem, st.wrf_lats, st.wrf_lons, TerrainConfig())
    names = payload["feature_names"].astype(str).tolist()
    expected_lats = np.asarray(st.wrf_lats, dtype=np.float32)
    expected_lons = np.asarray(st.wrf_lons, dtype=np.float32)
    if not np.array_equal(payload["wrf_lats"].astype(np.float32), expected_lats):
        raise ValueError("Las latitudes topográficas no coinciden con static WRF float32")
    if not np.array_equal(payload["wrf_lons"].astype(np.float32), expected_lons):
        raise ValueError("Las longitudes topográficas no coinciden con static WRF float32")

    bundle: dict[str, dict] = {"terrain": payload}
    experimental = terrain_set in {
        "terrain_boundary", "terrain_hessian", "terrain_experimental",
        "terrain_full_experimental", "terrain_morphology_experimental",
    }
    if experimental:
        from feature_engineering.boundary_features import compute_boundary_features
        from feature_engineering.hessian_features import compute_hessian_features, NAMES as HESSIAN_NAMES

        boundary = compute_boundary_features(st.dem, st.wrf_lats, st.wrf_lons)
        bnames = list(boundary)
        braw = np.stack([boundary[n] for n in bnames], axis=-1).astype(np.float32)
        bmean, bstd = braw.mean((0, 1)), braw.std((0, 1))
        bscale = np.where(bstd > 1e-12, bstd, 1.0)
        bundle["boundary"] = {
            "features_raw": braw,
            "features_normalized": ((braw - bmean) / bscale).astype(np.float32),
            "feature_names": np.asarray(bnames), "wrf_lats": payload["wrf_lats"],
            "wrf_lons": payload["wrf_lons"],
        }
        deriv = {n: payload["features_raw"][..., names.index(n)]
                 for n in ("d2h_dx2", "d2h_dy2", "d2h_dxdy")}
        _, hraw = compute_hessian_features(deriv)
        hraw = hraw.astype(np.float32)
        hnames = list(HESSIAN_NAMES)
        hmean, hstd = hraw.mean((0, 1)), hraw.std((0, 1))
        hscale = np.where(hstd > 1e-12, hstd, 1.0)
        hnorm = (hraw - hmean) / hscale
        ai = hnames.index("hessian_anisotropy")
        hnorm[..., ai] = hraw[..., ai]
        bundle["hessian"] = {
            "features_raw": hraw, "features_normalized": hnorm.astype(np.float32),
            "feature_names": np.asarray(hnames), "wrf_lats": payload["wrf_lats"],
            "wrf_lons": payload["wrf_lons"],
        }

    selected, selected_names = select_bundle(bundle, terrain_set, normalized=True)
    if len(selected_names) != len(set(selected_names)):
        raise ValueError("Conjunto topográfico contiene canales duplicados")
    if selected.shape != (70, 35, len(selected_names)) or not np.isfinite(selected).all():
        raise ValueError(f"Tensor topográfico inválido: {selected.shape}")

    # Sustituye el canal elevation normalizado por la normalización histórica de CNN.
    if "elevation" in selected_names:
        i = selected_names.index("elevation")
        dem = np.asarray(st.dem, dtype=np.float32)
        selected[..., i] = (dem - dem.mean()) / (dem.std() + 1e-6)
    return np.ascontiguousarray(selected.transpose(2, 0, 1), dtype=np.float32), selected_names


_STATIC_TERRAIN_CACHE: dict[tuple[str, str], tuple[np.ndarray, list[str]]] = {}


def _static_cache_key(split: Split, terrain_set: str) -> tuple[str, str]:
    st = split.static
    digest = hashlib.sha256()
    for array in (st.dem, st.wrf_lats, st.wrf_lons, st.gfs_lats, st.gfs_lons):
        a = np.ascontiguousarray(array)
        digest.update(str(a.shape).encode("ascii"))
        digest.update(a.dtype.str.encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest(), terrain_set


def prepare_terrain_cache(split: Split, terrain_sets=("terrain_geometry",)) -> None:
    """Calcula una sola vez los mapas estáticos reutilizables entre trials/folds."""
    for terrain_set in terrain_sets:
        key = _static_cache_key(split, terrain_set)
        if key not in _STATIC_TERRAIN_CACHE:
            _STATIC_TERRAIN_CACHE[key] = _compute_terrain_bundle(split, terrain_set)


def clear_terrain_cache() -> None:
    """Libera cachés topográficos, principalmente después de una sesión HPO."""
    _STATIC_TERRAIN_CACHE.clear()


def _terrain_bundle(split: Split, terrain_set: str) -> tuple[np.ndarray, list[str]]:
    key = _static_cache_key(split, terrain_set)
    if key not in _STATIC_TERRAIN_CACHE:
        prepare_terrain_cache(split, (terrain_set,))
    values, names = _STATIC_TERRAIN_CACHE[key]
    return values.copy(), list(names)


class CNNTerrain(Model):
    """Adaptador de la CNN original cuyo decoder recibe un set topográfico."""

    def __init__(self, width: int = 64, epochs: int = 25, batch_size: int = 32,
                 lr: float = 2e-3, weight_decay: float = 1e-4, val_frac: float = 0.15,
                 seed: int = 0, device: str = "auto", terrain_set: str = "terrain_morphology",
                 head_id: str = "H00", terrain_encoder: bool = False):
        self.width, self.epochs, self.batch_size = int(width), int(epochs), int(batch_size)
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        self.val_frac, self.seed, self.device = float(val_frac), int(seed), str(device)
        self.terrain_set = str(terrain_set)
        self.head_id, self.terrain_encoder = str(head_id), bool(terrain_encoder)
        self.config = {"width": self.width, "epochs": self.epochs, "batch_size": self.batch_size,
                       "lr": self.lr, "weight_decay": self.weight_decay, "val_frac": self.val_frac,
                       "seed": self.seed, "device": self.device, "terrain_set": self.terrain_set,
                       "head_id": self.head_id, "terrain_encoder": self.terrain_encoder}

    def _dev(self) -> str:
        return ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device

    def _seed_everything(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _set_grid(self, split: Split, dev: str) -> None:
        st = split.static
        lat, lon = np.meshgrid(st.wrf_lats, st.wrf_lons, indexing="ij")
        gy = (lat - st.gfs_lats[0]) / (st.gfs_lats[-1] - st.gfs_lats[0]) * 2 - 1
        gx = (lon - st.gfs_lons[0]) / (st.gfs_lons[-1] - st.gfs_lons[0]) * 2 - 1
        self.net_.grid.copy_(torch.as_tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev))

    def _x(self, W: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((W - self.mu_x_) / self.sd_x_, dtype=torch.float32, device=dev)

    def _y(self, Y: np.ndarray, h: np.ndarray, dev: str) -> torch.Tensor:
        return torch.as_tensor((Y - self.clim_[h]) / self.anom_sd_, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _predict_windows(self, W: np.ndarray, h: np.ndarray) -> np.ndarray:
        self.net_.eval()
        dev, out = self._dev(), []
        for s in range(0, len(W), 256):
            x = self._x(W[s:s + 256], dev)
            hb = h[s:s + 256]
            a = self.net_(x, torch.as_tensor(hb, dtype=torch.float32, device=dev))
            out.append((self.clim_[hb] + a.cpu().numpy() * self.anom_sd_).astype(np.float32))
        return np.concatenate(out, axis=0)

    def _internal_score(self, W: np.ndarray, Y: np.ndarray, h: np.ndarray) -> float:
        pred = self._predict_windows(W, h)
        return float(1.0 - (rmse(pred, Y) / rmse(self.clim_[h], Y)).mean())

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNNTerrain necesita Y para entrenar")
        self._seed_everything()
        dev, idx = self._dev(), split.train_indices
        W = make_windows(split.X, split.times)[idx]
        Y, t = split.Y[idx], split.times[idx]
        h = hour_of_day(t)
        self.mu_x_ = split.X[idx].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = split.X[idx].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        self.clim_ = climatology(Y, t)
        self.anom_sd_ = (Y - self.clim_[h]).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        terrain, self.feature_names_ = _terrain_bundle(split, self.terrain_set)
        self.net_ = TerrainNet(self.width, terrain, head_id=self.head_id,
                               terrain_encoder=self.terrain_encoder).to(dev)
        self._set_grid(split, dev)

        n = len(idx)
        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac)))
            tr_pos, va_pos = np.arange(n - n_val), np.arange(n - n_val, n)
        else:
            tr_pos, va_pos = np.arange(n), None
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(1, int(np.ceil(len(tr_pos) / self.batch_size)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * steps)
        best, best_state, best_epoch = -np.inf, None, 0
        self.training_history_ = []
        for ep in range(1, self.epochs + 1):
            self.net_.train()
            order, total, t0 = np.random.permutation(tr_pos), 0.0, time.time()
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                x, hb = self._x(W[b], dev), h[b]
                y = self._y(Y[b], hb, dev)
                pred = self.net_(x, torch.as_tensor(hb, dtype=torch.float32, device=dev))
                loss = F.mse_loss(pred, y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
                total += float(loss.item()) * len(b)
            msg = f"epoch {ep:02d}/{self.epochs} loss={total / max(1, len(order)):.4f}"
            if va_pos is not None:
                score = self._internal_score(W[va_pos], Y[va_pos], h[va_pos])
                msg += f" val={score:.4f}"
                if score > best:
                    best, best_epoch = score, ep
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            self.training_history_.append({"epoch": ep, "loss": total / max(1, len(order)),
                                           "validation_score": None if va_pos is None else float(score),
                                           "elapsed_seconds": time.time() - t0})
            log.info("%s %.1fs", msg, time.time() - t0)
            print(f"[train] {self.__class__.__name__} epoch {ep}/{self.epochs} "
                  f"loss={self.training_history_[-1]['loss']:.6f} "
                  f"elapsed={self.training_history_[-1]['elapsed_seconds']:.1f}s", flush=True)
        if best_state is not None:
            self.net_.load_state_dict(best_state)
            self.best_internal_score_, self.best_epoch_ = float(best), int(best_epoch)
        else:
            self.best_internal_score_, self.best_epoch_ = None, self.epochs
        self.net_.eval()

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "net_"):
            raise RuntimeError("llama a fit() antes de predict()")
        idx = split.eval_indices
        W = make_windows(split.X, split.times)[idx]
        return self._predict_windows(W, hour_of_day(split.times[idx]))

    def save(self, path: str | Path) -> None:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "feature_names": self.feature_names_,
                    "state_dict": self.net_.state_dict(), "mu_x": self.mu_x_, "sd_x": self.sd_x_,
                    "clim": self.clim_, "anom_sd": self.anom_sd_,
                    "training_history": getattr(self, "training_history_", []),
                    "best_epoch": getattr(self, "best_epoch_", None),
                    "best_internal_score": getattr(self, "best_internal_score_", None)}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CNNTerrain":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(**{**ckpt["config"], "device": "auto"})
        obj.feature_names_ = list(ckpt["feature_names"])
        state = ckpt["state_dict"]
        terrain = state["terrain"][0].cpu().numpy()
        obj.net_ = TerrainNet(obj.width, terrain, head_id=obj.head_id,
                              terrain_encoder=obj.terrain_encoder).to(obj._dev())
        obj.net_.load_state_dict(state)
        obj.mu_x_, obj.sd_x_ = ckpt["mu_x"], ckpt["sd_x"]
        obj.clim_, obj.anom_sd_ = ckpt["clim"], ckpt["anom_sd"]
        obj.best_epoch_ = ckpt.get("best_epoch")
        obj.best_internal_score_ = ckpt.get("best_internal_score")
        obj.training_history_ = ckpt.get("training_history", [])
        obj.net_.eval()
        return obj


def load_cnn_weights_for_basic(terrain_net: TerrainNet, cnn_state: dict[str, torch.Tensor]) -> None:
    """Mapea pesos CNN->terrain_basic para prueba de forward equivalente."""
    if terrain_net.terrain.shape[1] != 1:
        raise ValueError("La equivalencia sólo aplica a terrain_basic")
    state = dict(cnn_state)
    dem = state.pop("dem")
    state["terrain"] = dem
    terrain_net.load_state_dict(state, strict=True)
