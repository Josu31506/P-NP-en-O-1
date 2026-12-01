"""Modular CNN experiment with derived, physically motivated input channels.

This is feature augmentation, not a PINN: there is no governing-equation loss.
The ``none`` path delegates to CNNTerrain and therefore preserves its forward
path and optimization contract exactly.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from feature_engineering.dynamic import compute_dynamic_features
from feature_engineering.dynamic.normalization import apply_normalization, fit_normalization
from train.models.cnn_terrain import CNNTerrain, TerrainNet, _terrain_bundle
from train.utils.data import hour_of_day, make_windows
from train.utils.metrics import climatology, rmse


class PhysicsGuidedNet(nn.Module):
    """CNNTerrain encoder/decoder extended with causal GFS-derived channels."""

    def __init__(self, width: int, terrain: np.ndarray, dynamic_channels: int,
                 dynamic_wrf_channels: int = 0):
        super().__init__()
        terrain = np.asarray(terrain, dtype=np.float32)
        self.dynamic_channels = int(dynamic_channels)
        self.dynamic_wrf_channels = int(dynamic_wrf_channels)
        self.enc = nn.Sequential(
            nn.Conv2d(14 + 3 * self.dynamic_channels, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.register_buffer("grid", torch.zeros(1, 70, 35, 2))
        self.register_buffer("terrain", torch.as_tensor(terrain[None]))
        self.dec = nn.Sequential(
            nn.Conv2d(width + terrain.shape[0] + 8 + self.dynamic_wrf_channels, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 4, 1),
        )

    def forward(self, x: torch.Tensor, h: torch.Tensor, dynamic: torch.Tensor,
                dynamic_wrf: torch.Tensor | None = None) -> torch.Tensor:
        b = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        ang = 2 * math.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(b, 2, 17, 13)
        dynamic = dynamic.permute(0, 1, 4, 2, 3).reshape(b, 3 * self.dynamic_channels, 17, 13)
        encoded = self.enc(torch.cat([x, hh, dynamic], 1))
        mapped = F.grid_sample(encoded, self.grid.expand(b, -1, -1, -1), align_corners=True)
        components = [mapped, self.terrain.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)]
        if self.dynamic_wrf_channels:
            if dynamic_wrf is None or dynamic_wrf.shape != (b, 3, 70, 35, self.dynamic_wrf_channels):
                raise ValueError("dynamic WRF tensor is missing or has an invalid shape")
            components.append(dynamic_wrf[:, -1].permute(0, 3, 1, 2))
        fused = torch.cat(components, 1)
        return self.dec(fused).permute(0, 2, 3, 1)


class PhysicsGuidedCNN(CNNTerrain):
    """CNNTerrain-compatible model with optional training-normalized dynamics.

    Supported initial feature sets: ``none``, ``wind``, ``thermodynamic``,
    ``gradients_advection``, ``temporal`` and ``full``. Statistics are fit only
    from fold training indices. Derived derivatives are regional tangent-plane
    approximations on the coarse GFS grid; they do not imply native fine-scale
    meteorological information.
    """

    def __init__(self, *args, dynamic_features: str = "none", **kwargs):
        super().__init__(*args, **kwargs)
        self.dynamic_features = str(dynamic_features)
        self.config["dynamic_features"] = self.dynamic_features
        # Early validation of the named set.
        from feature_engineering.dynamic import feature_names
        self.dynamic_feature_names_ = feature_names(self.dynamic_features)
        self.orographic_feature_names_ = ("wind_terrain_ascent_proxy","wind_terrain_normal_component",
            "wind_terrain_tangent_component","windward_exposure","wind_terrain_alignment_cosine") \
            if self.dynamic_features in ("orographic", "full_orographic") else ()

    def fit(self, split) -> None:
        if self.dynamic_features == "none":
            return super().fit(split)
        if split.Y is None:
            raise ValueError("PhysicsGuidedCNN necesita targets para entrenamiento")
        self._seed_everything()
        dev, idx = self._dev(), split.train_indices
        all_windows = make_windows(split.X, split.times)
        windows = all_windows[idx]
        selected_times = split.times[idx]
        core_set = "full" if self.dynamic_features == "full_orographic" else (
            "none" if self.dynamic_features == "orographic" else self.dynamic_features)
        physical, names = compute_dynamic_features(windows, selected_times, split.static, core_set,
                                                   availability_times=split.times)
        if names != self.dynamic_feature_names_:
            raise RuntimeError("dynamic feature names changed after model initialization")
        local_idx = np.arange(len(idx))
        self.dynamic_mean_, self.dynamic_scale_ = fit_normalization(physical, local_idx)
        self.dynamic_normalization_metadata_ = {"fit_indices": idx.tolist(), "scope": "fold training only",
                                                "mean": self.dynamic_mean_.tolist(),
                                                "scale": self.dynamic_scale_.tolist()}
        dynamic = apply_normalization(physical, self.dynamic_mean_, self.dynamic_scale_)
        dynamic_wrf = None
        if self.orographic_feature_names_:
            from feature_engineering.dynamic.orographic_features import compute_orographic_features
            wrf_physical, wrf_names = compute_orographic_features(windows, split.static, split.static.dem)
            self.orographic_feature_names_ = tuple(wrf_names)
            self.dynamic_wrf_mean_, self.dynamic_wrf_scale_ = fit_normalization(wrf_physical, local_idx)
            dynamic_wrf = apply_normalization(wrf_physical, self.dynamic_wrf_mean_, self.dynamic_wrf_scale_)
        W, D = windows, dynamic
        DW = dynamic_wrf
        Y, times = split.Y[idx], split.times[idx]
        h = hour_of_day(times)
        self.mu_x_ = split.X[idx].mean(axis=(0, 1, 2)).astype(np.float32)
        self.sd_x_ = split.X[idx].std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        self.clim_ = climatology(Y, times)
        self.anom_sd_ = (Y - self.clim_[h]).std(axis=(0, 1, 2)).astype(np.float32) + 1e-6
        terrain, self.feature_names_ = _terrain_bundle(split, self.terrain_set)
        self.net_ = PhysicsGuidedNet(self.width, terrain, len(names),
                                    len(self.orographic_feature_names_)).to(dev)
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
        for epoch in range(1, self.epochs + 1):
            self.net_.train(); order = np.random.permutation(tr_pos); total = 0.0
            started = time.perf_counter()
            for start in range(0, len(order), self.batch_size):
                b = order[start:start + self.batch_size]
                xt = self._x(W[b], dev); dt = torch.as_tensor(D[b], dtype=torch.float32, device=dev)
                dwt = None if DW is None else torch.as_tensor(DW[b], dtype=torch.float32, device=dev)
                hb = h[b]; target = self._y(Y[b], hb, dev)
                output = self.net_(xt, torch.as_tensor(hb, dtype=torch.float32, device=dev), dt, dwt)
                loss = F.mse_loss(output, target)
                if not torch.isfinite(loss): raise FloatingPointError(f"non-finite loss epoch {epoch}")
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
                total += float(loss.detach()) * len(b)
            score = None
            if va_pos is not None:
                score = self._internal_score_dynamic(W[va_pos], D[va_pos], Y[va_pos], h[va_pos],
                                                    None if DW is None else DW[va_pos])
                if score > best:
                    best, best_epoch = score, epoch
                    best_state = {k:v.detach().clone() for k,v in self.net_.state_dict().items()}
            self.training_history_.append({"epoch": epoch, "loss": total/max(len(order), 1),
                                           "validation_score": score,
                                           "elapsed_seconds": time.perf_counter()-started})
        if best_state is not None:
            self.net_.load_state_dict(best_state); self.best_internal_score_, self.best_epoch_ = float(best), best_epoch
        else:
            self.best_internal_score_, self.best_epoch_ = None, self.epochs
        self.net_.eval()

    def _predict_windows_dynamic(self, windows, dynamic, hours, dynamic_wrf=None):
        self.net_.eval(); dev = self._dev(); outputs=[]
        with torch.no_grad():
            for start in range(0, len(windows), 128):
                x = self._x(windows[start:start+128], dev)
                d = torch.as_tensor(dynamic[start:start+128], dtype=torch.float32, device=dev)
                dw = None if dynamic_wrf is None else torch.as_tensor(dynamic_wrf[start:start+128], dtype=torch.float32, device=dev)
                h = hours[start:start+128]
                out = self.net_(x, torch.as_tensor(h, dtype=torch.float32, device=dev), d, dw)
                outputs.append((self.clim_[h] + out.cpu().numpy()*self.anom_sd_).astype(np.float32))
        return np.concatenate(outputs) if outputs else np.empty((0,70,35,4),np.float32)

    def _internal_score_dynamic(self, windows, dynamic, targets, hours, dynamic_wrf=None):
        prediction = self._predict_windows_dynamic(windows,dynamic,hours,dynamic_wrf)
        return float(1-(rmse(prediction,targets)/rmse(self.clim_[hours],targets)).mean())

    def predict(self, split) -> np.ndarray:
        if self.dynamic_features == "none": return super().predict(split)
        if not hasattr(self,"net_"): raise RuntimeError("llama a fit() antes de predict()")
        all_windows = make_windows(split.X, split.times)
        idx = split.eval_indices
        windows = all_windows[idx]
        selected_times = split.times[idx]
        core_set = "full" if self.dynamic_features == "full_orographic" else (
            "none" if self.dynamic_features == "orographic" else self.dynamic_features)
        physical,_ = compute_dynamic_features(windows,selected_times,split.static,core_set,
                                              availability_times=split.times)
        dynamic = apply_normalization(physical,self.dynamic_mean_,self.dynamic_scale_)
        dynamic_wrf = None
        if self.orographic_feature_names_:
            from feature_engineering.dynamic.orographic_features import compute_orographic_features
            wrf_physical,_ = compute_orographic_features(windows,split.static,split.static.dem)
            dynamic_wrf = apply_normalization(wrf_physical,self.dynamic_wrf_mean_,self.dynamic_wrf_scale_)
        return self._predict_windows_dynamic(windows,dynamic,hour_of_day(selected_times),dynamic_wrf)

    def save(self, path: str | Path) -> None:
        if not hasattr(self,"net_"): raise RuntimeError("No se puede guardar un modelo sin entrenar")
        doc={"config":self.config,"state_dict":self.net_.state_dict(),
             "feature_names":getattr(self,"feature_names_",[]),
             "dynamic_feature_names":self.dynamic_feature_names_,
             "orographic_feature_names":self.orographic_feature_names_,
             "mu_x":self.mu_x_,"sd_x":self.sd_x_,"clim":self.clim_,"anom_sd":self.anom_sd_,
             "training_history":getattr(self,"training_history_",[]),
             "best_epoch":getattr(self,"best_epoch_",None),
             "best_internal_score":getattr(self,"best_internal_score_",None)}
        for name in ("dynamic_mean_","dynamic_scale_","dynamic_wrf_mean_","dynamic_wrf_scale_",
                     "dynamic_normalization_metadata_"):
            if hasattr(self,name): doc[name]=getattr(self,name)
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);torch.save(doc,path)

    @classmethod
    def load(cls,path: str | Path) -> "PhysicsGuidedCNN":
        doc=torch.load(path,map_location="cpu",weights_only=False)
        obj=cls(**{**doc["config"],"device":"auto"})
        state=doc["state_dict"];terrain=state["terrain"][0].cpu().numpy()
        if obj.dynamic_features=="none": obj.net_=TerrainNet(obj.width,terrain).to(obj._dev())
        else:
            obj.net_=PhysicsGuidedNet(obj.width,terrain,len(doc["dynamic_feature_names"]),
                                      len(doc["orographic_feature_names"])).to(obj._dev())
        obj.net_.load_state_dict(state)
        obj.feature_names_=list(doc.get("feature_names",[]))
        obj.dynamic_feature_names_=list(doc.get("dynamic_feature_names",[]))
        obj.orographic_feature_names_=tuple(doc.get("orographic_feature_names",[]))
        obj.mu_x_,obj.sd_x_,obj.clim_,obj.anom_sd_=doc["mu_x"],doc["sd_x"],doc["clim"],doc["anom_sd"]
        obj.training_history_=doc.get("training_history",[])
        obj.best_epoch_=doc.get("best_epoch");obj.best_internal_score_=doc.get("best_internal_score")
        for name in ("dynamic_mean_","dynamic_scale_","dynamic_wrf_mean_","dynamic_wrf_scale_",
                     "dynamic_normalization_metadata_"):
            if name in doc:setattr(obj,name,doc[name])
        obj.net_.eval();return obj


def build_network_for_mode(width: int, terrain: np.ndarray, dynamic_channels: int,
                           dynamic_wrf_channels: int = 0):
    """Factory used by exact forward-parity tests and architecture setup."""
    if dynamic_channels == 0 and dynamic_wrf_channels == 0:
        return TerrainNet(width, terrain)
    return PhysicsGuidedNet(width, terrain, dynamic_channels, dynamic_wrf_channels)
