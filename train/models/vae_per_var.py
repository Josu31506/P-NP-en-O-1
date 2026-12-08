"""VAE independiente por variable, con opción de acoplar el viento U/V.

En lugar de un único decoder con 4 canales de salida, entrena cuatro VAE
pequeñas: una para RH, otra para T, otra para U y otra para V. Cada una ve el
mismo GFS y el mismo relieve, pero su propio objetivo y su propio latente.
Con `joint_wind=True`, RH y T siguen separados, mientras U y V comparten un
latente y un decoder de dos salidas. `wind_width` y `wind_latent` permiten
ampliar U/V manteniendo sus modelos independientes.

El contrato con el runner es el mismo: devuelve (n, 70, 35, 4).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from train.models.base import Model
from train.models.checkpoint_io import load_model_checkpoint
from train.models.vae import VAE
from train.utils.data import VARS, Split


class VAEPerVar(Model):
    PROGRESS_NAME = "vae_per_var"

    def __init__(
        self,
        width: int = 32,
        latent: int = 8,
        epochs: int = 25,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        beta: float = 1e-4,
        use_dem: bool = True,
        samples: int = 1,
        sample_scale: float = 0.25,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
        epochs_per_var: dict | None = None,
        joint_wind: bool = False,
        wind_width: int | None = None,
        wind_latent: int | None = None,
    ):
        self.width = int(width)
        self.latent = int(latent)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta = float(beta)
        self.use_dem = bool(use_dem)
        self.samples = max(1, int(samples))
        self.sample_scale = float(sample_scale)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.device = str(device)
        self.epochs_per_var = dict(epochs_per_var) if epochs_per_var else None
        self.joint_wind = bool(joint_wind)
        default_wind_width = 48 if self.joint_wind else self.width
        default_wind_latent = 16 if self.joint_wind else self.latent
        self.wind_width = int(
            default_wind_width if wind_width is None else wind_width
        )
        self.wind_latent = int(
            default_wind_latent if wind_latent is None else wind_latent
        )
        self.config = {
            "width": self.width,
            "latent": self.latent,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "beta": self.beta,
            "use_dem": self.use_dem,
            "samples": self.samples,
            "sample_scale": self.sample_scale,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "device": self.device,
            "epochs_per_var": self.epochs_per_var,
            "joint_wind": self.joint_wind,
            "wind_width": self.wind_width,
            "wind_latent": self.wind_latent,
        }

    def _groups(self) -> tuple[tuple[int, ...], ...]:
        if self.joint_wind:
            return ((0,), (1,), (2, 3))
        return tuple((i,) for i in range(len(VARS)))

    def _new_group_model(self, indices: tuple[int, ...], group_index: int) -> VAE:
        cfg = {
            k: v
            for k, v in self.config.items()
            if k not in {"epochs_per_var", "joint_wind", "wind_width", "wind_latent"}
        }
        is_wind_group = all(i in (2, 3) for i in indices)
        cfg["width"] = self.wind_width if is_wind_group else self.width
        cfg["latent"] = self.wind_latent if is_wind_group else self.latent
        cfg["n_out"] = len(indices)
        cfg["seed"] = self.seed + group_index
        if self.epochs_per_var:
            configured_epochs = [
                self.epochs_per_var[VARS[i]]
                for i in indices
                if VARS[i] in self.epochs_per_var
            ]
            if configured_epochs:
                cfg["epochs"] = max(
                    1, int(round(float(np.median(configured_epochs))))
                )
        return VAE(**cfg)

    def _new_var_model(self, index: int) -> VAE:
        return self._new_group_model((index,), index)

    # ------------------------------------------------------------------- API
    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("VAEPerVar necesita Y para entrenar")
        self.models_: list[VAE] = []
        self.groups_ = self._groups()
        for group_index, indices in enumerate(self.groups_):
            model = self._new_group_model(indices, group_index)
            model._progress_model = self.PROGRESS_NAME
            model._progress_variable = ",".join(VARS[i] for i in indices)
            group_split = replace(
                split, Y=split.Y[..., list(indices)]
            )
            model.fit(group_split)
            self.models_.append(model)

        epochs = [m.best_epoch_ for m in self.models_ if m.best_epoch_]
        weighted_scores = [
            (m.best_internal_score_, len(indices))
            for indices, m in zip(self.groups_, self.models_)
            if m.best_internal_score_ is not None
        ]
        self.best_epochs_ = {}
        self.best_updates_ = {}
        for indices, model in zip(self.groups_, self.models_):
            for i in indices:
                self.best_epochs_[VARS[i]] = model.best_epoch_
                self.best_updates_[VARS[i]] = model.best_updates_
        self.best_epoch_ = int(round(float(np.median(epochs)))) if epochs else self.epochs
        if weighted_scores:
            total_channels = sum(weight for _, weight in weighted_scores)
            self.best_internal_score_ = sum(
                score * weight for score, weight in weighted_scores
            ) / total_channels
        else:
            self.best_internal_score_ = None

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "models_"):
            raise RuntimeError("llama a fit() antes de predict()")
        n = len(split.eval_indices)
        preds = np.empty((n, 70, 35, len(VARS)), dtype=np.float32)
        for indices, model in zip(self.groups_, self.models_):
            preds[..., list(indices)] = model.predict(split)
        return preds

    @staticmethod
    def _pack(model: VAE) -> dict:
        state = {k: v.detach().cpu() for k, v in model.net_.state_dict().items()}
        return {
            "state_dict": state,
            "mu_x": model.mu_x_,
            "sd_x": model.sd_x_,
            "clim": model.clim_,
            "anom_sd": model.anom_sd_,
            "best_epoch": getattr(model, "best_epoch_", None),
            "best_internal_score": getattr(model, "best_internal_score_", None),
            "best_updates": getattr(model, "best_updates_", None),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config,
                "groups": [list(group) for group in self.groups_],
                "models": [self._pack(model) for model in self.models_],
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "VAEPerVar":
        ckpt = load_model_checkpoint(path)
        cfg = dict(ckpt["config"])
        cfg["device"] = "auto"
        obj = cls(**cfg)
        groups = tuple(tuple(group) for group in ckpt.get(
            "groups", [[i] for i in range(len(ckpt["models"]))]
        ))
        if groups != obj._groups():
            raise ValueError(
                f"grupos guardados {groups} no coinciden con la configuración {obj._groups()}"
            )
        if len(ckpt["models"]) != len(groups):
            raise ValueError(
                f"checkpoint tiene {len(ckpt['models'])} modelos para {len(groups)} grupos"
            )
        obj.groups_ = groups
        obj.models_ = []
        for group_index, blob in enumerate(ckpt["models"]):
            model = obj._new_group_model(groups[group_index], group_index)
            model.mu_x_ = blob["mu_x"]
            model.sd_x_ = blob["sd_x"]
            model.clim_ = blob["clim"]
            model.anom_sd_ = blob["anom_sd"]
            model.best_epoch_ = blob["best_epoch"]
            model.best_internal_score_ = blob["best_internal_score"]
            model.best_updates_ = blob.get("best_updates")
            model.net_ = model._make_net().to(model._dev())
            model.net_.load_state_dict(blob["state_dict"])
            model.net_.eval()
            obj.models_.append(model)
        obj.best_epochs_ = {}
        obj.best_updates_ = {}
        for indices, model in zip(obj.groups_, obj.models_):
            for i in indices:
                obj.best_epochs_[VARS[i]] = model.best_epoch_
                obj.best_updates_[VARS[i]] = model.best_updates_
        return obj
