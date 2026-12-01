"""VAE independiente por variable.

En lugar de un único decoder con 4 canales de salida, entrena cuatro VAE
pequeñas: una para RH, otra para T, otra para U y otra para V. Cada una ve el
mismo GFS y el mismo relieve, pero su propio objetivo y su propio latente.

Coste aproximado: 4 veces el tiempo de `vae`. El contrato con el runner es el
mismo: devuelve (n, 70, 35, 4) apilando las cuatro predicaciones.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from train.models.base import Model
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
        }

    def _new_var_model(self, index: int) -> VAE:
        cfg = {k: v for k, v in self.config.items() if k != "epochs_per_var"}
        cfg["n_out"] = 1
        cfg["seed"] = self.seed + index  # inicialización distinta por variable
        var = VARS[index]
        if self.epochs_per_var and var in self.epochs_per_var:
            cfg["epochs"] = int(self.epochs_per_var[var])
        return VAE(**cfg)

    # ------------------------------------------------------------------- API
    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("VAEPerVar necesita Y para entrenar")
        self.models_: list[VAE] = []
        for i, var in enumerate(VARS):
            model = self._new_var_model(i)
            model._progress_model = self.PROGRESS_NAME
            model._progress_variable = var
            one_var_split = replace(split, Y=split.Y[..., i:i + 1])
            model.fit(one_var_split)
            self.models_.append(model)

        epochs = [m.best_epoch_ for m in self.models_ if m.best_epoch_]
        scores = [m.best_internal_score_ for m in self.models_ if m.best_internal_score_ is not None]
        self.best_epochs_ = dict(zip(VARS, (m.best_epoch_ for m in self.models_)))
        self.best_updates_ = dict(zip(VARS, (m.best_updates_ for m in self.models_)))
        self.best_epoch_ = int(round(float(np.median(epochs)))) if epochs else self.epochs
        self.best_internal_score_ = float(np.mean(scores)) if scores else None

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "models_"):
            raise RuntimeError("llama a fit() antes de predict()")
        preds = [model.predict(split) for model in self.models_]
        return np.concatenate(preds, axis=-1).astype(np.float32)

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
                "models": [self._pack(model) for model in self.models_],
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "VAEPerVar":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"])
        cfg["device"] = "auto"
        obj = cls(**cfg)
        obj.models_ = []
        for i, blob in enumerate(ckpt["models"]):
            model = obj._new_var_model(i)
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
        obj.best_epochs_ = dict(zip(VARS, (m.best_epoch_ for m in obj.models_)))
        obj.best_updates_ = dict(zip(VARS, (m.best_updates_ for m in obj.models_)))
        return obj
