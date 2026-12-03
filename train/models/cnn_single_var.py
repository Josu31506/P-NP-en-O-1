"""CNN enfocada en una variable objetivo (V por defecto)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.models.base import Model
from train.models.cnn import CNN, Net
from train.utils.data import Split, VARS, hour_of_day
from train.utils.metrics import climatology


class _SingleOutputCNN(CNN):
    def __init__(self, n_out: int = 1, **kwargs):
        if int(n_out) != 1:
            raise ValueError("CNN de variable única debe tener una salida")
        super().__init__(**kwargs)
        self.config["n_out"] = 1

    def _make_net(self) -> Net:
        return Net(self.width, n_out=1)


class CNNSingleVar(Model):
    """Ajusta una CNN para un canal; los otros se rellenan con climatología."""

    PROGRESS_NAME = "cnn_single_var"

    def __init__(
        self,
        target_var: str = "V",
        width: int = 64,
        epochs: int = 25,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        val_frac: float = 0.15,
        seed: int = 0,
        device: str = "auto",
    ):
        target_var = str(target_var).upper()
        if target_var not in VARS:
            raise ValueError(f"target_var debe ser uno de {VARS}, recibido: {target_var}")
        self.target_var = target_var
        self.target_index = VARS.index(target_var)
        self.width = int(width)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.device = str(device)
        self.config = {
            "target_var": self.target_var,
            "width": self.width,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "device": self.device,
        }

    def _new_model(self) -> _SingleOutputCNN:
        return _SingleOutputCNN(
            width=self.width,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            val_frac=self.val_frac,
            seed=self.seed,
            device=self.device,
        )

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNNSingleVar necesita Y para entrenar")

        idx = split.train_indices
        n = len(idx)
        if self.val_frac > 0 and n >= 30:
            n_val = max(1, int(round(n * self.val_frac)))
            stats_idx = idx[:n - n_val]
        else:
            stats_idx = idx
        self.clim_ = climatology(split.Y[stats_idx], split.times[stats_idx])

        self.model_ = self._new_model()
        self.model_._progress_model = self.PROGRESS_NAME
        self.model_._progress_variable = self.target_var
        target_split = Split(
            X=split.X,
            times=split.times,
            static=split.static,
            Y=split.Y[..., self.target_index:self.target_index + 1],
            train_idx=split.train_idx,
            eval_idx=split.eval_idx,
        )
        self.model_.fit(target_split)
        self.best_epoch_ = self.model_.best_epoch_
        self.best_updates_ = self.model_.best_updates_
        self.best_internal_score_ = self.model_.best_internal_score_

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("llama a fit() antes de predict()")
        times = split.times[split.eval_indices]
        hours = hour_of_day(times)
        pred = self.clim_[hours].copy()
        target = self.model_.predict(split)[..., 0]
        pred[..., self.target_index] = target
        return pred.astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        model = self.model_
        torch.save(
            {
                "config": self.config,
                "clim": self.clim_,
                "state_dict": {k: v.detach().cpu() for k, v in model.net_.state_dict().items()},
                "mu_x": model.mu_x_,
                "sd_x": model.sd_x_,
                "model_clim": model.clim_,
                "anom_sd": model.anom_sd_,
                "best_epoch": model.best_epoch_,
                "best_internal_score": model.best_internal_score_,
                "best_updates": model.best_updates_,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CNNSingleVar":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        config = dict(blob["config"])
        config["device"] = "auto"
        obj = cls(**config)
        obj.clim_ = blob["clim"]
        model = obj._new_model()
        model.mu_x_ = blob["mu_x"]
        model.sd_x_ = blob["sd_x"]
        model.clim_ = blob["model_clim"]
        model.anom_sd_ = blob["anom_sd"]
        model.best_epoch_ = blob["best_epoch"]
        model.best_internal_score_ = blob["best_internal_score"]
        model.best_updates_ = blob["best_updates"]
        model.net_ = model._make_net().to(model._dev())
        model.net_.load_state_dict(blob["state_dict"])
        model.net_.eval()
        obj.model_ = model
        obj.best_epoch_ = model.best_epoch_
        obj.best_updates_ = model.best_updates_
        obj.best_internal_score_ = model.best_internal_score_
        return obj
