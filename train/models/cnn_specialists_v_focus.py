"""Especialistas RH/T y U/V con optimización y selección enfocadas en V."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.models.cnn_specialists import CNNSpecialists, GROUPS, _SpecialistCNN
from train.utils.data import Split, VARS
from train.utils.metrics import rmse


class _VFocusedUV(_SpecialistCNN):
    """Experto U/V: mayor peso de V y checkpoint elegido por skill de V."""

    def __init__(self, v_loss_weight: float = 2.0, **kwargs):
        if float(v_loss_weight) <= 0:
            raise ValueError("v_loss_weight debe ser positivo")
        super().__init__(**kwargs)
        self.v_loss_weight = float(v_loss_weight)
        self.config["v_loss_weight"] = self.v_loss_weight

    def _loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # U y V ya están normalizadas por su escala de anomalía. Normalizar los
        # pesos a media 1 conserva la escala global de la pérdida y duplica la
        # contribución relativa de V respecto a U.
        weights = pred.new_tensor([1.0, self.v_loss_weight])
        weights = weights / weights.mean()
        return ((pred - target).square() * weights.view(1, 1, 1, 2)).mean()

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
        true_v = Y[..., 1]
        pred_v = pred[..., 1]
        clim_v = clim_[h, ..., 1]
        rmse_model = float(rmse(pred_v[..., None], true_v[..., None])[0])
        rmse_base = float(rmse(clim_v[..., None], true_v[..., None])[0])
        return float(1.0 - rmse_model / max(rmse_base, 1e-8))


class CNNSpecialistsVFocus(CNNSpecialists):
    """Misma arquitectura CNN U/V; enfoca gradiente y época de selección en V."""

    PROGRESS_NAME = "cnn_specialists_v_focus"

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
        epochs_per_var: dict | None = None,
        v_loss_weight: float = 2.0,
    ):
        super().__init__(
            width=width, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, val_frac=val_frac, seed=seed,
            device=device, epochs_per_var=epochs_per_var,
        )
        if float(v_loss_weight) <= 0:
            raise ValueError("v_loss_weight debe ser positivo")
        self.v_loss_weight = float(v_loss_weight)
        self.config["v_loss_weight"] = self.v_loss_weight

    def _new_expert(self, group_index: int) -> _SpecialistCNN:
        group = GROUPS[group_index]
        epochs = self.epochs
        if self.epochs_per_var:
            names = [VARS[i] for i in group]
            configured = [self.epochs_per_var[name] for name in names if name in self.epochs_per_var]
            if configured:
                epochs = max(1, int(round(float(np.median(configured)))))

        kwargs = {
            "width": self.width,
            "epochs": epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "val_frac": self.val_frac,
            "seed": self.seed + group_index,
            "device": self.device,
        }
        if group_index == 1:
            return _VFocusedUV(v_loss_weight=self.v_loss_weight, **kwargs)
        return _SpecialistCNN(**kwargs)

    def fit(self, split: Split) -> None:
        super().fit(split)
        # El runner reporta el criterio de selección que define este modelo:
        # skill V de la rama U/V, no la media entre las dos ramas.
        self.best_epoch_ = self.experts_[1].best_epoch_
        self.best_internal_score_ = self.experts_[1].best_internal_score_

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        experts = []
        for expert in self.experts_:
            experts.append({
                "config": expert.config,
                "state_dict": {k: v.detach().cpu() for k, v in expert.net_.state_dict().items()},
                "mu_x": expert.mu_x_, "sd_x": expert.sd_x_,
                "clim": expert.clim_, "anom_sd": expert.anom_sd_,
                "best_epoch": expert.best_epoch_,
                "best_internal_score": expert.best_internal_score_,
                "best_updates": expert.best_updates_,
            })
        torch.save({"config": self.config, "experts": experts}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CNNSpecialistsVFocus":
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = dict(checkpoint["config"])
        config["device"] = "auto"
        obj = cls(**config)
        obj.experts_ = []
        for index, blob in enumerate(checkpoint["experts"]):
            expert_config = dict(blob["config"])
            expert_config["device"] = "auto"
            if index == 1:
                expert = _VFocusedUV(**expert_config)
            else:
                expert = _SpecialistCNN(**expert_config)
            expert.mu_x_, expert.sd_x_ = blob["mu_x"], blob["sd_x"]
            expert.clim_, expert.anom_sd_ = blob["clim"], blob["anom_sd"]
            expert.best_epoch_ = blob["best_epoch"]
            expert.best_internal_score_ = blob["best_internal_score"]
            expert.best_updates_ = blob["best_updates"]
            expert.net_ = expert._make_net().to(expert._dev())
            expert.net_.load_state_dict(blob["state_dict"])
            expert.net_.eval()
            obj.experts_.append(expert)
        obj.best_epochs_, obj.best_updates_ = {}, {}
        for expert, indices in zip(obj.experts_, GROUPS):
            for i in indices:
                obj.best_epochs_[VARS[i]] = expert.best_epoch_
                obj.best_updates_[VARS[i]] = expert.best_updates_
        obj.best_epoch_ = obj.experts_[1].best_epoch_
        obj.best_internal_score_ = obj.experts_[1].best_internal_score_
        return obj
