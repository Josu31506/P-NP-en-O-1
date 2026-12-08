"""Especialistas CNN separados en variables termodinámicas y viento."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.models.base import Model
from train.models.checkpoint_io import load_model_checkpoint
from train.models.cnn import CNN, Net, _parse_vars
from train.models.cnn_affine import AffineNet
from train.utils.data import Split, VARS


GROUPS = ((0, 1), (2, 3))


class _SpecialistCNN(CNN):
    """CNN con salida de dos variables; el resto del entrenamiento es CNN."""

    def __init__(self, n_out: int = 2, out_vars: tuple[str, ...] | None = None,
                 affine_head: bool = False, **kwargs):
        if int(n_out) != 2:
            raise ValueError("los especialistas de CNNSpecialists deben tener 2 salidas")
        super().__init__(**kwargs)
        self.out_vars = tuple(out_vars) if out_vars else VARS
        self.affine_head = bool(affine_head)
        self.config["n_out"] = 2
        self.config["out_vars"] = list(self.out_vars)
        self.config["affine_head"] = self.affine_head
        self.config["official_metric"] = self.official_metric

    def _out_vars(self) -> tuple[str, ...]:
        return self.out_vars

    def _make_net(self) -> Net:
        if self.affine_head:
            return AffineNet(self.width, n_out=2, dropout=self.dropout)
        return Net(self.width, n_out=2, dropout=self.dropout)


class CNNSpecialists(Model):
    """Dos CNN independientes: RH/T y U/V, con canales acoplados por grupo."""

    PROGRESS_NAME = "cnn_specialists"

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
        recency_tau: float | None = None,
        recency_floor: float = 0.0,
        recency_vars: tuple[str, ...] | None = None,
        input_noise_std: float = 0.0,
        dropout: float = 0.0,
        mixup_alpha: float = 0.0,
        affine_head: bool = False,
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
        self.epochs_per_var = dict(epochs_per_var) if epochs_per_var else None
        self.recency_tau = None if recency_tau is None else float(recency_tau)
        self.recency_floor = float(recency_floor)
        self.recency_vars = _parse_vars(recency_vars)
        self.input_noise_std = float(input_noise_std)
        self.dropout = float(dropout)
        self.mixup_alpha = float(mixup_alpha)
        self.affine_head = bool(affine_head)
        self.official_metric = bool(official_metric)
        self.config = {
            "width": self.width,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "device": self.device,
            "epochs_per_var": self.epochs_per_var,
            "recency_tau": self.recency_tau,
            "recency_floor": self.recency_floor,
            "recency_vars": list(self.recency_vars) if self.recency_vars else None,
            "input_noise_std": self.input_noise_std,
            "dropout": self.dropout,
            "mixup_alpha": self.mixup_alpha,
            "affine_head": self.affine_head,
            "official_metric": self.official_metric,
        }

    def _new_expert(self, group_index: int) -> _SpecialistCNN:
        group = GROUPS[group_index]
        epochs = self.epochs
        if self.epochs_per_var:
            names = [VARS[i] for i in group]
            configured = [self.epochs_per_var[name] for name in names if name in self.epochs_per_var]
            if configured:
                epochs = max(1, int(round(float(np.median(configured)))))
        return _SpecialistCNN(
            width=self.width,
            epochs=epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            val_frac=self.val_frac,
            seed=self.seed + group_index,
            device=self.device,
            recency_tau=self.recency_tau,
            recency_floor=self.recency_floor,
            recency_vars=self.recency_vars,
            input_noise_std=self.input_noise_std,
            dropout=self.dropout,
            mixup_alpha=self.mixup_alpha,
            out_vars=tuple(VARS[i] for i in group),
            affine_head=self.affine_head,
            official_metric=self.official_metric,
        )

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNNSpecialists necesita Y para entrenar")
        self.experts_: list[_SpecialistCNN] = []
        self.best_epochs_ = {}
        self.best_updates_ = {}
        scores = []
        for group_index, indices in enumerate(GROUPS):
            expert = self._new_expert(group_index)
            expert._progress_model = self.PROGRESS_NAME
            expert._progress_variable = ",".join(VARS[i] for i in indices)
            group_split = Split(
                X=split.X,
                times=split.times,
                static=split.static,
                Y=split.Y[..., list(indices)],
                train_idx=split.train_idx,
                eval_idx=split.eval_idx,
            )
            expert.fit(group_split)
            self.experts_.append(expert)
            for i in indices:
                var = VARS[i]
                self.best_epochs_[var] = expert.best_epoch_
                self.best_updates_[var] = expert.best_updates_
            if expert.best_internal_score_ is not None:
                scores.append(expert.best_internal_score_)
        self.best_epoch_ = int(round(float(np.median(list(self.best_epochs_.values())))))
        self.best_internal_score_ = float(np.mean(scores)) if scores else None

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "experts_"):
            raise RuntimeError("llama a fit() antes de predict()")
        chunks = [expert.predict(split) for expert in self.experts_]
        return np.concatenate(chunks, axis=-1).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        experts = []
        for expert in self.experts_:
            experts.append({
                "config": expert.config,
                "state_dict": {k: v.detach().cpu() for k, v in expert.net_.state_dict().items()},
                "mu_x": expert.mu_x_,
                "sd_x": expert.sd_x_,
                "clim": expert.clim_,
                "anom_sd": expert.anom_sd_,
                "best_epoch": expert.best_epoch_,
                "best_internal_score": expert.best_internal_score_,
                "best_updates": expert.best_updates_,
            })
        torch.save({"config": self.config, "experts": experts}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CNNSpecialists":
        checkpoint = load_model_checkpoint(path)
        config = dict(checkpoint["config"])
        config["device"] = "auto"
        obj = cls(**config)
        obj.experts_ = []
        for blob in checkpoint["experts"]:
            expert = _SpecialistCNN(**blob["config"])
            expert.mu_x_ = blob["mu_x"]
            expert.sd_x_ = blob["sd_x"]
            expert.clim_ = blob["clim"]
            expert.anom_sd_ = blob["anom_sd"]
            expert.best_epoch_ = blob["best_epoch"]
            expert.best_internal_score_ = blob["best_internal_score"]
            expert.best_updates_ = blob["best_updates"]
            expert.net_ = expert._make_net().to(expert._dev())
            expert.net_.load_state_dict(blob["state_dict"])
            expert.net_.eval()
            obj.experts_.append(expert)
        obj.best_epochs_ = {}
        obj.best_updates_ = {}
        for expert, indices in zip(obj.experts_, GROUPS):
            for i in indices:
                obj.best_epochs_[VARS[i]] = expert.best_epoch_
                obj.best_updates_[VARS[i]] = expert.best_updates_
        obj.best_epoch_ = int(round(float(np.median(list(obj.best_epochs_.values())))))
        scores = [e.best_internal_score_ for e in obj.experts_ if e.best_internal_score_ is not None]
        obj.best_internal_score_ = float(np.mean(scores)) if scores else None
        return obj
