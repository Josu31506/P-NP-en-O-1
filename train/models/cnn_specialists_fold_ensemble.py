"""Ensamble CNN specialists con modelos de ventanas temporales ponderadas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.models.base import Model
from train.models.cnn_specialists import CNNSpecialists
from train.utils.data import Split


FOLD_WINDOWS = {
    "F1": ("2024030100", "2024040100"),
    "F2": ("2024040100", "2024050100"),
    "F3": ("2024050100", "2024060100"),
}
FOLD_ORDER = ("F1", "F2", "F3", "CURRENT")
DEFAULT_FOLD_WEIGHTS = "F1=0.10,F2=0.15,F3=0.25,CURRENT=0.50"


def _parse_fold_weights(value: str) -> dict[str, float]:
    weights = {name: 0.0 for name in FOLD_ORDER}
    seen = set()
    for item in value.split(","):
        name, sep, raw_weight = item.partition("=")
        name = name.strip().upper()
        if not sep or name not in weights:
            raise ValueError(
                "fold_weights debe usar F1, F2, F3 y CURRENT, "
                "por ejemplo F1=0.1,F2=0.15,F3=0.25,CURRENT=0.5"
            )
        if name in seen:
            raise ValueError(f"fold_weights repite {name}")
        try:
            weight = float(raw_weight)
        except ValueError as exc:
            raise ValueError(f"peso inválido para {name}: {raw_weight!r}") from exc
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"el peso de {name} debe ser finito y no negativo")
        weights[name] = weight
        seen.add(name)
    if sum(weights.values()) <= 0:
        raise ValueError("fold_weights debe tener al menos un peso positivo")
    return weights


def _member_train_indices(times: np.ndarray, train_indices: np.ndarray) -> dict[str, np.ndarray]:
    available = np.asarray(train_indices, dtype=np.int64)
    if available.size == 0:
        raise ValueError("el split no contiene horas de entrenamiento")

    members = {}
    available_times = times[available]
    for name, (latest_month_start, cutoff) in FOLD_WINDOWS.items():
        has_latest_month = np.any(
            (available_times >= latest_month_start) & (available_times < cutoff)
        )
        if has_latest_month:
            members[name] = available[available_times < cutoff]
    members["CURRENT"] = available
    return members


def _normalize_available_weights(
    weights: dict[str, float], available_members: list[str]
) -> dict[str, float]:
    active = {name: weights[name] for name in available_members if weights[name] > 0}
    total = sum(active.values())
    if total <= 0:
        raise ValueError(
            f"ninguno de los miembros disponibles tiene peso positivo: {available_members}"
        )
    return {name: weight / total for name, weight in active.items()}


class CNNSpecialistsFoldEnsemble(Model):
    """Promedia especialistas CNN de F1/F2/F3 y del train disponible."""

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
        fold_weights: str = DEFAULT_FOLD_WEIGHTS,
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
        self.recency_vars = recency_vars
        self.fold_weights = _parse_fold_weights(fold_weights)
        self.fold_weights_config = ",".join(
            f"{name}={self.fold_weights[name]:g}" for name in FOLD_ORDER
        )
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
            "recency_vars": self.recency_vars,
            "fold_weights": self.fold_weights_config,
        }

    def _base_config(self, seed: int) -> dict:
        return {
            "width": self.width,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "val_frac": self.val_frac,
            "seed": seed,
            "device": self.device,
            "epochs_per_var": self.epochs_per_var,
            "recency_tau": self.recency_tau,
            "recency_floor": self.recency_floor,
            "recency_vars": self.recency_vars,
        }

    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("CNNSpecialistsFoldEnsemble necesita Y para entrenar")

        indices = _member_train_indices(split.times, split.train_indices)
        self.member_weights_ = _normalize_available_weights(
            self.fold_weights, list(indices)
        )
        self.members_ = {}
        seed_offsets = {name: i for i, name in enumerate(FOLD_ORDER)}
        for name in FOLD_ORDER:
            if name not in self.member_weights_:
                continue
            member_split = Split(
                X=split.X,
                times=split.times,
                static=split.static,
                Y=split.Y,
                train_idx=indices[name],
                eval_idx=split.eval_idx,
            )
            member = CNNSpecialists(
                **self._base_config(self.seed + seed_offsets[name])
            )
            member.PROGRESS_NAME = f"cnn_specialists_fold_ensemble_{name.lower()}"
            member.fit(member_split)
            self.members_[name] = member

        reference = next(
            self.members_[name]
            for name in ("CURRENT", "F3", "F2", "F1")
            if name in self.members_
        )
        for attr in (
            "best_epoch_",
            "best_epochs_",
            "best_updates_",
            "best_internal_score_",
        ):
            if hasattr(reference, attr):
                setattr(self, attr, getattr(reference, attr))

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "members_"):
            raise RuntimeError("llama a fit() antes de predict()")
        prediction = None
        for name, member in self.members_.items():
            member_prediction = member.predict(split)
            if prediction is None:
                prediction = member_prediction * self.member_weights_[name]
            else:
                if member_prediction.shape != prediction.shape:
                    raise ValueError(
                        f"{name}: predicción {member_prediction.shape} "
                        f"!= acumulador {prediction.shape}"
                    )
                prediction += member_prediction * self.member_weights_[name]
        if prediction is None:
            raise RuntimeError("el ensamble no tiene miembros entrenados")
        return prediction.astype(np.float32, copy=False)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        member_files = {}
        for name, member in self.members_.items():
            member_path = path.with_name(f"{path.stem}_{name}{path.suffix}")
            member.save(member_path)
            member_files[name] = {
                "file": member_path.name,
                "weight": self.member_weights_[name],
            }
        torch.save(
            {"config": self.config, "members": member_files},
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CNNSpecialistsFoldEnsemble":
        path = Path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = dict(checkpoint["config"])
        config["device"] = "auto"
        obj = cls(**config)
        obj.members_ = {
            name: CNNSpecialists.load(path.parent / details["file"])
            for name, details in checkpoint["members"].items()
        }
        obj.member_weights_ = {
            name: details["weight"]
            for name, details in checkpoint["members"].items()
        }
        reference = next(
            obj.members_[name]
            for name in ("CURRENT", "F3", "F2", "F1")
            if name in obj.members_
        )
        for attr in (
            "best_epoch_",
            "best_epochs_",
            "best_updates_",
            "best_internal_score_",
        ):
            if hasattr(reference, attr):
                setattr(obj, attr, getattr(reference, attr))
        return obj
