"""Modelo trivial: climatología por hora. Sirve para validar el pipeline (score ~0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from train.utils.data import Split, hour_of_day
from train.utils.metrics import climatology
from train.models.base import Model


class Climatology(Model):
    def fit(self, split: Split) -> None:
        if split.Y is None:
            raise ValueError("Climatology necesita Y para entrenar")
        self.clim_ = climatology(split.Y[split.train_indices], split.times[split.train_indices])

    def predict(self, split: Split) -> np.ndarray:
        if not hasattr(self, "clim_"):
            raise RuntimeError("llama a fit() antes de predict()")
        h = hour_of_day(split.times[split.eval_indices])
        return self.clim_[h]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.save(f, self.clim_)

    @classmethod
    def load(cls, path: str | Path) -> "Climatology":
        obj = cls()
        with Path(path).open("rb") as f:
            obj.clim_ = np.load(f)
        return obj
