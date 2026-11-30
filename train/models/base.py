"""Contrato común de los modelos."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from train.utils.data import Split


class Model(ABC):
    """Todo modelo recibe un Split y devuelve (n, 70, 35, 4) en unidades físicas."""

    @abstractmethod
    def fit(self, split: Split) -> None:
        """Entrena usando split.X_train / split.Y_train (nunca split.Y_eval)."""

    @abstractmethod
    def predict(self, split: Split) -> np.ndarray:
        """Predice split.X_eval."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Guarda los pesos y todo lo necesario para predecir."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "Model":
        """Reconstruye el modelo desde un archivo de save()."""
