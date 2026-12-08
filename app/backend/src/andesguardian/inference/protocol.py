"""Contrato mínimo que implementa un adaptador de arquitectura instalado."""

from __future__ import annotations

from typing import Mapping, Protocol

import numpy as np

from andesguardian.inference.metadata import ModelManifest


class InferenceAdapter(Protocol):
    """Adapta un checkpoint verificado a la inferencia del producto.

    ``load`` recibe sólo pesos ya deserializados por el cargador restringido y
    configura el modelo. ``eval`` activa modo evaluación. ``predict_batch``
    reproduce el pre/postprocesamiento de entrenamiento sin recalcular
    estadísticas con el pronóstico en ejecución.
    """

    def load(
        self, manifest: ModelManifest, checkpoint_state: Mapping[str, object], device: str
    ) -> None: ...

    def eval(self) -> None: ...

    def predict_batch(
        self,
        windows: np.ndarray,
        valid_times: tuple[str, ...],
        static: Mapping[str, np.ndarray],
        *,
        device: str,
    ) -> np.ndarray: ...

    # Optional full-series route for models whose training pipeline applies
    # model-specific lag filling rather than the core's complete-window policy.
    def predict_series(
        self,
        values: np.ndarray,
        valid_times: tuple[str, ...],
        static: Mapping[str, np.ndarray],
        *,
        device: str,
    ) -> tuple[np.ndarray, tuple[str, ...]]: ...
