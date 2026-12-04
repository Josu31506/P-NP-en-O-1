"""Métrica oficial y diagnósticos por variable."""

from __future__ import annotations

import numpy as np

from train.utils.data import VARS, climatology, hour_of_day

__all__ = [
    "OFFICIAL_CLIM_RMSE",
    "OFFICIAL_HOURS",
    "climatology",
    "rmse",
    "evaluate",
    "evaluate_official",
]

# Denominadores oficiales de Kaggle: RMSE de la climatología sobre el test
# completo (2 jul - 4 ago 2024). El leaderboard NO renormaliza por el fold.
OFFICIAL_CLIM_RMSE = {"RH": 25.360, "T": 2.0652, "U": 2.6776, "V": 2.0876}
OFFICIAL_HOURS = (0, 3, 6, 9, 12, 15, 18, 21)


def rmse(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))


def evaluate(pred: np.ndarray, true: np.ndarray, times: np.ndarray, clim: np.ndarray, hours=None) -> dict:
    """Score oficial + RMSE, ratio y sesgo por variable.

    `clim` debe venir del train del fold (nunca del período evaluado).
    `hours` filtra horas UTC (por ejemplo, (0, 3, ..., 21) para el test de Kaggle).
    """
    h = hour_of_day(times)
    if hours is not None:
        mask = np.isin(h, list(hours))
        pred, true, h = pred[mask], true[mask], h[mask]

    clim_pred = clim[h]
    r = rmse(pred, true)
    rc = rmse(clim_pred, true)
    ratio = r / rc
    bias = (pred - true).mean(axis=(0, 1, 2))
    return {
        "n": int(len(pred)),
        "score": float(1.0 - ratio.mean()),
        "score_by_variable": dict(zip(VARS, (float(1.0 - x) for x in ratio))),
        "rmse": dict(zip(VARS, (float(x) for x in r))),
        "rmse_clim": dict(zip(VARS, (float(x) for x in rc))),
        "ratio": dict(zip(VARS, (float(x) for x in ratio))),
        "bias": dict(zip(VARS, (float(x) for x in bias))),
    }


def evaluate_official(
    pred: np.ndarray,
    true: np.ndarray,
    times: np.ndarray,
    hours=OFFICIAL_HOURS,
    constants: dict | None = None,
) -> dict:
    """Skill score con los denominadores fijos del leaderboard.

    Kaggle divide el RMSE de cada variable entre el RMSE de la climatología
    calculada sobre el test completo, no sobre el train del fold. Estas
    constantes permiten reproducir la escala real del leaderboard de forma
    local. La métrica es separable por variable: para cada una solo importa
    su RMSE frente a su constante, así que el ranking por variable no cambia
    al pasar de climatología-del-fold a constantes fijas.
    """
    const = OFFICIAL_CLIM_RMSE if constants is None else constants
    missing = [v for v in VARS if v not in const]
    if missing:
        raise ValueError(f"faltan constantes para {missing}")

    h = hour_of_day(times)
    if hours is not None:
        mask = np.isin(h, list(hours))
        pred, true, h = pred[mask], true[mask], h[mask]
    if len(pred) == 0:
        raise ValueError("no hay observaciones en las horas seleccionadas")

    r = rmse(pred, true)
    denom = np.array([float(const[v]) for v in VARS], dtype=np.float64)
    ratio = r / denom
    bias = (pred - true).mean(axis=(0, 1, 2))
    return {
        "n": int(len(pred)),
        "score": float(1.0 - ratio.mean()),
        "score_by_variable": dict(zip(VARS, (float(1.0 - x) for x in ratio))),
        "rmse": dict(zip(VARS, (float(x) for x in r))),
        "rmse_clim": dict(zip(VARS, (float(x) for x in denom))),
        "ratio": dict(zip(VARS, (float(x) for x in ratio))),
        "bias": dict(zip(VARS, (float(x) for x in bias))),
        "hours": tuple(sorted(set(int(x) for x in h))),
    }


class PooledEvaluator:
    """Acumula el score sobre varios bloques como una sola evaluación.

    Cada bloque puede tener su climatología calculada solo con el train
    disponible antes de ese bloque. Se suman SSE y luego se calcula RMSE; no
    se promedian scores ya normalizados por separado.
    """

    def __init__(self):
        self.sse = None
        self.sse_clim = None
        self.bias_sum = None
        self.n = 0

    def update(self, pred: np.ndarray, true: np.ndarray, times: np.ndarray,
               clim: np.ndarray, hours=None) -> None:
        h = hour_of_day(times)
        if hours is not None:
            mask = np.isin(h, list(hours))
            pred, true, h = pred[mask], true[mask], h[mask]
        if len(pred) == 0:
            return
        clim_pred = clim[h]
        axes = (0, 1, 2)
        sse = np.square(pred - true).sum(axis=axes, dtype=np.float64)
        sse_clim = np.square(clim_pred - true).sum(axis=axes, dtype=np.float64)
        bias_sum = (pred - true).sum(axis=axes, dtype=np.float64)
        n = int(np.prod(pred.shape[:3]))
        if self.sse is None:
            self.sse = np.zeros_like(sse, dtype=np.float64)
            self.sse_clim = np.zeros_like(sse_clim, dtype=np.float64)
            self.bias_sum = np.zeros_like(bias_sum, dtype=np.float64)
        self.sse += sse
        self.sse_clim += sse_clim
        self.bias_sum += bias_sum
        self.n += n

    def compute(self) -> dict:
        if not self.n:
            raise ValueError("no hay observaciones acumuladas")
        r = np.sqrt(self.sse / self.n)
        rc = np.sqrt(self.sse_clim / self.n)
        ratio = r / rc
        bias = self.bias_sum / self.n
        return {
            "n": self.n,
            "score": float(1.0 - ratio.mean()),
            "score_by_variable": dict(zip(VARS, (float(1.0 - x) for x in ratio))),
            "rmse": dict(zip(VARS, (float(x) for x in r))),
            "rmse_clim": dict(zip(VARS, (float(x) for x in rc))),
            "ratio": dict(zip(VARS, (float(x) for x in ratio))),
            "bias": dict(zip(VARS, (float(x) for x in bias))),
        }

    def compute_official(self, constants: dict | None = None) -> dict:
        """Igual que `compute`, pero con los denominadores fijos de Kaggle.

        El RMSE agrupado se calcula sumando SSE entre folds, que es lo correcto
        para comparar contra una única constante del test completo.
        """
        if not self.n:
            raise ValueError("no hay observaciones acumuladas")
        const = OFFICIAL_CLIM_RMSE if constants is None else constants
        missing = [v for v in VARS if v not in const]
        if missing:
            raise ValueError(f"faltan constantes para {missing}")
        r = np.sqrt(self.sse / self.n)
        denom = np.array([float(const[v]) for v in VARS], dtype=np.float64)
        ratio = r / denom
        bias = self.bias_sum / self.n
        return {
            "n": self.n,
            "score": float(1.0 - ratio.mean()),
            "score_by_variable": dict(zip(VARS, (float(1.0 - x) for x in ratio))),
            "rmse": dict(zip(VARS, (float(x) for x in r))),
            "rmse_clim": dict(zip(VARS, (float(x) for x in denom))),
            "ratio": dict(zip(VARS, (float(x) for x in ratio))),
            "bias": dict(zip(VARS, (float(x) for x in bias))),
        }


def alpha_sweep(
    pred: np.ndarray,
    true: np.ndarray,
    times: np.ndarray,
    clim: np.ndarray,
    alphas=(0.0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25),
    hours=(0, 3, 6, 9, 12, 15, 18, 21),
) -> dict:
    """Score de `clim + alpha * (pred - clim)`; alpha=1 es el modelo sin contracción.

    Se reporta junto al score principal, nunca en su lugar: es un diagnóstico
    obligatorio de finalistas para ver si el modelo se aleja demasiado de la
    climatología en el régimen que evalúa Kaggle (solo horas 3h).
    """
    out = {}
    clim_pred = clim[hour_of_day(times)]
    for a in alphas:
        shrink = clim_pred + float(a) * (pred - clim_pred)
        s24 = evaluate(shrink, true, times, clim)
        s3 = evaluate(shrink, true, times, clim, hours=hours)
        out[f"{a:g}"] = {"score": s24["score"], "score_3h": s3["score"]}
    return out
