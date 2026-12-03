"""Carga de datos, folds cronológicos y ventanas temporales."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ["DATA_DIR"]) if "DATA_DIR" in os.environ else ROOT / "data"
VARS = ("RH", "T", "U", "V")


@dataclass(frozen=True)
class Static:
    """Relieve y coordenadas de ambas grillas."""

    dem: np.ndarray
    gfs_lats: np.ndarray
    gfs_lons: np.ndarray
    wrf_lats: np.ndarray
    wrf_lons: np.ndarray
    vars: tuple[str, ...] = VARS


@dataclass
class Split:
    """Un período de datos con índices opcionales de train y evaluación.

    - Para un fold, `train_idx` y `eval_idx` seleccionan las horas.
    - Para el test, `Y` es None y ambos índices son None (se usa todo).
    """

    X: np.ndarray
    times: np.ndarray
    static: Static
    Y: np.ndarray | None = None
    train_idx: np.ndarray | None = None
    eval_idx: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.times)

    @property
    def train_indices(self) -> np.ndarray:
        if self.train_idx is None:
            return np.arange(len(self.times))
        return self.train_idx

    @property
    def eval_indices(self) -> np.ndarray:
        if self.eval_idx is None:
            return np.arange(len(self.times))
        return self.eval_idx

    @property
    def X_train(self) -> np.ndarray:
        return self.X[self.train_indices]

    @property
    def Y_train(self) -> np.ndarray:
        if self.Y is None:
            raise ValueError("este Split no tiene Y")
        return self.Y[self.train_indices]

    @property
    def times_train(self) -> np.ndarray:
        return self.times[self.train_indices]

    @property
    def X_eval(self) -> np.ndarray:
        return self.X[self.eval_indices]

    @property
    def Y_eval(self) -> np.ndarray:
        if self.Y is None:
            raise ValueError("este Split no tiene Y")
        return self.Y[self.eval_indices]

    @property
    def times_eval(self) -> np.ndarray:
        return self.times[self.eval_indices]

    def with_indices(self, train_idx, eval_idx) -> "Split":
        return replace(self, train_idx=np.asarray(train_idx), eval_idx=np.asarray(eval_idx))


def load_static() -> Static:
    st = np.load(DATA_DIR / "static.npz")
    return Static(
        dem=np.asarray(st["dem"], dtype=np.float32),
        gfs_lats=np.asarray(st["gfs_lats"], dtype=np.float32),
        gfs_lons=np.asarray(st["gfs_lons"], dtype=np.float32),
        wrf_lats=np.asarray(st["wrf_lats"], dtype=np.float32),
        wrf_lons=np.asarray(st["wrf_lons"], dtype=np.float32),
        vars=tuple(str(v) for v in st["vars"]),
    )


def load_data() -> tuple[Split, Split]:
    """Devuelve (train, test). train tiene Y; test no."""
    static = load_static()
    tr = np.load(DATA_DIR / "train.npz")
    train = Split(
        X=np.asarray(tr["X"], dtype=np.float32),
        Y=np.asarray(tr["Y"], dtype=np.float32),
        times=np.asarray(tr["times"], dtype=str),
        static=static,
    )
    te = np.load(DATA_DIR / "test.npz")
    test = Split(
        X=np.asarray(te["X"], dtype=np.float32),
        times=np.asarray(te["times"], dtype=str),
        static=static,
    )
    return train, test


@dataclass(frozen=True)
class FoldDef:
    name: str
    val_start: str
    val_end: str


# Ventana expansiva: cada fold entrena con todo lo anterior y valida el mes siguiente.
FOLDS = (
    FoldDef("F1", "2024040100", "2024050100"),  # feb-mar -> abril
    FoldDef("F2", "2024050100", "2024060100"),  # feb-abr -> mayo
    FoldDef("F3", "2024060100", "2024070100"),  # feb-may -> junio
    FoldDef("F4", "2024061600", "2024070100"),  # feb-jun15 -> jun16-30 (solo diagnóstico)
)


def make_folds(train: Split, names: list[str] | None = None) -> list[tuple[str, Split]]:
    valid = {f.name for f in FOLDS}
    if names:
        bad = set(names) - valid
        if bad:
            raise ValueError(f"folds desconocidos: {sorted(bad)}; válidos: {sorted(valid)}")
    out = []
    for f in FOLDS:
        if names and f.name not in names:
            continue
        train_idx = np.where(train.times < f.val_start)[0]
        eval_idx = np.where((train.times >= f.val_start) & (train.times < f.val_end))[0]
        if len(train_idx) == 0 or len(eval_idx) == 0:
            raise ValueError(f"{f.name}: split vacío")
        out.append((f.name, train.with_indices(train_idx, eval_idx)))
    return out


def hour_of_day(times: np.ndarray) -> np.ndarray:
    return np.array([int(t[-2:]) for t in times], dtype=np.int64)


def dayofyear_features(times: np.ndarray) -> np.ndarray:
    """(n, 2): sin/cos del día del año, con periodo 365.25."""
    doy = pd.to_datetime(times, format="%Y%m%d%H").dayofyear.to_numpy()
    ang = 2.0 * np.pi * (doy - 1) / 365.25
    return np.stack([np.sin(ang), np.cos(ang)], 1).astype(np.float32)


def climatology(Y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """(24, 70, 35, 4): promedio por hora del día y celda."""
    h = hour_of_day(times)
    out = np.empty((24,) + Y.shape[1:], dtype=np.float32)
    overall = Y.mean(axis=0)
    for k in range(24):
        sel = Y[h == k]
        out[k] = sel.mean(axis=0) if len(sel) else overall
    return out


def make_windows(X: np.ndarray, times: np.ndarray, n_lags: int = 3) -> np.ndarray:
    """(n, n_lags, 17, 13, 4) con [t-(n_lags-1), ..., t-1, t].

    Si falta una hora, repite la muestra actual. `n_lags=3` reproduce el
    comportamiento histórico.
    """
    n_lags = int(n_lags)
    ts = pd.to_datetime(times, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), n_lags) + X.shape[1:], dtype=np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(range(n_lags - 1, -1, -1)):
            idx = pos.get(k - pd.Timedelta(hours=lag))
            out[i, j] = X[idx] if idx is not None else X[i]
    return out
