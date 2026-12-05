"""Inferencia con los expertos por variable guardados en models/experts/.

Los checkpoints se generan con:
  MODEL_OUT=models/experts python train_dyn_var.py VAR 12 20 128

Cada checkpoint guarda config, pesos y estadísticas de normalización
(mu_x, sd_x, clim, gfs_clim, clim_full), así que `CNNUVV2.load` basta para
predecir sin volver a entrenar.

Uso:
  from train.experiments.per_var_dyn.inference import load_experts, predict_experts
  experts = load_experts()                 # 4 variables x N seeds
  pred = predict_experts(experts, split)   # (n, 70, 35, 4) solo canales de cada var
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from train.models import MODELS
from train.utils.data import Split, VARS

ROOT = Path(__file__).resolve().parents[3]
EXPERTS = ROOT / "models" / "experts"


def find_checkpoints(var: str, pattern: str = "l12_*") -> list[Path]:
    d = EXPERTS / var.lower()
    return sorted(d.glob(f"{pattern}/seed*.pt"))


def load_experts(pattern: str = "l12_*") -> dict[str, list]:
    """Carga todos los seeds disponibles por variable."""
    out: dict[str, list] = {}
    for var in VARS:
        paths = find_checkpoints(var, pattern)
        if paths:
            out[var] = [MODELS["cnn_uv_v2"].load(p) for p in paths]
    return out


def predict_experts(experts: dict[str, list], split: Split) -> np.ndarray:
    """Media de seeds por variable; devuelve (n, 70, 35, 4) con climatología
    en los canales que no tienen experto."""
    base = None
    for var, models in experts.items():
        k = VARS.index(var)
        # float64: np.mean en float32 sobre ejes grandes acumula error apreciable
        preds = np.mean([m.predict(split).astype(np.float64) for m in models], axis=0)
        if base is None:
            base = np.zeros_like(preds)
        base[..., k] = preds[..., k]
    if base is None:
        raise RuntimeError(f"no hay checkpoints en {EXPERTS}")
    return base.astype(np.float32)
