"""Experto por variable con features dinámicas y contexto configurable.

Uso: python train_dyn_var.py VAR NLAGS [EPOCHS] [WIDTH]
Salida: train/artifacts/preds/testpred_<var>_l<NLAGS>_s<seed>.npy
(PRED_OUT permite cambiar el directorio de salida)

Si se define MODEL_OUT, guarda además los pesos de cada seed con su config y
estadísticas de normalización: MODEL_OUT/<var>/l<lag>_w<width>_e<epochs>/seed<seed>.pt
"""
import os
import sys
from pathlib import Path

import numpy as np

from train.utils.data import load_data
from train.models import MODELS

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("PRED_OUT", ROOT / "train" / "artifacts" / "preds"))
OUT.mkdir(parents=True, exist_ok=True)
MODEL_OUT = Path(os.environ["MODEL_OUT"]) if os.environ.get("MODEL_OUT") else None
if MODEL_OUT is not None:
    MODEL_OUT.mkdir(parents=True, exist_ok=True)

var = sys.argv[1].upper()
n_lags = int(sys.argv[2]) if len(sys.argv) > 2 else 6
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
width = int(sys.argv[4]) if len(sys.argv) > 4 else 96
idx = {"RH": 0, "T": 1, "U": 2, "V": 3}[var]

train, test = load_data()
print(f"{var} lags={n_lags} w={width} ep={epochs} train={train.X.shape}", flush=True)

for seed in (0, 1, 2):
    m = MODELS["cnn_uv_v2"](
        width=width, epochs=epochs, batch_size=32, lr=2e-3, weight_decay=1e-4,
        val_frac=0.0, seed=seed, v_loss_weight=1.0,
        use_div_vort=True, use_advection=True, n_lags=n_lags,
        out_vars=(var,), official_metric=True,
    )
    m.fit(train)
    p = m.predict(test)
    np.save(OUT / f"testpred_{var.lower()}_l{n_lags}_s{seed}.npy", p.astype(np.float32))
    if MODEL_OUT is not None:
        ckpt = MODEL_OUT / var.lower() / f"l{n_lags}_w{width}_e{epochs}" / f"seed{seed}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        m.save(ckpt)
        print(f"{var} l{n_lags} seed {seed} pesos -> {ckpt}", flush=True)
    print(f"{var} l{n_lags} seed {seed} OK mean={p[..., idx].mean():.3f}", flush=True)
print("DONE")
