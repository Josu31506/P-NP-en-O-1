"""Estima el sesgo sistemático del ensamble base usando el holdout cronológico.

Calcula, por variable, el sesgo medio por celda y por (celda, hora UTC):
  bias = mean(pred - Y)
y lo guarda en un .npz para corregir las predicciones del test.

Validación: 4 bloques temporales (ajustar en 3, evaluar en el 1 restante).

Uso:
  python fit_bias.py [--weights JSON] [--out NPZ]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
H = ROOT / "train" / "artifacts" / "holdout"
VARS = ("RH", "T", "U", "V")


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(ROOT / "train" / "experiments" /
                                             "final_ensemble" / "base_weights_holdout_v2.json"))
    ap.add_argument("--out", default=str(ROOT / "train" / "experiments" /
                                        "final_ensemble" / "bias_holdout.npz"))
    args = ap.parse_args()

    Y = np.load(H / "Y.npy").astype(np.float64)
    times = np.load(H / "times.npy")
    comps = ["spec", "uv", "rt", "convlstm", "unet", "vae"]
    P = {c: np.load(H / f"{c}.npy").astype(np.float64) for c in comps}
    bw = json.loads(Path(args.weights).read_text())

    blend = np.zeros_like(Y)
    for k, var in enumerate(VARS):
        for c, w in bw[var].items():
            blend[..., k] += float(w) * P[c][..., k]

    hours = np.array([int(str(t)[-2:]) for t in times])
    n = len(Y)

    # Validación por bloques: ajustar sesgo en 3/4 y evaluar en el bloque libre.
    blocks = np.array_split(np.arange(n), 4)
    cv = {v: {"raw": [], "cell": [], "cellhour": []} for v in VARS}
    for b in blocks:
        mask = np.zeros(n, dtype=bool)
        mask[b] = True
        tr = ~mask
        bcell = (blend[tr] - Y[tr]).mean(axis=0)
        bch = np.zeros((24,) + Y.shape[1:])
        for hh in range(24):
            m = tr & (hours == hh)
            if m.any():
                bch[hh] = (blend[m] - Y[m]).mean(axis=0)
        for k, var in enumerate(VARS):
            ye = Y[mask, ..., k].ravel()
            cv[var]["raw"].append(rmse(blend[mask, ..., k].ravel(), ye))
            cv[var]["cell"].append(rmse((blend[mask, ..., k] - bcell[..., k]).ravel(), ye))
            p = blend[mask, ..., k].copy()
            for hh in range(24):
                p[hours[mask] == hh] -= bch[hh, ..., k]
            cv[var]["cellhour"].append(rmse(p.ravel(), ye))

    print("CV 4 bloques (RMSE):")
    for var in VARS:
        print(f"  {var}: raw={np.mean(cv[var]['raw']):.4f}  "
              f"cell={np.mean(cv[var]['cell']):.4f}  "
              f"cell+hora={np.mean(cv[var]['cellhour']):.4f}")

    # Sesgo final con todo el holdout.
    bcell = (blend - Y).mean(axis=0)
    bch = np.zeros((24,) + Y.shape[1:])
    for hh in range(24):
        m = hours == hh
        if m.any():
            bch[hh] = (blend[m] - Y[m]).mean(axis=0)

    np.savez(args.out, bias_cell=bcell, bias_cell_hour=bch, hours=np.arange(24))
    print(f"-> {args.out}  bias_cell={bcell.shape}  bias_cell_hour={bch.shape}")


if __name__ == "__main__":
    main()
