"""Ajusta pesos convexos por variable para mezclar componentes base usando las
predicciones del holdout cronológico.

Incluye una validación por bloques temporales: los pesos se ajustan en 3 de 4
bloques y se evalúan en el bloque restante, para medir si la ganancia es real y
no sobreajuste al holdout.

Uso:
  python fit_base_weights.py [--components spec,uv,...] [--out JSON]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
H = ROOT / "train" / "artifacts" / "holdout"
VARS = ("RH", "T", "U", "V")
# `rt` solo predice RH y T; el resto está disponible para las 4 variables.
NO_WIND = {"rt"}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = X.shape[1]
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    r = minimize(
        lambda w: np.mean((X @ w - y) ** 2),
        np.ones(n) / n,
        bounds=[(0.0, 1.0)] * n,
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return r.x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--components", default="spec,uv,rt,convlstm,unet,vae")
    ap.add_argument("--out", default=str(ROOT / "train" / "experiments" /
                                        "final_ensemble" / "base_weights_holdout_v2.json"))
    args = ap.parse_args()
    comps = [c.strip() for c in args.components.split(",") if c.strip()]

    Y = np.load(H / "Y.npy").astype(np.float64)
    P = {}
    for c in comps:
        f = H / f"{c}.npy"
        if not f.is_file():
            print(f"[aviso] falta {f}, se omite {c}")
            continue
        P[c] = np.load(f).astype(np.float64)
    comps = list(P)
    n = len(Y)
    blocks = np.array_split(np.arange(n), 4)

    out = {}
    for k, var in enumerate(VARS):
        cs = [c for c in comps if not (var in ("U", "V") and c in NO_WIND)]
        y = Y[..., k].ravel()
        X = np.stack([P[c][..., k].ravel() for c in cs], 1)
        full = fit_weights(X, y)

        # validación por bloques: ajustar en 3, evaluar en el 4.º
        cv_eq, cv_opt, cv_cur = [], [], []
        for b in blocks:
            tr = np.setdiff1d(np.arange(n), b)
            Xtr = np.stack([P[c][tr, ..., k].ravel() for c in cs], 1)
            ytr = Y[tr, ..., k].ravel()
            # índices planos del bloque de validación (sample, celda)
            mask = np.zeros(n, dtype=bool)
            mask[b] = True
            Xte = np.stack([P[c][mask, ..., k].ravel() for c in cs], 1)
            yte = Y[mask, ..., k].ravel()
            w = fit_weights(Xtr, ytr)
            cv_eq.append(rmse(Xte.mean(1), yte))
            cv_opt.append(rmse(Xte @ w, yte))
            # receta actual de la reconstrucción F12
            if var == "RH":
                cur = 0.5 * P["spec"][mask, ..., k] + 0.5 * P["uv"][mask, ..., k]
            elif var == "T":
                cur = 0.5 * P["uv"][mask, ..., k] + 0.5 * P["rt"][mask, ..., k]
            elif var == "U":
                cur = P["spec"][mask, ..., k]
            else:
                cur = 0.5 * P["spec"][mask, ..., k] + 0.5 * P["uv"][mask, ..., k]
            cv_cur.append(rmse(cur.ravel(), yte))

        out[var] = {c: round(float(w), 4) for c, w in zip(cs, full)}
        print(f"\n== {var} ==")
        print(f"  componentes: {cs}")
        print(f"  actual(holdout) RMSE={rmse(_current(P, var, k, np.arange(n)).ravel(), y):.4f}")
        print(f"  media           RMSE={rmse(X.mean(1), y):.4f}")
        print(f"  optimo          RMSE={rmse(X @ full, y):.4f}  pesos={out[var]}")
        print(f"  CV bloques      actual={np.mean(cv_cur):.4f}  "
              f"media={np.mean(cv_eq):.4f}  opt={np.mean(cv_opt):.4f}")

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n-> {args.out}")


def _current(P, var, k, idx):
    if var == "RH":
        return 0.5 * P["spec"][idx, ..., k] + 0.5 * P["uv"][idx, ..., k]
    if var == "T":
        return 0.5 * P["uv"][idx, ..., k] + 0.5 * P["rt"][idx, ..., k]
    if var == "U":
        return P["spec"][idx, ..., k]
    return 0.5 * P["spec"][idx, ..., k] + 0.5 * P["uv"][idx, ..., k]


if __name__ == "__main__":
    main()
