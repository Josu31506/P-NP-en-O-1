"""Reconstruye la submission desde los pesos guardados (sin CSV intermedios).

Carga la base (models/base, 3 seeds por componente) y los expertos por variable
(models/experts, 3 seeds) y aplica la misma receta del ensamble final.

Base `E` (receta F3, público 0.47892):
  RH = clip(mean(spec, uv), 0, 100)
  T  = mean(uv, rt)
  U  = mean(spec)
  V  = mean(spec, uv)
  trio = mean(convlstm, unet, vae)
  base = 0.5*E + 0.5*trio   (RH, U, V)
  base_T = E_T              (el trío empeora T)

Mezcla con expertos (receta F12 por defecto):
  RH, T = 0.45*base + 0.25*experto_6h + 0.30*experto_12h
  U, V  = 0.45*base + 0.20*experto_6h + 0.25*experto_12h + 0.10*experto_24h

Uso:
  python build_from_models.py SALIDA [--recipe f12|f10|base]
                                  [--w6 W] [--w12 W] [--w24 W]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train.models import MODELS
from train.utils.data import DATA_DIR, VARS, load_data

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "models" / "base"
EXPERTS = ROOT / "models" / "experts"

RECIPES: dict[str, dict[str, dict[int, float]]] = {
    "f12": {
        "RH": {6: 0.25, 12: 0.30},
        "T": {6: 0.25, 12: 0.30},
        "U": {6: 0.20, 12: 0.25, 24: 0.10},
        "V": {6: 0.20, 12: 0.25, 24: 0.10},
    },
    "f10": {
        "RH": {6: 0.25, 12: 0.30},
        "T": {6: 0.25, 12: 0.30},
        "U": {6: 0.25, 12: 0.30},
        "V": {6: 0.25, 12: 0.30},
    },
    "base": {},
    "simple": {v: {12: 0.50} for v in VARS},
}

# componente -> (clase, patrón de carpeta de seeds)
COMPONENTS = {
    "spec": "cnn_specialists",
    "uv": "cnn_uv_v2",
    "rt": "cnn_rt_anomaly",
    "convlstm": "convlstm",
    "unet": "unet",
    "vae": "vae_per_var",
}


def load_component(name: str, split):
    """Media de las seeds disponibles de un componente."""
    paths = sorted((BASE / name).glob("seed*.pt"))
    if not paths:
        raise SystemExit(f"faltan pesos de {name} en {BASE / name}")
    preds = []
    for p in paths:
        m = MODELS[COMPONENTS[name]].load(p)
        preds.append(m.predict(split).astype(np.float64))
    return np.mean(preds, axis=0), len(paths)


def load_expert(var: str, lag: int, split):
    paths = sorted((EXPERTS / var.lower()).glob(f"l{lag}_*/seed*.pt"))
    if not paths:
        return None
    preds = [MODELS["cnn_uv_v2"].load(p).predict(split).astype(np.float64) for p in paths]
    return np.mean(preds, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="f12")
    ap.add_argument("--base", choices=["full", *COMPONENTS], default="full",
                    help="'full' = ensamble F3 (6 arquitecturas); otro valor = un solo componente")
    ap.add_argument("--w6", type=float, default=None, help="peso uniforme (anula la receta)")
    ap.add_argument("--w12", type=float, default=None)
    ap.add_argument("--w24", type=float, default=None)
    ap.add_argument("--no-experts", action="store_true")
    args = ap.parse_args()

    if args.no_experts or args.recipe == "base":
        weights = {v: {} for v in VARS}
    elif any(w is not None for w in (args.w6, args.w12, args.w24)):
        weights = {
            v: {lag: w for lag, w in ((6, args.w6), (12, args.w12), (24, args.w24))
                if w is not None and w > 0}
            for v in VARS
        }
    else:
        weights = RECIPES[args.recipe]

    train, test = load_data()
    print(f"test={test.X.shape}", flush=True)

    comp = {}
    names = list(COMPONENTS) if args.base == "full" else [args.base]
    for name in names:
        comp[name], n = load_component(name, test)
        print(f"  base/{name}: {n} seeds", flush=True)

    if args.base != "full":
        base = comp[args.base].copy()
        base[..., 0] = np.clip(base[..., 0], 0, 100)
        print(f"  base = {args.base} (un solo componente)", flush=True)
    else:
        # base E por variable
        E = np.zeros_like(comp["spec"])
        E[..., 0] = np.clip(0.5 * (comp["spec"][..., 0] + comp["uv"][..., 0]), 0, 100)
        E[..., 1] = 0.5 * (comp["uv"][..., 1] + comp["rt"][..., 1])
        E[..., 2] = comp["spec"][..., 2]
        E[..., 3] = 0.5 * (comp["spec"][..., 3] + comp["uv"][..., 3])

        trio = np.mean([comp["convlstm"], comp["unet"], comp["vae"]], axis=0)
        base = E.copy()
        for k in (0, 2, 3):
            base[..., k] = 0.5 * E[..., k] + 0.5 * trio[..., k]

    out = base.copy()
    for k, var in enumerate(VARS):
        w = weights.get(var, {})
        wsum = sum(w.values())
        if wsum > 0.9:
            raise SystemExit(f"{var}: la suma de pesos de expertos debe ser <= 0.9")
        if not w:
            out[..., k] = base[..., k]
            continue
        val = (1.0 - wsum) * base[..., k]
        used = []
        for lag in sorted(w):
            p = load_expert(var, lag, test)
            if p is None:
                print(f"  aviso: sin experto {var} l{lag}, se omite", flush=True)
                continue
            val = val + w[lag] * p[..., k]
            used.append(f"l{lag}={w[lag]}")
        if var == "RH":
            val = np.clip(val, 0, 100)
        out[..., k] = val
        print(f"  {var}: base={1 - wsum:.2f} {' '.join(used)}", flush=True)

    # rejilla -> CSV
    samp = pd.read_csv(DATA_DIR / "sample_submission.csv")
    pos = {t: i for i, t in enumerate(test.times)}
    parts = samp["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).to_numpy(dtype=np.int64)
    r = parts[1].to_numpy(dtype=np.int64)
    c = parts[2].to_numpy(dtype=np.int64)
    sub = pd.DataFrame({"id": samp["id"]})
    for k, var in enumerate(VARS):
        sub[var] = out[ti, r, c, k].round(3)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(dest, index=False)
    print(f"{dest}: {len(sub)} filas, nulos={int(sub.isna().sum().sum())}", flush=True)


if __name__ == "__main__":
    main()
