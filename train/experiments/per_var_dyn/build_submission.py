"""Construye una submission a partir de la base F3 y los expertos por variable.

La base se recupera del CSV versionado del ensamble F3 (solo contiene las horas
oficiales 00,03,...,21; se reconstruye la rejilla desde los `id`).

Uso:
  python build_submission.py SALIDA W6 W12 [VARS]

  W6/W12: peso de los expertos de 6 h y 12 h (el resto es la base)
  VARS:   variables a las que aplicar expertos (por defecto RH,T,U,V)

Ejemplo (mejor público conocido):
  python build_submission.py final.csv 0.25 0.25 RH,T,U,V
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from train.utils.data import load_data, VARS, DATA_DIR

ROOT = Path(__file__).resolve().parents[3]
PREDS = ROOT / "train" / "artifacts" / "preds"
BASE_CSV = ROOT / "train" / "history" / "final_ensemble" / "submission_final_crossarch_multiseed.csv"

dest = Path(sys.argv[1])
w6 = float(sys.argv[2])
w12 = float(sys.argv[3])
target = [v.strip().upper() for v in (sys.argv[4] if len(sys.argv) > 4 else "RH,T,U,V").split(",") if v.strip()]

train, test = load_data()
samp = pd.read_csv(DATA_DIR / "sample_submission.csv")
pos = {k: i for i, k in enumerate(test.times)}
parts = samp["id"].str.split("_", expand=True)
ti = parts[0].map(pos).to_numpy(dtype=np.int64)
r = parts[1].to_numpy(dtype=np.int64)
c = parts[2].to_numpy(dtype=np.int64)

base = np.zeros((len(test.times), 70, 35, 4), dtype=np.float64)
inv = pd.read_csv(BASE_CSV)
for k, v in enumerate(VARS):
    base[ti, r, c, k] = inv[v].to_numpy(dtype=np.float64)

out = base.copy()
for v in target:
    k = VARS.index(v)
    val = (1.0 - w6 - w12) * base[..., k]
    for w, lag in ((w6, 6), (w12, 12)):
        if not w:
            continue
        files = [PREDS / f"testpred_{v.lower()}_l{lag}_s{s}.npy" for s in (0, 1, 2)]
        miss = [f.name for f in files if not f.is_file()]
        if miss:
            raise SystemExit(f"faltan predicciones: {miss}")
        p = np.mean([np.load(f).astype(np.float64) for f in files], axis=0)
        val = val + w * p[..., k]
    if v == "RH":
        val = np.clip(val, 0, 100)
    out[..., k] = val

sub = pd.DataFrame({"id": samp["id"]})
for k, v in enumerate(VARS):
    sub[v] = out[ti, r, c, k].round(3)
dest.parent.mkdir(parents=True, exist_ok=True)
sub.to_csv(dest, index=False)
print(f"{dest}: {len(sub)} filas, nulos={int(sub.isna().sum().sum())}, "
      f"pesos base={1 - w6 - w12:.2f} 6h={w6:.2f} 12h={w12:.2f}, vars={target}")
