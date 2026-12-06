"""Entrena un proxy de cada componente base en un holdout cronológico y guarda
sus predicciones para elegir la mezcla por variable (experimento 1) y estimar
la corrección de sesgo (experimento 3).

Split: primeras 80 % de train -> entrenamiento; últimas 20 % -> holdout
(2024-06-05 13:00 a 2024-06-30 23:00, justo antes del test).

Salida (ignorada por git): train/artifacts/holdout/<componente>.npy,
Y.npy y times.npy.

Uso: python holdout_base.py [--models uv,rt,...]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from train.models import MODELS
from train.utils.data import Split, load_data

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "train" / "artifacts" / "holdout"
CUT = 0.80

RECIPE: dict[str, tuple[str, dict]] = {
    "spec": ("cnn_specialists", dict(width=64, epochs=18, val_frac=0.0)),
    "uv": ("cnn_uv_v2", dict(width=64, epochs=9, val_frac=0.0, v_loss_weight=1.25,
                             out_vars=("RH", "T", "U", "V"))),
    "rt": ("cnn_rt_anomaly", dict(width=64, epochs=9, val_frac=0.0,
                                  out_vars=("RH", "T"))),
    "convlstm": ("convlstm", dict(width=64, epochs=23, val_frac=0.0)),
    "unet": ("unet", dict(width=32, levels=3, epochs=25, val_frac=0.0)),
    "vae": ("vae_per_var", dict(width=32, latent=8, epochs=20, val_frac=0.0)),
    "convlstm12": ("convlstm", dict(width=64, epochs=23, val_frac=0.0,
                                   n_lags=12, official_metric=True)),
    "convlstm12n": ("convlstm", dict(width=64, epochs=23, val_frac=0.0,
                                    n_lags=12, official_metric=False)),
    "convlstm6n": ("convlstm", dict(width=64, epochs=23, val_frac=0.0,
                                   n_lags=6, official_metric=False)),
    "convlstm3o": ("convlstm", dict(width=64, epochs=23, val_frac=0.0,
                                   n_lags=3, official_metric=True)),
    "v_noter": ("cnn_uv_v2", dict(width=128, epochs=20, val_frac=0.0, seed=0,
                                  v_loss_weight=1.0, use_div_vort=True,
                                  use_advection=True, n_lags=12,
                                  out_vars=("V",), official_metric=True)),
    "v_ter": ("cnn_uv_v2", dict(width=128, epochs=20, val_frac=0.0, seed=0,
                                v_loss_weight=1.0, use_div_vort=True,
                                use_advection=True, n_lags=12,
                                out_vars=("V",), official_metric=True,
                                use_terrain=True)),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(RECIPE))
    args = ap.parse_args()
    names = [m.strip() for m in args.models.split(",") if m.strip()]

    train, _ = load_data()
    n = len(train.times)
    n_tr = int(round(n * CUT))
    tr = Split(X=train.X[:n_tr], Y=train.Y[:n_tr], times=train.times[:n_tr],
               static=train.static)
    va = Split(X=train.X[n_tr:], Y=train.Y[n_tr:], times=train.times[n_tr:],
               static=train.static)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "Y.npy", va.Y.astype(np.float32))
    np.save(OUT / "times.npy", va.times)
    print(f"train={len(tr.times)} ({tr.times[0]}..{tr.times[-1]})  "
          f"holdout={len(va.times)} ({va.times[0]}..{va.times[-1]})", flush=True)

    for name in names:
        dest = OUT / f"{name}.npy"
        if dest.is_file():
            print(f"[skip] {name}", flush=True)
            continue
        cls_name, kwargs = RECIPE[name]
        t0 = time.time()
        m = MODELS[cls_name](**{"seed": 0, **kwargs})
        m.fit(tr)
        p = m.predict(va)
        np.save(dest, p.astype(np.float32))
        y = va.Y
        rmses = [float(np.sqrt(np.mean((p[..., k] - y[..., k]) ** 2))) for k in range(4)]
        print(f"[ok] {name} ({time.time()-t0:.1f} min) RMSE RH/T/U/V = "
              f"{rmses[0]:.3f} / {rmses[1]:.3f} / {rmses[2]:.3f} / {rmses[3]:.3f}",
              flush=True)
    print("HOLDOUT_DONE", flush=True)


if __name__ == "__main__":
    main()
