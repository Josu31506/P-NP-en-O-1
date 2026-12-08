"""Reentrena la base del ensamble F3 con sus 3 seeds y guarda los pesos.

Receta documentada en `train/experiments/final_ensemble/RESULTADOS.md`
(base `E` del ensamble `final_crossarch_multiseed`, público 0.47892):

| componente   | configuración                                             |
|--------------|-----------------------------------------------------------|
| spec_e18     | cnn_specialists(width=64, epochs=18, val_frac=0.0)        |
| uv_v2        | cnn_uv_v2(width=64, epochs=9, val_frac=0.0, v_loss_weight=1.25) |
| rt_anomaly   | cnn_rt_anomaly(width=64, epochs=9, val_frac=0.0, out_vars=RH,T) |
| convlstm     | convlstm(width=64, epochs=23, val_frac=0.0)               |
| unet         | unet(width=32, levels=3, epochs=25, val_frac=0.0)         |
| vae_per_var  | vae_per_var(width=32, latent=8, epochs=20, val_frac=0.0)  |

Salidas (ignoradas por git):
  - pesos:      models/base/<componente>/seed<k>.pt
  - predicciones de test: train/artifacts/preds/base_<componente>_s<k>.npy

Rutas de salida:
  F15_BASE_OUT / PRED_OUT pueden apuntar a un directorio temporal para evitar
  guardar checkpoints y predicciones dentro de /kaggle/working.

Uso:
  python train_base_multiseed.py [--models spec,uv,rt,convlstm,unet,vae]
                                 [--seeds 0,1,2] [--force]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from train.models import MODELS
from train.utils.data import load_data

ROOT = Path(__file__).resolve().parents[3]
BASE_OUT = Path(os.environ.get("F15_BASE_OUT", ROOT / "models" / "base"))
PRED_OUT = Path(os.environ.get("PRED_OUT", ROOT / "train" / "artifacts" / "preds"))

# componente -> (clave en MODELS, kwargs de la receta F3)
RECIPE: dict[str, tuple[str, dict]] = {
    "spec": ("cnn_specialists", dict(width=64, epochs=18, val_frac=0.0)),
    "uv": ("cnn_uv_v2", dict(width=64, epochs=9, val_frac=0.0, v_loss_weight=1.25,
                             out_vars=("RH", "T", "U", "V"))),
    "rt": ("cnn_rt_anomaly", dict(width=64, epochs=9, val_frac=0.0,
                                  out_vars=("RH", "T"))),
    "convlstm": ("convlstm", dict(width=64, epochs=23, val_frac=0.0)),
    "unet": ("unet", dict(width=32, levels=3, epochs=25, val_frac=0.0)),
    "vae": ("vae_per_var", dict(width=32, latent=8, epochs=20, val_frac=0.0)),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(RECIPE),
                    help="componentes separados por coma (default: todos)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--force", action="store_true", help="reentrena aunque exista el .pt")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    unknown = set(models) - set(RECIPE)
    if unknown:
        raise SystemExit(f"componentes desconocidos: {sorted(unknown)}")

    train, test = load_data()
    print(f"train={train.X.shape} test={test.X.shape}", flush=True)

    for name in models:
        cls_name, kwargs = RECIPE[name]
        for seed in seeds:
            ckpt = BASE_OUT / name / f"seed{seed}.pt"
            pred_path = PRED_OUT / f"base_{name}_s{seed}.npy"
            if ckpt.is_file() and pred_path.is_file() and not args.force:
                print(f"[skip] {name} seed {seed} ya existe", flush=True)
                continue
            t0 = time.time()
            model = MODELS[cls_name](seed=seed, **kwargs)
            model.fit(train)
            p = model.predict(test)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            PRED_OUT.mkdir(parents=True, exist_ok=True)
            model.save(ckpt)
            np.save(pred_path, p.astype(np.float32))
            dt = time.time() - t0
            print(
                f"[ok] {name} seed {seed} ({dt / 60:.1f} min) "
                f"pesos={ckpt.relative_to(ROOT) if ckpt.is_relative_to(ROOT) else Path('temporary') / ckpt.relative_to(BASE_OUT)} pred={pred_path.name}",
                flush=True,
            )

    print("BASE_DONE", flush=True)


if __name__ == "__main__":
    main()
