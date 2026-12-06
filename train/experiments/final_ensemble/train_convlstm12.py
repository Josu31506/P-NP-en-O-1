"""Entrena el ConvLSTM de contexto largo (12 h) con pérdida oficial y guarda 3
seeds en models/base/convlstm12/.

Experimento 2: añadir un experto recurrente con 12 h de contexto para el viento
(U y V), distinto a los lags apilados de cnn_uv_v2.

Uso:
  python train_convlstm12.py [--lags 12] [--epochs 23] [--width 64] [--seeds 3]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from train.models import MODELS
from train.utils.data import load_data

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "models" / "base" / "convlstm12"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lags", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=23)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "models" / "base" / "convlstm12"))
    args = ap.parse_args()

    train, _ = load_data()
    print(f"train={train.X.shape} lags={args.lags} w={args.width} ep={args.epochs} "
          f"official={args.official}", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for seed in range(args.seeds):
        dest = out / f"seed{seed}.pt"
        if dest.is_file():
            print(f"[skip] {dest}", flush=True)
            continue
        t0 = time.time()
        m = MODELS["convlstm"](
            width=args.width, epochs=args.epochs, batch_size=32, lr=2e-3,
            weight_decay=1e-4, val_frac=0.0, seed=seed,
            n_lags=args.lags, official_metric=args.official,
        )
        m.fit(train)
        m.save(dest)
        print(f"[ok] seed {seed} ({(time.time()-t0)/60:.1f} min) -> {dest}", flush=True)
    print("CONVLSTM12_DONE", flush=True)


if __name__ == "__main__":
    main()
