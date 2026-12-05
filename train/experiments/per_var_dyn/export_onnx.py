"""Exporta a ONNX los expertos guardados en models/experts/.

El ONNX contiene solo la red (x normalizada + features temporales -> anomalía).
El preprocesamiento (lags, divergencia, vorticidad, advección, normalización y
climatología) queda documentado y se reproduce en `inference.py` / la app.

Uso:
  python export_onnx.py [PATRON]
  PATRON por defecto: "l12_*"
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import torch

from train.models import MODELS

ROOT = Path(__file__).resolve().parents[3]
EXPERTS = ROOT / "models" / "experts"
pattern = sys.argv[1] if len(sys.argv) > 1 else "l12_*"


def export(ckpt: Path) -> Path:
    m = MODELS["cnn_uv_v2"].load(ckpt)
    m.net_.eval()
    x = torch.zeros(1, m._in_channels(), 17, 13)
    tf = torch.zeros(1, 2)
    dest = ckpt.with_suffix(".onnx")
    torch.onnx.export(
        m.net_,
        (x, tf),
        dest,
        input_names=["x_norm", "time_feat"],
        output_names=["anomaly"],
        dynamic_axes={"x_norm": {0: "batch"}, "time_feat": {0: "batch"},
                      "anomaly": {0: "batch"}},
        opset_version=17,
    )
    # El exportador dynamo escribe los pesos en un .onnx.data aparte; lo
    # consolidamos en un único .onnx autocontenido (más simple para web/JS).
    model = onnx.load(str(dest), load_external_data=True)
    onnx.save_model(model, str(dest), save_as_external_data=False)
    data = dest.with_suffix(".onnx.data")
    if data.exists():
        data.unlink()

    # estadísticas necesarias para reconstruir la predicción
    np.savez(
        dest.with_suffix(".stats.npz"),
        mu_x=m.mu_x_, sd_x=m.sd_x_, clim=m.clim_, clim_full=m.clim_full_,
        gfs_clim=m.gfs_clim_, anom_sd=m.anom_sd_,
    )
    return dest


total = 0
for var_dir in sorted(EXPERTS.glob("*")):
    if not var_dir.is_dir():
        continue
    for ckpt in sorted(var_dir.glob(f"{pattern}/seed*.pt")):
        dest = export(ckpt)
        total += 1
        print(f"{ckpt.relative_to(ROOT)} -> {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
print(f"exportados: {total}")
