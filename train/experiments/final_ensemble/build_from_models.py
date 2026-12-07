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
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train.models import MODELS
from train.utils.data import DATA_DIR, VARS, load_data

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "models" / "base"
EXPERTS = ROOT / "models" / "experts"
CHECKPOINTS_USED: set[Path] = set()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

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
    "convlstm12": "convlstm",
    "convlstm3o": "convlstm",
}


EXPECTED_SEEDS = (0, 1, 2)


def _seed_paths(directory: Path, suffix: str, label: str) -> list[Path]:
    """Require the complete seed set used by the published recipes."""
    paths = sorted(directory.glob(f"seed*.{suffix}"))
    found = []
    for path in paths:
        try:
            found.append(int(path.stem.removeprefix("seed")))
        except ValueError:
            raise SystemExit(f"nombre de checkpoint inválido para {label}: {path.name}")
    if tuple(found) != EXPECTED_SEEDS:
        raise SystemExit(
            f"{label}: se requieren exactamente las seeds {EXPECTED_SEEDS}; "
            f"en {directory} se encontraron {tuple(found)}"
        )
    return paths


def _save_prediction(path: Path, prediction: np.ndarray, split) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        prediction=np.asarray(prediction),
        times=np.asarray(split.times, dtype=str),
        variables=np.asarray(VARS, dtype=str),
    )


def load_component(name: str, split, prediction_dir: Path | None = None):
    """Average exactly seeds 0–2 and optionally preserve each raw prediction."""
    paths = _seed_paths(BASE / name, "pt", f"base/{name}")
    preds = []
    for seed, p in enumerate(paths):
        CHECKPOINTS_USED.add(p)
        m = MODELS[COMPONENTS[name]].load(p)
        raw_prediction = m.predict(split)
        pred = raw_prediction.astype(np.float64)
        preds.append(pred)
        if prediction_dir is not None:
            _save_prediction(prediction_dir / "base" / name / f"seed{seed}.npz", raw_prediction, split)
    mean = np.mean(preds, axis=0)
    if prediction_dir is not None:
        _save_prediction(prediction_dir / "base" / name / "architecture_mean.npz", mean, split)
    return mean, len(paths)


def load_expert(var: str, lag: int, split, prediction_dir: Path | None = None):
    matches = sorted((EXPERTS / var.lower()).glob(f"l{lag}_*"))
    if len(matches) != 1:
        raise SystemExit(f"{var} l{lag}: se esperaba un directorio de experto, se hallaron {len(matches)}")
    directory = matches[0]
    paths = _seed_paths(directory, "pt", f"experts/{var.lower()}/{directory.name}")
    preds = []
    for seed, path in enumerate(paths):
        CHECKPOINTS_USED.add(path)
        raw_prediction = MODELS["cnn_uv_v2"].load(path).predict(split)
        pred = raw_prediction.astype(np.float64)
        preds.append(pred)
        if prediction_dir is not None:
            _save_prediction(
                prediction_dir / "experts" / var.lower() / directory.name / f"seed{seed}.npz",
                raw_prediction,
                split,
            )
    mean = np.mean(preds, axis=0)
    if prediction_dir is not None:
        _save_prediction(
            prediction_dir / "experts" / var.lower() / directory.name / "architecture_mean.npz",
            mean,
            split,
        )
    return mean


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="f12")
    ap.add_argument("--base", choices=["full", *COMPONENTS], default="full",
                    help="'full' = ensamble F3 (6 arquitecturas); otro valor = un solo componente")
    ap.add_argument("--base-weights", default=None,
                    help="JSON {var: {componente: peso}} para mezclar la base por variable "
                         "(anula la receta F3; requiere --base full)")
    ap.add_argument("--w6", type=float, default=None, help="peso uniforme (anula la receta)")
    ap.add_argument("--w12", type=float, default=None)
    ap.add_argument("--w24", type=float, default=None)
    ap.add_argument("--no-experts", action="store_true")
    ap.add_argument("--bias", default=None, help=".npz con bias_cell / bias_cell_hour")
    ap.add_argument("--bias-alpha", type=float, default=0.0,
                    help="factor de la corrección de sesgo (0 = sin corrección)")
    ap.add_argument("--bias-mode", choices=["cell", "cellhour"], default="cellhour")
    ap.add_argument("--shrink", default="1,1,1,1",
                    help="factores k por variable (RH,T,U,V) sobre las anomalías; "
                         "k<1 encoge (atenúa ruido), k>1 expande")
    ap.add_argument("--predictions-dir", default=None,
                    help="guarda predicciones individuales y promedios sin redondear")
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
    if len(np.unique(test.times)) != len(test.times) or not np.all(test.times[:-1] <= test.times[1:]):
        raise SystemExit("timestamps de test duplicados o fuera de orden")
    if test.X.shape[1:] != (17, 13, 4) or not np.isfinite(test.X).all():
        raise SystemExit(f"X de test inválido: shape={test.X.shape}, finito={np.isfinite(test.X).all()}")

    prediction_dir = Path(args.predictions_dir) if args.predictions_dir else None
    dataset_hashes = {}
    for filename in ("static.npz", "train.npz", "test.npz", "sample_submission.csv"):
        path = DATA_DIR / filename
        if not path.is_file():
            raise SystemExit(f"falta archivo oficial {path}")
        dataset_hashes[filename] = _sha256(path)

    model_manifest_path = ROOT / "models" / "manifest.json"
    model_manifest_doc = json.loads(model_manifest_path.read_text(encoding="utf-8"))

    bw = None
    if args.base_weights:
        import json

        bw = json.loads(Path(args.base_weights).read_text())

    comp = {}
    if args.base == "full" and bw is not None:
        needed = sorted({c for w in bw.values() for c in w if w[c] > 0})
        names = [c for c in COMPONENTS if c in needed]
    elif args.base == "full":
        names = list(COMPONENTS)
    else:
        names = [args.base]
    for name in names:
        comp[name], n = load_component(name, test, prediction_dir)
        print(f"  base/{name}: {n} seeds", flush=True)

    if args.base != "full":
        base = comp[args.base].copy()
        base[..., 0] = np.clip(base[..., 0], 0, 100)
        print(f"  base = {args.base} (un solo componente)", flush=True)
    elif bw is not None:
        base = np.zeros_like(comp[names[0]])
        for k, var in enumerate(VARS):
            w = {n: float(x) for n, x in bw[var].items()}
            wsum = float(sum(w.values()))
            if wsum <= 0:
                raise SystemExit(f"{var}: pesos de base vacíos")
            w = {n: x / wsum for n, x in w.items()}
            for name, wv in w.items():
                if wv > 0:
                    base[..., k] += wv * comp[name][..., k]
            if var == "RH":
                base[..., k] = np.clip(base[..., k], 0, 100)
            print(f"  base {var}: {w}", flush=True)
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
            p = load_expert(var, lag, test, prediction_dir)
            val = val + w[lag] * p[..., k]
            used.append(f"l{lag}={w[lag]}")
        if var == "RH":
            val = np.clip(val, 0, 100)
        out[..., k] = val
        print(f"  {var}: base={1 - wsum:.2f} {' '.join(used)}", flush=True)

    # escalado de anomalías respecto a la climatología del train
    ks = [float(x) for x in args.shrink.split(",")]
    if len(ks) != 4:
        raise SystemExit("--shrink necesita 4 valores: RH,T,U,V")
    if any(k != 1.0 for k in ks):
        from train.utils.data import climatology

        clim = climatology(train.Y, train.times).astype(np.float64)
        hh = np.array([int(str(t)[-2:]) for t in test.times])
        for k in range(4):
            if ks[k] != 1.0:
                out[..., k] = clim[hh][..., k] + ks[k] * (out[..., k] - clim[hh][..., k])
        out[..., 0] = np.clip(out[..., 0], 0, 100)
        print(f"  shrink={ks}", flush=True)

    # corrección de sesgo sistemático (celda y hora UTC)
    if args.bias and args.bias_alpha != 0.0:
        bz = np.load(args.bias)
        key = "bias_cell_hour" if args.bias_mode == "cellhour" else "bias_cell"
        bias = bz[key].astype(np.float64)
        if args.bias_mode == "cellhour":
            hours = np.array([int(str(t)[-2:]) for t in test.times])
            out = out - args.bias_alpha * bias[hours]
        else:
            out = out - args.bias_alpha * bias[None]
        out[..., 0] = np.clip(out[..., 0], 0, 100)
        print(f"  bias {args.bias_mode} alpha={args.bias_alpha}", flush=True)

    # rejilla -> CSV
    samp = pd.read_csv(DATA_DIR / "sample_submission.csv")
    if samp.columns.tolist() != ["id", *VARS] or len(samp) != 646800 or samp["id"].duplicated().any():
        raise SystemExit(f"sample_submission inválida: shape={samp.shape}, columns={samp.columns.tolist()}")
    pos = {t: i for i, t in enumerate(test.times)}
    parts = samp["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).to_numpy(dtype=np.int64)
    r = parts[1].to_numpy(dtype=np.int64)
    c = parts[2].to_numpy(dtype=np.int64)
    sub = pd.DataFrame({"id": samp["id"]})
    for k, var in enumerate(VARS):
        sub[var] = out[ti, r, c, k].round(3)
    if not np.isfinite(out).all():
        raise SystemExit("predicciones finales con NaN o infinitos")
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(dest, index=False)
    print(f"{dest}: {len(sub)} filas, nulos={int(sub.isna().sum().sum())}", flush=True)

    if prediction_dir is not None:
        _save_prediction(prediction_dir / "base_f15.npz", base, test)
        _save_prediction(prediction_dir / "final_f15.npz", out, test)
        component_specs = model_manifest_doc.get("pipeline", {}).get("base", {}).get("components", {})
        config = {
            "recipe": args.recipe,
            "base_weights": bw,
            "expert_weights": weights,
            "base_component_specs": {name: component_specs[name] for name in names},
            "experts": model_manifest_doc.get("pipeline", {}).get("experts", {}),
            "variables": list(VARS),
            "seeds": list(EXPECTED_SEEDS),
            "prediction_shape": list(out.shape),
        }
        config_bytes = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest = {
            "schema_version": 1,
            "kind": "private_prediction_artifacts",
            "configuration": config,
            "configuration_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "generator": {"module": "train.experiments.final_ensemble.build_from_models", "algorithm_version": "strict_seed_raw_predictions_v1"},
            "components": {name: {"model": COMPONENTS[name], "seeds": EXPECTED_SEEDS} for name in names},
            "expert_seed_policy": list(EXPECTED_SEEDS),
            "variables": list(VARS),
            "prediction_shape": list(out.shape),
            "coordinate_audit": {
                "gfs_grid_shape": list(test.X.shape[1:3]),
                "wrf_grid_shape": list(train.static.dem.shape),
                "gfs_latitude_descending": bool(test.static.gfs_lats[0] > test.static.gfs_lats[-1]),
                "gfs_longitude_ascending": bool(test.static.gfs_lons[0] < test.static.gfs_lons[-1]),
                "wrf_points_outside_gfs_domain": int(np.count_nonzero(
                    (test.static.wrf_lats < np.min(test.static.gfs_lats))
                    | (test.static.wrf_lats > np.max(test.static.gfs_lats))
                    | (test.static.wrf_lons < np.min(test.static.gfs_lons))
                    | (test.static.wrf_lons > np.max(test.static.gfs_lons))
                )),
                "wrf_to_gfs_extrapolation": "none",
            },
            "timestamps": test.times.tolist(),
            "dataset_sha256": dataset_hashes,
            "model_manifest_sha256": _sha256(model_manifest_path),
            "checkpoint_sha256": {
                p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                for p in sorted(CHECKPOINTS_USED)
            },
            "prediction_artifacts": {
                p.relative_to(prediction_dir).as_posix(): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                for p in sorted(prediction_dir.rglob("*.npz"))
            },
            "submission_csv": {
                "path": dest.relative_to(ROOT).as_posix() if dest.is_relative_to(ROOT) else str(dest),
                "bytes": dest.stat().st_size,
                "sha256": _sha256(dest),
                "rows": len(sub),
                "columns": sub.columns.tolist(),
            },
            "rounding": {"raw_npz": "unrounded float32 casts of full precision predictions", "submission_csv": 3},
        }
        prediction_dir.mkdir(parents=True, exist_ok=True)
        (prediction_dir / "manifest_private.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"raw predictions -> {prediction_dir}", flush=True)


if __name__ == "__main__":
    main()
