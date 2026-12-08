"""Entrena el modelo elegido con todo el train y genera train/submission.csv.

Uso:
    python -m train.run_test --model cnn
    python -m train.run_test --model cnn --run 2026-11-29/14.08.05
    python -m train.run_test --model cnn --set epochs=20 --no-publish
    python -m train.run_test --model cnn --force-retrain
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from train.utils.data import DATA_DIR, VARS, Split, load_data
from train.models import MODELS
from train.utils.common import (
    HISTORY_DIR, ROOT, SUBMISSION_CSV, best_run, json_dump, parse_set, resolve_config,
)

log = logging.getLogger("make_submission")


def resolve_run_dir(model: str, run: str | None) -> tuple[str, Path]:
    if run:
        run_dir = HISTORY_DIR / model / run
        if not (run_dir / "config.json").exists():
            raise SystemExit(f"no existe la corrida {run_dir}")
        log.info("corrida indicada explícitamente: %s", run)
        return run, run_dir
    row = best_run(model)
    if row is None:
        raise SystemExit(
            f"no hay corridas completas de {model} en {HISTORY_DIR / 'runs.csv'}; "
            f"corre train.run_train o pasa --run"
        )
    log.info(
        "mejor corrida elegida entre las de %s en runs.csv: %s (score_mean=%s)",
        model, row["run"], row.get("score_mean"),
    )
    return row["run"], HISTORY_DIR / model / row["run"]


def _update_array_hash(digest, name: str, values: np.ndarray) -> None:
    array = np.ascontiguousarray(values)
    digest.update(name.encode("utf-8"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(array.tobytes(order="C"))


def training_data_fingerprint(train: Split) -> str:
    if train.Y is None:
        raise ValueError("el fingerprint de entrenamiento requiere targets")
    digest = hashlib.sha256()
    for name in ("X", "Y", "times"):
        _update_array_hash(digest, name, getattr(train, name))
    for name in ("dem", "gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"):
        _update_array_hash(digest, f"static.{name}", getattr(train.static, name))
    digest.update(json.dumps(train.static.vars).encode("utf-8"))
    return digest.hexdigest()


def training_code_fingerprint() -> str:
    source_files = [ROOT / "train" / "run_test.py", ROOT / "train" / "run_train.py"]
    for directory in (ROOT / "train" / "models", ROOT / "train" / "utils"):
        source_files.extend(
            path for path in directory.glob("*.py") if not path.name.startswith("test_")
        )

    digest = hashlib.sha256()
    for path in sorted(set(source_files)):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def build_cache_signature(
    model_name: str,
    run_rel: str,
    config: dict,
    fit_budget: dict,
    train: Split,
) -> dict:
    normalized_config = json.loads(json.dumps(config, sort_keys=True, default=str))
    normalized_budget = json.loads(json.dumps(fit_budget, sort_keys=True, default=str))
    return {
        "model": model_name,
        "based_on_run": run_rel,
        "config": normalized_config,
        "fit_budget": normalized_budget,
        "training_data_sha256": training_data_fingerprint(train),
        "training_code_sha256": training_code_fingerprint(),
    }


def load_cached_model(
    model_cls, weights: Path, cache_signature: dict
) -> tuple[object | None, dict | None]:
    metadata_path = weights.with_suffix(".json")
    if not weights.is_file() or not metadata_path.is_file():
        return None, None

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("cache_signature") != cache_signature:
        log.info(
            "el checkpoint existente no coincide con esta corrida/configuración; se reentrena"
        )
        return None, metadata

    model = model_cls.load(weights)
    log.info("reutilizando modelo final guardado en %s", weights)
    return model, metadata


def resolve_fit_budget(
    run_dir: Path,
    cfg: dict,
    n_train: int,
    overrides: dict,
    model_cls,
) -> tuple[dict, dict]:
    """Traduce el presupuesto validado en los folds al fit final.

    La referencia es la mediana de `best_epoch` (validada el 2026-12-01:
    especialista U/V con 18 épocas -> 0.45839 vs 8-9 épocas -> 0.43835).
    `best_updates` queda como fallback para corridas sin época registrada.
    `--set epochs=...` sigue ganando si el usuario lo da explícitamente.
    """
    steps = max(1, int(np.ceil(n_train / max(1, int(cfg.get("batch_size", 32))))))
    info = {"steps_per_epoch": steps, "source": None}
    if "epochs" in overrides:
        info["source"] = "override"
        info["final_epochs"] = int(cfg["epochs"])
        return {}, info

    paths = [run_dir / f / "metrics.json" for f in ("F1", "F2", "F3")]
    paths = [p for p in paths if p.exists()]
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]

    # 1) Mediana de la época ganadora en los folds: referencia actual.
    epochs = [int(d["best_epoch"]) for d in docs if d.get("best_epoch") is not None]
    if epochs:
        final = max(1, int(round(float(np.median(epochs)))))
        info["source"] = "best_epoch"
        info["final_epochs"] = final
        per_var_epochs = {v: [] for v in VARS}
        for d in docs:
            be = d.get("best_epochs")
            if isinstance(be, dict):
                for v, e in be.items():
                    if v in per_var_epochs and e is not None:
                        per_var_epochs[v].append(int(e))
        accepts_per_var = "epochs_per_var" in inspect.signature(model_cls.__init__).parameters
        if accepts_per_var and any(per_var_epochs.values()):
            epochs_by_var = {
                v: max(1, int(round(float(np.median(vals)))))
                for v, vals in per_var_epochs.items() if vals
            }
            info["epochs_per_var"] = epochs_by_var
            return {"epochs_per_var": epochs_by_var, "epochs": final}, info
        return {"epochs": final}, info

    # 2) Fallback: mediana de actualizaciones (protocolo anterior).
    updates = [d.get("best_updates") for d in docs if d.get("best_updates") is not None]
    info["best_updates"] = updates
    per_var = {v: [int(u[v]) for u in updates if isinstance(u, dict) and v in u] for v in VARS}
    if any(per_var.values()):
        epochs_by_var = {
            v: max(1, int(round(float(np.median(vals)) / steps)))
            for v, vals in per_var.items() if vals
        }
        accepts_per_var = "epochs_per_var" in inspect.signature(model_cls.__init__).parameters
        info["epochs_per_var"] = epochs_by_var
        if accepts_per_var:
            info["source"] = "best_updates por variable"
            info["final_epochs"] = int(round(float(np.median(list(epochs_by_var.values())))))
            return {
                "epochs_per_var": epochs_by_var,
                "epochs": info["final_epochs"],
            }, info
        updates = [float(np.median(list(epochs_by_var.values()))) * steps]

    if updates:
        total = float(np.median([float(u) for u in updates]))
        fixed = int(cfg.get("vae_epochs", 0)) * steps  # VAECNN: etapa 1 + etapa 2
        total = max(1.0, total - fixed)
        final = max(1, int(round(total / steps)))
        info["source"] = "best_updates"
        info["final_epochs"] = final
        return {"epochs": final}, info

    fallback = int(cfg.get("epochs", 25))
    info["source"] = "config.epochs"
    info["final_epochs"] = fallback
    return {"epochs": fallback}, info


def finalist_report(run_dir: Path) -> dict:
    """Contracción hacia climatología y F4 separados del promedio de 3 folds."""
    report = {}
    for fold in ("F1", "F2", "F3", "F4"):
        path = run_dir / fold / "metrics.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        sweep = d.get("alpha_scores") or {}
        report[fold] = {
            "score": d.get("score"),
            "score_3h": d.get("score_3h"),
            "best_epoch": d.get("best_epoch"),
            "best_updates": d.get("best_updates"),
            "best_alpha_3h": d.get("best_alpha_3h"),
            "alpha_3h": {a: s["score_3h"] for a, s in sweep.items()},
        }
        log.info(
            "%s · score_3h=%s · alpha*=%s · 3h=%s",
            fold,
            round(float(d.get("score_3h", float("nan"))), 4),
            d.get("best_alpha_3h"),
            {a: round(s["score_3h"], 4) for a, s in sweep.items()},
        )
    if "F4" in report:
        log.warning("F4 es diagnóstico (solapa con F3); no entra en score_mean ni en best_run")
    return report


def build_submission(pred: np.ndarray, test_times: np.ndarray, out: Path) -> pd.DataFrame:
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    pos = {k: i for i, k in enumerate(test_times)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos)
    if ti.isna().any():
        missing = parts.loc[ti.isna(), 0].unique()[:5]
        raise SystemExit(f"hay horas del sample que no están en test: {list(missing)}")
    ti = ti.to_numpy(dtype=np.int64)
    r = parts[1].to_numpy(dtype=np.int64)
    c = parts[2].to_numpy(dtype=np.int64)
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = pred[ti, r, c, k].round(3)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    return sub


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="cnn", choices=sorted(MODELS))
    p.add_argument("--run", default=None, help="corrida base, p. ej. 2026-11-29/14.08.05")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--out", default=str(SUBMISSION_CSV))
    p.add_argument("--no-publish", action="store_true", help="no copiar los pesos a models/modelo.pt")
    p.add_argument(
        "--force-retrain",
        action="store_true",
        help="ignora un checkpoint local compatible y vuelve a entrenar",
    )
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")

    model_cls = MODELS[args.model]
    run_rel, run_dir = resolve_run_dir(args.model, args.run)
    doc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = dict(doc.get("config", {}))
    overrides = parse_set(args.set)
    cfg.update(overrides)
    cfg = resolve_config(model_cls, cfg)

    train, test = load_data()
    budget, budget_info = resolve_fit_budget(run_dir, cfg, len(train), overrides, model_cls)
    cfg.update(budget)
    if "val_frac" in cfg and "val_frac" not in overrides:
        cfg["val_frac"] = 0.0

    log.info("run base: %s", run_rel)
    log.info("modelo: %s · config: %s", args.model, json.dumps(cfg, sort_keys=True))
    log.info(
        "presupuesto de entrenamiento: %s -> %s época(s), %s paso(s)/época",
        budget_info["source"], budget_info.get("final_epochs"), budget_info["steps_per_epoch"],
    )
    if "epochs_per_var" in budget:
        log.info("épocas por variable: %s", budget["epochs_per_var"])

    report = finalist_report(run_dir)
    weights = HISTORY_DIR / args.model / "weights.pt"
    cache_signature = build_cache_signature(
        args.model, run_rel, cfg, budget_info, train
    )
    cached_metadata = None
    model = None
    if args.force_retrain:
        log.info("reentrenamiento forzado; se ignora cualquier checkpoint existente")
    else:
        model, cached_metadata = load_cached_model(model_cls, weights, cache_signature)

    if model is None:
        log.info("entrenando con todo train (%d horas) ...", len(train))
        model = model_cls(**cfg)
        t0 = time.time()
        model.fit(train)
        fit_s = time.time() - t0
        model.save(weights)
        cached_metadata = {
            "model": args.model,
            "based_on_run": run_rel,
            "config": cfg,
            "seed": cfg.get("seed"),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "fit_time_s": round(fit_s, 1),
            "fit_budget": budget_info,
            "finalist_report": report,
            "public_score": None,
            "cache_signature": cache_signature,
        }
        json_dump(cached_metadata, weights.with_suffix(".json"))
        log.info("fit listo en %.1fs; checkpoint guardado en %s", fit_s, weights)
    else:
        log.info("se omite el fit; prediciendo test (%d horas) ...", len(test))

    pred = model.predict(test)
    if pred.shape != (len(test), 70, 35, 4):
        raise SystemExit(f"predicción con forma inesperada: {pred.shape}")

    out = Path(args.out)
    sub = build_submission(pred, test.times, out)
    log.info("submission: %s (%d filas)", out, len(sub))

    cached_metadata["submission"] = str(out.resolve())
    cached_metadata["submission_rows"] = int(len(sub))
    cached_metadata["public_score"] = None
    json_dump(cached_metadata, weights.with_suffix(".json"))

    if not args.no_publish:
        dest = ROOT / "models" / "modelo.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(weights, dest)
        log.info("pesos publicados en %s", dest)

    public = HISTORY_DIR / args.model / "public_scores.csv"
    if not public.exists():
        public.write_text("fecha,run,archivo,public_score,notas\n", encoding="utf-8")
        log.info("creado %s (anota ahí el score público de Kaggle)", public)


if __name__ == "__main__":
    main()
