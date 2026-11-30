"""Entrena el modelo elegido con todo el train y genera train/submission.csv.

Uso:
    python -m train.run_test --model cnn
    python -m train.run_test --model cnn --run 2026-11-29/14.08.05
    python -m train.run_test --model cnn --set epochs=20 --no-publish
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from train.utils.data import DATA_DIR, VARS, load_data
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

    best_epochs = []
    for path in sorted(run_dir.glob("F*/metrics.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("best_epoch"):
            best_epochs.append(int(d["best_epoch"]))
    if "epochs" in cfg and best_epochs and "epochs" not in overrides:
        cfg["epochs"] = int(np.median(best_epochs))
    if "val_frac" in cfg and "val_frac" not in overrides:
        cfg["val_frac"] = 0.0

    log.info("run base: %s", run_rel)
    log.info("modelo: %s · config: %s", args.model, json.dumps(cfg, sort_keys=True))
    if best_epochs:
        log.info("epochs tomados de los folds: %s -> %s", best_epochs, cfg.get("epochs"))

    train, test = load_data()
    log.info("entrenando con todo train (%d horas) ...", len(train))
    model = model_cls(**cfg)
    t0 = time.time()
    model.fit(train)
    fit_s = time.time() - t0
    log.info("fit listo en %.1fs; prediciendo test (%d horas) ...", fit_s, len(test))
    pred = model.predict(test)
    if pred.shape != (len(test), 70, 35, 4):
        raise SystemExit(f"predicción con forma inesperada: {pred.shape}")

    out = Path(args.out)
    sub = build_submission(pred, test.times, out)
    log.info("submission: %s (%d filas)", out, len(sub))

    weights = HISTORY_DIR / args.model / "weights.pt"
    existed = weights.exists()
    model.save(weights)
    json_dump(
        {
            "model": args.model,
            "based_on_run": run_rel,
            "config": cfg,
            "seed": cfg.get("seed"),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "fit_time_s": round(fit_s, 1),
            "submission": str(out.resolve()),
            "submission_rows": int(len(sub)),
            "public_score": None,
        },
        weights.with_suffix(".json"),
    )
    log.info("pesos %s: %s", "actualizados" if existed else "creados", weights)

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
