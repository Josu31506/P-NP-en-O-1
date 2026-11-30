"""Orquestador: entrena un modelo en F1/F2/F3 y guarda el historial.

Uso:
    python -m train.run_train --model cnn
    python -m train.run_train --model cnn --set epochs=10 --set width=32
    python -m train.run_train --model climatology --note sanity
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from train.utils.data import VARS, load_data, make_folds
from train.utils.metrics import climatology, evaluate
from train.models import MODELS
from train.utils.common import (
    HISTORY_DIR, append_runs_csv, git_commit, json_dump, parse_set, resolve_config,
)

log = logging.getLogger("run_folds")
HOURS_3H = tuple(range(0, 24, 3))


def setup_logging(path) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)-5s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def make_run_dir(model: str) -> tuple[str, Path]:
    stamp = datetime.now()
    day = stamp.strftime("%Y-%m-%d")
    clock = stamp.strftime("%H.%M.%S")
    run_dir = HISTORY_DIR / model / day / clock
    n = 1
    while run_dir.exists():
        run_dir = HISTORY_DIR / model / day / f"{clock}-{n}"
        n += 1
    run_dir.mkdir(parents=True)
    return f"{day}/{run_dir.name}", run_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="cnn", choices=sorted(MODELS))
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override de configuración del modelo (repetible)")
    p.add_argument("--folds", default="F1,F2,F3", help="lista separada por comas")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--note", default="", help="etiqueta libre para el historial")
    args = p.parse_args()

    model_cls = MODELS[args.model]
    overrides = parse_set(args.set)
    cfg = resolve_config(model_cls, overrides)
    if "seed" in cfg and "seed" not in overrides:
        cfg["seed"] = args.seed
    fold_names = [x.strip() for x in args.folds.split(",") if x.strip()]

    train, _ = load_data()
    folds = make_folds(train, fold_names)

    run_rel, run_dir = make_run_dir(args.model)
    setup_logging(run_dir / "train.log")
    commit = git_commit()
    started = datetime.now()

    log.info("run=%s model=%s seed=%s", run_rel, args.model, cfg.get("seed"))
    log.info("config=%s", json.dumps(cfg, sort_keys=True))
    log.info("folds=%s git=%s", fold_names, commit)

    json_dump(
        {
            "model": args.model,
            "class": f"{model_cls.__module__}.{model_cls.__name__}",
            "config": cfg,
            "seed": cfg.get("seed"),
            "folds": fold_names,
            "note": args.note,
            "git_commit": commit,
            "started_at": started.isoformat(timespec="seconds"),
        },
        run_dir / "config.json",
    )

    results: dict[str, dict] = {}
    t_all = time.time()
    for name, split in folds:
        train_times = split.times[split.train_indices]
        eval_times = split.times[split.eval_indices]
        log.info(
            "%s train=%d val=%d train=%s..%s val=%s..%s",
            name, len(train_times), len(eval_times),
            train_times[0], train_times[-1], eval_times[0], eval_times[-1],
        )

        model = model_cls(**cfg)
        t0 = time.time()
        model.fit(split)
        fit_s = time.time() - t0

        t0 = time.time()
        pred = model.predict(split)
        pred_s = time.time() - t0

        true = split.Y[split.eval_indices]
        if pred.shape != true.shape:
            raise ValueError(f"{name}: predicción {pred.shape} != target {true.shape}")

        clim = climatology(split.Y[split.train_indices], train_times)
        m = evaluate(pred, true, eval_times, clim)
        m3 = evaluate(pred, true, eval_times, clim, hours=HOURS_3H)

        doc = {
            "fold": name,
            "train_range": [str(train_times[0]), str(train_times[-1])],
            "val_range": [str(eval_times[0]), str(eval_times[-1])],
            "n_train": int(len(train_times)),
            "n_val": int(len(eval_times)),
            "score": m["score"],
            "score_3h": m3["score"],
            "rmse": m["rmse"],
            "rmse_clim": m["rmse_clim"],
            "ratio": m["ratio"],
            "bias": m["bias"],
            "rmse_3h": m3["rmse"],
            "ratio_3h": m3["ratio"],
            "best_epoch": getattr(model, "best_epoch_", None),
            "best_internal_score": getattr(model, "best_internal_score_", None),
            "fit_time_s": round(fit_s, 2),
            "predict_time_s": round(pred_s, 2),
        }
        json_dump(doc, run_dir / name / "metrics.json")
        results[name] = doc
        log.info(
            "%s done score=%.4f score_3h=%.4f ratio=%s fit=%.1fs",
            name, doc["score"], doc["score_3h"],
            {k: round(v, 3) for k, v in doc["ratio"].items()}, fit_s,
        )

    scores = np.array([results[n]["score"] for n in results], dtype=float)
    summary = {
        "model": args.model,
        "run": run_rel,
        "n_folds": len(results),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_3h_mean": float(np.mean([results[n]["score_3h"] for n in results])),
        "folds": {
            n: {"score": results[n]["score"], "score_3h": results[n]["score_3h"], "ratio": results[n]["ratio"]}
            for n in results
        },
        "duration_s": round(time.time() - t_all, 1),
        "seed": cfg.get("seed"),
        "git_commit": commit,
        "note": args.note,
    }
    json_dump(summary, run_dir / "summary.json")

    row = {
        "timestamp": started.isoformat(timespec="seconds"),
        "model": args.model,
        "run": run_rel,
        "n_folds": len(results),
        "score_mean": summary["score_mean"],
        "score_std": summary["score_std"],
        "score_3h_mean": summary["score_3h_mean"],
        "duration_s": summary["duration_s"],
        "seed": cfg.get("seed"),
        "git_commit": commit,
        "note": args.note,
    }
    for n in ("F1", "F2", "F3"):
        if n in results:
            row[f"score_{n}"] = results[n]["score"]
    for v in VARS:
        row[f"rmse_{v}"] = float(np.mean([results[n]["rmse"][v] for n in results]))
        row[f"ratio_{v}"] = float(np.mean([results[n]["ratio"][v] for n in results]))
        row[f"bias_{v}"] = float(np.mean([results[n]["bias"][v] for n in results]))
    append_runs_csv(row)

    print(f"\nrun {run_rel} · {args.model}")
    for n in results:
        print(f"  {n}: score {results[n]['score']:.4f}  score_3h {results[n]['score_3h']:.4f}")
    print(f"score_mean = {summary['score_mean']:.4f} ± {summary['score_std']:.4f}")
    print(f"historial: {run_dir}")


if __name__ == "__main__":
    main()
