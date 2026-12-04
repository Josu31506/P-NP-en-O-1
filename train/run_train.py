"""Orquestador: entrena un modelo en F1/F2/F3 y guarda el historial.

Uso:
    python -m train.run_train --model cnn
    python -m train.run_train --model cnn --set epochs=10 --set width=32
    python -m train.run_train --model climatology --note sanity
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from train.utils.data import VARS, hour_of_day, load_data, make_folds
from train.utils.metrics import (
    PooledEvaluator,
    alpha_sweep,
    climatology,
    evaluate,
    evaluate_official,
)
from train.models import MODELS
from train.utils.common import (
    HISTORY_DIR, append_runs_csv, git_commit, json_dump, parse_set, resolve_config,
)

log = logging.getLogger("run_folds")
HOURS_3H = tuple(range(0, 24, 3))
ALPHA_KEYS = ("0", "0.5", "0.75", "0.9", "1", "1.1", "1.25")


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


def refit_config(model_cls, cfg: dict, best_updates, n_train: int,
                 best_epoch: int | None = None) -> tuple[dict | None, dict]:
    """Refit on all outer-train rows after selecting a budget on an inner holdout."""
    if not cfg.get("val_frac", 0) or best_updates is None:
        return None, {"source": "not_applicable"}

    steps = max(1, int(np.ceil(n_train / max(1, int(cfg.get("batch_size", 32))))))
    probe_n = n_train
    if n_train >= 30:
        probe_n -= max(1, int(round(n_train * float(cfg["val_frac"]))))
    probe_steps = max(1, int(np.ceil(probe_n / max(1, int(cfg.get("batch_size", 32))))))
    out = dict(cfg)
    out["val_frac"] = 0.0
    info = {
        "source": "best_updates",
        "steps_per_epoch": steps,
        "probe_train_examples": probe_n,
        "refit_train_examples": n_train,
        "selected_updates": best_updates,
    }

    if isinstance(best_updates, dict):
        epochs_by_var = {
            var: max(1, int(round(float(updates) / steps)))
            for var, updates in best_updates.items()
        }
        if "epochs_per_var" in inspect.signature(model_cls.__init__).parameters:
            out["epochs_per_var"] = epochs_by_var
            median_epochs = float(np.median(list(epochs_by_var.values())))
            out["epochs"] = max(1, int(round(median_epochs)))
            info.update({"source": "best_updates_per_var", "epochs_per_var": epochs_by_var})
            return out, info
        total_updates = float(np.median(list(best_updates.values())))
    else:
        total_updates = float(best_updates)

    if "vae_epochs" in cfg and best_epoch is not None:
        # La etapa AE mantiene sus épocas fijas; escala solo las actualizaciones
        # de la etapa supervisada al tamaño completo del fold.
        out["epochs"] = max(1, int(round(int(best_epoch) * probe_steps / steps)))
        info.update({"source": "best_epoch_scaled_to_full_fold", "epochs": out["epochs"]})
        return out, info

    fixed_updates = int(cfg.get("vae_epochs", 0)) * steps
    out["epochs"] = max(1, int(round(max(1.0, total_updates - fixed_updates) / steps)))
    info["epochs"] = out["epochs"]
    return out, info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="cnn", choices=sorted(MODELS))
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override de configuración del modelo (repetible)")
    p.add_argument("--folds", default="F1,F2,F3", help="lista separada por comas")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--note", default="", help="etiqueta libre para el historial")
    p.add_argument("--save-preds", action="store_true",
                   help="guarda F*/pred.npy para diagnóstico espacial/temporal")
    p.add_argument("--save-models", action="store_true",
                   help="guarda el modelo final refit de cada fold en F*/model.pt")
    args = p.parse_args()

    model_cls = MODELS[args.model]
    overrides = parse_set(args.set)
    cfg = resolve_config(model_cls, overrides)
    if "seed" in cfg and "seed" not in overrides:
        cfg["seed"] = args.seed
    fold_names = [x.strip() for x in args.folds.split(",") if x.strip()]
    pooled_folds = set(fold_names) & {"F1", "F2", "F3"}
    if not pooled_folds:
        pooled_folds = set(fold_names)  # permite correr F4 aislado como diagnóstico
    score_protocol = (
        "pooled_refit_oof_rmse_v1" if {"F1", "F2", "F3"}.issubset(pooled_folds)
        else "diagnostic_pooled_rmse_v1"
    )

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
            "save_models": args.save_models,
            "git_commit": commit,
            "evaluation_fit": "inner_holdout_select_updates_then_refit_full_outer_train",
            "started_at": started.isoformat(timespec="seconds"),
        },
        run_dir / "config.json",
    )

    results: dict[str, dict] = {}
    pooled_all = PooledEvaluator()
    pooled_3h = PooledEvaluator()
    pooled_alpha_3h = {a: PooledEvaluator() for a in ALPHA_KEYS}
    t_all = time.time()
    for name, split in folds:
        train_times = split.times[split.train_indices]
        eval_times = split.times[split.eval_indices]
        log.info(
            "%s train=%d val=%d train=%s..%s val=%s..%s",
            name, len(train_times), len(eval_times),
            train_times[0], train_times[-1], eval_times[0], eval_times[-1],
        )

        t0 = time.time()
        selector = model_cls(**cfg)
        selector.fit(split)
        select_s = time.time() - t0

        selected = {
            attr: getattr(selector, attr)
            for attr in ("best_epoch_", "best_internal_score_", "best_updates_", "best_epochs_")
            if hasattr(selector, attr)
        }
        # Some models select a budget and refit inside fit() because their
        # rounds are not minibatch updates. Avoid fitting them a second time.
        internal_refit = getattr(selector, "refit_info_", None)
        if internal_refit is not None:
            refit_cfg, refit_info = None, internal_refit
            log.info("%s selección/refit interno del modelo: %s", name, refit_info)
        else:
            refit_cfg, refit_info = refit_config(
                model_cls, cfg, selected.get("best_updates_"), len(split.train_indices),
                selected.get("best_epoch_"),
            )
        if refit_cfg is not None:
            log.info("%s refit con todo el train del fold: %s", name, refit_info)
            model = model_cls(**refit_cfg)
            t0 = time.time()
            model.fit(split)
            fit_s = select_s + time.time() - t0
            # Conserva la selección del probe; las épocas del refit no son una
            # nueva estimación del presupuesto validado.
            for attr, value in selected.items():
                setattr(model, attr, value)
        else:
            model = selector
            fit_s = select_s

        t0 = time.time()
        pred = model.predict(split)
        pred_s = time.time() - t0

        true = split.Y[split.eval_indices]
        if pred.shape != true.shape:
            raise ValueError(f"{name}: predicción {pred.shape} != target {true.shape}")

        fold_dir = run_dir / name
        if args.save_preds or args.save_models:
            fold_dir.mkdir(parents=True, exist_ok=True)
        saved_model = None
        if args.save_models:
            model_path = fold_dir / "model.pt"
            model.save(model_path)
            saved_model = str(model_path.relative_to(run_dir))
            log.info("%s modelo final guardado en %s", name, model_path)
        if args.save_preds:
            np.save(fold_dir / "pred.npy", pred.astype(np.float32))
            log.info("%s predicciones guardadas para diagnóstico", name)

        clim = climatology(split.Y[split.train_indices], train_times)
        m = evaluate(pred, true, eval_times, clim)
        m3 = evaluate(pred, true, eval_times, clim, hours=HOURS_3H)
        # Misma predicción, escala real del leaderboard (constantes fijas).
        mo = evaluate_official(pred, true, eval_times)
        sweep = alpha_sweep(pred, true, eval_times, clim, hours=HOURS_3H)
        best_alpha = max(sweep, key=lambda a: sweep[a]["score_3h"])
        if name in pooled_folds:
            pooled_all.update(pred, true, eval_times, clim)
            pooled_3h.update(pred, true, eval_times, clim, hours=HOURS_3H)
            eval_clim = clim[hour_of_day(eval_times)]
            for alpha, evaluator in pooled_alpha_3h.items():
                shrink = eval_clim + float(alpha) * (pred - eval_clim)
                evaluator.update(shrink, true, eval_times, clim, hours=HOURS_3H)

        doc = {
            "fold": name,
            "train_range": [str(train_times[0]), str(train_times[-1])],
            "val_range": [str(eval_times[0]), str(eval_times[-1])],
            "n_train": int(len(train_times)),
            "n_val": int(len(eval_times)),
            "score": m["score"],
            "score_3h": m3["score"],
            "score_official_3h": mo["score"],
            "score_official_3h_by_variable": mo["score_by_variable"],
            "score_by_variable": m["score_by_variable"],
            "score_3h_by_variable": m3["score_by_variable"],
            "rmse": m["rmse"],
            "rmse_clim": m["rmse_clim"],
            "ratio": m["ratio"],
            "bias": m["bias"],
            "rmse_3h": m3["rmse"],
            "rmse_clim_3h": m3["rmse_clim"],
            "ratio_3h": m3["ratio"],
            "rmse_clim_official": mo["rmse_clim"],
            "ratio_official_3h": mo["ratio"],
            "best_epoch": getattr(model, "best_epoch_", None),
            "best_epochs": getattr(model, "best_epochs_", None),
            "best_internal_score": getattr(model, "best_internal_score_", None),
            "best_updates": getattr(model, "best_updates_", None),
            "refit": refit_info,
            "best_alpha_3h": best_alpha,
            "alpha_scores": sweep,
            "saved_model": saved_model,
            "fit_time_s": round(fit_s, 2),
            "predict_time_s": round(pred_s, 2),
        }
        json_dump(doc, run_dir / name / "metrics.json")
        results[name] = doc
        log.info(
            "%s done score=%.4f score_3h=%.4f official_3h=%.4f ratio=%s alpha*=%s fit=%.1fs",
            name, doc["score"], doc["score_3h"], doc["score_official_3h"],
            {k: round(v, 3) for k, v in doc["ratio"].items()},
            best_alpha, fit_s,
        )

    pooled_all_result = pooled_all.compute()
    pooled_3h_result = pooled_3h.compute()
    pooled_official_3h_result = pooled_3h.compute_official()
    selection_names = [f for f in fold_names if f in pooled_folds]
    alpha_mean = {
        a: evaluator.compute()["score"] for a, evaluator in pooled_alpha_3h.items()
    }
    best_alpha = max(alpha_mean, key=alpha_mean.get)
    summary = {
        "model": args.model,
        "run": run_rel,
        "n_folds": len(results),
        "score_mean": pooled_all_result["score"],
        "score_by_variable": pooled_all_result["score_by_variable"],
        "score_std": float(np.std([results[n]["score"] for n in selection_names])),
        "score_min": float(min(results[n]["score"] for n in selection_names)),
        "score_max": float(max(results[n]["score"] for n in selection_names)),
        "score_3h_mean": pooled_3h_result["score"],
        "score_3h_by_variable": pooled_3h_result["score_by_variable"],
        "score_official_3h_mean": pooled_official_3h_result["score"],
        "score_official_3h_by_variable": pooled_official_3h_result["score_by_variable"],
        "score_3h_std": float(np.std([results[n]["score_3h"] for n in results])),
        "score_protocol": score_protocol,
        "pooled_folds": selection_names,
        "pooled_all": pooled_all_result,
        "pooled_3h": pooled_3h_result,
        "pooled_official_3h": pooled_official_3h_result,
        "alpha_3h_mean": alpha_mean,
        "best_alpha_3h": best_alpha,
        "f4_diagnostic": "F4" in results,
        "folds": {
            n: {
                "score": results[n]["score"],
                "score_3h": results[n]["score_3h"],
                "ratio": results[n]["ratio"],
                "rmse_3h": results[n]["rmse_3h"],
                "rmse_clim_3h": results[n]["rmse_clim_3h"],
                "ratio_3h": results[n]["ratio_3h"],
            }
            for n in results
        },
        "duration_s": round(time.time() - t_all, 1),
        "seed": cfg.get("seed"),
        "git_commit": commit,
        "note": args.note,
        "save_models": args.save_models,
    }
    json_dump(summary, run_dir / "summary.json")
    if "F4" in results:
        log.warning("F4 incluido: esta corrida es diagnóstico, no entra en best_run")

    row = {
        "timestamp": started.isoformat(timespec="seconds"),
        "model": args.model,
        "run": run_rel,
        "n_folds": len(results),
        "score_mean": summary["score_mean"],
        "score_std": summary["score_std"],
        "score_3h_mean": summary["score_3h_mean"],
        "score_official_3h_mean": summary["score_official_3h_mean"],
        "score_protocol": summary["score_protocol"],
        "best_alpha_3h": best_alpha,
        "best_updates": getattr(model, "best_updates_", None),
        "duration_s": summary["duration_s"],
        "seed": cfg.get("seed"),
        "git_commit": commit,
        "note": args.note,
    }
    for n in ("F1", "F2", "F3", "F4"):
        if n in results:
            row[f"score_{n}"] = results[n]["score"]
            row[f"score_3h_{n}"] = results[n]["score_3h"]
    for v in VARS:
        row[f"score_{v}"] = pooled_all_result["score_by_variable"][v]
        row[f"score_3h_{v}"] = pooled_3h_result["score_by_variable"][v]
        row[f"rmse_{v}"] = pooled_all_result["rmse"][v]
        row[f"ratio_{v}"] = pooled_all_result["ratio"][v]
        row[f"bias_{v}"] = pooled_all_result["bias"][v]
    append_runs_csv(row)

    print(f"\nrun {run_rel} · {args.model}")
    for n in results:
        variable_scores = {
            v: round(s, 4) for v, s in results[n]["score_3h_by_variable"].items()
        }
        print(f"  {n}: score {results[n]['score']:.4f}  score_3h {results[n]['score_3h']:.4f}"
              f"  score_3h_by_variable={json.dumps(variable_scores, sort_keys=True)}")
    print(f"score_mean = {summary['score_mean']:.4f} ± {summary['score_std']:.4f}")
    print(f"score_3h_mean = {summary['score_3h_mean']:.4f}; mejor alpha (3h) = {best_alpha}")
    print(f"score_official_3h_mean = {summary['score_official_3h_mean']:.4f}")
    print("score_3h_by_variable = " + json.dumps(
        {v: round(s, 4) for v, s in summary["score_3h_by_variable"].items()}, sort_keys=True))
    print(f"historial: {run_dir}")


if __name__ == "__main__":
    main()
