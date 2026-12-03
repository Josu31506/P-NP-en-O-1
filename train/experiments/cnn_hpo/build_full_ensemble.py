"""Build the CNN-only hybrid ensemble with width-80 Specialist members."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import time
from pathlib import Path

import numpy as np

from train.models.cnn_specialists import CNNSpecialists
from train.models.cnn_uv_v2 import CNNUVV2
from train.run_test import build_submission
from train.utils.common import HISTORY_DIR
from train.utils.data import load_data

log = logging.getLogger("build_cnn_width80_ensemble")

SPECIALIST_FOLD_RUNS = {
    0: {"F2": "2026-12-02/17.15.42", "F3": "2026-12-02/17.45.34"},
    1: {"F2": "2026-12-02/20.53.52", "F3": "2026-12-02/20.53.52"},
    2: {"F2": "2026-12-02/21.24.07", "F3": "2026-12-02/21.24.07"},
}


def specialist_config_for_seed(seed: int) -> tuple[dict, dict]:
    runs = SPECIALIST_FOLD_RUNS[seed]
    source_config = None
    best_epochs = {name: [] for name in ("RH", "T", "U", "V")}
    aggregate_epochs = []

    for fold, run in runs.items():
        run_dir = HISTORY_DIR / "cnn_specialists" / run
        config_doc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        fold_config = config_doc["config"]
        if fold_config.get("seed") != seed or fold_config.get("width") != 80:
            raise ValueError(f"{run}: configuración no corresponde a width 80, seed {seed}")
        if source_config is None:
            source_config = fold_config
        elif fold_config != source_config:
            raise ValueError(f"{run}: la configuración difiere entre folds de seed {seed}")

        metrics = json.loads((run_dir / fold / "metrics.json").read_text(encoding="utf-8"))
        if metrics.get("best_epoch") is not None:
            aggregate_epochs.append(int(metrics["best_epoch"]))
        for variable, epochs in (metrics.get("best_epochs") or {}).items():
            if variable in best_epochs and epochs is not None:
                best_epochs[variable].append(int(epochs))

    if source_config is None or not aggregate_epochs or any(not epochs for epochs in best_epochs.values()):
        raise ValueError(f"faltan épocas seleccionadas en F2/F3 para seed {seed}")

    epochs_per_var = {
        variable: max(1, int(round(float(np.median(epochs)))))
        for variable, epochs in best_epochs.items()
    }
    config = dict(source_config)
    config.update(
        epochs=max(1, int(round(float(np.median(aggregate_epochs))))),
        epochs_per_var=epochs_per_var,
        val_frac=0.0,
        device="auto",
    )
    return config, runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(HISTORY_DIR / "hybrid_ens_uv" / "sub_hybrid_ens_uv_width80.csv"),
    )
    parser.add_argument(
        "--cache-dir",
        default="/tmp/cnn_width80_ensemble_components",
        help="directorio temporal para poder reanudar predicciones de componentes",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    train, test = load_data()
    n_test = len(test.times)
    uv_weights = HISTORY_DIR / "cnn_uv_v2" / "weights.pt"
    rt_weights = HISTORY_DIR / "cnn_rt_anomaly" / "weights.pt"
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    uv = CNNUVV2.load(uv_weights)
    rt1 = CNNUVV2.load(rt_weights)
    if uv.config.get("seed") != 0:
        raise ValueError(f"se esperaba cnn_uv_v2 seed 0, se encontró {uv.config.get('seed')}")
    if rt1.config.get("seed") != 1:
        raise ValueError(
            f"se esperaba cnn_rt_anomaly seed 1, se encontró {rt1.config.get('seed')}"
        )

    pred_uv = uv.predict(test)
    if pred_uv.shape != (n_test, 70, 35, 4):
        raise ValueError(f"cnn_uv_v2: forma de salida inesperada {pred_uv.shape}")
    pred_rt1 = rt1.predict(test)
    if pred_rt1.shape != pred_uv.shape:
        raise ValueError(f"cnn_rt_anomaly seed 1: forma de salida inesperada {pred_rt1.shape}")

    specialist_configs = {
        seed: specialist_config_for_seed(seed) for seed in range(3)
    }
    checkpoint_dir = HISTORY_DIR / "hybrid_ens_uv" / "width80_specialists"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rt0_config = {
        key: value
        for key, value in rt1.config.items()
        if key in inspect.signature(CNNUVV2.__init__).parameters and key != "self"
    }
    rt0_config.update(seed=0, val_frac=0.0)
    CNNUVV2(**rt0_config)

    specialist_preds = []
    for seed in range(3):
        specialist_config, _ = specialist_configs[seed]
        cache_path = cache_dir / f"specialists_width80_seed{seed}.npy"
        checkpoint_path = checkpoint_dir / f"seed{seed}.pt"
        model = None
        if checkpoint_path.exists():
            candidate = CNNSpecialists.load(checkpoint_path)
            if candidate.config == specialist_config:
                model = candidate
                log.info("reusing saved Specialists model for seed %d", seed)
            else:
                log.info("saved Specialists seed %d has a different config; retraining", seed)

        if model is not None and cache_path.exists():
            pred = np.load(cache_path)
            log.info("reusing cached Specialists predictions for seed %d", seed)
        else:
            if model is None:
                model = CNNSpecialists(**specialist_config)
                t0 = time.time()
                model.fit(train)
                model.save(checkpoint_path)
                log.info(
                    "cnn_specialists width=80 seed=%d fit=%.1fs config=%s checkpoint=%s",
                    seed,
                    time.time() - t0,
                    specialist_config,
                    checkpoint_path,
                )
            pred = model.predict(test)
            np.save(cache_path, pred.astype(np.float32))
        if pred.shape != (n_test, 70, 35, 4):
            raise ValueError(f"cnn_specialists seed {seed}: forma inesperada {pred.shape}")
        del model
        gc.collect()
        persisted = CNNSpecialists.load(checkpoint_path)
        roundtrip_pred = persisted.predict(test)
        if not np.allclose(pred, roundtrip_pred, rtol=1e-5, atol=1e-6):
            raise ValueError(f"seed {seed}: checkpoint no reproduce las predicciones")
        del persisted, roundtrip_pred
        gc.collect()
        specialist_preds.append(pred)

    rt0_cache = cache_dir / "cnn_rt_anomaly_seed0.npy"
    rt0_checkpoint = checkpoint_dir / "cnn_rt_anomaly_seed0.pt"
    if rt0_cache.exists() and rt0_checkpoint.exists():
        pred_rt0 = np.load(rt0_cache)
        log.info("reusing cached cnn_rt_anomaly seed 0 predictions")
        rt0 = CNNUVV2.load(rt0_checkpoint)
    else:
        if rt0_checkpoint.exists():
            rt0 = CNNUVV2.load(rt0_checkpoint)
            log.info("reusing saved cnn_rt_anomaly seed 0 model")
        else:
            rt0 = CNNUVV2(**rt0_config)
            t0 = time.time()
            rt0.fit(train)
            rt0.save(rt0_checkpoint)
            log.info(
                "cnn_rt_anomaly seed=0 fit=%.1fs checkpoint=%s",
                time.time() - t0,
                rt0_checkpoint,
            )
        pred_rt0 = rt0.predict(test)
        np.save(rt0_cache, pred_rt0.astype(np.float32))
    if pred_rt0.shape != pred_uv.shape:
        raise ValueError("cnn_rt_anomaly: forma de salida inesperada")
    del rt0
    gc.collect()
    persisted_rt0 = CNNUVV2.load(rt0_checkpoint)
    if not np.allclose(pred_rt0, persisted_rt0.predict(test), rtol=1e-5, atol=1e-6):
        raise ValueError("cnn_rt_anomaly seed 0: checkpoint no reproduce las predicciones")
    del persisted_rt0
    gc.collect()

    sums = {
        "RH": pred_uv[..., 0].copy(),
        "T": pred_uv[..., 1].copy(),
        "U": np.zeros((n_test, 70, 35), dtype=np.float32),
        "V": pred_uv[..., 3].copy(),
    }
    for pred in specialist_preds:
        sums["RH"] += pred[..., 0]
        sums["U"] += pred[..., 2]
        sums["V"] += pred[..., 3]
    del specialist_preds
    sums["RH"] /= 4.0
    sums["U"] /= 3.0
    sums["V"] /= 4.0
    sums["RH"] = np.clip(sums["RH"], 0.0, 100.0)

    sums["T"] += pred_rt0[..., 1]
    sums["T"] += pred_rt1[..., 1]
    sums["T"] /= 3.0

    blended = np.empty((n_test, 70, 35, 4), dtype=np.float32)
    blended[..., 0] = sums["RH"]
    blended[..., 1] = sums["T"]
    blended[..., 2] = sums["U"]
    blended[..., 3] = sums["V"]
    out = Path(args.out)
    sub = build_submission(blended, test.times, out)
    if sub.shape != (646800, 5) or sub.isna().any().any():
        raise ValueError(f"submission inválida: shape={sub.shape}, nulls={sub.isna().sum().to_dict()}")
    if not np.isfinite(sub[["RH", "T", "U", "V"]].to_numpy()).all():
        raise ValueError("submission contiene valores no finitos")

    manifest = {
        "candidate": "hybrid_ens_uv_width80_specialists",
        "based_on": "hybrid_ens_uv",
        "changed_component": "cnn_specialists: width 64 -> 80",
        "specialist_seeds": [0, 1, 2],
        "specialist_configs": {
            str(seed): {
                "config": config,
                "validation_runs": runs,
            }
            for seed, (config, runs) in specialist_configs.items()
        },
        "specialist_checkpoints": [
            str((checkpoint_dir / f"seed{seed}.pt").resolve()) for seed in range(3)
        ],
        "new_rt_checkpoint": str(rt0_checkpoint.resolve()),
        "unchanged_components": {
            "cnn_uv_v2": {
                "weights": str(uv_weights),
                "config": uv.config,
            },
            "cnn_rt_anomaly": {
                "seeds": [0, 1],
                "seed_0_config": rt0_config,
                "seed_1_weights": str(rt_weights),
                "seed_1_config": rt1.config,
            },
        },
        "composition": {
            "RH": "mean(Specialists seeds 0-2, cnn_uv_v2 seed 0), clipped to [0, 100]",
            "T": "mean(cnn_uv_v2 seed 0, cnn_rt_anomaly seeds 0-1)",
            "U": "mean(Specialists seeds 0-2)",
            "V": "mean(Specialists seeds 0-2, cnn_uv_v2 seed 0)",
        },
        "submission": str(out.resolve()),
        "rows": int(len(sub)),
        "public_score": None,
    }
    out.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    log.info("submission validada: %s (%d filas)", out, len(sub))


if __name__ == "__main__":
    main()
