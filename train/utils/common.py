"""Utilidades compartidas: configuración, JSON, git y registro de corridas."""

from __future__ import annotations

import csv
import inspect
import json
import logging
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = Path(__file__).resolve().parents[1]
HISTORY_DIR = TRAIN_DIR / "history"
RUNS_CSV = HISTORY_DIR / "runs.csv"
SUBMISSION_CSV = TRAIN_DIR / "submission.csv"

RUNS_FIELDS = [
    "timestamp", "model", "run", "n_folds", "score_mean", "score_std",
    "score_F1", "score_F2", "score_F3", "score_F4",
    "score_3h_F1", "score_3h_F2", "score_3h_F3", "score_3h_F4", "score_3h_mean",
    "score_official_3h_mean",
    "score_RH", "score_T", "score_U", "score_V",
    "score_3h_RH", "score_3h_T", "score_3h_U", "score_3h_V",
    "score_protocol",
    "best_alpha_3h", "best_updates",
    "rmse_RH", "rmse_T", "rmse_U", "rmse_V",
    "ratio_RH", "ratio_T", "ratio_U", "ratio_V",
    "bias_RH", "bias_T", "bias_U", "bias_V",
    "duration_s", "seed", "git_commit", "note",
]


def log_fit_progress(
    logger: logging.Logger,
    *,
    model: str,
    stage: str,
    iteration: int,
    total_iterations: int,
    variable: str = "all",
    loss: float | None = None,
    val_score: float | None = None,
    elapsed_s: float | None = None,
    samples: int | None = None,
) -> None:
    """Emite progreso de entrenamiento con campos y orden consistentes."""
    fields = [
        "train",
        f"model={model}",
        f"variable={variable}",
        f"stage={stage}",
        f"iteration={iteration:02d}/{total_iterations:02d}",
    ]
    if loss is not None:
        fields.append(f"loss={loss:.4f}")
    if val_score is not None:
        fields.append(f"val_score={val_score:.4f}")
    if samples is not None:
        fields.append(f"samples={samples}")
    if elapsed_s is not None:
        fields.append(f"elapsed={elapsed_s:.1f}s")
    logger.info(" ".join(fields))


def coerce(value: str):
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    return value


def parse_set(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set espera KEY=VALUE, recibí: {item!r}")
        out[key.strip()] = coerce(value.strip())
    return out


def git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def json_dump(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_config(cls, overrides: dict) -> dict:
    """Completa los defaults del __init__ y valida que no haya claves desconocidas."""
    if cls.__init__ is object.__init__:
        if overrides:
            raise SystemExit(f"{cls.__name__} no acepta configuración: {sorted(overrides)}")
        return {}
    params = {
        k: p for k, p in inspect.signature(cls.__init__).parameters.items()
        if k != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    unknown = set(overrides) - set(params)
    if unknown:
        raise SystemExit(f"config desconocida para {cls.__name__}: {sorted(unknown)}; válidas: {sorted(params)}")
    cfg = {k: p.default for k, p in params.items() if p.default is not inspect.Parameter.empty}
    cfg.update(overrides)
    return cfg


def append_runs_csv(row: dict) -> None:
    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    if not RUNS_CSV.exists():
        with RUNS_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RUNS_FIELDS)
            w.writeheader()
            w.writerow({k: row.get(k, "") for k in RUNS_FIELDS})
        return

    # El historial es append-only, pero agregar columnas nuevas exige migrar el
    # encabezado una vez. Las filas antiguas conservan sus valores; las columnas
    # nuevas quedan vacías.
    with RUNS_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old_fields = reader.fieldnames or []
        old_rows = list(reader)
    if old_fields != RUNS_FIELDS:
        with RUNS_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RUNS_FIELDS)
            w.writeheader()
            for old in old_rows:
                w.writerow({k: old.get(k, "") for k in RUNS_FIELDS})

    with RUNS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_FIELDS)
        w.writerow({k: row.get(k, "") for k in RUNS_FIELDS})


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _num(row: dict, key: str, default: float = 0.0) -> float:
    value = _as_float(row.get(key))
    return default if math.isnan(value) else value


REQUIRED_FOLDS = ("F1", "F2", "F3")
SCORE_PROTOCOL = "pooled_refit_oof_rmse_v1"


def _score(row: dict, key: str) -> float | None:
    """Lee una métrica; None si la columna no existe (filas antiguas)."""
    value = _as_float(row.get(key))
    return None if math.isnan(value) else value


def _tie_key(row: dict) -> tuple:
    """Desempate acordado, en orden: 3h, F3, dispersión, U/V, sesgo T/RH, tiempo."""
    return (
        -_num(row, "score_3h_mean"),
        -_num(row, "score_F3"),
        _num(row, "score_std"),
        (_num(row, "ratio_U") + _num(row, "ratio_V")) / 2,
        (abs(_num(row, "bias_T")) + abs(_num(row, "bias_RH"))) / 2,
        _num(row, "duration_s"),
    )


def _paired_sem(a: dict, b: dict) -> float:
    """SEM de la diferencia por fold entre dos corridas.

    Usa `score_3h_*` por fold; si una fila es antigua y no lo tiene, cae a
    `score_*` (24 h). Es el precio de ruido que se exige superar antes de
    declarar ganador.
    """
    diffs = []
    for fold in REQUIRED_FOLDS:
        av = _score(a, f"score_3h_{fold}")
        bv = _score(b, f"score_3h_{fold}")
        if av is None or bv is None:
            av, bv = _score(a, f"score_{fold}"), _score(b, f"score_{fold}")
        if av is not None and bv is not None:
            diffs.append(av - bv)
    n = len(diffs)
    if n < 2:
        return float("nan")
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return math.sqrt(var / n)


def best_run(model: str, min_folds: int = 3, tol: float = 0.003) -> dict | None:
    """Mejor corrida de 3 folds; manda `score_3h` y la ventaja debe ser real.

    Solo entran corridas con exactamente F1, F2 y F3 (F4 es diagnóstico).
    Si el candidato no supera al segundo por más de `tol` **y** más de 2 SEM,
    la selección se declara ambigua: hay que pasar `--run` explícitamente.
    """
    if not RUNS_CSV.exists():
        return None
    with RUNS_CSV.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("model") == model]

    def eligible(row: dict) -> bool:
        return (
            _num(row, "n_folds") == min_folds
            and row.get("score_protocol") == SCORE_PROTOCOL
            and _score(row, "score_3h_mean") is not None
            and all(_score(row, f"score_{f}") is not None for f in REQUIRED_FOLDS)
        )

    pool = [r for r in rows if eligible(r)]
    if not pool:
        return None
    ranked = sorted(
        pool,
        key=lambda r: (-_num(r, "score_3h_mean", float("-inf")), _tie_key(r)),
    )
    if len(ranked) == 1:
        return ranked[0]

    best, second = ranked[0], ranked[1]
    delta = _score(best, "score_3h_mean") - _score(second, "score_3h_mean")
    sem = _paired_sem(best, second)
    if delta <= tol and (math.isnan(sem) or delta <= 2 * sem):
        raise SystemExit(
            f"selección ambigua para {model}: {best['run']} ({delta:+.4f} sobre "
            f"{second['run']}, SEM={sem:.4f}). Pasa --run con la corrida elegida."
        )
    return best
