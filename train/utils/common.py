"""Utilidades compartidas: configuración, JSON, git y registro de corridas."""

from __future__ import annotations

import csv
import inspect
import json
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
    "score_F1", "score_F2", "score_F3", "score_3h_mean",
    "rmse_RH", "rmse_T", "rmse_U", "rmse_V",
    "ratio_RH", "ratio_T", "ratio_U", "ratio_V",
    "bias_RH", "bias_T", "bias_U", "bias_V",
    "duration_s", "seed", "git_commit", "note",
]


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
    write_header = not RUNS_CSV.exists()
    with RUNS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RUNS_FIELDS})


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _num(row: dict, key: str, default: float = 0.0) -> float:
    value = _as_float(row.get(key))
    return default if math.isnan(value) else value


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


def best_run(model: str, min_folds: int = 3, tol: float = 0.01) -> dict | None:
    """Mejor corrida del modelo; exige 3 folds y desempata si la diferencia < tol."""
    if not RUNS_CSV.exists():
        return None
    with RUNS_CSV.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("model") == model]
    rows = [r for r in rows if not math.isnan(_as_float(r.get("score_mean")))]
    if not rows:
        return None
    full = [r for r in rows if _num(r, "n_folds") >= min_folds]
    pool = full or rows
    top = max(_num(r, "score_mean", float("-inf")) for r in pool)
    contenders = [r for r in pool if top - _num(r, "score_mean", float("-inf")) <= tol]
    if len(contenders) == 1:
        return contenders[0]
    return min(contenders, key=_tie_key)
