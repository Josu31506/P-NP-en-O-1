"""Nested chronological validation and conservative ensemble fitting gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from train.utils.data import VARS
from train.utils.metrics import OFFICIAL_CLIM_RMSE, OFFICIAL_HOURS
from train.experiments.final_hybrid.metrics import evaluate_pooled, validate_chronology


@dataclass(frozen=True)
class TemporalFold:
    train_idx: np.ndarray
    validation_idx: np.ndarray
    train_end_exclusive: str
    validation_start: str
    validation_end_exclusive: str


@dataclass(frozen=True)
class NestedFold:
    outer: TemporalFold
    inner: tuple[TemporalFold, ...]


def _fold(times: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> TemporalFold:
    train_idx = np.flatnonzero(times < start)
    validation_idx = np.flatnonzero((times >= start) & (times < end))
    if not len(train_idx) or not len(validation_idx):
        raise ValueError(f"bloque sin train/eval: [{start}, {end})")
    validate_chronology(times[train_idx].astype(str), times[validation_idx].astype(str))
    return TemporalFold(
        train_idx=train_idx,
        validation_idx=validation_idx,
        train_end_exclusive=str(start),
        validation_start=str(start),
        validation_end_exclusive=str(end),
    )


def plan_nested_expanding_folds(
    timestamps: Sequence[str],
    outer_blocks: Sequence[tuple[str, str]],
    *,
    inner_days: int = 7,
    n_inner: int = 3,
    min_inner_train_days: int = 21,
) -> tuple[NestedFold, ...]:
    """Plan rolling inner validation strictly before each external time block.

    All strings use ``YYYYMMDDHH``. The returned indices refer to the input
    order; dates must be unique and chronological. Any period previously seen
    during development remains potentially exposed even when this planner is
    used correctly.
    """
    if inner_days < 1 or n_inner < 1 or min_inner_train_days < 1:
        raise ValueError("inner_days, n_inner y min_inner_train_days deben ser positivos")
    original = np.asarray(timestamps, dtype=str)
    dates = pd.to_datetime(original, format="%Y%m%d%H", errors="raise")
    if dates.ndim != 1 or not len(dates) or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("timestamps deben ser únicos y estrictamente cronológicos")

    result = []
    for start_s, end_s in outer_blocks:
        start = pd.to_datetime(start_s, format="%Y%m%d%H")
        end = pd.to_datetime(end_s, format="%Y%m%d%H")
        if start >= end:
            raise ValueError(f"bloque externo inválido [{start_s}, {end_s})")
        outer = _fold(dates, start, end)
        inner_folds = []
        for offset in range(n_inner, 0, -1):
            inner_end = start - pd.Timedelta(days=(offset - 1) * inner_days)
            inner_start = inner_end - pd.Timedelta(days=inner_days)
            train_idx = np.flatnonzero(dates < inner_start)
            val_idx = np.flatnonzero((dates >= inner_start) & (dates < inner_end))
            if not len(train_idx) or not len(val_idx):
                continue
            if (inner_start - dates[train_idx[0]]).days < min_inner_train_days:
                continue
            validate_chronology(dates[train_idx].strftime("%Y%m%d%H"), dates[val_idx].strftime("%Y%m%d%H"))
            if np.any(val_idx >= outer.train_idx[-1] + 1) or dates[val_idx].max() >= start:
                raise ValueError("bloque interno toca o supera el bloque externo")
            inner_folds.append(TemporalFold(
                train_idx=train_idx,
                validation_idx=val_idx,
                train_end_exclusive=str(inner_start),
                validation_start=str(inner_start),
                validation_end_exclusive=str(inner_end),
            ))
        if not inner_folds:
            raise ValueError(f"{start_s}: no hay suficientes fechas para folds internos")
        result.append(NestedFold(outer=outer, inner=tuple(inner_folds)))
    return tuple(result)


def fit_scalar_blend(
    inner_blocks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Sequence[str]]],
    *,
    outer_start: str,
    regularization: float = 0.02,
) -> dict[str, float]:
    """Fit one convex candidate weight on inner OOF only, shrunk to F15.

    Inputs per block: baseline, candidate, truth, fold-climatology forecast,
    and timestamps.
    The only free parameter is alpha in ``(1-alpha)*F15 + alpha*candidate``.
    The objective is the official fixed-denominator score plus a fixed L2
    penalty toward F15. ``regularization`` must be frozen before outer scoring.
    """
    if regularization < 0 or not np.isfinite(regularization):
        raise ValueError("regularization debe ser finita y no negativa")
    baseline_parts, candidate_parts, truth_parts, climate_parts = [], [], [], []
    all_times = []
    for baseline, candidate, truth, climate, timestamps in inner_blocks:
        b, c, y, clim = (np.asarray(x, dtype=np.float64) for x in (baseline, candidate, truth, climate))
        if b.shape != c.shape or b.shape != y.shape or b.shape != clim.shape or b.ndim != 4 or b.shape[-1] != 4:
            raise ValueError("cada predicción interna debe compartir shape (time,row,col,4)")
        if not all(np.isfinite(x).all() for x in (b, c, y, clim)):
            raise ValueError("valores no finitos en fold interno")
        block_times = np.asarray(timestamps, dtype=str)
        if len(block_times) != len(b):
            raise ValueError("cantidad de timestamps distinta a las muestras internas")
        validate_chronology(block_times, np.asarray([outer_start], dtype=str))
        all_times.extend(block_times.tolist())
        official_mask = np.isin(np.asarray([int(t[-2:]) for t in block_times]), OFFICIAL_HOURS)
        if not np.any(official_mask):
            continue
        baseline_parts.append(b[official_mask])
        candidate_parts.append(c[official_mask])
        truth_parts.append(y[official_mask])
        climate_parts.append(clim[official_mask])
    if not baseline_parts:
        raise ValueError("se requiere al menos un fold interno")
    if len(set(all_times)) != len(all_times):
        raise ValueError("bloques internos duplicados; se exige OOF sin solapamiento")

    base = np.concatenate(baseline_parts)
    cand = np.concatenate(candidate_parts)
    truth = np.concatenate(truth_parts)
    clim = np.concatenate(climate_parts)
    denominators = np.array([OFFICIAL_CLIM_RMSE[v] for v in VARS], dtype=np.float64)
    def objective(alpha: float) -> float:
        prediction = (1.0 - alpha) * base + alpha * cand
        rmse = np.sqrt(np.square(prediction - truth).mean(axis=(0, 1, 2)))
        score = 1.0 - np.mean(rmse / denominators)
        return float(1.0 - score + regularization * alpha * alpha)
    result = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6})
    candidates = [(objective(x), float(x)) for x in (0.0, 1.0, float(result.x))]
    _, alpha = min(candidates)
    return {"alpha": alpha, "regularization": float(regularization), "inner_objective": objective(alpha)}


def paired_block_bootstrap(
    baseline: np.ndarray,
    candidate: np.ndarray,
    truth: np.ndarray,
    times: Sequence[str],
    *,
    block_days: int,
    replicates: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired temporal bootstrap; every resample recomputes pooled official RMSE."""
    b, c, y = (np.asarray(a, dtype=np.float64) for a in (baseline, candidate, truth))
    t = np.asarray(times, dtype=str)
    if b.shape != c.shape or b.shape != y.shape or b.ndim != 4 or len(t) != len(b):
        raise ValueError("predicciones y timestamps incompatibles")
    if block_days < 1 or replicates < 1 or not all(np.isfinite(a).all() for a in (b, c, y)):
        raise ValueError("parámetros bootstrap o datos inválidos")
    dates = pd.to_datetime(t, format="%Y%m%d%H", errors="raise").normalize()
    official_mask = np.isin(np.array([int(x[-2:]) for x in t]), OFFICIAL_HOURS)
    b, c, y, t, dates = b[official_mask], c[official_mask], y[official_mask], t[official_mask], dates[official_mask]
    if not len(t):
        raise ValueError("no quedan timestamps horarios oficiales para bootstrap")
    block_id = ((dates - dates[0]).days // block_days).to_numpy()
    groups = [np.flatnonzero(block_id == k) for k in np.unique(block_id)]
    if len(groups) < 2:
        raise ValueError("bootstrap requiere al menos dos bloques temporales")
    denom = np.array([OFFICIAL_CLIM_RMSE[v] for v in VARS], dtype=np.float64)
    def score_from_sse(sse: np.ndarray, count: int) -> float:
        rmse = np.sqrt(sse / count)
        return float(1.0 - np.mean(rmse / denom))
    cell_count = int(np.prod(b.shape[1:3]))
    base_sse = np.stack([np.square(b[ix]-y[ix]).sum(axis=(0, 1, 2)) for ix in groups])
    cand_sse = np.stack([np.square(c[ix]-y[ix]).sum(axis=(0, 1, 2)) for ix in groups])
    group_counts = np.asarray([len(ix) * cell_count for ix in groups], dtype=np.int64)
    observed = score_from_sse(cand_sse.sum(axis=0), int(group_counts.sum())) - score_from_sse(
        base_sse.sum(axis=0), int(group_counts.sum())
    )
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for i in range(replicates):
        chosen = rng.integers(0, len(groups), len(groups))
        sample_count = int(group_counts[chosen].sum())
        deltas[i] = score_from_sse(cand_sse[chosen].sum(axis=0), sample_count) - score_from_sse(
            base_sse[chosen].sum(axis=0), sample_count
        )
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {"observed_delta": observed, "ci95_low": float(lo), "ci95_high": float(hi),
            "block_days": int(block_days), "replicates": int(replicates),
            "bootstrap_positive_fraction": float(np.mean(deltas > 0.0))}


def promotion_gates(
    *,
    official_oof_gain: float,
    improved_external_blocks: int,
    total_external_blocks: int,
    bootstrap_2d_lower: float,
    bootstrap_4d_lower: float,
    no_important_variable_regression: bool,
    stable_across_seeds: bool,
    leakage_free: bool,
    reproducible: bool,
) -> dict[str, object]:
    """Apply the frozen operational gates from the Phase 9 anti-overfit protocol."""
    if total_external_blocks < 1:
        raise ValueError("total_external_blocks debe ser positivo")
    checks = {
        "official_oof_gain_at_least_0_002": official_oof_gain >= 0.002,
        "improves_at_least_two_thirds_of_blocks": improved_external_blocks / total_external_blocks >= 2/3,
        "bootstrap_2_day_lower_positive": bootstrap_2d_lower > 0,
        "bootstrap_4_day_lower_positive": bootstrap_4d_lower > 0,
        "no_important_variable_regression": bool(no_important_variable_regression),
        "stable_across_seeds": bool(stable_across_seeds),
        "leakage_free": bool(leakage_free),
        "reproducible": bool(reproducible),
    }
    return {"promote": all(checks.values()), "checks": checks,
            "failed_gates": [name for name, passed in checks.items() if not passed]}
