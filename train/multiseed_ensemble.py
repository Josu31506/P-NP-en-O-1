"""Private prediction caching and hierarchical multiseed ensemble operations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


MODEL_IDS = ("M1", "M2", "M3", "M4")
VARIABLES = ("RH", "T", "U", "V")


def validate_weights(weights: np.ndarray, *, n_models: int = 4) -> np.ndarray:
    """Accept shared ``(M,)`` or variable-specific ``(4,M)`` simplex weights.

    The returned representation is always ``(4,M)`` in RH,T,U,V order.
    """
    value = np.asarray(weights, dtype=np.float64)
    if value.shape == (n_models,):
        value = np.broadcast_to(value, (4, n_models)).copy()
    elif value.shape != (4, n_models):
        raise ValueError(f"weights must have shape ({n_models},) or (4,{n_models}), got {value.shape}")
    if not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError("weights must be finite and non-negative")
    if not np.allclose(value.sum(axis=1), 1.0, rtol=0, atol=1e-8):
        raise ValueError("each variable's architecture weights must sum to one")
    return value


def validate_seed_map(seeds_by_model: dict[str, list[int] | tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """Validate and return explicit M1,M2,M3,M4 seed lists."""
    if not isinstance(seeds_by_model, dict):
        raise ValueError("seed map must be a mapping")
    if tuple(seeds_by_model) != MODEL_IDS:
        raise ValueError(f"seed map keys and order must be {MODEL_IDS}")
    result = {}
    for model_id in MODEL_IDS:
        raw_seeds = tuple(seeds_by_model[model_id])
        if any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) for seed in raw_seeds):
            raise ValueError(f"{model_id} seeds must be integers")
        seeds = tuple(int(seed) for seed in raw_seeds)
        if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError(f"{model_id} seeds must be unique nonnegative integers")
        result[model_id] = seeds
    return result


def average_seeds(predictions: list[np.ndarray]) -> np.ndarray:
    """Average seeds within an architecture before architecture-level weighting."""
    if not predictions:
        raise ValueError("at least one seed prediction is required")
    arrays = [np.asarray(p, dtype=np.float32) for p in predictions]
    if any(p.shape != arrays[0].shape for p in arrays):
        raise ValueError("all seed predictions for an architecture must have equal shapes")
    if any(not np.isfinite(p).all() for p in arrays):
        raise ValueError("seed predictions must be finite")
    return np.mean(np.stack(arrays, axis=0), axis=0, dtype=np.float64).astype(np.float32)


def combine_architectures(predictions: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Apply one weight vector per target variable after seed averaging."""
    if len(predictions) != 4:
        raise ValueError("predictions must be ordered M1, M2, M3, M4")
    arrays = [np.asarray(p, dtype=np.float32) for p in predictions]
    if any(p.shape != arrays[0].shape for p in arrays) or arrays[0].ndim != 4 or arrays[0].shape[-1] != 4:
        raise ValueError("model predictions must share shape (time, y, x, 4)")
    w = validate_weights(weights, n_models=len(arrays))
    out = np.stack([
        np.einsum("m,mthw->thw", w[v], np.stack([p[..., v] for p in arrays], axis=0))
        for v in range(4)
    ], axis=-1)
    # Keep the weighted sum in float64, matching the frozen E05 combination and
    # avoiding precision loss before the competition's final CSV rounding.
    return out


def load_weights(path: Path) -> np.ndarray:
    document = json.loads(path.read_text(encoding="utf-8"))
    weights = document["E05_all_per_variable_simplex"]["weights_fit_jointly_F1_F2"]
    return validate_weights(np.asarray(weights))


def prediction_filename(model_id: str, fold: str, seed: int) -> str:
    if model_id not in MODEL_IDS:
        raise ValueError(f"unknown model id: {model_id}")
    if fold not in {"F1", "F2", "F3", "F4"} or seed < 0:
        raise ValueError("invalid fold or seed")
    return f"{model_id}_{fold}_seed{seed}_predictions.npz"


def existing_seed0_path(root: Path, model_id: str, fold: str) -> Path:
    paths = {
        "M1": root / "advanced_terrain_comparison" / f"M1_geometry_40_{fold}_seed0_predictions.npz",
        "M2": root / "advanced_terrain_comparison" / f"M2_optuna_trial26_{fold}_seed0_predictions.npz",
        "M3": root / "terrain_ensemble" / "model_predictions" / f"M3_resnet_hpo_trial11_{fold}_seed0_predictions.npz",
        "M4": root / "terrain_ensemble" / "model_predictions" / f"M4_transformer_hpo_trial17_{fold}_seed0_predictions.npz",
    }
    path = paths[model_id]
    if not path.is_file():
        raise FileNotFoundError(f"verified seed-0 prediction is missing: {path}")
    return path


def existing_prediction_path(root: Path, model_id: str, fold: str, seed: int) -> Path:
    if fold in {"F1", "F2"} and seed == 0:
        return existing_seed0_path(root, model_id, fold)
    if fold == "F3":
        if model_id in {"M1", "M2"} and seed == 0:
            name = "M1_geometry40" if model_id == "M1" else "M2_geometry_hpo26"
            path = root / "terrain_ensemble" / "model_predictions" / f"{name}_F3_seed0_predictions.npz"
        elif model_id == "M3":
            path = root / "advanced_terrain_hpo" / "resnet" / f"pred_trial11_F3_seed{seed}.npz"
        elif model_id == "M4":
            path = root / "advanced_terrain_hpo" / "transformer" / f"pred_trial17_F3_seed{seed}.npz"
        else:
            path = Path()
        if path.is_file():
            return path
    raise FileNotFoundError(f"no compatible archived {model_id}/{fold}/seed{seed} prediction under {root}")


def load_prediction(path: Path, *, fold: str, expected_shape: tuple[int, ...] | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"prediction", "truth", "times"}
        if not required.issubset(archive.files):
            raise ValueError(f"prediction bundle lacks keys {sorted(required - set(archive.files))}: {path}")
        result = {key: archive[key].copy() for key in required}
    if result["prediction"].shape != result["truth"].shape or result["prediction"].ndim != 4:
        raise ValueError(f"invalid prediction/truth shapes in {path}")
    if result["prediction"].shape[-1] != 4 or len(result["times"]) != len(result["prediction"]):
        raise ValueError(f"invalid variable or time dimensions in {path}")
    if expected_shape is not None and result["prediction"].shape != expected_shape:
        raise ValueError(f"expected shape {expected_shape}, got {result['prediction'].shape} in {path}")
    if not np.isfinite(result["prediction"]).all() or not np.isfinite(result["truth"]).all():
        raise ValueError(f"non-finite prediction bundle: {path}")
    if result["times"].dtype.kind not in "US" or np.any(result["times"][1:] <= result["times"][:-1]):
        raise ValueError(f"timestamps must be unique and strictly ordered in {path}")
    return result
