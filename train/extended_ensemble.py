"""Strict reusable prediction import and E08 submission utilities.

This module contains no model code and never trains. It is safe to bundle into
the standalone Kaggle ensemble notebook.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = ("RH", "T", "U", "V")
MODEL_IDS = ("M1", "M2", "M3", "M4")
S06_SEED_MAP = {model: (0, 1, 2) for model in MODEL_IDS}
ST01_SEEDS = (0, 1, 2)
GRID_SHAPE = (70, 35)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(array).tobytes())


def timestamp_sha256(times: np.ndarray | list[str]) -> str:
    normalized = np.asarray(times).astype(str)
    return sha256_bytes("\n".join(normalized.tolist()).encode("utf-8"))


def dataset_identity(data_dir: str | Path) -> dict[str, str]:
    root = Path(data_dir)
    required = ("train.npz", "test.npz", "static.npz", "sample_submission.csv")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"official dataset is missing files: {missing}")
    return {name: sha256_file(root / name) for name in required}


def validate_weights(weights: np.ndarray, *, n_models: int = 4) -> np.ndarray:
    value = np.asarray(weights, dtype=np.float64)
    if value.shape == (n_models,):
        value = np.broadcast_to(value, (4, n_models)).copy()
    if value.shape != (4, n_models):
        raise ValueError(f"weights must have shape ({n_models},) or (4,{n_models})")
    if not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError("weights must be finite and nonnegative")
    if not np.allclose(value.sum(axis=1), 1.0, rtol=0, atol=1e-8):
        raise ValueError("weight rows must sum to one")
    return value


def validate_alpha(alpha: float | list[float] | np.ndarray) -> np.ndarray:
    value = np.asarray(alpha, dtype=np.float64)
    if value.ndim == 0:
        value = np.full(4, float(value), dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        raise ValueError("alpha must be a scalar or four finite values in [0,1], ordered RH,T,U,V")
    return value


def blend_predictions(s06: np.ndarray, st01: np.ndarray,
                      alpha: float | list[float] | np.ndarray = 0.30) -> np.ndarray:
    first = np.asarray(s06, dtype=np.float32)
    second = np.asarray(st01, dtype=np.float32)
    if first.shape != second.shape or first.ndim != 4 or first.shape[-1] != 4:
        raise ValueError("S06 and ST01 tensors must share shape (time,70,35,4)")
    if first.shape[1:3] != GRID_SHAPE or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("prediction tensors must be finite on the 70x35 grid")
    a = validate_alpha(alpha)[None, None, None, :]
    return ((1.0 - a) * first.astype(np.float64) + a * second.astype(np.float64)).astype(np.float32)


def blend_three_predictions(s06: np.ndarray, st01: np.ndarray, h03: np.ndarray,
                            st01_alpha: float | list[float] | np.ndarray = 0.30,
                            h03_alpha: float | list[float] | np.ndarray = 0.0) -> np.ndarray:
    """Blend S06, ST01 and optional H03 predictions in RH,T,U,V order.

    The residual S06 weight is ``1 - st01_alpha - h03_alpha`` for each variable.
    This function contains no experiment-specific coefficients.
    """
    first, second, third = (np.asarray(value, dtype=np.float32) for value in (s06, st01, h03))
    if first.shape != second.shape or first.shape != third.shape or first.ndim != 4 or first.shape[-1] != 4:
        raise ValueError("S06, ST01 and H03 tensors must share shape (time,70,35,4)")
    if first.shape[1:3] != GRID_SHAPE or not all(np.isfinite(value).all() for value in (first, second, third)):
        raise ValueError("three-member predictions must be finite on the 70x35 grid")
    ta, ha = validate_alpha(st01_alpha), validate_alpha(h03_alpha)
    if np.any(ta + ha > 1.0 + 1e-12):
        raise ValueError("ST01 and H03 weights must sum to at most one for every variable")
    sa = 1.0 - ta - ha
    return (sa[None, None, None, :] * first.astype(np.float64)
            + ta[None, None, None, :] * second.astype(np.float64)
            + ha[None, None, None, :] * third.astype(np.float64)).astype(np.float32)


def _read_manifest(archive) -> dict:
    if "manifest_json" not in archive.files:
        raise ValueError("prediction artifact has no manifest_json; provenance cannot be verified")
    try:
        manifest = json.loads(str(archive["manifest_json"].item()))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("prediction manifest is invalid JSON") from exc
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported prediction manifest schema")
    if "config" in manifest and "config_sha256" in manifest:
        config_hash = sha256_bytes(json.dumps(manifest["config"], sort_keys=True,
                                              separators=(",", ":")).encode("utf-8"))
        if config_hash != manifest["config_sha256"]:
            raise ValueError("prediction manifest configuration checksum mismatch")
    if "artifact_id" in manifest:
        declared = manifest["artifact_id"]
        full_identity = {key: value for key, value in manifest.items() if key != "artifact_id"}
        old_identity = {key: value for key, value in full_identity.items() if key != "prediction_sha256"}
        possible = {
            sha256_bytes(json.dumps(full_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")),
            sha256_bytes(json.dumps(old_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")),
        }
        if declared not in possible:
            raise ValueError("prediction manifest artifact identity mismatch")
    return manifest


def _validate_common(prediction: np.ndarray, times: np.ndarray, variables: list[str],
                     manifest: dict, expected_dataset: dict[str, str],
                     expected_times: np.ndarray) -> np.ndarray:
    array = np.asarray(prediction)
    saved_times = np.asarray(times).astype(str)
    if array.ndim != 4 or array.shape[1:] != (*GRID_SHAPE, 4):
        raise ValueError(f"prediction shape must be (time,70,35,4), got {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("prediction tensor must use a floating-point dtype")
    if array.shape[0] != len(expected_times) or not np.array_equal(saved_times, expected_times):
        raise ValueError("prediction timestamps do not match official sample timestamps")
    if list(variables) != list(VARIABLES) or list(manifest.get("variable_order", [])) != list(VARIABLES):
        raise ValueError("variable order must be exactly RH,T,U,V")
    if manifest.get("dataset_sha256") != expected_dataset:
        raise ValueError("prediction dataset identity differs from the attached official dataset")
    if manifest.get("timestamp_sha256") != timestamp_sha256(expected_times):
        raise ValueError("prediction timestamp provenance mismatch")
    if manifest.get("timestamp_count", len(expected_times)) != len(expected_times):
        raise ValueError("prediction manifest timestamp count mismatch")
    if manifest.get("shape") not in (None, list(array.shape)):
        raise ValueError("prediction shape does not match manifest")
    if manifest.get("dtype") not in (None, str(array.dtype)):
        raise ValueError("prediction dtype does not match manifest")
    if not np.isfinite(array).all():
        raise ValueError("prediction contains NaN or infinity")
    payload_hash = manifest.get("prediction_sha256")
    if not payload_hash:
        raise ValueError("prediction manifest lacks a payload checksum")
    if payload_hash != array_sha256(array):
        raise ValueError("prediction payload checksum mismatch")
    return array.astype(np.float32, copy=True)


def load_combined_npz(path: str | Path, expected_dataset: dict[str, str],
                      expected_times: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if not {"prediction", "times", "variables"}.issubset(archive.files):
            raise ValueError("combined S06 NPZ must contain prediction, times, variables")
        manifest = _read_manifest(archive)
        if manifest.get("experiment") != "S06":
            raise ValueError("combined prediction artifact is not an S06 run")
        return _validate_common(archive["prediction"], archive["times"],
                                archive["variables"].astype(str).tolist(), manifest,
                                expected_dataset, expected_times)


def load_model_prediction_npz(path: str | Path, expected_model_id: str, expected_seed: int,
                              expected_dataset: dict[str, str], expected_times: np.ndarray) -> np.ndarray:
    """Load a manifested individual model prediction such as H03."""
    with np.load(path, allow_pickle=False) as archive:
        required = {"prediction", "times", "variables"}
        if not required.issubset(archive.files):
            raise ValueError(f"model prediction NPZ missing {sorted(required - set(archive.files))}")
        manifest = _read_manifest(archive)
        if manifest.get("model_id") != expected_model_id or int(manifest.get("seed", -1)) != int(expected_seed):
            raise ValueError("model prediction identity or seed mismatch")
        return _validate_common(archive["prediction"], archive["times"],
                                archive["variables"].astype(str).tolist(), manifest,
                                expected_dataset, expected_times)


def load_architecture_means_npz(path: str | Path, expected_dataset: dict[str, str],
                                expected_times: np.ndarray, weights: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        required = {"predictions", "times", "variables", "model_ids"}
        if not required.issubset(archive.files):
            raise ValueError(f"architecture means NPZ missing {sorted(required - set(archive.files))}")
        manifest = _read_manifest(archive)
        if manifest.get("experiment") != "S06" or list(archive["model_ids"].astype(str)) != list(MODEL_IDS):
            raise ValueError("architecture means must be an S06 artifact ordered M1,M2,M3,M4")
        means = np.asarray(archive["predictions"])
        if means.shape != (4, len(expected_times), *GRID_SHAPE, 4) or not np.isfinite(means).all():
            raise ValueError("architecture means tensor has invalid dimensions or values")
        if not np.issubdtype(means.dtype, np.floating):
            raise ValueError("architecture means tensor must use a floating-point dtype")
        if list(archive["variables"].astype(str)) != list(VARIABLES):
            raise ValueError("architecture means variable order mismatch")
        if not np.array_equal(archive["times"].astype(str), expected_times):
            raise ValueError("architecture means timestamps mismatch")
        if manifest.get("dataset_sha256") != expected_dataset:
            raise ValueError("architecture means dataset identity mismatch")
        if manifest.get("timestamp_sha256") != timestamp_sha256(expected_times):
            raise ValueError("architecture means timestamp provenance mismatch")
        if manifest.get("model_order") != list(MODEL_IDS):
            raise ValueError("architecture mean model order mismatch")
        if manifest.get("shape") != list(means.shape[1:]):
            raise ValueError("architecture mean spatial/temporal shape mismatch")
        seed_map = manifest.get("seed_map", {})
        if any(seed_map.get(model) != [0, 1, 2] for model in MODEL_IDS):
            raise ValueError("S06 architecture means must use seeds 0,1,2 for M1–M4")
        if not manifest.get("prediction_sha256"):
            raise ValueError("architecture means manifest lacks a payload checksum")
        if manifest["prediction_sha256"] != array_sha256(means):
            raise ValueError("architecture means payload checksum mismatch")
    w = validate_weights(weights, n_models=4)
    return np.stack([
        np.einsum("m,mtyx->tyx", w[v], means[..., v].astype(np.float64))
        for v in range(4)
    ], axis=-1).astype(np.float32)


def load_s06_individual_npz(directory: str | Path, run_manifest_path: str | Path,
                            expected_dataset: dict[str, str], expected_times: np.ndarray,
                            weights: np.ndarray) -> np.ndarray:
    root = Path(directory)
    run_manifest = json.loads(Path(run_manifest_path).read_text(encoding="utf-8"))
    if run_manifest.get("schema_version") != 1 or run_manifest.get("experiment") != "S06":
        raise ValueError("run manifest must identify schema-version-1 S06")
    if run_manifest.get("dataset_sha256") != expected_dataset:
        raise ValueError("S06 run manifest dataset identity mismatch")
    if run_manifest.get("timestamp_sha256") != timestamp_sha256(expected_times):
        raise ValueError("S06 run manifest timestamps mismatch")
    if run_manifest.get("model_order") != list(MODEL_IDS):
        raise ValueError("S06 run manifest model order mismatch")
    if any(run_manifest.get("seed_map", {}).get(model) != [0, 1, 2] for model in MODEL_IDS):
        raise ValueError("S06 must contain three seeds for each M1–M4 member")
    records = {(r["model_id"], int(r["seed"])): r for r in run_manifest.get("members", [])}
    architecture_means = []
    for model in MODEL_IDS:
        seed_predictions = []
        for seed in S06_SEED_MAP[model]:
            path = root / f"{model}_seed{seed}_predictions.npz"
            record = records.get((model, seed))
            if record is None:
                raise ValueError(f"S06 run manifest lacks member {model}/seed{seed}")
            with np.load(path, allow_pickle=False) as archive:
                if not {"prediction", "times", "variables"}.issubset(archive.files):
                    raise ValueError(f"member NPZ is incomplete: {path.name}")
                manifest = _read_manifest(archive)
                expected_identity = record.get("identity")
                if {k: v for k, v in manifest.items() if k != "prediction_sha256"} != expected_identity:
                    raise ValueError(f"S06 member identity differs from run manifest: {path.name}")
                prediction = _validate_common(archive["prediction"], archive["times"],
                                              archive["variables"].astype(str).tolist(), manifest,
                                              expected_dataset, expected_times)
            seed_predictions.append(prediction)
        architecture_means.append(
            np.mean(np.stack(seed_predictions).astype(np.float64), axis=0).astype(np.float32)
        )
    w = validate_weights(weights, n_models=4)
    return np.stack([
        np.einsum("m,mtyx->tyx", w[v], np.stack([p[..., v] for p in architecture_means]).astype(np.float64))
        for v in range(4)
    ], axis=-1).astype(np.float32)


def load_st01_seeds(paths: dict[int, str | Path], expected_dataset: dict[str, str],
                    expected_times: np.ndarray) -> np.ndarray:
    if set(paths) != set(ST01_SEEDS):
        raise ValueError("ST01 requires prediction files for seeds 0,1,2")
    predictions = []
    for seed in ST01_SEEDS:
        path = Path(paths[seed])
        with np.load(path, allow_pickle=False) as archive:
            if not {"prediction", "times", "variables"}.issubset(archive.files):
                raise ValueError(f"ST01 NPZ missing required arrays: {path.name}")
            manifest = _read_manifest(archive)
            if manifest.get("model_id") != "ST01" or int(manifest.get("seed", -1)) != seed:
                raise ValueError(f"ST01 model/seed identity mismatch: {path.name}")
            prediction = _validate_common(archive["prediction"], archive["times"],
                                          archive["variables"].astype(str).tolist(), manifest,
                                          expected_dataset, expected_times)
        predictions.append(prediction)
    return np.mean(np.stack(predictions).astype(np.float64), axis=0).astype(np.float32)


def _ids_sha256(ids) -> str:
    return sha256_bytes("\n".join(pd.Series(ids).astype(str).tolist()).encode("utf-8"))


def load_submission_csv(path: str | Path, manifest_path: str | Path,
                        expected_dataset: dict[str, str], sample_ids) -> pd.DataFrame:
    path = Path(path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    required = {"schema_version", "dataset_sha256", "variable_order", "row_count",
                "ids_sha256", "submission_sha256"}
    if not required.issubset(manifest):
        raise ValueError("CSV artifact lacks a full provenance sidecar; legacy CSVs are not verified")
    if manifest["schema_version"] != 1 or manifest["dataset_sha256"] != expected_dataset:
        raise ValueError("CSV artifact dataset/schema identity mismatch")
    if manifest["variable_order"] != list(VARIABLES):
        raise ValueError("CSV artifact variables must be ordered RH,T,U,V")
    if sha256_file(path) != manifest["submission_sha256"]:
        raise ValueError("CSV submission checksum mismatch")
    frame = pd.read_csv(path, dtype={"id": str})
    expected = pd.Series(sample_ids).astype(str).reset_index(drop=True)
    if frame.columns.tolist() != ["id", *VARIABLES] or len(frame) != len(expected):
        raise ValueError("CSV has invalid columns or row count")
    if not frame["id"].equals(expected) or _ids_sha256(frame["id"]) != manifest["ids_sha256"]:
        raise ValueError("CSV IDs/order do not exactly match the official sample")
    if manifest["row_count"] != len(frame):
        raise ValueError("CSV sidecar row count mismatch")
    values = frame.loc[:, VARIABLES].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("CSV submission contains NaN or infinity")
    return frame


def blend_submissions(s06: pd.DataFrame, st01: pd.DataFrame,
                      alpha: float | list[float] | np.ndarray = 0.30) -> pd.DataFrame:
    if s06.columns.tolist() != ["id", *VARIABLES] or st01.columns.tolist() != ["id", *VARIABLES]:
        raise ValueError("both submissions must have id,RH,T,U,V columns")
    if not s06["id"].reset_index(drop=True).equals(st01["id"].reset_index(drop=True)):
        raise ValueError("S06 and ST01 submission IDs/order differ")
    a = validate_alpha(alpha)
    first = s06.loc[:, VARIABLES].to_numpy(dtype=np.float64)
    second = st01.loc[:, VARIABLES].to_numpy(dtype=np.float64)
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("submission inputs contain NaN or infinity")
    result = pd.DataFrame({"id": s06["id"].astype(str)})
    result.loc[:, VARIABLES] = (1.0-a[None, :])*first + a[None, :]*second
    return result


def build_submission(sample: pd.DataFrame, times: np.ndarray,
                     prediction: np.ndarray, *, expected_rows: int = 646800) -> pd.DataFrame:
    if sample.columns.tolist() != ["id", *VARIABLES] or len(sample) != expected_rows:
        raise ValueError(f"official sample must have {expected_rows} rows and id,RH,T,U,V columns")
    if sample["id"].astype(str).duplicated().any():
        raise ValueError("official sample IDs must be unique")
    array = np.asarray(prediction)
    if array.shape != (len(times), *GRID_SHAPE, 4) or not np.isfinite(array).all():
        raise ValueError("prediction must be finite with shape (time,70,35,4)")
    parts = sample["id"].astype(str).str.extract(r"^(\d{10})_(\d+)_(\d+)$")
    if parts.isna().any().any():
        raise ValueError("sample ID does not match YYYYMMDDHH_row_col")
    time_lookup = {str(t): i for i, t in enumerate(np.asarray(times).astype(str))}
    time_index = parts[0].map(time_lookup)
    if time_index.isna().any():
        raise ValueError("official sample contains timestamps absent from predictions")
    row = parts[1].astype(int).to_numpy()
    col = parts[2].astype(int).to_numpy()
    if np.any((row < 0) | (row >= GRID_SHAPE[0]) | (col < 0) | (col >= GRID_SHAPE[1])):
        raise ValueError("official sample contains grid coordinates outside 70x35")
    values = array[time_index.to_numpy(dtype=int), row, col]
    result = pd.DataFrame({"id": sample["id"].astype(str).to_numpy()})
    for j, variable in enumerate(VARIABLES):
        result[variable] = np.round(values[:, j], 3)
    if len(result) != expected_rows or not np.isfinite(result.loc[:, VARIABLES].to_numpy()).all():
        raise ValueError("submission failed final row/value validation")
    return result


def submission_sidecar(frame: pd.DataFrame, csv_path: str | Path,
                       dataset_hashes: dict[str, str], *, model_id: str,
                       source_artifact_hashes: dict[str, str]) -> dict:
    csv_path = Path(csv_path)
    return {
        "schema_version": 1,
        "model_id": model_id,
        "dataset_sha256": dataset_hashes,
        "variable_order": list(VARIABLES),
        "row_count": int(len(frame)),
        "ids_sha256": _ids_sha256(frame["id"]),
        "submission_sha256": sha256_file(csv_path),
        "source_artifact_sha256": source_artifact_hashes,
    }
