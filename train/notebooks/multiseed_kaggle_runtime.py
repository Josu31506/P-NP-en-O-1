"""Runtime cell embedded into the standalone multiseed Kaggle notebook."""

import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train.multiseed_ensemble import (
    MODEL_IDS, VARIABLES, average_seeds, combine_architectures,
    validate_seed_map, validate_weights,
)

PRESET_SEEDS = {
    "S00": {model: [0] for model in MODEL_IDS},
    "S05": {"M1": [0, 1, 2], "M2": [0, 1, 2], "M3": [0], "M4": [0]},
    "S06": {model: [0, 1, 2] for model in MODEL_IDS},
    "S07": {model: [0, 1, 2] for model in MODEL_IDS},
}
if EXPERIMENT == "CUSTOM":
    seed_mapping = MODEL_SEEDS_CUSTOM
elif EXPERIMENT in PRESET_SEEDS:
    seed_mapping = PRESET_SEEDS[EXPERIMENT]
else:
    raise ValueError(f"unknown EXPERIMENT={EXPERIMENT}")
seed_mapping = validate_seed_map(seed_mapping)
if EXPERIMENT == "S07":
    ARCHITECTURE_WEIGHTS = [0.25] * 4
if EXPERIMENT in {"S00", "S05", "S06"} and not USE_PRIVATE_E05_WEIGHTS:
    raise ValueError("Enter the frozen private E05 weights in this Kaggle copy before running S00/S05/S06")
weights = validate_weights(np.asarray(ARCHITECTURE_WEIGHTS, dtype=np.float64), n_models=4)
if [spec["id"] for spec in MODEL_SPECS] != list(MODEL_IDS):
    raise ValueError("MODEL_SPECS must be ordered M1, M2, M3, M4")
if [spec["id"] for spec in MODEL_SPECS] != ["M1", "M2", "M3", "M4"]:
    raise ValueError("architecture order must be M1,M2,M3,M4")

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


DATA_HASHES = {
    name: _sha256_file(DATA_DIR / name)
    for name in ("train.npz", "test.npz", "static.npz", "sample_submission.csv")
}
times = test_split.times.astype(str)
time_hash = hashlib.sha256("\n".join(times).encode("utf-8")).hexdigest()
if DEVICE == "cuda":
    print(f"[device] CUDA available=True; device={torch.cuda.get_device_name(0)}; "
          f"torch={torch.__version__}; cuda={torch.version.cuda}", flush=True)
else:
    print(f"[device] CUDA available={torch.cuda.is_available()}; device=CPU; torch={torch.__version__}", flush=True)


def _identity(spec: dict, seed: int, config: dict) -> dict:
    config_json = json.dumps(config, sort_keys=True, separators=(",", ":"))
    identity = {
        "schema_version": 1,
        "model_id": spec["id"],
        "model_name": spec["name"],
        "seed": int(seed),
        "config": config,
        "config_sha256": hashlib.sha256(config_json.encode("utf-8")).hexdigest(),
        "dataset_sha256": DATA_HASHES,
        "timestamp_count": len(times),
        "timestamp_first": str(times[0]),
        "timestamp_last": str(times[-1]),
        "timestamp_sha256": time_hash,
        "shape": [len(times), 70, 35, 4],
        "dtype": "float32",
        "variable_order": list(VARIABLES),
    }
    identity["artifact_id"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return identity


def _read_prediction(path: Path, expected: dict) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as archive:
        prediction = np.asarray(archive["prediction"], dtype=np.float32)
        saved_times = archive["times"].astype(str)
        variables = archive["variables"].astype(str).tolist()
        manifest = json.loads(str(archive["manifest_json"].item()))
    if {key: value for key, value in manifest.items() if key != "prediction_sha256"} != expected:
        raise ValueError(f"model/seed/config/data identity mismatch: {path.name}")
    if prediction.shape != tuple(expected["shape"]) or not np.isfinite(prediction).all():
        raise ValueError(f"invalid prediction tensor in {path.name}")
    if not np.array_equal(saved_times, times) or variables != list(VARIABLES):
        raise ValueError(f"timestamp or RH,T,U,V order mismatch in {path.name}")
    payload_hash = hashlib.sha256(np.ascontiguousarray(prediction).tobytes()).hexdigest()
    if payload_hash != manifest["prediction_sha256"]:
        raise ValueError(f"prediction checksum mismatch in {path.name}")
    return prediction, manifest


if MODE not in {"train", "combine_saved_predictions"}:
    raise ValueError(f"unknown MODE={MODE}")
if MODE == "combine_saved_predictions" and not SAVE_INDIVIDUAL_PREDICTIONS:
    raise ValueError("saved-prediction mode requires SAVE_INDIVIDUAL_PREDICTIONS=True")

member_records = []
architecture_means = []
total_members = sum(len(seed_mapping[spec["id"]]) for spec in MODEL_SPECS)
completed_members = 0
run_started = time.perf_counter()
for spec in MODEL_SPECS:
    model_id = spec["id"]
    seed_predictions = []
    for seed in seed_mapping[model_id]:
        member_started = time.perf_counter()
        print(f"[member {completed_members + 1}/{total_members}] {model_id} seed={seed} start", flush=True)
        config = dict(spec["config"])
        config.update(seed=int(seed), device=DEVICE, val_frac=0.0)
        identity = _identity(spec, seed, config)
        output_path = RUN_DIR / f"{model_id}_seed{seed}_predictions.npz"
        prediction = None
        fit_seconds = None
        cache_status = "trained"

        # During a training run, compatible completed seeds are reused. When
        # saving is disabled, there is no path lookup: this seed is trained once
        # and its in-memory prediction proceeds directly to aggregation.
        if MODE == "combine_saved_predictions":
            prediction, _ = _read_prediction(output_path, identity)
            cache_status = "reused"
        elif MODE == "train" and SAVE_INDIVIDUAL_PREDICTIONS and output_path.exists():
            try:
                prediction, _ = _read_prediction(output_path, identity)
                cache_status = "reused"
            except (KeyError, OSError, ValueError):
                if not RETRAIN_INCOMPATIBLE:
                    raise

        if prediction is None:
            cls = getattr(importlib.import_module(spec["module"]), spec["class"])
            model = cls(**config)
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model.fit(train_split)
            fit_seconds = time.perf_counter() - started
            prediction = np.asarray(model.predict(test_split), dtype=np.float32)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            if prediction.shape != tuple(identity["shape"]) or not np.isfinite(prediction).all():
                raise ValueError(f"invalid prediction array for {model_id}/seed{seed}")
            peak_vram_bytes = torch.cuda.max_memory_allocated() if DEVICE == "cuda" else None
            if SAVE_INDIVIDUAL_PREDICTIONS:
                manifest = {
                    **identity,
                    "prediction_sha256": hashlib.sha256(
                        np.ascontiguousarray(prediction).tobytes()
                    ).hexdigest(),
                }
                np.savez_compressed(
                    output_path,
                    prediction=prediction,
                    times=times,
                    variables=np.array(VARIABLES),
                    manifest_json=np.array(json.dumps(manifest, sort_keys=True)),
                )
                print(f"[saved] prediction={output_path}", flush=True)
            if SAVE_PRIVATE_CHECKPOINTS:
                checkpoint_path = RUN_DIR / f"{model_id}_seed{seed}.pt"
                model.save(checkpoint_path)
                print(f"[saved] checkpoint={checkpoint_path}", flush=True)
            del model
        else:
            peak_vram_bytes = None

        if cache_status == "reused":
            print(f"[member {completed_members + 1}/{total_members}] {model_id} seed={seed} "
                  f"reused saved predictions", flush=True)
        else:
            print(f"[member {completed_members + 1}/{total_members}] {model_id} seed={seed} "
                  f"training finished fit_s={fit_seconds:.1f} "
                  f"peak_vram_mib={None if peak_vram_bytes is None else round(peak_vram_bytes / 2**20, 1)}",
                  flush=True)
        if cache_status == "reused" and SAVE_INDIVIDUAL_PREDICTIONS:
            print(f"[available] prediction={output_path}", flush=True)
        completed_members += 1
        print(f"[member {completed_members}/{total_members}] {model_id} seed={seed} done "
              f"elapsed_s={time.perf_counter()-member_started:.1f} "
              f"cumulative_s={time.perf_counter()-run_started:.1f}", flush=True)
        seed_predictions.append(prediction)
        member_records.append({
            "model_id": model_id,
            "model_name": spec["name"],
            "seed": int(seed),
            "cache_status": cache_status,
            "fit_seconds": fit_seconds,
            "peak_vram_bytes": peak_vram_bytes,
            "identity": identity,
        })
    architecture_means.append(average_seeds(seed_predictions))

# Apply member weights only after seed averaging. A 1-D vector is shared across
# variables; a (4,M) matrix uses rows RH,T,U,V and columns M1,M2,M3,M4.
prediction = combine_architectures(architecture_means, weights)
if prediction.shape != (len(test_split), 70, 35, 4) or not np.isfinite(prediction).all():
    raise ValueError("invalid combined prediction tensor")

if SAVE_INDIVIDUAL_PREDICTIONS:
    architecture_array = np.stack(architecture_means).astype(np.float32)
    means_manifest = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "model_order": list(MODEL_IDS),
        "seed_map": {key: list(value) for key, value in seed_mapping.items()},
        "dataset_sha256": DATA_HASHES,
        "timestamp_sha256": time_hash,
        "variable_order": list(VARIABLES),
        "shape": list(architecture_means[0].shape),
        "prediction_sha256": hashlib.sha256(
            np.ascontiguousarray(architecture_array).tobytes()
        ).hexdigest(),
    }
    np.savez_compressed(
        RUN_DIR / f"{EXPERIMENT}_architecture_seed_means.npz",
        predictions=architecture_array,
        times=times,
        variables=np.array(VARIABLES),
        model_ids=np.array(MODEL_IDS),
        manifest_json=np.array(json.dumps(means_manifest, sort_keys=True)),
    )
    if EXPERIMENT == "S06":
        combined_manifest = {
            "schema_version": 1, "experiment": "S06", "model_order": list(MODEL_IDS),
            "seed_map": {key: list(value) for key, value in seed_mapping.items()},
            "architecture_weights": weights.tolist(), "dataset_sha256": DATA_HASHES,
            "timestamp_sha256": time_hash, "timestamp_count": len(times),
            "variable_order": list(VARIABLES), "shape": list(prediction.shape),
            "prediction_sha256": hashlib.sha256(np.ascontiguousarray(prediction).tobytes()).hexdigest(),
        }
        combined_path = RUN_DIR / "S06_combined_predictions.npz"
        np.savez_compressed(combined_path, prediction=prediction, times=times,
                            variables=np.array(VARIABLES),
                            manifest_json=np.array(json.dumps(combined_manifest, sort_keys=True)))
        print(f"[saved] combined_prediction={combined_path}", flush=True)

parts = sample.id.astype(str).str.extract(r"^(\d{10})_(\d+)_(\d+)$")
time_positions = {str(value): index for index, value in enumerate(times)}
time_index = parts[0].map(time_positions)
if parts.isna().any().any() or time_index.isna().any():
    raise ValueError("sample IDs do not align with test timestamps")
row = parts[1].astype(int).to_numpy()
column = parts[2].astype(int).to_numpy()
if np.any((row < 0) | (row >= 70) | (column < 0) | (column >= 35)):
    raise ValueError("sample grid coordinates are out of range")
submission = pd.DataFrame({"id": sample.id.astype(str)})
for variable_index, variable in enumerate(VARIABLES):
    submission[variable] = np.round(
        prediction[time_index.to_numpy(dtype=int), row, column, variable_index], 3
    )
if len(submission) != 646800 or not submission.id.is_unique:
    raise ValueError("submission must contain 646800 unique IDs")
if not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
    raise ValueError("submission contains non-finite values")
submission.to_csv(OUTPUT_CSV, index=False)
csv_sha256 = _sha256_file(Path(OUTPUT_CSV))
ids_sha256 = hashlib.sha256("\n".join(submission.id.astype(str)).encode("utf-8")).hexdigest()
submission_sidecar = {
    "schema_version": 1, "model_id": EXPERIMENT, "dataset_sha256": DATA_HASHES,
    "variable_order": list(VARIABLES), "row_count": int(len(submission)),
    "ids_sha256": ids_sha256, "submission_sha256": csv_sha256,
}
Path(OUTPUT_CSV + ".manifest.json").write_text(
    json.dumps(submission_sidecar, indent=2, sort_keys=True), encoding="utf-8")
print(f"[saved] submission={OUTPUT_CSV}; rows={len(submission)}", flush=True)
print(f"[saved] submission_manifest={OUTPUT_CSV}.manifest.json", flush=True)

run_manifest = {
    "schema_version": 1,
    "experiment": EXPERIMENT,
    "mode": MODE,
    "model_order": list(MODEL_IDS),
    "variable_order": list(VARIABLES),
    "seed_map": {key: list(value) for key, value in seed_mapping.items()},
    "architecture_weights": weights.tolist(),
    "dataset_sha256": DATA_HASHES,
    "timestamp_count": len(times),
    "timestamp_first": str(times[0]),
    "timestamp_last": str(times[-1]),
    "timestamp_sha256": time_hash,
    "members": member_records,
}
(RUN_DIR / f"{EXPERIMENT}_run_manifest.json").write_text(
    json.dumps(run_manifest, indent=2, sort_keys=True), encoding="utf-8"
)
print({"submission": OUTPUT_CSV, "experiment": EXPERIMENT, "mode": MODE,
       "seed_map": run_manifest["seed_map"], "weights_shape": list(weights.shape)})
