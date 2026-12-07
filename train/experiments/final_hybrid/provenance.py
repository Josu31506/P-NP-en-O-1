"""Private-file provenance checks for a reconstructed F15 prediction bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_reconstruction_manifest(
    manifest_path: Path,
    *,
    repo_root: Path,
    data_dir: Path,
    prediction_dir: Path,
) -> dict[str, object]:
    """Validate inputs, checkpoint identities and all saved raw prediction NPZs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"schema_version incompatible: {manifest.get('schema_version')}")
    if tuple(manifest.get("variables", ())) != ("RH", "T", "U", "V"):
        raise ValueError("orden de variables incorrecto en el manifiesto")
    config = manifest.get("configuration")
    if not isinstance(config, dict):
        raise ValueError("configuration ausente o inválida")
    config_bytes = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(config_bytes).hexdigest() != manifest.get("configuration_sha256"):
        raise ValueError("hash de configuración inválido")
    if manifest.get("generator", {}).get("module") != "train.experiments.final_ensemble.build_from_models":
        raise ValueError("identidad de módulo generador incompatible")
    checks = {"dataset_sha256": {}, "model_manifest": {}, "checkpoints": {}, "prediction_artifacts": {}}
    model_manifest = repo_root / "models" / "manifest.json"
    if not model_manifest.is_file():
        raise FileNotFoundError(f"falta manifiesto de modelos {model_manifest}")
    checks["model_manifest"]["models/manifest.json"] = sha256_file(model_manifest) == manifest.get("model_manifest_sha256")
    for filename, expected in manifest.get("dataset_sha256", {}).items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"falta fuente de datos {path}")
        actual = sha256_file(path)
        checks["dataset_sha256"][filename] = actual == expected
    for relative, expected in manifest.get("checkpoint_sha256", {}).items():
        path = repo_root / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(f"falta checkpoint {path}")
        actual_sha, actual_size = sha256_file(path), path.stat().st_size
        checks["checkpoints"][relative] = actual_sha == expected["sha256"] and actual_size == expected["bytes"]
    for relative, expected in manifest.get("prediction_artifacts", {}).items():
        path = prediction_dir / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(f"falta artefacto de predicción {path}")
        actual_sha, actual_size = sha256_file(path), path.stat().st_size
        checks["prediction_artifacts"][relative] = actual_sha == expected["sha256"] and actual_size == expected["bytes"]
    submission = manifest.get("submission_csv")
    if not isinstance(submission, dict):
        raise ValueError("manifiesto sin hash de submission CSV")
    if submission:
        submission_path = Path(submission["path"])
        if not submission_path.is_absolute():
            submission_path = repo_root / submission_path
        if not submission_path.is_file():
            raise FileNotFoundError(f"falta submission reconstruida {submission_path}")
        actual_sha, actual_size = sha256_file(submission_path), submission_path.stat().st_size
        checks["submission_csv"] = {
            submission["path"]: actual_sha == submission.get("sha256")
            and actual_size == submission.get("bytes")
        }
    if not manifest.get("checkpoint_sha256") or not manifest.get("prediction_artifacts"):
        raise ValueError("manifiesto sin hashes de checkpoints o predicciones")
    registered = set(manifest["prediction_artifacts"])
    actual = {p.relative_to(prediction_dir).as_posix() for p in prediction_dir.rglob("*.npz")}
    if registered != actual:
        raise ValueError(f"inventario de predicciones no coincide: faltan={sorted(registered-actual)}, extra={sorted(actual-registered)}")
    failed = [f"{group}:{name}" for group, items in checks.items() for name, passed in items.items() if not passed]
    return {"valid": not failed, "checks": checks, "failed": failed,
            "prediction_shape": manifest.get("prediction_shape"),
            "n_prediction_artifacts": len(checks["prediction_artifacts"])}
