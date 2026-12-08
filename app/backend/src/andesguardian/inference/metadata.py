"""Carga y validación estricta de manifiestos y procedencia del modelo."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path


class ModelManifestError(ValueError):
    """Manifiesto ausente, incompleto o incompatible con el contrato."""


@dataclass(frozen=True)
class ModelManifest:
    path: Path
    data: dict
    checkpoint: Path

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def version(self) -> str:
        return self.data["version"]

    @property
    def architecture(self) -> str:
        return self.data["architecture"]

    @property
    def status(self) -> str:
        return self.data["status"]

    @property
    def window_hours(self) -> int:
        return self.data["input"]["temporalWindowHours"]

    @property
    def adapter(self) -> str:
        return self.data["adapter"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ModelManifestError(message)


def validate_manifest_data(data: object) -> dict:
    _require(isinstance(data, dict), "Model manifest must be a JSON object")
    required = {
        "schemaVersion", "name", "version", "architecture", "status",
        "trainingRevision", "adapter", "checkpoint", "config", "input",
        "staticVariables", "preprocessing", "normalization", "output",
    }
    _require(required <= data.keys(), f"Model manifest missing fields: {sorted(required - data.keys())}")
    _require(data["schemaVersion"] == "1", "Unsupported model manifest schemaVersion")
    for field in ("name", "version", "architecture", "adapter"):
        _require(isinstance(data[field], str) and bool(data[field].strip()), f"{field} must be a non-empty string")
    _require(isinstance(data["status"], str) and data["status"] in {"provisional", "final"}, "status must be provisional or final")
    _require(bool(re.fullmatch(r"[0-9a-fA-F]{7,40}", str(data["trainingRevision"]))), "trainingRevision must be a Git commit hash")
    _require(isinstance(data["checkpoint"], dict), "checkpoint must be an object")
    checkpoint = data["checkpoint"]
    _require(isinstance(checkpoint.get("path"), str) and bool(checkpoint["path"]), "checkpoint.path is required")
    rel = Path(checkpoint["path"])
    _require(not rel.is_absolute() and ".." not in rel.parts, "checkpoint.path must stay inside the manifest directory")
    _require(bool(re.fullmatch(r"[0-9a-f]{64}", str(checkpoint.get("sha256", "")))), "checkpoint.sha256 must be a lowercase SHA-256")
    _require(checkpoint.get("format") in {
        "safetensors", "torch_state_dict_weights_only", "json_bundle_manifest"
    }, "Unsafe or unsupported checkpoint format")
    _require(isinstance(data["config"], dict), "config must be an object")
    _require(isinstance(data["input"], dict), "input must be an object")
    inp = data["input"]
    _require(inp.get("variables") == ["RH", "T", "U", "V"], "input.variables must preserve RH,T,U,V order")
    _require(inp.get("units") == {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}, "input.units do not match the official GFS contract")
    _require(inp.get("gridShape") == [17, 13], "input.gridShape must be [17,13]")
    _require(inp.get("latitudeOrder") == "north_to_south", "GFS input latitudeOrder must be north_to_south")
    _require(isinstance(inp.get("temporalWindowHours"), int) and inp["temporalWindowHours"] > 0, "input.temporalWindowHours must be a positive integer")
    _require(inp.get("gapPolicy") in {"omit", "repeat_current"}, "gapPolicy must be omit or repeat_current")
    _require(isinstance(data["staticVariables"], list) and all(isinstance(x, str) for x in data["staticVariables"]), "staticVariables must be a list of names")
    artifacts = data.get("staticArtifacts", [])
    _require(isinstance(artifacts, list), "staticArtifacts must be a list")
    for artifact in artifacts:
        _require(isinstance(artifact, dict) and isinstance(artifact.get("path"), str), "static artifact needs a relative path")
        artifact_path = Path(artifact["path"])
        _require(not artifact_path.is_absolute() and ".." not in artifact_path.parts, "static artifact path must stay inside the manifest directory")
        _require(artifact.get("format") == "npz", "Only safe NumPy NPZ static artifacts are supported")
        _require(bool(re.fullmatch(r"[0-9a-f]{64}", str(artifact.get("sha256", "")))), "static artifact sha256 must be a lowercase SHA-256")
        _require(isinstance(artifact.get("arrays"), dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in artifact["arrays"].items()), "static artifact arrays must map product variable names to NPZ keys")
    _require(isinstance(data["preprocessing"], dict) and bool(data["preprocessing"].get("id")), "preprocessing.id must identify the training preprocessing")
    _require(isinstance(data["normalization"], dict) and bool(data["normalization"].get("source")), "normalization.source must document where fixed training statistics are stored")
    _require(isinstance(data["output"], dict), "output must be an object")
    out = data["output"]
    _require(out.get("variables") == ["RH", "T", "U", "V"], "output.variables must use RH,T,U,V order")
    _require(out.get("units") == {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}, "output.units do not match the product contract")
    _require(out.get("gridShape") == [70, 35], "output.gridShape must be [70,35]")
    _require(out.get("latitudeOrder") == "south_to_north", "WRF output latitudeOrder must be south_to_north")
    if "kaggleSubmission" in data:
        _require(isinstance(data["kaggleSubmission"], dict), "kaggleSubmission must be an object")
    return data


def load_model_manifest(path: str | Path, *, verify_checkpoint: bool = True) -> ModelManifest:
    manifest_path = Path(path).resolve()
    try:
        data = validate_manifest_data(json.loads(manifest_path.read_text(encoding="utf-8")))
    except OSError as exc:
        raise ModelManifestError(f"Cannot read model manifest {manifest_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ModelManifestError(f"Invalid JSON in model manifest {manifest_path}: {exc}") from exc
    checkpoint = (manifest_path.parent / data["checkpoint"]["path"]).resolve()
    _require(checkpoint.is_relative_to(manifest_path.parent), "checkpoint.path resolves outside the manifest directory")
    if verify_checkpoint:
        if not checkpoint.is_file():
            raise ModelManifestError(f"Checkpoint is missing: {checkpoint}")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != data["checkpoint"]["sha256"]:
            raise ModelManifestError(f"Checkpoint SHA-256 mismatch: expected {data['checkpoint']['sha256']}, got {digest}")
        for artifact in data.get("staticArtifacts", []):
            artifact_path = (manifest_path.parent / artifact["path"]).resolve()
            _require(artifact_path.is_relative_to(manifest_path.parent), "static artifact path resolves outside the manifest directory")
            if not artifact_path.is_file():
                raise ModelManifestError(f"Static artifact is missing: {artifact_path}")
            artifact_digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            if artifact_digest != artifact["sha256"]:
                raise ModelManifestError(f"Static artifact SHA-256 mismatch: {artifact_path}")
    return ModelManifest(manifest_path, data, checkpoint)
