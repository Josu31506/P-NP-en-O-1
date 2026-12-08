from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import shutil
import uuid

from andesguardian.export.weather_json import export_live
from andesguardian.geography.official_grid import export_geography, load_static
from andesguardian.inference.metadata import load_model_manifest
from andesguardian.inference.registry import AdapterRegistry
from andesguardian.inference.runtime import run_inference
from andesguardian.biodiversity.gbif import export_exposure, update_occurrences

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STATIC = os.getenv("ANDES_STATIC_NPZ", str(PROJECT_ROOT / "data" / "static.npz"))
DEFAULT_LIVE = os.getenv("ANDES_LIVE_DIR", str(PROJECT_ROOT / "frontend" / "public" / "data" / "live"))
DEFAULT_MODEL_MANIFEST = os.getenv("ANDES_MODEL_MANIFEST", "model.json")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="andesguardian")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect")
    inspect.add_argument("--static", default=DEFAULT_STATIC)

    geography = sub.add_parser("export-geography")
    geography.add_argument("--static", default=DEFAULT_STATIC)
    geography.add_argument("--output", default=f"{DEFAULT_LIVE}/geography")

    update = sub.add_parser("update")
    update.add_argument("--static", default=DEFAULT_STATIC)
    update.add_argument("--output", default=DEFAULT_LIVE)
    update.add_argument(
        "--cache",
        default=os.getenv("ANDES_CACHE_DIR", str(Path.home() / ".cache" / "andesguardian")),
    )
    update.add_argument("--hours", type=int, default=24)
    update.add_argument("--past-hours", type=int, default=2)
    update.add_argument("--ttl", type=int, default=3600)
    update.add_argument("--cell-selection", choices=["land", "nearest"], default=None)
    update.add_argument("--elevation", choices=["auto", "nan"], default="auto")
    update.add_argument("--model-manifest", default=None)
    update.add_argument("--history-hdf", default=os.getenv("ANDES_HISTORICAL_HDF"))
    update.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    update.add_argument("--batch-size", type=int, default=8)

    refresh = sub.add_parser("refresh", help="Build and atomically publish one complete live-data release")
    refresh.add_argument("--static", default=DEFAULT_STATIC)
    refresh.add_argument("--output", default=DEFAULT_LIVE)
    refresh.add_argument("--cache", default=os.getenv("ANDES_CACHE_DIR", str(Path.home() / ".cache" / "andesguardian")))
    refresh.add_argument("--hours", type=int, default=24)
    refresh.add_argument("--past-hours", type=int, default=2)
    refresh.add_argument("--ttl", type=int, default=3600)
    refresh.add_argument("--cell-selection", choices=["land", "nearest"], default=None)
    refresh.add_argument("--elevation", choices=["auto", "nan"], default="auto")
    refresh.add_argument("--model-manifest", default=None)
    refresh.add_argument("--history-hdf", default=os.getenv("ANDES_HISTORICAL_HDF"))
    refresh.add_argument("--refresh-gbif", action="store_true", help="Explicitly query GBIF rather than reuse sanitized cached records")
    refresh.add_argument("--gbif-cache", default=os.getenv("ANDES_GBIF_CACHE", str(Path.home() / ".cache" / "andesguardian" / "gbif")))
    refresh.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    refresh.add_argument("--batch-size", type=int, default=8)

    biodiversity = sub.add_parser("update-biodiversity")
    biodiversity.add_argument("--static", default=DEFAULT_STATIC)
    biodiversity.add_argument("--gfs", default=f"{DEFAULT_LIVE}/gfs.json")
    biodiversity.add_argument("--output", default=f"{DEFAULT_LIVE}/biodiversity")
    biodiversity.add_argument("--cache", default=os.getenv("ANDES_GBIF_CACHE", str(Path.home() / ".cache" / "andesguardian" / "gbif")))
    biodiversity.add_argument("--refresh", action="store_true", help="Ignore cached GBIF responses and perform a fresh query")

    model_inspect = sub.add_parser("inspect-model")
    model_inspect.add_argument("--manifest", default=DEFAULT_MODEL_MANIFEST)

    check = sub.add_parser("check-model")
    check.add_argument("--manifest", default=DEFAULT_MODEL_MANIFEST)

    infer = sub.add_parser("infer")
    infer.add_argument("--manifest", default=DEFAULT_MODEL_MANIFEST)
    infer.add_argument("--gfs", default=f"{DEFAULT_LIVE}/gfs.json")
    infer.add_argument("--static", default=DEFAULT_STATIC)
    infer.add_argument("--output", default=DEFAULT_LIVE)
    infer.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    infer.add_argument("--batch-size", type=int, default=8)
    return parser


def _inspect_model(path: str) -> dict:
    registry = AdapterRegistry()
    manifest_path = Path(path)
    if not manifest_path.is_file():
        return {
            "available": False,
            "manifest": str(manifest_path),
            "reason": "model manifest is not configured",
            "registeredAdapters": registry.names(),
        }
    model = load_model_manifest(manifest_path, verify_checkpoint=False)
    checkpoint_exists = model.checkpoint.is_file()
    observed_hash = (
        hashlib.sha256(model.checkpoint.read_bytes()).hexdigest()
        if checkpoint_exists
        else None
    )
    adapter_installed = model.adapter in registry.names()
    hash_valid = observed_hash == model.data["checkpoint"]["sha256"]
    static_artifacts_valid = True
    for artifact in model.data.get("staticArtifacts", []):
        artifact_path = (model.path.parent / artifact["path"]).resolve()
        valid = (
            artifact_path.is_relative_to(model.path.parent)
            and artifact_path.is_file()
            and hashlib.sha256(artifact_path.read_bytes()).hexdigest() == artifact["sha256"]
        )
        static_artifacts_valid = static_artifacts_valid and valid
    return {
        "available": checkpoint_exists and hash_valid and adapter_installed and static_artifacts_valid,
        "name": model.name,
        "version": model.version,
        "architecture": model.architecture,
        "status": model.status,
        "trainingRevision": model.data["trainingRevision"],
        "checkpoint": str(model.checkpoint),
        "checkpointExists": checkpoint_exists,
        "checkpointHashValid": hash_valid,
        "staticArtifactsValid": static_artifacts_valid,
        "checkpointSha256": model.data["checkpoint"]["sha256"],
        "windowHours": model.window_hours,
        "staticVariables": model.data["staticVariables"],
        "adapter": model.adapter,
        "adapterInstalled": adapter_installed,
        "registeredAdapters": registry.names(),
    }


def _cached_occurrences(output: Path, static_path: str | Path) -> dict | None:
    """Load only hash-verified, already-sanitized occurrence data."""
    root_manifest = output / "manifest.json"
    try:
        root = json.loads(root_manifest.read_text(encoding="utf-8"))
        static_digest = hashlib.sha256(Path(static_path).read_bytes()).hexdigest()
        if root.get("geography", {}).get("staticSha256") != static_digest:
            return None
        active = root.get("activeRelease")
        if active is not None:
            if not isinstance(active, str) or not active.startswith("releases/") or ".." in Path(active).parts:
                return None
            base = output / active
        else:
            base = output
        bio = base / "biodiversity"
        manifest = json.loads((bio / "biodiversity-manifest.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256((bio / "occurrences.json").read_bytes()).hexdigest()
        if digest != manifest.get("files", {}).get("occurrences.json"):
            return None
        payload = json.loads((bio / "occurrences.json").read_text(encoding="utf-8"))
        if payload.get("metadata", {}).get("coordinatesWithheld") is not True:
            return None
        return payload
    except (OSError, ValueError, TypeError):
        return None


def _empty_occurrences() -> dict:
    from datetime import datetime, timezone
    from andesguardian.biodiversity.gbif import SPECIES
    return {"metadata": {
        "schemaVersion": "1", "source": "GBIF occurrence API; no verified cached records",
        "acquiredAt": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "coordinatesWithheld": True, "rawCounts": {item["id"]: 0 for item in SPECIES},
        "eligibleRecordsBySpecies": {}, "rejectedCounts": {}, "retainedRecords": 0,
        "cellAssociatedRecords": 0, "cacheHits": 0, "status": "unavailable",
    }, "occurrences": []}


def _publish_release(args) -> dict:
    """Build products in isolation and atomically switch the frontend manifest."""
    output = Path(args.output).resolve()
    releases = output / "releases"
    # Keep incomplete output outside the frontend's watched public tree. On
    # Windows a dev server/file watcher may deny renaming watched directories.
    staging_root = output.parent / f".{output.name}-staging"
    releases.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    release_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
    stage = staging_root / release_id
    final = releases / release_id
    stage.mkdir()
    try:
        gfs_manifest = export_live(
            args.static, stage, args.cache, args.hours, args.past_hours, args.ttl,
            cell_selection=args.cell_selection,
            elevation=None if args.elevation == "auto" else args.elevation,
            history_hdf=args.history_hdf,
        )
        live_manifest = stage / "manifest.json"
        model_status = None
        try:
            model_status = _inspect_model(args.model_manifest) if args.model_manifest else None
        except (OSError, ValueError, KeyError) as exc:
            model_status = {"available": False, "reason": f"Configured model could not be verified: {exc}"}
        if args.model_manifest and model_status and model_status.get("available"):
            run_inference(args.model_manifest, stage / "gfs.json", args.static, stage,
                          device=args.device, batch_size=args.batch_size)
        elif model_status:
            current = json.loads(live_manifest.read_text(encoding="utf-8"))
            current["aiModel"] = {"available": False, "reason": model_status.get("reason", "Checkpoint or adapter verification failed.")}
            live_manifest.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")

        if args.refresh_gbif:
            occurrences = update_occurrences(args.static, stage / "biodiversity", args.gbif_cache,
                                             cache_ttl_seconds=0)
        else:
            occurrences = _cached_occurrences(output, args.static) or _empty_occurrences()
        ai_path = stage / "ai.json"
        exposure = export_exposure(occurrences, stage / "gfs.json", stage / "biodiversity",
                                   ai_path if ai_path.is_file() else None)

        manifest = json.loads(live_manifest.read_text(encoding="utf-8"))
        manifest["releaseId"] = release_id
        manifest["publishedAt"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        manifest["retention"] = "Previous complete releases are retained; root manifest identifies the active release."
        # Directory rename is denied on some Windows file-watcher setups.
        # Copy into a unique, inactive release directory; the root manifest is
        # still switched only after the full copy succeeds.
        shutil.copytree(stage, final)
        shutil.rmtree(stage)
        # The root manifest is the sole publication marker. Until this replace,
        # clients continue reading the previous complete release.
        manifest["activeRelease"] = f"releases/{release_id}"
        temp_manifest = output / f"manifest.{release_id}.tmp"
        temp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_manifest, output / "manifest.json")
        return {"releaseId": release_id, "activeRelease": manifest["activeRelease"],
                "gfsForecastId": manifest["datasetId"], "aiAvailable": manifest.get("availability", {}).get("ai", False),
                "biodiversityStatus": exposure["exposure"]["metadata"]["status"],
                "recordsRetained": exposure["manifest"]["recordsRetained"], "manifest": manifest}
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        if final.exists():
            shutil.rmtree(final)
        raise


def _publish_biodiversity_release(args) -> dict:
    """Refresh GBIF products against the active forecast without mutating it."""
    output = Path(args.output).resolve().parent
    root_path = output / "manifest.json"
    root = json.loads(root_path.read_text(encoding="utf-8"))
    active = root.get("activeRelease")
    if active is not None and (not isinstance(active, str) or not active.startswith("releases/") or ".." in Path(active).parts):
        raise ValueError("Active release path in manifest is invalid")
    source = output / active if active else output
    stage_root = output.parent / f".{output.name}-staging"
    stage_root.mkdir(parents=True, exist_ok=True)
    releases = output / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    release_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    stage, final = stage_root / release_id, releases / release_id
    stage.mkdir()
    try:
        # Copy only files listed in the active integrity manifest.
        for relative, expected in root.get("files", {}).items():
            rel = Path(relative)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe active-manifest file path: {relative}")
            src, dst = source / rel, stage / rel
            if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Active release file failed hash verification: {relative}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        active_manifest = source / "manifest.json"
        if not active_manifest.is_file():
            raise ValueError("Active release has no manifest.json")
        shutil.copy2(active_manifest, stage / "manifest.json")
        gfs = stage / "gfs.json"
        supplied_gfs = Path(args.gfs).resolve()
        if supplied_gfs.is_file() and supplied_gfs != gfs:
            if hashlib.sha256(supplied_gfs.read_bytes()).hexdigest() != root.get("files", {}).get("gfs.json"):
                raise ValueError("--gfs does not match the active forecast SHA-256")
        occurrences = update_occurrences(
            args.static, stage / "biodiversity", args.cache,
            cache_ttl_seconds=0 if args.refresh else 86400,
        )
        ai_path = stage / "ai.json"
        result = export_exposure(occurrences, gfs, stage / "biodiversity", ai_path if ai_path.is_file() else None)
        manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
        manifest["releaseId"] = release_id
        manifest["publishedAt"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        manifest["activeRelease"] = f"releases/{release_id}"
        shutil.copytree(stage, final)
        shutil.rmtree(stage)
        temp = output / f"manifest.{release_id}.tmp"
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, root_path)
        return {"releaseId": release_id, "activeRelease": manifest["activeRelease"],
                "forecastId": manifest["datasetId"], "recordsRetrieved": result["manifest"]["recordsRetrieved"],
                "recordsRetained": result["manifest"]["recordsRetained"],
                "exposureStatus": result["exposure"]["metadata"]["status"]}
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        if final.exists():
            shutil.rmtree(final)
        raise


def main() -> None:
    args = _parser().parse_args()
    if args.command == "inspect":
        arrays = load_static(args.static)
        summary = {
            name: {
                "shape": value.shape,
                "dtype": str(value.dtype),
                "min": float(value.min()) if value.size and value.dtype.kind in "fiu" else None,
                "max": float(value.max()) if value.size and value.dtype.kind in "fiu" else None,
            }
            for name, value in arrays.items()
        }
        print(json.dumps(summary, indent=2))
        return
    if args.command == "export-geography":
        print(json.dumps(export_geography(args.static, args.output), indent=2))
        return
    if args.command == "refresh":
        print(json.dumps(_publish_release(args), ensure_ascii=False, indent=2))
        return
    if args.command == "update-biodiversity":
        print(json.dumps(_publish_biodiversity_release(args), ensure_ascii=False, indent=2))
        return
    if args.command == "inspect-model":
        print(json.dumps(_inspect_model(args.manifest), indent=2))
        return
    if args.command == "check-model":
        model = load_model_manifest(args.manifest)
        registry = AdapterRegistry()
        adapter = registry.create(model)
        state = registry.load_checkpoint(model)
        adapter.load(model, state, "cpu")
        adapter.eval()
        print(json.dumps({
            "available": True,
            "name": model.name,
            "checkpointSha256": model.data["checkpoint"]["sha256"],
            "adapter": model.adapter,
            "adapterValid": True,
            "loadOnCpu": True,
        }, indent=2))
        return
    if args.command == "infer":
        result = run_inference(
            args.manifest, args.gfs, args.static, args.output,
            device=args.device, batch_size=args.batch_size,
        )
        print(json.dumps(result, indent=2))
        return

    model = load_model_manifest(args.model_manifest) if args.model_manifest else None
    past_hours = max(args.past_hours, model.window_hours - 1) if model else args.past_hours
    manifest = export_live(
        args.static,
        args.output,
        args.cache,
        args.hours,
        past_hours,
        args.ttl,
        cell_selection=args.cell_selection,
        elevation=None if args.elevation == "auto" else args.elevation,
        history_hdf=args.history_hdf,
    )
    result = {"gfsManifest": manifest}
    if model:
        result["aiInference"] = run_inference(
            args.model_manifest,
            Path(args.output) / "gfs.json",
            args.static,
            args.output,
            device=args.device,
            batch_size=args.batch_size,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
