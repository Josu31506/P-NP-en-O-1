import hashlib
import json

import pytest

from andesguardian import cli


def _args(tmp_path):
    class Args:
        output = str(tmp_path / "live")
        static = str(tmp_path / "static.npz")
        cache = str(tmp_path / "cache")
        hours = 24
        past_hours = 2
        ttl = 3600
        cell_selection = None
        elevation = "auto"
        history_hdf = None
        model_manifest = None
        refresh_gbif = False
        gbif_cache = str(tmp_path / "gbif-cache")
        device = "cpu"
        batch_size = 1
    return Args()


def test_refresh_switches_manifest_only_after_complete_release(tmp_path, monkeypatch):
    args = _args(tmp_path)
    output = tmp_path / "live"
    old = output / "releases" / "previous"
    old.mkdir(parents=True)
    (output / "manifest.json").write_text(json.dumps({"activeRelease": "releases/previous", "datasetId": "old"}))

    def fake_export(static, stage, *args, **kwargs):
        (stage / "gfs.json").write_text("{}")
        (stage / "manifest.json").write_text(json.dumps({"datasetId": "gfs-new", "files": {"gfs.json": "0"*64}, "availability": {"ai": False}}))
        return {"datasetId": "gfs-new"}

    def fake_exposure(occ, gfs, bio, ai):
        bio.mkdir(parents=True)
        (bio / "biodiversity-manifest.json").write_text("{}")
        return {"manifest": {"recordsRetained": 0}, "exposure": {"metadata": {"status": "unavailable"}}}

    monkeypatch.setattr(cli, "export_live", fake_export)
    monkeypatch.setattr(cli, "export_exposure", fake_exposure)
    result = cli._publish_release(args)
    root = json.loads((output / "manifest.json").read_text())
    assert root["activeRelease"] == result["activeRelease"]
    assert root["datasetId"] == "gfs-new"
    assert (output / root["activeRelease"] / "gfs.json").is_file()
    assert (output / "releases" / "previous").is_dir()


def test_refresh_failure_keeps_last_valid_manifest_and_release(tmp_path, monkeypatch):
    args = _args(tmp_path)
    output = tmp_path / "live"
    old = output / "releases" / "previous"
    old.mkdir(parents=True)
    marker = {"activeRelease": "releases/previous", "datasetId": "old"}
    (output / "manifest.json").write_text(json.dumps(marker))
    monkeypatch.setattr(cli, "export_live", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("upstream failed")))
    with pytest.raises(RuntimeError, match="upstream failed"):
        cli._publish_release(args)
    assert json.loads((output / "manifest.json").read_text()) == marker
    assert old.is_dir()
    assert list((output.parent / ".live-staging").iterdir()) == []


def test_cached_occurrences_requires_matching_checksum_and_coordinate_privacy(tmp_path):
    bio = tmp_path / "live" / "biodiversity"
    bio.mkdir(parents=True)
    payload = {"metadata": {"coordinatesWithheld": True}, "occurrences": []}
    raw = json.dumps(payload).encode()
    (bio / "occurrences.json").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (bio / "biodiversity-manifest.json").write_text(json.dumps({"files": {"occurrences.json": digest}}))
    static = tmp_path / "static.npz"
    static.write_bytes(b"official grid fixture")
    static_digest = hashlib.sha256(static.read_bytes()).hexdigest()
    (tmp_path / "live" / "manifest.json").write_text(json.dumps({"geography": {"staticSha256": static_digest}}))
    assert cli._cached_occurrences(tmp_path / "live", static) == payload
    (bio / "occurrences.json").write_text(json.dumps({"metadata": {"coordinatesWithheld": False}, "occurrences": []}))
    assert cli._cached_occurrences(tmp_path / "live", static) is None


def test_biodiversity_update_publishes_new_release_without_changing_weather(tmp_path, monkeypatch):
    output = tmp_path / "live"
    previous = output / "releases" / "previous"
    previous.mkdir(parents=True)
    gfs_bytes = b"verified gfs bytes"
    (previous / "gfs.json").write_bytes(gfs_bytes)
    gfs_hash = hashlib.sha256(gfs_bytes).hexdigest()
    active = {"datasetId": "gfs-1", "files": {"gfs.json": gfs_hash}, "availability": {"gfs": True}}
    (previous / "manifest.json").write_text(json.dumps(active))
    (output / "manifest.json").write_text(json.dumps({"activeRelease": "releases/previous", "datasetId": "gfs-1", "files": {"gfs.json": gfs_hash}}))

    class Args: pass
    args = Args()
    args.output = str(output / "biodiversity")
    args.static = str(tmp_path / "static.npz")
    args.gfs = str(output / "gfs.json")
    args.cache = str(tmp_path / "gbif-cache")
    args.refresh = False

    monkeypatch.setattr(cli, "update_occurrences", lambda *a, **k: {"occurrences": [], "metadata": {"coordinatesWithheld": True}})
    def fake_exposure(occ, gfs, bio, ai):
        assert gfs.read_bytes() == gfs_bytes
        bio.mkdir(parents=True, exist_ok=True)
        (bio / "biodiversity-manifest.json").write_text("{}")
        manifest_path = bio.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"]["biodiversity/biodiversity-manifest.json"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
        return {"manifest": {"recordsRetrieved": 0, "recordsRetained": 0}, "exposure": {"metadata": {"status": "unavailable"}}}
    monkeypatch.setattr(cli, "export_exposure", fake_exposure)
    result = cli._publish_biodiversity_release(args)
    root = json.loads((output / "manifest.json").read_text())
    assert root["activeRelease"] == result["activeRelease"]
    assert root["datasetId"] == "gfs-1"
    assert (output / root["activeRelease"] / "gfs.json").read_bytes() == gfs_bytes
    assert previous.is_dir()
