from __future__ import annotations

import hashlib
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train.extended_ensemble import (
    VARIABLES,
    array_sha256,
    blend_predictions,
    blend_three_predictions,
    blend_submissions,
    build_submission,
    load_combined_npz,
    load_model_prediction_npz,
    load_submission_csv,
    timestamp_sha256,
)


def _dataset() -> dict[str, str]:
    return {name: hashlib.sha256(name.encode()).hexdigest()
            for name in ("train.npz", "test.npz", "static.npz", "sample_submission.csv")}


def _artifact(path: Path, prediction: np.ndarray, times: np.ndarray,
              variables: tuple[str, ...] = VARIABLES, dataset=None) -> None:
    manifest = {
        "schema_version": 1,
        "experiment": "S06",
        "dataset_sha256": _dataset() if dataset is None else dataset,
        "timestamp_count": len(times),
        "timestamp_sha256": timestamp_sha256(times),
        "variable_order": list(variables),
        "shape": list(prediction.shape),
        "prediction_sha256": array_sha256(prediction),
    }
    manifest["config"] = {"fixture": "test"}
    manifest["config_sha256"] = hashlib.sha256(
        json.dumps(manifest["config"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest["artifact_id"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    np.savez_compressed(path, prediction=prediction, times=times,
                        variables=np.asarray(variables), manifest_json=np.asarray(json.dumps(manifest)))


def test_blend_scalar_and_per_variable_weights():
    a = np.zeros((2, 70, 35, 4), dtype=np.float32)
    b = np.ones_like(a)
    assert np.allclose(blend_predictions(a, b, 0.30), 0.30)
    assert np.allclose(blend_predictions(a, b, [0.1, 0.2, 0.3, 0.4])[0, 0, 0], [0.1, 0.2, 0.3, 0.4])


def test_blend_rejects_nonfinite_and_misaligned_arrays():
    a = np.zeros((1, 70, 35, 4), dtype=np.float32)
    b = np.zeros_like(a)
    b[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        blend_predictions(a, b)
    with pytest.raises(ValueError, match="share shape"):
        blend_predictions(a, b[:, :69])


def test_three_member_blend_supports_scalar_and_variable_weights():
    s06 = np.zeros((2, 70, 35, 4), dtype=np.float32)
    st01 = np.ones_like(s06)
    h03 = np.full_like(s06, 2.0)
    out = blend_three_predictions(s06, st01, h03, st01_alpha=0.30, h03_alpha=0.25)
    assert np.allclose(out, 0.8)
    alphas = [0.1, 0.2, 0.3, 0.4]
    h_alphas = [0.2, 0.2, 0.1, 0.1]
    out = blend_three_predictions(s06, st01, h03, alphas, h_alphas)
    assert np.allclose(out[0, 0, 0], np.asarray(alphas) + 2 * np.asarray(h_alphas))
    with pytest.raises(ValueError, match="sum to at most one"):
        blend_three_predictions(s06, st01, h03, 0.8, 0.3)


def test_combined_npz_validates_identity_and_checksum(tmp_path: Path):
    times = np.asarray(["2020010100", "2020010103"])
    p = np.zeros((2, 70, 35, 4), dtype=np.float32)
    path = tmp_path / "combined.npz"
    _artifact(path, p, times)
    assert np.array_equal(load_combined_npz(path, _dataset(), times), p)
    with pytest.raises(ValueError, match="dataset identity"):
        load_combined_npz(path, {**_dataset(), "static.npz": "changed"}, times)
    with pytest.raises(ValueError, match="timestamps"):
        load_combined_npz(path, _dataset(), times[::-1])


def test_combined_npz_rejects_wrong_variable_order_and_missing_manifest(tmp_path: Path):
    times = np.asarray(["2020010100"])
    p = np.zeros((1, 70, 35, 4), dtype=np.float32)
    path = tmp_path / "bad.npz"
    _artifact(path, p, times, ("T", "RH", "U", "V"))
    with pytest.raises(ValueError, match="variable order"):
        load_combined_npz(path, _dataset(), times)
    path = tmp_path / "legacy.npz"
    np.savez_compressed(path, prediction=p, times=times, variables=np.asarray(VARIABLES))
    with pytest.raises(ValueError, match="no manifest"):
        load_combined_npz(path, _dataset(), times)


def test_combined_npz_rejects_tampered_configuration_or_artifact_id(tmp_path: Path):
    times = np.asarray(["2020010100"])
    prediction = np.zeros((1, 70, 35, 4), dtype=np.float32)
    path = tmp_path / "tampered.npz"
    _artifact(path, prediction, times)
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest_json"].item()))
        arrays = {key: archive[key].copy() for key in archive.files if key != "manifest_json"}
    manifest["config"]["fixture"] = "modified"
    np.savez_compressed(path, **arrays, manifest_json=np.asarray(json.dumps(manifest)))
    with pytest.raises(ValueError, match="configuration checksum"):
        load_combined_npz(path, _dataset(), times)


def test_individual_model_npz_checks_manifest_identity_and_payload(tmp_path: Path):
    times = np.asarray(["2020010100", "2020010103"])
    prediction = np.full((2, 70, 35, 4), 0.125, dtype=np.float32)
    manifest = {"schema_version": 1, "model_id": "H03", "seed": 0,
                "dataset_sha256": _dataset(), "timestamp_count": len(times),
                "timestamp_sha256": timestamp_sha256(times),
                "variable_order": list(VARIABLES), "shape": list(prediction.shape),
                "dtype": str(prediction.dtype), "prediction_sha256": array_sha256(prediction)}
    path = tmp_path / "h03.npz"
    np.savez_compressed(path, prediction=prediction, times=times,
                        variables=np.asarray(VARIABLES), manifest_json=np.asarray(json.dumps(manifest)))
    loaded = load_model_prediction_npz(path, "H03", 0, _dataset(), times)
    assert np.array_equal(loaded, prediction)
    with pytest.raises(ValueError, match="identity or seed"):
        load_model_prediction_npz(path, "H03", 1, _dataset(), times)
    with pytest.raises(ValueError, match="payload checksum"):
        tampered = prediction.copy(); tampered[0, 0, 0, 0] = 3
        np.savez_compressed(path, prediction=tampered, times=times,
                            variables=np.asarray(VARIABLES), manifest_json=np.asarray(json.dumps(manifest)))
        load_model_prediction_npz(path, "H03", 0, _dataset(), times)


def test_submission_builder_preserves_official_order_and_rounds_only_output():
    times = np.asarray(["2020010100"])
    sample = pd.DataFrame({"id": ["2020010100_0_0", "2020010100_0_1"],
                           "RH": [0, 0], "T": [0, 0], "U": [0, 0], "V": [0, 0]})
    p = np.zeros((1, 70, 35, 4), dtype=np.float32)
    p[0, 0, 0] = [1.23456, 2.34567, 3.45678, 4.56789]
    p[0, 0, 1] = [5.4321, 6.5432, 7.6543, 8.7654]
    result = build_submission(sample, times, p, expected_rows=2)
    assert result.columns.tolist() == ["id", *VARIABLES]
    assert result.id.tolist() == sample.id.tolist()
    assert np.allclose(result.iloc[0, 1:].to_numpy(dtype=float), [1.235, 2.346, 3.457, 4.568], atol=1e-6)


def test_csv_sidecar_and_blend_validate_ids_and_checksum(tmp_path: Path):
    sample = pd.DataFrame({"id": ["2020010100_0_0"], "RH": [1.0], "T": [2.0], "U": [3.0], "V": [4.0]})
    csv = tmp_path / "source.csv"
    sample.to_csv(csv, index=False)
    hashes = _dataset()
    sidecar = {"schema_version": 1, "dataset_sha256": hashes, "variable_order": list(VARIABLES),
               "row_count": 1, "ids_sha256": hashlib.sha256(sample.id.iloc[0].encode()).hexdigest(),
               "submission_sha256": hashlib.sha256(csv.read_bytes()).hexdigest()}
    manifest_path = tmp_path / "source.csv.manifest.json"
    manifest_path.write_text(json.dumps(sidecar), encoding="utf-8")
    loaded = load_submission_csv(csv, manifest_path, hashes, sample.id)
    blended = blend_submissions(loaded, loaded, 0.3)
    assert np.allclose(blended.loc[:, VARIABLES].to_numpy(), sample.loc[:, VARIABLES].to_numpy())
    with pytest.raises(ValueError, match="checksum"):
        csv.write_text(csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        load_submission_csv(csv, manifest_path, hashes, sample.id)


def test_helper_imports_in_isolated_directory(tmp_path: Path):
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "extended_ensemble_kaggle.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    setup = next("".join(cell["source"]) for cell in notebook["cells"]
                 if cell["cell_type"] == "code" and "BUNDLED =" in "".join(cell["source"]))
    tree = ast.parse(setup)
    bundle_node = next(node.value for node in tree.body
                       if isinstance(node, ast.Assign) and any(
                           isinstance(target, ast.Name) and target.id == "BUNDLED" for target in node.targets))
    bundled = ast.literal_eval(bundle_node)
    isolated = tmp_path / "isolated"
    for relative, source in bundled.items():
        target = isolated / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    script = isolated / "check_import.py"
    script.write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).parent))\n"
                      "from train.extended_ensemble import blend_predictions\nprint('isolated-import-ok')\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp_path, text=True,
                            capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "isolated-import-ok" in result.stdout
