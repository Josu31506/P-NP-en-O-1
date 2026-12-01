"""Execute bundled imports in temporary roots, without repository module access."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_DIR = REPO_ROOT / "train" / "notebooks"
STANDALONE_NOTEBOOKS = (
    "cnn_terrain_kaggle.ipynb",
    "cnn_terrain_hpo_kaggle.ipynb",
    "resnet_terrain_kaggle.ipynb",
    "terrain_transformer_kaggle.ipynb",
    "terrain_ensemble_kaggle.ipynb",
    "terrain_ensemble_kaggle_v2.ipynb",
    "temporal_cnn_kaggle.ipynb",
    "convgru_terrain_kaggle.ipynb",
)


def _extract_bundle(notebook: Path) -> dict[str, str]:
    document = json.loads(notebook.read_text(encoding="utf-8"))
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            if names.intersection({"BUNDLED", "BUNDLED_SOURCE"}):
                bundle = ast.literal_eval(node.value)
                if isinstance(bundle, dict):
                    return bundle
    raise AssertionError(f"No literal source bundle found in {notebook.name}")


def _module_names(bundle: dict[str, str]) -> list[str]:
    return sorted(
        path[:-3].replace("/", ".")
        for path in bundle
        if path.endswith(".py") and not path.endswith("/__init__.py")
    )


@pytest.mark.parametrize("notebook_name", STANDALONE_NOTEBOOKS)
def test_standalone_notebook_bundle_imports_are_isolated(tmp_path: Path, notebook_name: str) -> None:
    bundle = _extract_bundle(NOTEBOOK_DIR / notebook_name)
    bundle_root = tmp_path / Path(notebook_name).stem
    for relative, source in bundle.items():
        target = bundle_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")

    modules = _module_names(bundle)
    isolated_import = r"""
import importlib, json, pathlib, sys
bundle_root = pathlib.Path(sys.argv[1]).resolve()
repo_root = pathlib.Path(sys.argv[2]).resolve()
def inside(path, parent):
    try: pathlib.Path(path).resolve().relative_to(parent); return True
    except ValueError: return False
external_sites = json.loads(sys.argv[4])
sys.path[:] = [str(bundle_root), *external_sites] + [p for p in sys.path if p and not inside(p, repo_root)]
for name in json.loads(sys.argv[3]):
    module = importlib.import_module(name)
    origin = getattr(module, "__file__", None)
    if origin and (name == "train" or name.startswith("train.") or name == "feature_engineering" or name.startswith("feature_engineering.")):
        if not inside(origin, bundle_root):
            raise AssertionError(f"{name} resolved outside temporary bundle: {origin}")
from train.models import Model, CNNTerrain
assert Model is not None and CNNTerrain is not None
from train import models
expected = [name for source, name in (
    ("train/models/base.py", "Model"),
    ("train/models/cnn_terrain.py", "CNNTerrain"),
    ("train/models/resnet_terrain.py", "ResNetTerrain"),
    ("train/models/terrain_transformer.py", "TerrainTransformer"),
) if (bundle_root / source).is_file()]
assert models.__all__ == expected, (models.__all__, expected)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", isolated_import, str(bundle_root), str(REPO_ROOT),
         json.dumps(modules), json.dumps([sysconfig.get_paths()["purelib"]])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, (
        f"Isolated imports failed for {notebook_name}.\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
