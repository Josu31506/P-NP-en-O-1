"""Helpers for minimal, self-contained standalone Kaggle source bundles."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable


MODEL_EXPORTS = (
    ("train/models/base.py", ".base", "Model"),
    ("train/models/cnn_terrain.py", ".cnn_terrain", "CNNTerrain"),
    ("train/models/resnet_terrain.py", ".resnet_terrain", "ResNetTerrain"),
    ("train/models/terrain_transformer.py", ".terrain_transformer", "TerrainTransformer"),
)


def load_bundled_sources(root: Path, source_paths: Iterable[str]) -> dict[str, str]:
    """Read sources as UTF-8 and replace eager package imports with bundled models only."""
    paths = tuple(source_paths)
    sources = {
        relative: (root / relative).read_text(encoding="utf-8")
        for relative in paths
        if relative != "train/models/__init__.py"
    }
    present = set(paths)
    exports = [(module, name) for source, module, name in MODEL_EXPORTS if source in present]
    if not {"Model", "CNNTerrain"}.issubset({name for _, name in exports}):
        raise ValueError("Standalone model bundles must include Model and CNNTerrain")
    lines = ['"""Minimal exports for models included in this standalone bundle."""']
    lines.extend(f"from {module} import {name}" for module, name in exports)
    lines.extend(("", "__all__ = " + repr([name for _, name in exports])))
    sources["train/models/__init__.py"] = "\n".join(lines) + "\n"
    return sources
