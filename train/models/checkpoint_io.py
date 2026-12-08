"""Safe loading/conversion helpers for trusted legacy model checkpoints."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

SAFE_NUMPY_KEY = "__pnp_safe_numpy_v1__"


def _convert_for_safe_save(value, path: str, arrays: list[dict]):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":
            raise TypeError(f"Unsupported NumPy dtype {value.dtype} at {path or '/'}")
        arrays.append({"path": path, "dtype": value.dtype.str})
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        items = ((key, _convert_for_safe_save(item, f"{path}/{key}", arrays))
                 for key, item in value.items())
        converted = OrderedDict(items) if isinstance(value, OrderedDict) else dict(items)
        if isinstance(value, OrderedDict) and hasattr(value, "_metadata"):
            converted._metadata = _convert_for_safe_save(
                value._metadata, f"{path}/_metadata", arrays
            )
        return converted
    if isinstance(value, tuple):
        return tuple(_convert_for_safe_save(item, f"{path}/{i}", arrays)
                     for i, item in enumerate(value))
    if isinstance(value, list):
        return [_convert_for_safe_save(item, f"{path}/{i}", arrays)
                for i, item in enumerate(value)]
    if value is None or isinstance(value, (str, int, float, bool, torch.Tensor)):
        return value
    raise TypeError(f"Unsupported checkpoint object {type(value).__name__} at {path or '/'}")


def convert_checkpoint_to_safe(source: str | Path, destination: str | Path) -> dict:
    """Convert a trusted legacy save() file; never overwrite its source."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("safe conversion must preserve the original checkpoint")
    legacy = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(legacy, dict):
        raise TypeError("legacy model checkpoint must be a mapping")
    arrays: list[dict] = []
    safe = _convert_for_safe_save(legacy, "", arrays)
    safe[SAFE_NUMPY_KEY] = {"schema_version": 1, "arrays": arrays}
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(safe, destination)
    return {"arrays_restored": len(arrays), "safe_bytes": destination.stat().st_size}


def _restore_path(root, path: str, dtype: str) -> None:
    parts = path.strip("/").split("/")
    target = root
    for part in parts[:-1]:
        target = target[int(part)] if isinstance(target, list) else target[part]
    tensor = target[int(parts[-1])] if isinstance(target, list) else target[parts[-1]]
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Safe checkpoint array entry {path} is not a tensor")
    value = tensor.detach().cpu().numpy()
    restored = np.array(value, dtype=np.dtype(dtype), copy=True)
    if isinstance(target, list):
        target[int(parts[-1])] = restored
    else:
        target[parts[-1]] = restored


def load_model_checkpoint(path: str | Path):
    """Use weights_only for converted files; preserve legacy loader behavior."""
    path = Path(path)
    if not path.name.endswith(".safe.pt"):
        # Legacy originals retain their established trusted local load path.
        return torch.load(path, map_location="cpu", weights_only=False)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or SAFE_NUMPY_KEY not in checkpoint:
        raise ValueError("File is named .safe.pt but has no safe checkpoint metadata")
    metadata = checkpoint.pop(SAFE_NUMPY_KEY)
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported safe checkpoint schema")
    for item in metadata.get("arrays", []):
        _restore_path(checkpoint, item["path"], item["dtype"])
    return checkpoint
