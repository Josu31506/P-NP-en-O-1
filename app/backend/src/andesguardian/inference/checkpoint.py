"""Helpers for safe deserialization used by trusted inference adapters."""

from __future__ import annotations

import json
from pathlib import Path


def load_checkpoint_state(path: str | Path, checkpoint_format: str):
    """Load tensor-only weights; never fall back to unrestricted pickle loading."""
    checkpoint = Path(path)
    if checkpoint_format == "torch_state_dict_weights_only":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install the optional PyTorch inference dependency to load this checkpoint") from exc
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise RuntimeError("Installed PyTorch lacks weights_only loading; unsafe fallback is disabled") from exc
        if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
            raise ValueError("PyTorch checkpoint must be a string-keyed state dictionary")
        return state
    if checkpoint_format == "safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError("Install safetensors to load this checkpoint format") from exc
        state = load_file(str(checkpoint), device="cpu")
        if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
            raise ValueError("Safetensors checkpoint must be a string-keyed state dictionary")
        return state
    if checkpoint_format == "json_bundle_manifest":
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("F15 bundle manifest must be a schema_version 1 JSON object")
        if not isinstance(state.get("checkpoint_sha256"), dict):
            raise ValueError("F15 bundle manifest must list checkpoint hashes")
        return state
    raise ValueError(f"Unsupported or unsafe checkpoint format: {checkpoint_format}")
