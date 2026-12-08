"""Registro por entry points para adaptar arquitecturas sin acoplar el core."""

from __future__ import annotations

from importlib.metadata import entry_points
from collections.abc import Callable

from andesguardian.inference.metadata import ModelManifest, ModelManifestError


ENTRY_POINT_GROUP = "andesguardian.inference_adapters"


class AdapterRegistry:
    def __init__(self, adapters: dict[str, object] | None = None, *, checkpoint_loaders: dict[str, Callable] | None = None):
        self._adapters = dict(adapters or {})
        self._checkpoint_loaders = dict(checkpoint_loaders or {})

    def load_checkpoint(self, manifest: ModelManifest):
        from andesguardian.inference.checkpoint import load_checkpoint_state

        loader = self._checkpoint_loaders.get(manifest.adapter)
        if loader is not None:
            return loader(manifest.checkpoint, manifest.data["checkpoint"]["format"])
        return load_checkpoint_state(manifest.checkpoint, manifest.data["checkpoint"]["format"])

    def names(self) -> tuple[str, ...]:
        names = set(self._adapters)
        try:
            names.update(point.name for point in entry_points(group=ENTRY_POINT_GROUP))
        except TypeError:  # Python 3.11 compatibility for older importlib.metadata
            names.update(point.name for point in entry_points().get(ENTRY_POINT_GROUP, ()))
        return tuple(sorted(names))

    def create(self, manifest: ModelManifest):
        name = manifest.adapter
        if name in self._adapters:
            factory = self._adapters[name]
            adapter = factory() if callable(factory) else factory
        else:
            try:
                points = entry_points(group=ENTRY_POINT_GROUP)
            except TypeError:
                points = entry_points().get(ENTRY_POINT_GROUP, ())
            matches = [point for point in points if point.name == name]
            if len(matches) != 1:
                raise ModelManifestError(
                    f"Inference adapter {name!r} is not installed; registered adapters: {', '.join(self.names()) or '(none)'}"
                )
            adapter = matches[0].load()()
        if not all(callable(getattr(adapter, method, None)) for method in ("load", "eval", "predict_batch")):
            raise ModelManifestError(f"Adapter {name!r} does not implement load(), eval(), and predict_batch()")
        return adapter
