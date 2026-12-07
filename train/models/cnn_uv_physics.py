"""Experimental SI-corrected CNNUVV2 variants; legacy checkpoint code is untouched."""

from __future__ import annotations

import numpy as np
import torch

from train.experiments.final_hybrid.dynamics import (
    compute_dynamic_features,
    compute_terrain_geometry,
    compute_wind_relief_interactions,
)
from train.models.cnn_uv_v2 import CNNUVV2, UVNet
from train.utils.data import Split


class CNNUVPhysical(CNNUVV2):
    """Same trunk family as CNNUVV2 with SI spatial diagnostics.

    `wind_relief=True` adds terrain_geometry at the WRF decoder and three
    in-domain GFS-grid wind/terrain interaction channels. The old model and
    its saved checkpoints continue to use the original feature formulas.
    """

    PROGRESS_NAME = "cnn_uv_physical_v1"

    def __init__(self, *args, wind_relief: bool = False, **kwargs):
        for key in ("use_div_vort", "use_advection", "use_terrain", "physical_dynamics_variant"):
            kwargs.pop(key, None)
        super().__init__(
            *args,
            use_div_vort=True,
            use_advection=True,
            use_terrain=bool(wind_relief),
            **kwargs,
        )
        self.wind_relief = bool(wind_relief)
        self.config.update({
            "physical_dynamics_variant": "physical_dynamic_v1",
            "wind_relief": self.wind_relief,
        })
        self._terrain_feature_cache = None

    def _terrain(self, static):
        if self._terrain_feature_cache is None:
            self._terrain_feature_cache = compute_terrain_geometry(
                static.dem, static.wrf_lats, static.wrf_lons
            )
        return self._terrain_feature_cache

    def _features(self, X: np.ndarray, times: np.ndarray, static) -> np.ndarray:
        dynamic = compute_dynamic_features(
            X, times, self.gfs_clim_, static.gfs_lats, static.gfs_lons
        ).values
        if self.wind_relief:
            _, _, gradients = self._terrain(static)
            interactions = compute_wind_relief_interactions(
                X[..., 2], X[..., 3], static.gfs_lats, static.gfs_lons,
                static.wrf_lats, static.wrf_lons,
                gradients["dh_dx"], gradients["dh_dy"],
            ).values
            dynamic = np.concatenate([dynamic, interactions], axis=-1)
        return dynamic

    def _in_channels(self) -> int:
        return self.n_lags * (15 + (3 if self.wind_relief else 0))

    def _make_net(self) -> UVNet:
        return UVNet(
            in_ch=self._in_channels(),
            width=self.width,
            n_out=len(self.out_idx),
            n_terrain=7 if self.wind_relief else 0,
        )

    def _set_static(self, split: Split, dev: str) -> None:
        super()._set_static(split, dev)
        if self.wind_relief:
            geometry, _, _ = self._terrain(split.static)
            self.net_.terrain.copy_(torch.as_tensor(geometry[None], dtype=torch.float32, device=dev))
