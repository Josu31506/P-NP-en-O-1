from __future__ import annotations

import numpy as np

from andesguardian.geography.official_grid import grid_geojson


def terrain_slope_product(arrays: dict[str, np.ndarray]) -> dict:
    """Return WRF-grid slope context in degrees; DEM rows remain south-to-north."""
    dem = np.asarray(arrays["dem"], dtype=np.float64)
    lat = np.asarray(arrays["wrf_lats"], dtype=np.float64)
    lon = np.asarray(arrays["wrf_lons"], dtype=np.float64)
    if dem.shape != (70, 35) or np.any(~np.isfinite(dem)):
        raise ValueError("Expected finite 70×35 official DEM")
    if not (np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)):
        raise ValueError("WRF coordinates must increase south-to-north and west-to-east")
    radius = 6_371_008.8
    dy = np.deg2rad(np.diff(lat)) * radius
    dy_m = float(np.median(dy))
    dlat = np.deg2rad(np.median(np.diff(lat)))
    dlon = np.deg2rad(np.diff(lon))
    east_m = radius * np.cos(np.deg2rad(lat))[:, None] * dlon[None, :]
    north_gradient = np.gradient(dem, dy_m, axis=0, edge_order=2)
    east_gradient = np.empty_like(dem)
    east_gradient[:, 0] = (dem[:, 1] - dem[:, 0]) / east_m[:, 0]
    east_gradient[:, -1] = (dem[:, -1] - dem[:, -2]) / east_m[:, -1]
    east_gradient[:, 1:-1] = (dem[:, 2:] - dem[:, :-2]) / (east_m[:, 1:] + east_m[:, :-1])
    slope = np.degrees(np.arctan(np.hypot(east_gradient, north_gradient)))
    grid = grid_geojson(lat, lon, "wrf", "south")
    for feature, value in zip(grid["features"], slope.ravel(), strict=True):
        feature["properties"]["slopeDegrees"] = float(value)
    return {
        "metadata": {
            "schemaVersion": "1", "product": "official-dem-slope-context",
            "resolution": "wrf", "dimensions": {"rows": 70, "columns": 35},
            "coordinateOrder": "longitude,latitude", "row0": "south",
            "units": "degree", "calculation": "atan(sqrt((dh/dx)^2+(dh/dy)^2))",
            "horizontalMetric": "spherical local east/north spacing from official WRF coordinates",
            "source": "official static.npz DEM; derived on update, source DEM is not copied into product",
            "contextOnly": True,
        },
        "grid": grid,
    }
