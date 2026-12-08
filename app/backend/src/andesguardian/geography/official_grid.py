from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SHAPES = {"dem": (70, 35), "wrf_lats": (70,), "wrf_lons": (35,), "gfs_lats": (17,), "gfs_lons": (13,)}


def load_static(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: np.array(archive[key]) for key in archive.files}
    for key, shape in SHAPES.items():
        if key not in arrays or arrays[key].shape != shape:
            raise ValueError(f"{key}: expected shape {shape}")
    if arrays["vars"].tolist() != ["RH", "T", "U", "V"]:
        raise ValueError("Unexpected channel order")
    for key in SHAPES:
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Non-finite {key}")
    return arrays


def _edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    delta = np.diff(centers)
    if len(centers) < 2 or not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError("Centers must be strictly monotonic")
    mid = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0] - (mid[0] - centers[0]), mid, centers[-1] + (centers[-1] - mid[-1])]


def grid_geojson(latitudes, longitudes, prefix: str, row0: str) -> dict:
    lat = np.asarray(latitudes, dtype=float)
    lon = np.asarray(longitudes, dtype=float)
    if row0 not in {"north", "south"}:
        raise ValueError("row0 must be north or south")
    north_first = lat[0] > lat[-1]
    if (row0 == "north" and not north_first) or (row0 == "south" and north_first):
        lat = lat[::-1]
    le, oe = _edges(lat), _edges(lon)
    features = []
    for i, y in enumerate(lat):
        for j, x in enumerate(lon):
            south, north = sorted((float(le[i]), float(le[i + 1])))
            ring = [[oe[j], south], [oe[j+1], south], [oe[j+1], north], [oe[j], north], [oe[j], south]]
            features.append({"type": "Feature", "id": f"{prefix}-{i:02d}-{j:02d}", "properties": {"row": i, "column": j, "center": [float(x), float(y)]}, "geometry": {"type": "Polygon", "coordinates": [ring]}})
    return {"type": "FeatureCollection", "metadata": {"crs": "EPSG:4326", "coordinateOrder": "longitude,latitude", "centersSource": "static.npz", "boundaries": "derived from midpoint edges and endpoint extrapolation", "row0": row0, "rows": len(lat), "columns": len(lon)}, "features": features}


def export_geography(static_path: str | Path, output_dir: str | Path) -> dict:
    arrays = load_static(static_path)
    from andesguardian.geography.validation import validate_official_geography
    validation = validate_official_geography(arrays)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grids = {"gfs-grid.json": grid_geojson(arrays["gfs_lats"], arrays["gfs_lons"], "gfs", "north"), "wrf-grid.json": grid_geojson(arrays["wrf_lats"], arrays["wrf_lons"], "wrf", "south")}
    for name, grid in grids.items():
        (output / name).write_text(json.dumps(grid, separators=(",", ":")), encoding="utf-8")
    describe = {k: {"shape": list(v.shape), "dtype": str(v.dtype), "min": float(np.min(v)) if np.issubdtype(v.dtype, np.number) else None, "max": float(np.max(v)) if np.issubdtype(v.dtype, np.number) else None} for k, v in arrays.items()}
    return {"arrays": describe, "gfsCells": len(grids["gfs-grid.json"]["features"]), "wrfCells": len(grids["wrf-grid.json"]["features"]), "staticSha256": hashlib.sha256(Path(static_path).read_bytes()).hexdigest(), "boundaryMethod": "midpoint edges with endpoint extrapolation", "validation": validation}
