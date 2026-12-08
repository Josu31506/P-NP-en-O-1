from __future__ import annotations

import numpy as np

from andesguardian.geography.official_grid import grid_geojson


def validate_grid(grid: dict, expected_rows: int, expected_columns: int, row0: str) -> dict:
    features = grid.get("features", [])
    expected = expected_rows * expected_columns
    if len(features) != expected:
        raise ValueError(f"Expected {expected} cells; found {len(features)}")
    ids = [feature.get("id") for feature in features]
    if len(set(ids)) != expected:
        raise ValueError("Cell identifiers are not unique")
    centers = np.asarray([f["properties"]["center"] for f in features], dtype=float).reshape(expected_rows, expected_columns, 2)
    xs, ys = centers[..., 0], centers[..., 1]
    if not np.all(np.diff(xs, axis=1) > 0):
        raise ValueError("Grid longitude orientation is not west to east")
    direction = -1 if row0 == "north" else 1
    if not np.all(direction * np.diff(ys[:, 0]) > 0):
        raise ValueError("Grid latitude row orientation is invalid")
    if not np.allclose(xs, xs[0:1, :], atol=1e-9) or not np.allclose(ys, ys[:, 0:1], atol=1e-9):
        raise ValueError("Grid centers are not a rectilinear coordinate mesh")

    for index, feature in enumerate(features):
        row, column = divmod(index, expected_columns)
        properties = feature["properties"]
        if (properties.get("row"), properties.get("column")) != (row, column):
            raise ValueError("Feature order and row/column indexes disagree")
        ring = feature["geometry"]["coordinates"][0]
        if len(ring) != 5 or ring[0] != ring[-1]:
            raise ValueError("Cell polygon must be a closed four-corner ring")
        signed_area = sum(ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1] for i in range(1, len(ring))) / 2
        if signed_area <= 0:
            raise ValueError("Cell polygon must be non-degenerate and counter-clockwise")
        center_x, center_y = centers[row, column]
        west = min(point[0] for point in ring)
        east = max(point[0] for point in ring)
        south = min(point[1] for point in ring)
        north = max(point[1] for point in ring)
        if not (west < center_x < east and south < center_y < north):
            raise ValueError("Cell center is outside its derived boundary")
        if (row0 == "north" and not north > south) or (row0 == "south" and not north > south):
            raise ValueError("Cell boundary orientation is invalid")
        if column + 1 < expected_columns:
            next_ring = features[index + 1]["geometry"]["coordinates"][0]
            if not np.isclose(ring[1][0], next_ring[0][0], atol=1e-10):
                raise ValueError("Gap or overlap between adjacent columns")
        if row + 1 < expected_rows:
            below_ring = features[index + expected_columns]["geometry"]["coordinates"][0]
            north_edge, south_edge = (ring[0][1], below_ring[3][1]) if row0 == "north" else (ring[3][1], below_ring[0][1])
            if not np.isclose(north_edge, south_edge, atol=1e-10):
                raise ValueError("Gap or overlap between adjacent rows")
    return {
        "valid": True,
        "rows": expected_rows,
        "columns": expected_columns,
        "cells": expected,
        "row0": row0,
        "longitudeSpacingDegrees": float(np.median(np.diff(xs, axis=1))),
        "latitudeSpacingDegrees": float(np.median(np.abs(np.diff(ys[:, 0])))),
        "bounds": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
        "centerToFeatureOrder": True,
        "closedCells": expected,
        "continuousEdges": True,
    }


def validate_official_geography(arrays: dict) -> dict:
    gfs = grid_geojson(arrays["gfs_lats"], arrays["gfs_lons"], "gfs", "north")
    wrf = grid_geojson(arrays["wrf_lats"], arrays["wrf_lons"], "wrf", "south")
    return {
        "gfs": validate_grid(gfs, 17, 13, "north"),
        "wrf": validate_grid(wrf, 70, 35, "south"),
        "boundaries": "derived from center midpoints and endpoint extrapolation",
    }
