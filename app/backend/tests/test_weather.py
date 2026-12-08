from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from andesguardian.geography.official_grid import grid_geojson, load_static
from andesguardian.geography.validation import validate_grid
from andesguardian.export.weather_json import export_live
from andesguardian.weather.gfs_client import associate_responses, fetch_gfs


def test_gfs_and_wrf_orientation_and_centers():
    lats = np.array([-11.25, -11, -10.75])
    lons = np.array([-79, -78.75, -78.5])
    gfs = grid_geojson(lats, lons, "gfs", "north")
    wrf = grid_geojson(lats, lons, "wrf", "south")
    assert gfs["features"][0]["properties"]["center"] == [-79.0, -10.75]
    assert wrf["features"][0]["properties"]["center"] == [-79.0, -11.25]
    assert validate_grid(gfs, 3, 3, "north")["continuousEdges"]
    assert validate_grid(wrf, 3, 3, "south")["cells"] == 9


def test_rejects_geometry_index_or_shape_mismatch():
    grid = grid_geojson([-10, -9.75], [-78, -77.75], "gfs", "north")
    grid["features"][0]["properties"]["column"] = 1
    with pytest.raises(ValueError, match="indexes disagree"):
        validate_grid(grid, 2, 2, "north")


def test_associate_jittered_responses_and_keep_requested_coordinates():
    points = [(-9.25, -79.0), (-9.25, -78.75)]
    response = [
        {"latitude": -9.19622, "longitude": -78.984375, "id": "first"},
        {"latitude": -9.19622, "longitude": -78.734375, "id": "second"},
    ]
    associated = associate_responses(points, response)
    assert [item["id"] for item in associated] == ["first", "second"]
    assert associated[0]["_association"]["requested"] == list(points[0])
    assert 0 < associated[0]["_association"]["distanceKm"] < 10


def test_rejects_reordered_responses():
    points = [(-9.25, -79.0), (-9.25, -78.75)]
    response = [
        {"latitude": -9.19622, "longitude": -78.734375, "id": "second"},
        {"latitude": -9.19622, "longitude": -78.984375, "id": "first"},
    ]
    with pytest.raises(ValueError, match="order/position mismatch"):
        associate_responses(points, response)


def test_rejects_large_duplicate_and_missing_responses():
    point = [(-9.25, -79.0)]
    with pytest.raises(ValueError, match="order/position mismatch"):
        associate_responses(point, [{"latitude": -8, "longitude": -77}])
    duplicate = [{"latitude": -9.2, "longitude": -79}, {"latitude": -9.2, "longitude": -79}]
    with pytest.raises(ValueError, match="Duplicate"):
        associate_responses(point * 2, duplicate)
    with pytest.raises(ValueError, match="returned 0"):
        associate_responses(point, [])


class FakeResponse:
    status_code = 200

    def __init__(self, params):
        lat = [float(x) for x in params["latitude"].split(",")]
        lon = [float(x) for x in params["longitude"].split(",")]
        self.data = [
            {
                "latitude": a,
                "longitude": b,
                "hourly": {
                    "time": ["2026-12-05T00:00", "2026-12-05T01:00"],
                    "temperature_2m": [10.0, 11.0],
                    "relative_humidity_2m": [60.0, 61.0],
                    "wind_speed_10m": [2.0, 3.0],
                    "wind_direction_10m": [180.0, 270.0],
                },
            }
            for a, b in zip(lat, lon, strict=True)
        ]

    def raise_for_status(self):
        return None

    def json(self):
        return self.data


class FakeSession:
    def __init__(self):
        self.calls = 0
        self.params = []

    def get(self, _url, params, timeout):
        self.calls += 1
        self.params.append(dict(params))
        assert timeout == (10, 60)
        return FakeResponse(params)


@pytest.fixture
def static_npz(tmp_path):
    path = tmp_path / "static.npz"
    np.savez(
        path,
        dem=np.ones((70, 35), dtype=np.float32),
        wrf_lats=np.linspace(-10.2, -8.4, 70),
        wrf_lons=np.linspace(-78.0, -77.0, 35),
        gfs_lats=np.linspace(-7.25, -11.25, 17),
        gfs_lons=np.linspace(-79.0, -76.0, 13),
        vars=np.array(["RH", "T", "U", "V"]),
    )
    return path


def test_fetch_validates_official_dimensions_channels_and_cache(static_npz, tmp_path):
    session = FakeSession()
    current = datetime(2026, 12, 5, tzinfo=timezone.utc).timestamp()
    payload, info = fetch_gfs(static_npz, tmp_path / "cache", 2, 0, session=session, now=current)
    assert info["cache"] == "miss"
    assert session.calls == 5
    assert np.asarray(payload["values"]).shape == (2, 17, 13, 4)
    assert payload["requested"]["elevation"] == "provider_default"
    # Official RH,T,U,V order; direction FROM south means V is northward positive.
    values = np.asarray(payload["values"])
    assert values[0, 0, 0, :2] == pytest.approx([60.0, 283.15])
    assert values[0, 0, 0, 2:] == pytest.approx([0.0, 2.0])
    hit, cache_info = fetch_gfs(static_npz, tmp_path / "cache", 2, 0, session=session, now=current + 30)
    assert cache_info["cache"] == "hit"
    assert session.calls == 5
    assert hit["values"] == payload["values"]


def test_export_converts_channels_and_preserves_official_row_order(static_npz, tmp_path):
    manifest = export_live(static_npz, tmp_path / "live", tmp_path / "cache", forecast_hours=2, past_hours=0, session=FakeSession())
    forecast = json.loads((tmp_path / "live" / "gfs.json").read_text(encoding="utf-8"))
    assert forecast["metadata"]["dimensions"] == {"rows": 17, "columns": 13}
    assert forecast["metadata"]["validTimes"][0] == "2026-12-05T00:00:00.000Z"
    assert len(forecast["grid"]["cells"]) == 221
    assert forecast["grid"]["cells"][0]["center"] == [-79.0, -7.25]
    assert forecast["values"][0][0] == pytest.approx([283.15, 60, 0, 2])
    assert manifest["availability"]["gfs"] is True
    assert manifest["availability"]["fireWeather"] is True
    assert manifest["availability"]["terrainContext"] is True
    assert manifest["availability"]["historical"]["status"] == "unavailable"
    assert manifest["geography"]["validated"] is True
    assert (tmp_path / "live" / "manifest.json").exists()
    fire = json.loads((tmp_path / "live" / "fire-weather.json").read_text(encoding="utf-8"))
    assert fire["metadata"]["sourceForecastId"] == forecast["metadata"]["forecastId"]
    assert fire["metadata"]["modelIndependent"] is True
    assert len(fire["values"]) == len(forecast["values"])
    assert len(fire["values"][0]) == 221
    terrain = json.loads((tmp_path / "live" / "terrain.json").read_text(encoding="utf-8"))
    assert len(terrain["grid"]["features"]) == 2450


def test_rejects_missing_weather_values(static_npz, tmp_path):
    class MissingSession(FakeSession):
        def get(self, url, params, timeout):
            response = super().get(url, params, timeout)
            response.data[0]["hourly"]["temperature_2m"][0] = None
            return response

    with pytest.raises(ValueError, match="missing/NaN/Inf"):
        fetch_gfs(static_npz, tmp_path / "cache", 2, 0, session=MissingSession())


def test_rejects_timestamp_mismatch_between_locations(static_npz, tmp_path):
    class TimestampSession(FakeSession):
        def get(self, url, params, timeout):
            response = super().get(url, params, timeout)
            response.data[1]["hourly"]["time"][1] = "2026-12-05T02:00"
            return response

    with pytest.raises(ValueError, match="Timestamps differ"):
        fetch_gfs(static_npz, tmp_path / "cache", 2, 0, session=TimestampSession())


def test_retries_http_429_with_bounded_attempts(static_npz, tmp_path, monkeypatch):
    import andesguardian.weather.gfs_client as client

    monkeypatch.setattr(client.time, "sleep", lambda _seconds: None)

    class RateLimit:
        status_code = 429

        def raise_for_status(self):
            raise AssertionError("Retry expected before raising")

    class LimitedSession(FakeSession):
        def get(self, url, params, timeout):
            self.calls += 1
            if self.calls == 1:
                return RateLimit()
            return FakeResponse(params)

    session = LimitedSession()
    payload, info = fetch_gfs(static_npz, tmp_path / "cache", 2, 0, session=session)
    assert len(payload["times"]) == 2
    assert session.calls == 6
    assert info["requests"] == 6


def test_auto_elevation_uses_provider_default_for_multi_point_requests(static_npz, tmp_path):
    session = FakeSession()
    payload, _ = fetch_gfs(static_npz, tmp_path / "cache", 2, 0, session=session, elevation="auto")
    assert all("elevation" not in params for params in session.params)
    assert payload["requested"]["elevation"] == "provider_default"
