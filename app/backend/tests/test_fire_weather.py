from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from andesguardian.fire_weather.history import calculate_hot_day_frequency, inspect_hdf_availability
from andesguardian.fire_weather.indicators import derive_fire_weather, saturation_vapor_pressure_kpa
from andesguardian.geography.terrain_context import terrain_slope_product


def _forecast(frame_values: list[list[float]]) -> dict:
    times = [datetime(2026, 12, 6, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(len(frame_values))]
    return {
        "metadata": {
            "resolution": "gfs", "simulated": False, "generatedAt": "2026-12-06T00:00:00Z",
            "forecastId": "gfs-test", "validTimes": [t.isoformat().replace("+00:00", "Z") for t in times],
            "units": {"temperature": "K", "humidity": "%", "u": "m/s", "v": "m/s"},
            "dimensions": {"rows": 17, "columns": 13},
        },
        "grid": {"cells": [{"id": f"gfs-{i}", "center": [-78.0, -9.0], "boundary": [[-78.1, -9.1], [-77.9, -9.1], [-77.9, -8.9], [-78.1, -8.9], [-78.1, -9.1]]} for i in range(221)]},
        "values": [[row[:] for _ in range(221)] for row in frame_values],
    }


def test_tetens_and_vpd_saturation_zero_and_dry_air():
    es = saturation_vapor_pressure_kpa(np.array([20.0]))[0]
    assert es == pytest.approx(2.338, abs=0.005)
    product = derive_fire_weather(_forecast([[293.15, 100, 0, 0], [293.15, 0, 0, 0]]))
    assert product["values"][0][0]["vpdKpa"] == pytest.approx(0)
    assert product["values"][1][0]["vpdKpa"] == pytest.approx(es)
    assert product["values"][0][0]["windDirectionFromDeg"] is None


def test_fmi_sharples_and_wind_from_direction_have_explicit_units():
    product = derive_fire_weather(_forecast([[303.15, 40, 0, -10]]))
    cell = product["values"][0][0]
    expected_fmi = 10 - 0.25 * (30 - 40)
    assert cell["fmi"] == pytest.approx(expected_fmi)
    assert cell["sharplesF"] == pytest.approx((10 * 3.6) / expected_fmi)
    assert cell["windDirectionFromDeg"] == pytest.approx(0)
    assert product["metadata"]["modelIndependent"] is True


def test_nonpositive_fmi_is_preserved_and_f_is_null():
    product=derive_fire_weather(_forecast([[323.15,0,0,0]]))
    value=product["values"][0][0]
    assert value["fmi"]==pytest.approx(-2.5)
    assert value["sharplesF"] is None
    daily=product["dailySummaries"][0]["cells"][0]
    assert daily["maxSharplesF"] is None and daily["maxSharplesFAt"] is None
    assert product["forecastHotDaysOver20C"][0] is None


@pytest.mark.parametrize("mutate, message", [
    (lambda f: f["metadata"].update(simulated=True), "real GFS"),
    (lambda f: f["values"][0][0].__setitem__(1, 110), "RH"),
    (lambda f: f["values"][0].pop(), "shape"),
])
def test_rejects_ineligible_or_invalid_input(mutate, message):
    forecast = _forecast([[293.15, 40, 1, 1]])
    mutate(forecast)
    with pytest.raises(ValueError, match=message):
        derive_fire_weather(forecast)


def test_tetens_rejects_out_of_domain_temperatures():
    with pytest.raises(ValueError, match="operational range"):
        saturation_vapor_pressure_kpa(np.array([61.0]))


def test_daily_extrema_keep_utc_peak_times_and_use_circular_wind_mean():
    product = derive_fire_weather(_forecast([
        [293.15, 30, 2.08, -11.82],  # peak wind direction FROM about 350 degrees
        [303.15, 20, -0.174, -9.998],  # near north, one side
        [298.15, 25, 0.174, -9.998],  # near north, other side
    ]))
    day = product["dailySummaries"][0]
    cell = day["cells"][0]
    assert day["dateLocal"] == "2026-12-05"
    assert day["complete"] is False
    assert cell["hoursAvailable"] == 3
    assert cell["maxVpdKpaAt"] == product["metadata"]["validTimes"][1]
    assert cell["maxWindSpeedMsAt"] == product["metadata"]["validTimes"][0]
    assert cell["windDirectionAtMaxSpeedDeg"] == pytest.approx(350, abs=1)
    # Mean directions straddling north are near 0°, not the arithmetic 180°.
    assert min(cell["windDirectionCircularMeanDeg"], 360 - cell["windDirectionCircularMeanDeg"]) < 5


def test_daily_forecast_uses_lima_date_and_excludes_partial_dates_from_hot_count():
    forecast = _forecast([[293.15, 40, 1, 1] for _ in range(26)])
    start = datetime(2026, 12, 7, 4, tzinfo=timezone.utc)
    forecast["metadata"]["validTimes"] = [
        (start + timedelta(hours=i)).isoformat().replace("+00:00", "Z") for i in range(26)
    ]
    forecast["values"][12][0][0] = 294.15
    product = derive_fire_weather(forecast)
    assert [day["dateLocal"] for day in product["dailySummaries"]] == ["2026-12-06", "2026-12-07", "2026-12-08"]
    assert [day["complete"] for day in product["dailySummaries"]] == [False, True, False]
    assert product["dailySummaries"][1]["cells"][0]["hotDayAbove20C"] is True
    assert product["dailySummaries"][0]["cells"][0]["hotDayAbove20C"] is None
    assert product["forecastHotDaysOver20C"][0] == 1


def test_historical_hdf_counts_only_complete_lima_days_and_preserves_gaps():
    times = [datetime(2026, 12, 6, 5, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(24)]
    temperatures = np.full((24, 2), 19.0)
    temperatures[0, 0] = 20.1
    complete = calculate_hot_day_frequency(times, temperatures)
    assert complete["metadata"]["timezone"] == "America/Lima"
    assert complete["metadata"]["status"] == "available"
    assert complete["days"][0]["dateLocal"] == "2026-12-06"
    assert complete["cells"][0]["hotDayCount"] == 1
    assert complete["cells"][1]["hotDayCount"] == 0

    partial = calculate_hot_day_frequency(
        times[:-1], temperatures[:-1],
        period_start_utc=times[0], period_end_utc=times[0] + timedelta(hours=48),
    )
    assert partial["metadata"]["status"] == "unavailable"
    assert partial["cells"][0]["hotDayCount"] is None
    assert partial["cells"][0]["completeDays"] == 0
    assert partial["days"][1]["cells"][0]["validHours"] == 0


def test_historical_hdf_rejects_naive_or_duplicate_timestamps():
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        calculate_hot_day_frequency([datetime(2026, 12, 6)], np.array([21.0]))
    instant = datetime(2026, 12, 6, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="strictly increasing"):
        calculate_hot_day_frequency([instant, instant], np.array([21.0, 20.0]))


def test_historical_hdf_requested_period_trims_observations_at_partial_boundaries():
    start = datetime(2026, 12, 6, 5, tzinfo=timezone.utc)
    times = [start + timedelta(hours=i) for i in range(24)]
    result = calculate_hot_day_frequency(
        times, np.full(24, 30.0),
        period_start_utc=start + timedelta(hours=1),
        period_end_utc=start + timedelta(hours=23),
    )
    assert result["metadata"]["coverageFraction"] == pytest.approx(22 / 24)
    assert result["cells"][0]["completeDays"] == 0
    assert result["cells"][0]["hotDayCount"] is None


def test_ai_resolution_uses_its_native_cell_count_without_resampling():
    forecast = _forecast([[293.15, 50, 1, 0]])
    forecast["metadata"]["resolution"] = "ai"
    forecast["metadata"]["dimensions"] = {"rows": 70, "columns": 35}
    forecast["metadata"].update({"modelStatus":"provisional","modelVersion":"test","inferenceAt":"2026-12-06T00:00:00Z","inferenceRunId":"run-1","sourceForecastId":"gfs-1","modelCheckpointSha256":"0"*64})
    forecast["grid"]["cells"] = [
        {"id": f"wrf-{i}", "center": [-78.0, -9.0], "boundary": []}
        for i in range(2450)
    ]
    forecast["values"] = [[forecast["values"][0][0] for _ in range(2450)]]
    product = derive_fire_weather(forecast)
    assert len(product["values"][0]) == 2450
    assert product["metadata"]["dimensions"] == {"rows": 70, "columns": 35}
    assert product["metadata"]["source"].startswith("F15 downscaled forecast")
    assert product["metadata"]["modelVersion"] == "test"
    assert product["metadata"]["modelStatus"] == "provisional"
    assert product["metadata"]["inputForecastId"] == "gfs-1"


def test_ai_forecast_without_checkpoint_provenance_is_rejected():
    forecast=_forecast([[293.15,50,1,0]])
    forecast["metadata"]["resolution"]="ai"
    forecast["metadata"]["dimensions"]={"rows":70,"columns":35}
    with pytest.raises(ValueError,match="provenance-validated"):
        derive_fire_weather(forecast)


def test_flat_east_slope_and_orientation_are_derived_from_official_coordinates():
    arrays = {
        "dem": np.tile(np.arange(35, dtype=float) * 100.0, (70, 1)),
        "wrf_lats": np.linspace(-10, -8, 70),
        "wrf_lons": np.linspace(-78, -77, 35),
    }
    product = terrain_slope_product(arrays)
    features = product["grid"]["features"]
    assert len(features) == 2450
    assert features[0]["properties"]["row"] == 0
    assert features[0]["properties"]["slopeDegrees"] > 0
    flat = terrain_slope_product({**arrays, "dem": np.full((70, 35), 1000.0)})
    assert all(feature["properties"]["slopeDegrees"] == pytest.approx(0) for feature in flat["grid"]["features"])


def test_hdf_history_is_nonblocking_when_unconfigured_or_missing(tmp_path):
    assert inspect_hdf_availability(None)["status"] == "unavailable"
    assert inspect_hdf_availability(tmp_path / "missing.h5")["recordsAvailable"] is False
