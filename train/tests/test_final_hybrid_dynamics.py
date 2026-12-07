from __future__ import annotations

import numpy as np
import pytest

from train.experiments.final_hybrid.dynamics import (
    EARTH_RADIUS_M,
    compute_dynamic_features,
    compute_terrain_geometry,
    compute_wind_relief_interactions,
    physical_wind_diagnostics,
)
from train.experiments.final_hybrid.distribution import analyze_distribution
from train.models.cnn_uv_physics import CNNUVPhysical


def axes():
    lat = np.linspace(-8.0, -12.0, 17)  # descending GFS rows are intentional
    lon = np.linspace(-79.0, -76.0, 13)
    return lat, lon


def test_physical_derivatives_respect_descending_latitude_and_si_units():
    lat, lon = axes()
    y = EARTH_RADIUS_M * np.deg2rad(lat)
    x = EARTH_RADIUS_M * np.cos(np.deg2rad(lat.mean())) * np.deg2rad(lon)
    u = np.broadcast_to(y[None, :, None], (2, len(lat), len(lon))).copy()
    v = np.ones_like(u)
    d = physical_wind_diagnostics(u, v, lat, lon)
    np.testing.assert_allclose(d["vorticity_s-1"], -1.0, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(d["divergence_s-1"], 0.0, atol=1e-10)
    # du/dy=1 and northward wind v=1, so horizontal advection of u is 1 m/s^2.
    np.testing.assert_allclose(d["advection_u_m_s-2"], 1.0, rtol=1e-7)
    assert np.isfinite(x).all()


def test_constant_wind_has_zero_divergence_vorticity_and_advection():
    lat, lon = axes()
    u = np.full((3, len(lat), len(lon)), 4.0)
    v = np.full_like(u, -2.0)
    d = physical_wind_diagnostics(u, v, lat, lon)
    for value in d.values():
        np.testing.assert_allclose(value, 0.0, atol=1e-12)


def test_dynamic_features_have_stable_order_and_hourly_anomalies():
    lat, lon = axes()
    times = np.array(["2024040100", "2024040101"])
    x = np.ones((2, len(lat), len(lon), 4), dtype=np.float32)
    x[..., 2] = 3.0
    x[..., 3] = 4.0
    climate = np.zeros((24, len(lat), len(lon), 4), dtype=np.float32)
    climate[1] = 0.5
    f = compute_dynamic_features(x, times, climate, lat, lon)
    assert f.values.shape == (2, len(lat), len(lon), 15)
    assert f.names[:4] == ("raw_RH", "raw_T", "raw_U", "raw_V")
    assert f.names[11:] == ("divergence_s-1", "vorticity_s-1", "advection_u_m_s-2", "advection_v_m_s-2")
    np.testing.assert_allclose(f.values[0, ..., 4], 1.0)
    np.testing.assert_allclose(f.values[1, ..., 4], 0.5)
    np.testing.assert_allclose(f.values[..., 8], 5.0)
    np.testing.assert_allclose(f.values[..., 9], 0.6)
    np.testing.assert_allclose(f.values[..., 10], 0.8)
    assert np.isfinite(f.values).all()


def test_wind_relief_interactions_do_not_extrapolate_outside_wrf():
    wrf_lat = np.array([0.0, 1.0, 2.0])
    wrf_lon = np.array([0.0, 1.0, 2.0])
    gfs_lat = np.array([2.0, 1.0, 0.0, -1.0])
    gfs_lon = np.array([0.0, 1.0, 2.0, 3.0])
    dh_dx = np.full((3, 3), 0.01)
    dh_dy = np.full((3, 3), 0.02)
    u = np.ones((1, 4, 4))
    v = np.zeros_like(u)
    f = compute_wind_relief_interactions(u, v, gfs_lat, gfs_lon, wrf_lat, wrf_lon, dh_dx, dh_dy)
    assert f.values.shape == (1, 4, 4, 3)
    assert np.all(f.values[0, :3, :3, 2] == 1)
    assert np.all(f.values[0, 3, :, 2] == 0)
    assert np.all(f.values[0, :, 3, 2] == 0)
    assert np.all(f.values[0, 3, :, :2] == 0)
    np.testing.assert_allclose(f.values[0, 0, 1, :2], [0.01, -0.02])


def test_terrain_geometry_uses_seven_contract_channels_and_valid_coordinates():
    lat = np.linspace(-10.0, -8.0, 5)
    lon = np.linspace(-78.0, -77.0, 4)
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    dem = 2000 + 100 * yy + 50 * xx
    geometry, names, gradients = compute_terrain_geometry(dem, lat, lon)
    assert geometry.shape == (5, 4, 7)
    assert names == ("elevation", "dh_dx", "dh_dy", "slope_degrees", "aspect_sin", "aspect_cos", "aspect_flat_mask")
    assert gradients["dh_dx"].shape == dem.shape
    assert np.isfinite(geometry).all()


def test_experimental_model_channel_count_and_legacy_contract_is_unchanged():
    old = CNNUVPhysical(width=8, n_lags=6, wind_relief=False)
    new = CNNUVPhysical(width=8, n_lags=12, wind_relief=True, out_vars=("V",))
    assert old._in_channels() == 90
    assert new._in_channels() == 216
    assert not hasattr(old._make_net(), "terrain")
    assert new._make_net().terrain.shape == (1, 7, 70, 35)
    assert new.config["physical_dynamics_variant"] == "physical_dynamic_v1"
    assert new.config["wind_relief"] is True


def test_distribution_diagnostic_uses_covariates_only_and_writes_json(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(4)
    times_train = np.array([f"202403{i:02d}00" for i in range(1, 5)])
    times_test = np.array(["2024040100", "2024040101"])
    np.savez(data_dir / "train.npz", X=rng.normal(size=(4, 3, 3, 4)).astype(np.float32), times=times_train)
    np.savez(data_dir / "test.npz", X=rng.normal(.2, size=(2, 3, 3, 4)).astype(np.float32), times=times_test)
    output = tmp_path / "private" / "distribution.json"
    result = analyze_distribution(data_dir, output)
    assert output.is_file()
    assert result["variables"]["RH"]["test"]["n"] == 18
    assert "etiquetas desconocidas" in result["purpose"]
    assert len(result["wind"]["test"]["speed_by_hour"]) == 24
