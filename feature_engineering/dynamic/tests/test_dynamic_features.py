from types import SimpleNamespace

import numpy as np
import pytest

from feature_engineering.dynamic.advection_features import scalar_advection
from feature_engineering.dynamic.normalization import apply_normalization, fit_normalization
from feature_engineering.dynamic.orographic_features import (
    compute_orographic_features, interpolate_gfs_to_wrf, orographic_wind_interaction,
)
from feature_engineering.dynamic.spatial_gradients import physical_gradient
from feature_engineering.dynamic.thermodynamic_features import compute_thermodynamic_features
from feature_engineering.dynamic.dynamic_feature_sets import compute_dynamic_features
from feature_engineering.dynamic.temporal_features import causal_differences
from feature_engineering.dynamic.wind_features import compute_wind_features


@pytest.fixture
def grid():
    return SimpleNamespace(gfs_lats=np.linspace(2, 0, 5), gfs_lons=np.linspace(10, 14, 7),
                           wrf_lats=np.linspace(.25, 1.75, 4), wrf_lons=np.linspace(10.5, 13.5, 5))


def test_physical_gradient_linear_plane_and_orientation(grid):
    lat, lon = np.meshgrid(grid.gfs_lats, grid.gfs_lons, indexing="ij")
    # Field affine in physical east/north coordinates.
    lat0 = np.deg2rad(grid.gfs_lats.mean())
    x = 6_371_000 * np.cos(lat0) * np.deg2rad(lon)
    y = 6_371_000 * np.deg2rad(lat)
    field = 4*x + 3*y
    dx, dy = physical_gradient(field, grid.gfs_lats, grid.gfs_lons)
    assert np.allclose(dx[:, 1:-1], 4, atol=.02)
    assert np.allclose(dy[1:-1], 3, atol=.02)


def test_wind_components_calm_and_kinematics(grid):
    u=np.full((2,5,7),3,dtype=np.float32); v=np.full_like(u,4)
    out=compute_wind_features(u,v,grid.gfs_lats,grid.gfs_lons)
    assert np.allclose(out["wind_speed"],5)
    assert np.allclose(out["wind_direction_east_unit"],.6)
    assert np.allclose(out["wind_direction_north_unit"],.8)
    assert np.allclose(out["wind_divergence"],0,atol=1e-8)
    calm=compute_wind_features(np.zeros_like(u),np.zeros_like(v),grid.gfs_lats,grid.gfs_lons)
    assert np.isfinite(calm["wind_direction_east_unit"]).all()
    assert np.all(calm["wind_direction_north_unit"]==0)


def test_thermodynamics_rh_zero_and_units():
    out=compute_thermodynamic_features(np.array([280.,280.]),np.array([0.,100.]))
    assert np.isfinite(np.stack(list(out.values()))).all()
    assert out["vapor_pressure_deficit_hpa"][0] > out["vapor_pressure_deficit_hpa"][1]
    assert out["dewpoint_k"][1] == pytest.approx(280, abs=1e-3)


def test_scalar_advection_sign_for_uniform_eastward_wind(grid):
    lat,lon=np.meshgrid(grid.gfs_lats,grid.gfs_lons,indexing="ij")
    lat0=np.deg2rad(grid.gfs_lats.mean())
    field=6_371_000*np.cos(lat0)*np.deg2rad(lon)
    out=scalar_advection(field,np.ones_like(field),np.zeros_like(field),grid.gfs_lats,grid.gfs_lons)
    assert np.allclose(out[:,1:-1],-1,atol=.01)


def test_interpolation_affine_and_no_extrapolation(grid):
    lat,lon=np.meshgrid(grid.gfs_lats,grid.gfs_lons,indexing="ij")
    values=2*lat+3*lon
    actual=interpolate_gfs_to_wrf(values,grid.gfs_lats,grid.gfs_lons,grid.wrf_lats,grid.wrf_lons)
    yy,xx=np.meshgrid(grid.wrf_lats,grid.wrf_lons,indexing="ij")
    assert np.allclose(actual,2*yy+3*xx,atol=1e-5)
    with pytest.raises(ValueError):
        interpolate_gfs_to_wrf(values,grid.gfs_lats,grid.gfs_lons,np.array([3.]),grid.wrf_lons)


def test_orographic_ascent_flat_calm_and_alignment():
    ones=np.ones((3,4),dtype=np.float32)
    flat=orographic_wind_interaction(ones,ones,np.zeros_like(ones),np.zeros_like(ones))
    assert np.all(flat["wind_terrain_ascent_proxy"]==0)
    assert np.all(flat["wind_terrain_alignment_cosine"]==0)
    east=orographic_wind_interaction(ones,np.zeros_like(ones),ones,np.zeros_like(ones))
    assert np.allclose(east["wind_terrain_ascent_proxy"],1)
    assert np.allclose(east["wind_terrain_alignment_cosine"],1)


def test_causal_differences_and_missing_hour_mask():
    times=np.array([f"20240101{i:02d}" for i in range(3)])
    x=np.zeros((3,3,2,2,4),dtype=np.float32)
    x[:,0]=1; x[:,1]=2; x[:,2]=3
    d1,d2,valid=causal_differences(x,times)
    assert np.all(d1==1) and np.all(d2==1)
    assert valid[-1].tolist()==[1.,1.]
    _,_,gaps=causal_differences(x,np.array(["2024010100","2024010101","2024010103"]))
    assert gaps[-1,0]==0


def test_train_only_normalization():
    x=np.zeros((4,2,3,4,1),dtype=np.float32); x[0]=1; x[1]=3; x[2]=100; x[3]=-100
    mean,scale=fit_normalization(x,np.array([0,1]))
    assert mean[0]==2
    assert apply_normalization(x[:2],mean,scale).mean()==pytest.approx(0,abs=1e-6)


def test_orographic_tensor_shapes(grid):
    x=np.zeros((2,3,17,13,4),dtype=np.float32); x[...,2]=2
    dem=np.add.outer(np.linspace(0,1,4),np.linspace(0,1,5)).astype(np.float32)
    st=SimpleNamespace(gfs_lats=np.linspace(2,0,17),gfs_lons=np.linspace(10,14,13),
                        wrf_lats=grid.wrf_lats,wrf_lons=grid.wrf_lons)
    values,names=compute_orographic_features(x,st,dem)
    assert values.shape==(2,3,4,5,5)
    assert names==["wind_terrain_ascent_proxy","wind_terrain_normal_component",
                   "wind_terrain_tangent_component","windward_exposure",
                   "wind_terrain_alignment_cosine"]
    assert np.isfinite(values).all()


def test_named_dynamic_set_shape_finiteness_and_reproducibility(grid):
    x=np.zeros((2,3,17,13,4),dtype=np.float32)
    x[...,0]=65; x[...,1]=280; x[...,2]=3; x[...,3]=4
    st=SimpleNamespace(gfs_lats=np.linspace(2,0,17),gfs_lons=np.linspace(10,14,13))
    times=np.array(["2024010101","2024010102"])
    a,names=compute_dynamic_features(x,times,st,"full")
    b,names2=compute_dynamic_features(x,times,st,"full")
    assert a.shape==(2,3,17,13,len(names))
    assert names==names2 and np.array_equal(a,b)
    assert np.isfinite(a).all()
    assert "temperature_advection_k_s" in names and "wind_divergence" in names
