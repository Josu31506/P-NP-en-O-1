import numpy as np
import pytest
from feature_engineering.boundary_features import compute_boundary_features
from feature_engineering.terrain_features import detrended_tpi, compute_terrain_features
from feature_engineering.build_features import calculate_features

def coords(n=17): return np.linspace(-10.2,-9.8,n),np.linspace(-78.2,-77.8,n)
def test_coverage():
 lat,lon=coords(); f=compute_boundary_features(np.ones((17,17)),lat,lon)
 for w in (3,5,9,15):
  a=f[f'coverage_{w}']; assert np.all((a>0)&(a<=1))
  r=w//2; assert np.all(a[r:-r,r:-r]==1)
  assert a[0,0]<1 and a[0,0]>0

def test_distance():
 lat,lon=coords(5); f=compute_boundary_features(np.ones((5,5)),lat,lon)
 d=f['distance_to_boundary_cells']; assert d[0,2]==0 and d[2,2]==2 and d[1,1]==1
 assert f['distance_to_boundary_m'][0,2]==pytest.approx(0)
 assert f['distance_to_boundary_m'][2,2]>f['distance_to_boundary_m'][1,1]

@pytest.mark.parametrize('sx,sy',[ (0,0),(.02,0),(0,-.03),(.015,.02)])
def test_planar_detrending_including_edges(sx,sy):
 lat,lon=coords();R=6_371_008.8;phi=np.deg2rad(lat);lam=np.deg2rad(lon)
 x=R*np.cos(phi.mean())*(lam[None,:]-lam.mean());y=R*(phi[:,None]-phi.mean())
 h=1200+sx*x+sy*y
 for w in (3,5,9,15): assert np.max(np.abs(detrended_tpi(h,lat,lon,w)))<1e-7

def test_mountain_valley_finite_repeat():
 lat,lon=coords(); y,x=np.mgrid[-8:9,-8:9]; mound=np.exp(-(x*x+y*y)/12)*1000
 for h in (mound,-mound):
  a=detrended_tpi(h,lat,lon,5);b=detrended_tpi(h,lat,lon,5)
  assert np.isfinite(a).all();np.testing.assert_array_equal(a,b);assert abs(a[8,8])>1

def test_original_channels_unchanged():
 lat,lon=coords();y,x=np.mgrid[:17,:17];h=1000+3*x*x+2*y*y
 p,_=calculate_features(h,lat,lon); m,_=compute_terrain_features(h,lat,lon)
 assert p['features_raw'].shape[-1]==33
 assert p['feature_names'].tolist()==list(m)
 np.testing.assert_array_equal(p['features_raw'],np.stack(list(m.values()),-1).astype(np.float32))
