import numpy as np
import pytest
from feature_engineering.hessian_features import hessian_descriptors,compute_hessian_features
from feature_engineering.terrain_features import spatial_derivatives,compute_terrain_features

def desc(H): return hessian_descriptors(np.full((3,3),H[0,0]),np.full((3,3),H[1,1]),np.full((3,3),H[0,1]))[1,1]
def test_flat_and_tilted():
 z=np.zeros((3,3));o=hessian_descriptors(z,z,z);assert np.all(o==0)
 # Hessian is independent of adding a linear plane.
 x,y=np.mgrid[-5:6,-5:6];lat=np.linspace(-10.1,-9.9,11);lon=np.linspace(-78.1,-77.9,11)
 a=compute_terrain_features(3*x+7*y,lat,lon)[0];b=compute_terrain_features(100+3*x+7*y+0*x*y,lat,lon)[0]
 for k in ('d2h_dx2','d2h_dy2','d2h_dxdy'): np.testing.assert_allclose(a[k],b[k],atol=1e-18)
@pytest.mark.parametrize('H,signs', [([-2,0,0,-2],(-1,-1)),([2,0,0,2],(1,1)),([0,-1,-1,0],(-1,1)),([-1,0,0,0],(-1,0)),([1,0,0,0],(0,1))])
def test_geomorphic_signs(H,signs):
 M=np.array(H).reshape(2,2);ev=np.linalg.eigvalsh(M);actual=desc(M)
 assert np.sign(actual[0])==signs[0] and np.sign(actual[1])==signs[1]
 np.testing.assert_allclose(actual[:2],ev)
 assert 0<=actual[3]<=1

def test_rotation_invariance():
 H=np.array([[3.,1.],[1.,-2.]])
 theta=.73;Q=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
 np.testing.assert_allclose(desc(H)[:2],desc(Q@H@Q.T)[:2],atol=1e-12)

def test_det_trace_laplacian_and_order():
 rng=np.random.default_rng(4);xx=rng.normal(size=(8,7));yy=rng.normal(size=(8,7));xy=rng.normal(size=(8,7));f=hessian_descriptors(xx,yy,xy)
 assert np.all(f[...,0]<=f[...,1]);np.testing.assert_allclose(f[...,2],f[...,0]*f[...,1],atol=1e-12);np.testing.assert_allclose(f[...,0]+f[...,1],xx+yy,atol=1e-12)
 lat=np.linspace(-10,-9,8);lon=np.linspace(-78,-77,7);maps,_=compute_terrain_features(np.add.outer(np.arange(8.)**2,np.arange(7.)**2),lat,lon)
 h,_=compute_hessian_features(maps);np.testing.assert_allclose(h['hessian_eigenvalue_min']+h['hessian_eigenvalue_max'],maps['laplacian'],atol=1e-12)

def test_near_zero_finite_repeat():
 z=np.full((4,4),1e-16);a=hessian_descriptors(z,-z,z*.2);b=hessian_descriptors(z,-z,z*.2)
 assert np.isfinite(a).all();np.testing.assert_array_equal(a,b);assert np.all(a[...,3]==0)
