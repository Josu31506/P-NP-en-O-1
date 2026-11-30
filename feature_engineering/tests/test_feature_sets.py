import numpy as np
import pytest
from feature_engineering.feature_sets import select_bundle,combine_sets,feature_set_inventory
from feature_engineering.redundancy_analysis import load_bundle,analyze

def bundle():
 names=['elevation','dh_dx','dh_dy','gradient_magnitude','slope_degrees','aspect_degrees','aspect_sin','aspect_cos','aspect_flat_mask','d2h_dx2','d2h_dy2','d2h_dxdy','laplacian']+[f'{k}_{w}' for w in (3,5,9,15) for k in ('tpi','tri','std','range')]+['mean_3','min_3','max_3','mean_15']
 assert len(names)==33
 def item(ns):
  x=np.arange(4*len(ns),dtype=float).reshape(2,2,len(ns));return dict(feature_names=np.array(ns),features_raw=x,features_normalized=x+1,wrf_lats=np.array([1.,2.]),wrf_lons=np.array([3.,4.]))
 t=item(names);t['landform_onehot']=np.eye(9,dtype='u1')[np.zeros((2,2),dtype=int)]
 return {'terrain':t,'boundary':item([f'b{i}' for i in range(10)]),'hessian':item([f'h{i}' for i in range(4)])}
def test_set_dimensions_order():
 b=bundle(); expected={'terrain_basic':1,'terrain_geometry':7,'terrain_morphology':16,'terrain_full':32,'terrain_full_landforms':41,'terrain_boundary':10,'terrain_hessian':4,'terrain_experimental':14,'terrain_full_experimental':55,'terrain_morphology_experimental':30}
 for k,n in expected.items():
  a,names=select_bundle(b,k);assert a.shape==(2,2,n);assert len(names)==n and len(names)==len(set(names))
def test_channels_first_values_and_combine():
 b=bundle();a,n=select_bundle(b,'terrain_basic',normalized=False,channels_first=True);assert a.shape==(1,2,2);np.testing.assert_array_equal(a[0],b['terrain']['features_raw'][...,0])
 with pytest.raises(ValueError,match='duplicados'):combine_sets(b,['terrain_basic','terrain_basic'])
def test_coords_finite_and_names():
 b=bundle();b['boundary']['wrf_lons']=np.array([3.,5.])
 with pytest.raises(ValueError,match='Coordenadas'):select_bundle(b,'terrain_experimental')
 b=bundle();b['terrain']['feature_names'][1]=b['terrain']['feature_names'][0]
 with pytest.raises(ValueError,match='duplicados'):select_bundle(b,'terrain_basic')
def test_inventory():
 inv=feature_set_inventory(bundle());assert inv['terrain_full_experimental']['count']==55
