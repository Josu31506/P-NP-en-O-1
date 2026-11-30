import numpy as np
import pytest
from feature_engineering.artifact_validation import validate_npz,validate_all
from feature_engineering.feature_sets import select_bundle

TERRAIN=('elevation','dh_dx','dh_dy','gradient_magnitude','slope_degrees','aspect_degrees','aspect_sin','aspect_cos','aspect_flat_mask','d2h_dx2','d2h_dy2','d2h_dxdy','laplacian','tpi_3','tri_3','std_3','range_3','mean_3','min_3','max_3','tpi_5','tri_5','std_5','range_5','tpi_9','tri_9','std_9','range_9','tpi_15','tri_15','std_15','range_15','mean_15')
BOUNDARY=('distance_to_boundary_cells','distance_to_boundary_m')+tuple(x for w in (3,5,9,15) for x in (f'coverage_{w}',f'detrended_tpi_{w}'))
HESSIAN=('hessian_eigenvalue_min','hessian_eigenvalue_max','hessian_determinant','hessian_anisotropy')
def make_artifact(path,kind,lap=0.):
 names={'terrain':TERRAIN,'boundary':BOUNDARY,'hessian':HESSIAN}[kind];h,w=70,35;c=len(names);raw=np.zeros((h,w,c),np.float32)
 if kind=='terrain':raw[...,names.index('aspect_flat_mask')]=1
 if kind=='boundary':
  for n in names:
   if n.startswith('coverage_'):raw[...,names.index(n)]=1
 if kind=='hessian':raw[...,0]=lap/2;raw[...,1]=lap/2;raw[...,2]=(lap/2)**2
 mean=np.zeros(c);scale=np.ones(c);norm=raw.copy()
 payload=dict(features_raw=raw,features_normalized=norm,feature_names=np.array(names),wrf_lats=np.linspace(-10,-8,h),wrf_lons=np.linspace(-78,-77,w),normalization_mean=mean,normalization_scale=scale)
 if kind=='terrain':
  cl=np.zeros((h,w),np.uint8);payload.update(landform_classes=cl,landform_onehot=np.eye(9,dtype=np.uint8)[cl],normalization_method=np.array(['zscore']*c,dtype='<U8'))
  payload['normalization_method'][names.index('aspect_degrees')]='identity';payload['normalization_method'][names.index('aspect_sin')]='identity';payload['normalization_method'][names.index('aspect_cos')]='identity';payload['normalization_method'][names.index('aspect_flat_mask')]='identity'
 np.savez(path,**payload);return payload

def test_synthetic_artifacts_validate_and_math(tmp_path):
 t=make_artifact(tmp_path/'terrain.npz','terrain');make_artifact(tmp_path/'boundary.npz','boundary');make_artifact(tmp_path/'hessian.npz','hessian')
 validate_npz(tmp_path/'terrain.npz','terrain');validate_npz(tmp_path/'boundary.npz','boundary',t);validate_npz(tmp_path/'hessian.npz','hessian',t)

def test_missing_key_and_bad_normalization(tmp_path):
 d=make_artifact(tmp_path/'source.npz','boundary');d.pop('features_normalized');np.savez(tmp_path/'bad.npz',**d)
 with pytest.raises(ValueError,match='missing keys'):validate_npz(tmp_path/'bad.npz','boundary')
 d=make_artifact(tmp_path/'source2.npz','boundary');d['features_normalized'][0,0,0]=5;np.savez(tmp_path/'bad_norm.npz',**d)
 with pytest.raises(ValueError,match='raw/normalized'):validate_npz(tmp_path/'bad_norm.npz','boundary')

def test_hessian_trace_and_normalization_failures(tmp_path):
 t=make_artifact(tmp_path/'terrain.npz','terrain');h=make_artifact(tmp_path/'hessian.npz','hessian')
 h['features_raw'][...,0]=1;h['features_raw'][...,1]=1;h['features_raw'][...,2]=1
 h['features_normalized'][...,0]=1;h['features_normalized'][...,1]=1
 np.savez(tmp_path/'bad_trace.npz',**h)
 with pytest.raises(ValueError,match='trace/laplacian'):validate_npz(tmp_path/'bad_trace.npz','hessian',t)
 h=make_artifact(tmp_path/'hessian2.npz','hessian');h['features_normalized'][0,0,0]=2;np.savez(tmp_path/'bad_hnorm.npz',**h)
 with pytest.raises(ValueError,match='raw/normalized'):validate_npz(tmp_path/'bad_hnorm.npz','hessian',t)

def test_official_bundle_if_available():
 from pathlib import Path
 p=Path('feature_engineering/outputs/terrain_features.npz')
 if not p.exists():pytest.skip('official artifacts are not available in a clean checkout')
 r=validate_all();assert r['terrain']['features_raw'].shape==(70,35,33);assert r['boundary']['features_raw'].shape==(70,35,10);assert r['hessian']['features_raw'].shape==(70,35,4)

def test_synthetic_channels_first_and_torch_cpu():
 torch=pytest.importorskip('torch');x=np.random.default_rng(3).normal(size=(70,35,7)).astype('f4');a=np.ascontiguousarray(x.transpose(2,0,1));B=2
 class Static(torch.nn.Module):
  def __init__(self,x):super().__init__();self.register_buffer('terrain',torch.tensor(x))
 s=Static(a);met=torch.zeros(B,64,70,35);joined=torch.cat([met,s.terrain[None].expand(B,-1,-1,-1)],1);y=torch.nn.Conv2d(joined.shape[1],4,1)(joined)
 assert y.shape==(B,4,70,35) and torch.isfinite(y).all() and not list(s.parameters())
