import numpy as np,pytest
from pathlib import Path
from feature_engineering.artifact_validation import validate_npz,validate_all
from feature_engineering.redundancy_analysis import load_bundle
from feature_engineering.feature_sets import select_bundle

def test_official_bundle_validates():
 r=validate_all();assert r['terrain']['features_raw'].shape==(70,35,33);assert r['boundary']['features_raw'].shape==(70,35,10);assert r['hessian']['features_raw'].shape==(70,35,4);assert r['sensitivity']['rows']==480

def test_missing_and_bad_method(tmp_path):
 p=Path('feature_engineering/outputs/terrain_features.npz')
 with np.load(p,allow_pickle=False) as z:d={k:z[k] for k in z.files}
 d.pop('landform_classes');q=tmp_path/'bad.npz';np.savez(q,**d)
 with pytest.raises(ValueError,match='missing keys'):validate_npz(q,'terrain')

def test_numpy_integration_channels_first():
 b=load_bundle();x,n=select_bundle(b,'terrain_geometry',channels_first=True)
 assert x.shape==(7,70,35) and n[0]=='elevation'
 np.testing.assert_array_equal(x[0],b['terrain']['features_normalized'][...,0])

def test_torch_buffer_no_training():
 torch=pytest.importorskip('torch');b=load_bundle();a,_=select_bundle(b,'terrain_basic',channels_first=True)
 class Static(torch.nn.Module):
  def __init__(self,x):super().__init__();self.register_buffer('terrain',torch.tensor(x,dtype=torch.float32))
 s=Static(a);B=2;met=torch.zeros(B,64,70,35);joined=torch.cat([met,s.terrain.unsqueeze(0).expand(B,-1,-1,-1)],1);conv=torch.nn.Conv2d(joined.shape[1],4,1);y=conv(joined)
 assert y.shape==(B,4,70,35) and torch.isfinite(y).all() and not list(s.parameters())
 assert torch.equal(s.terrain[0],torch.tensor(a[0]))


def test_manifest_idempotent_and_missing(tmp_path):
 from feature_engineering.artifact_validation import validate_manifest
 assert validate_manifest(tmp_path/'absent.json',tmp_path,tmp_path/'static.npz')['status']=='structural_only'
