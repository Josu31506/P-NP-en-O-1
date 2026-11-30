"""Validación central de contratos topográficos versionados, sin pickle."""
from pathlib import Path
import hashlib,json
import numpy as np
TERRAIN=('elevation','dh_dx','dh_dy','gradient_magnitude','slope_degrees','aspect_degrees','aspect_sin','aspect_cos','aspect_flat_mask','d2h_dx2','d2h_dy2','d2h_dxdy','laplacian','tpi_3','tri_3','std_3','range_3','mean_3','min_3','max_3','tpi_5','tri_5','std_5','range_5','tpi_9','tri_9','std_9','range_9','tpi_15','tri_15','std_15','range_15','mean_15')
BOUNDARY=('distance_to_boundary_cells','distance_to_boundary_m')+tuple(x for w in (3,5,9,15) for x in (f'coverage_{w}',f'detrended_tpi_{w}'))
HESSIAN=('hessian_eigenvalue_min','hessian_eigenvalue_max','hessian_determinant','hessian_anisotropy')
def validate_npz(path,kind,reference=None):
 p=Path(path)
 if not p.is_file():raise FileNotFoundError(p)
 with np.load(p,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
 names=tuple(d.get('feature_names',np.array([])).astype(str).tolist());expected={'terrain':TERRAIN,'boundary':BOUNDARY,'hessian':HESSIAN}[kind]
 req={'features_raw','features_normalized','feature_names','wrf_lats','wrf_lons','normalization_mean','normalization_scale'}
 if kind=='terrain':req|={'landform_classes','landform_onehot','normalization_method'}
 if req-set(d):raise ValueError(f'{kind}: missing keys {sorted(req-set(d))}')
 raw,norm=d['features_raw'],d['features_normalized'];h,w,c=raw.shape
 if names!=expected:raise ValueError(f'{kind}: channel order/schema mismatch')
 if len(set(names))!=c or norm.shape!=raw.shape or c!=len(names):raise ValueError('channel dimensions/names invalid')
 if raw.dtype!=np.float32 or norm.dtype!=np.float32:raise ValueError('feature tensors must be float32')
 if kind=='terrain' and (h,w)!=(70,35):raise ValueError('terrain grid must be 70x35')
 if kind=='boundary' and (h,w)!=(70,35):raise ValueError('boundary grid must be 70x35')
 if kind=='hessian' and (h,w)!=(70,35):raise ValueError('hessian grid must be 70x35')
 if d['wrf_lats'].shape!=(h,) or d['wrf_lons'].shape!=(w,) or np.any(np.diff(d['wrf_lats'])<=0) or np.any(np.diff(d['wrf_lons'])<=0):raise ValueError('coordinate order/shape invalid')
 for k in ('features_raw','features_normalized','wrf_lats','wrf_lons','normalization_mean','normalization_scale'):
  if not np.isfinite(d[k]).all():raise ValueError(f'{k} non-finite')
 if d['normalization_mean'].shape!=(c,) or d['normalization_scale'].shape!=(c,) or np.any(d['normalization_scale']<=0):raise ValueError('normalization parameters invalid')
 if kind=='terrain':
  methods=d['normalization_method'].astype(str)
  if methods.shape!=(c,) or not set(methods)<={'zscore','identity'}:raise ValueError('normalization methods invalid')
  rebuilt=(raw-d['normalization_mean'])/d['normalization_scale']
  for i,m in enumerate(methods):
   if m=='identity':rebuilt[...,i]=raw[...,i]
  if not np.allclose(rebuilt,norm,rtol=2e-5,atol=2e-5):raise ValueError('raw/normalized mismatch')
  cl=d['landform_classes'];oh=d['landform_onehot']
  if cl.shape!=(h,w) or oh.shape!=(h,w,9) or cl.dtype.kind not in 'iu' or cl.min()<0 or cl.max()>8 or not np.array_equal(oh,np.eye(9,dtype=oh.dtype)[cl]):raise ValueError('landform encoding invalid')
  ix=names.index('slope_degrees');asp=names.index('aspect_degrees')
  if np.any((raw[...,ix]<0)|(raw[...,ix]>=90)) or np.any((raw[...,asp]<0)|(raw[...,asp]>=360)):raise ValueError('slope/aspect out of range')
 if kind=='boundary':
  for n in (x for x in names if x.startswith('coverage_')):
   a=raw[...,names.index(n)];
   if np.any((a<0)|(a>1)):raise ValueError('coverage out of range')
  for n in ('distance_to_boundary_m','distance_to_boundary_cells'):
   if np.any(raw[...,names.index(n)]<0):raise ValueError('negative distance')
  rebuilt=(raw-d['normalization_mean'])/d['normalization_scale']
  if not np.allclose(rebuilt,norm,rtol=2e-5,atol=2e-5):raise ValueError('boundary raw/normalized mismatch')
 if kind=='hessian':
  lo,hi=raw[...,0],raw[...,1]
  if np.any(lo>hi) or np.any((raw[...,3]<0)|(raw[...,3]>1)):raise ValueError('Hessian ranges/order invalid')
  if not np.allclose(raw[...,2],lo*hi,rtol=2e-4,atol=1e-10):raise ValueError('Hessian determinant/eigenvalues inconsistent')
 if reference:
  if not np.array_equal(d['wrf_lats'],reference['wrf_lats']) or not np.array_equal(d['wrf_lons'],reference['wrf_lons']):raise ValueError('coordinate mismatch')
  if kind=='hessian' and reference:
   base_names=reference['feature_names'].astype(str).tolist()
   if 'laplacian' not in base_names:raise ValueError('reference terrain artifact lacks laplacian')
   lap=reference['features_raw'][...,base_names.index('laplacian')]
   if not np.allclose(d['features_raw'][...,0]+d['features_raw'][...,1],lap,rtol=2e-4,atol=1e-10):raise ValueError('Hessian trace/laplacian inconsistent')
 if kind=='hessian':
  rebuilt=(raw-d['normalization_mean'])/d['normalization_scale']
  # Anisotropy is stored with identity scaling on its natural [0,1] range.
  rebuilt[...,3]=raw[...,3]
  if not np.allclose(rebuilt,norm,rtol=2e-5,atol=2e-5):raise ValueError('Hessian raw/normalized mismatch')
 d['artifact_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 d['schema_version']=1
 return d
def validate_sensitivity(path):
 p=Path(path);m=json.loads((p/'sensitivity_metadata.json').read_text(encoding='utf-8'));r=__import__('pandas').read_csv(p/'sensitivity_results.csv')
 if len(r)!=480 or r.config_id.nunique()!=480 or m.get('total')!=480:raise ValueError('sensitivity schema/config count mismatch')
 return {'rows':len(r),'config_ids':r.config_id.tolist()}
def validate_all(root='feature_engineering/outputs'):
 p=Path(root);t=validate_npz(p/'terrain_features.npz','terrain');b=validate_npz(p/'boundary_features.npz','boundary',t);h=validate_npz(p/'hessian_features.npz','hessian',t)
 sens=validate_sensitivity(p/'sensitivity')
 from .feature_sets import feature_set_inventory
 from .redundancy_analysis import load_bundle
 inv=feature_set_inventory(load_bundle(p)); expected={'terrain_basic':1,'terrain_geometry':7,'terrain_morphology':16,'terrain_full':32,'terrain_full_landforms':41,'terrain_boundary':10,'terrain_hessian':4,'terrain_experimental':14,'terrain_full_experimental':55,'terrain_morphology_experimental':30}
 if {k:v['count'] for k,v in inv.items()}!=expected:raise ValueError('feature set dimensions mismatch')
 return {'terrain':t,'boundary':b,'hessian':h,'sensitivity':sens,'feature_sets':inv}


def file_sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def _module_sha(name):
 from importlib.util import find_spec
 spec=find_spec(name)
 return file_sha256(spec.origin) if spec and spec.origin and Path(spec.origin).is_file() else None

def build_manifest(output_dir='feature_engineering/outputs',static_path='data/static.npz',config=None,write=True):
 """Crea manifiesto determinista de procedencia; hashes sólo en outputs."""
 from importlib.metadata import version
 import platform,sys
 out=Path(output_dir);artifacts={}
 for kind,fn in [('terrain','terrain_features.npz'),('boundary','boundary_features.npz'),('hessian','hessian_features.npz')]:
  d=validate_npz(out/fn,kind)
  artifacts[fn]={'sha256':file_sha256(out/fn),'kind':kind,'schema_version':1,'shape':list(d['features_raw'].shape),'dtype':str(d['features_raw'].dtype),'feature_names':d['feature_names'].astype(str).tolist(),'coordinates_sha256':hashlib.sha256(d['wrf_lats'].tobytes()+d['wrf_lons'].tobytes()).hexdigest(),'depends_on':['static.npz'] if kind in ('terrain','boundary') else ['terrain_features.npz']}
 cfg=config or {'windows':[3,5,9,15],'local_window':3,'regional_window':15,'tpi_threshold':1.0,'slope_flat_degrees':2.0,'tri_flat_m':50.0,'earth_radius_m':6371008.8}
 cfg_json=json.dumps(cfg,sort_keys=True,separators=(',',':'),allow_nan=False)
 manifest={'schema_version':1,'algorithm_version':'terrain-feature-engineering-1.1.6B','source':{'filename':Path(static_path).name,'sha256':file_sha256(static_path)},'configuration':cfg,'configuration_sha256':hashlib.sha256(cfg_json.encode('utf-8')).hexdigest(),'artifacts':artifacts,'modules':{n:_module_sha(n) for n in ('feature_engineering.terrain_features','feature_engineering.boundary_features','feature_engineering.hessian_features','feature_engineering.terrain_sensitivity')},'software':{'python':platform.python_version(),'numpy':np.__version__,'scipy':version('scipy'),'pandas':version('pandas')}}
 if write:(out/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True),encoding='utf-8')
 return manifest

def validate_manifest(manifest_path,output_dir='feature_engineering/outputs',static_path='data/static.npz',config=None):
 p=Path(manifest_path)
 if not p.exists():return {'status':'structural_only','provenance_verified':False,'reason':'manifest missing'}
 m=json.loads(p.read_text(encoding='utf-8'))
 if m.get('schema_version')!=1:raise ValueError('incompatible manifest schema version')
 current=build_manifest(output_dir,static_path,config,write=False)
 if m['source']['sha256']!=current['source']['sha256']:raise ValueError('static.npz source changed')
 if m['configuration_sha256']!=current['configuration_sha256']:raise ValueError('topographic configuration changed')
 for name,entry in current['artifacts'].items():
  old=m['artifacts'].get(name)
  if old is None or old.get('sha256')!=entry['sha256']:raise ValueError(f'artifact modified or missing: {name}')
  if old.get('feature_names')!=entry['feature_names'] or old.get('shape')!=entry['shape']:raise ValueError(f'artifact schema/order changed: {name}')
 if m.get('modules')!=current['modules']:raise ValueError('generator module identity changed')
 return {'status':'full','provenance_verified':True,'manifest':m}
