"""Conjuntos topográficos seleccionables por nombre, sin dependencia de PyTorch."""
import numpy as np
BASE_GEOMETRY=('elevation','dh_dx','dh_dy','slope_degrees','aspect_sin','aspect_cos','aspect_flat_mask')
SETS={
'terrain_basic':('elevation',),
'terrain_geometry':BASE_GEOMETRY,
'terrain_morphology':BASE_GEOMETRY+('tpi_3','tpi_5','tpi_9','tpi_15','tri_3','tri_15','d2h_dx2','d2h_dy2','d2h_dxdy'),
}

def list_feature_sets(): return ['terrain_basic','terrain_geometry','terrain_morphology','terrain_full','terrain_full_landforms','terrain_boundary','terrain_hessian','terrain_experimental','terrain_full_experimental','terrain_morphology_experimental']
def feature_set_inventory(bundle):
 return {n:{'count':len(select_bundle(bundle,n)[1]),'channels':select_bundle(bundle,n)[1]} for n in list_feature_sets()}
def names_for(name,continuous_names):
 n=list(map(str,continuous_names))
 if len(n)!=len(set(n)): raise ValueError('Nombres de canal duplicados')
 if name in SETS: out=list(SETS[name])
 elif name in ('terrain_full','terrain_full_landforms'): out=[x for x in n if x!='aspect_degrees']
 elif name in ('terrain_boundary','terrain_hessian','terrain_experimental','terrain_full_experimental','terrain_morphology_experimental'): raise ValueError('Este conjunto requiere combinar varios archivos NPZ mediante select_bundle')
 else: raise ValueError(f'Conjunto desconocido: {name}')
 missing=set(out)-set(n)
 if missing: raise ValueError(f'Canales inexistentes: {sorted(missing)}')
 if name=='terrain_full_landforms': out += [f'landform_{i}' for i in range(9)]
 return out

def select_bundle(bundle,name,normalized=True,channels_first=False):
 """Selecciona canales de bundle {features, names, coords, landforms?} por nombre."""
 if name not in list_feature_sets(): raise ValueError(f'Conjunto desconocido: {name}')
 arrays=[];names=[];lat=lon=None
 for group in ('terrain','boundary','hessian'):
  item=bundle.get(group)
  if item is None: continue
  x=item['features_normalized' if normalized else 'features_raw']; ns=list(map(str,item['feature_names']))
  if len(ns)!=len(set(ns)): raise ValueError(f'Nombres duplicados en {group}')
  if x.ndim!=3 or x.shape[-1]!=len(ns): raise ValueError(f'Dimensiones inválidas en {group}')
  for key in ('wrf_lats','wrf_lons'):
   v=np.asarray(item[key]);old=lat if key=='wrf_lats' else lon
   if old is not None and not np.array_equal(old,v): raise ValueError('Coordenadas incompatibles entre archivos')
   if key=='wrf_lats': lat=v
   else: lon=v
  if not np.isfinite(x).all(): raise ValueError(f'Valores no finitos en {group}')
  arrays.append(x);names.extend(ns)
 if not arrays: raise ValueError('Bundle vacío')
 allx=np.concatenate(arrays,axis=-1)
 if len(names)!=len(set(names)): raise ValueError('Nombres ambiguos/duplicados al combinar grupos')
 index={n:i for i,n in enumerate(names)}
 if name in ('terrain_basic','terrain_geometry','terrain_morphology','terrain_full','terrain_full_landforms'):
  selected=names_for(name,bundle['terrain']['feature_names'])
  ids=[index[n] for n in selected if n in index]; result=allx[...,ids]
  if name=='terrain_full_landforms':
   if 'landform_onehot' not in bundle['terrain']: raise ValueError('Falta landform_onehot')
   oh=bundle['terrain']['landform_onehot'].astype(result.dtype);result=np.concatenate([result,oh],-1)
 elif name=='terrain_boundary': selected=list(map(str,bundle['boundary']['feature_names']));result=bundle['boundary']['features_normalized' if normalized else 'features_raw']
 elif name=='terrain_hessian': selected=list(map(str,bundle['hessian']['feature_names']));result=bundle['hessian']['features_normalized' if normalized else 'features_raw']
 elif name=='terrain_experimental':
  selected=list(map(str,bundle['boundary']['feature_names']))+list(map(str,bundle['hessian']['feature_names']));ids=[index[n] for n in selected];result=allx[...,ids]
 elif name=='terrain_full_experimental':
  selected=names_for('terrain_full',bundle['terrain']['feature_names'])+list(map(str,bundle['terrain']['landform_onehot'].shape[-1]*[None]))+list(map(str,bundle['boundary']['feature_names']))+list(map(str,bundle['hessian']['feature_names']));ids=[index[n] for n in selected if n in index];result=allx[...,ids];result=np.concatenate([result,bundle['terrain']['landform_onehot'].astype(result.dtype)],axis=-1);selected=[n for n in selected if n!='None']+[f'landform_{i}' for i in range(9)]
 else:
  selected=list(SETS['terrain_morphology'])+list(map(str,bundle['boundary']['feature_names']))+list(map(str,bundle['hessian']['feature_names']));ids=[index[n] for n in selected];result=allx[...,ids]
 if channels_first: result=np.ascontiguousarray(result.transpose(2,0,1))
 return result,selected

def combine_sets(bundle,names,normalized=True,channels_first=False):
 chans=[];ordered=[]
 for name in names:
  a,n=select_bundle(bundle,name,normalized,False)
  for i,k in enumerate(n):
   if k in ordered: raise ValueError(f'Canales duplicados al combinar: {k}')
   ordered.append(k);chans.append(a[...,i])
 out=np.stack(chans,-1)
 return (np.ascontiguousarray(out.transpose(2,0,1)) if channels_first else out),ordered
