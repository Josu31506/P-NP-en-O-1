"""Análisis factorial reproducible; umbrales descriptivos, no selección predictiva."""
from itertools import product
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import pandas as pd
from .config import TerrainConfig
from .terrain_features import load_static,compute_terrain_features
from .landform_classifier import classify_landforms

THRESHOLDS=(.5,.75,1.,1.25,1.5); SLOPES=(2,3,5); TRIS=(50,100,150,200); LOCALS=(3,5); REGIONALS=(9,15)
def configurations():
 return [(variant,t,s,r,l,g) for variant in ('conventional','detrended') for t,s,r,l,g in product(THRESHOLDS,SLOPES,TRIS,LOCALS,REGIONALS)]
def transition(a,b): return np.bincount(np.asarray(a).ravel()*9+np.asarray(b).ravel(),minlength=81).reshape(9,9)
def stability(maps,baseline):
 stack=np.stack(maps); n,h,w=stack.shape; freq=np.stack([(stack==k).mean(0) for k in range(9)])
 # np.argmax resolves ties toward lowest class id.
 modal=freq.argmax(0); maxf=freq.max(0); entropy=-(np.where(freq>0,freq*np.log(np.maximum(freq,1e-300)),0)).sum(0)
 return dict(modal_class=modal.astype('u1'),modal_frequency=maxf.astype('f4'),unique_categories=np.apply_along_axis(lambda x:np.unique(x).size,0,stack).astype('u1'),baseline_agreement=(stack==baseline).mean(0).astype('f4'),entropy=entropy.astype('f4'),modal_tie=(freq==maxf).sum(0)>1)
def evaluate(maps,baseline,variant_baseline,coverage15,shape=None):
 edge=coverage15<1; rows=[]; dists=[]; matrices={}; classes=[]; ids=[]
 for idx,(variant,t,s,r,l,g) in enumerate(configurations()):
  cfg=TerrainConfig(windows=(3,5,9,15),local_window=l,regional_window=g,tpi_threshold=t,slope_flat_degrees=s,tri_flat_m=r)
  selected=dict(maps)
  if variant=='detrended':
   selected[f'tpi_{l}']=maps[f'detrended_tpi_{l}'];selected[f'tpi_{g}']=maps[f'detrended_tpi_{g}']
  cl=classify_landforms(selected,cfg)[0]; classes.append(cl);ids.append(f'{variant}_t{t}_s{s}_r{r}_l{l}_g{g}')
  base=baseline; vb=variant_baseline[variant]
  mat=transition(base,cl);matrices[ids[-1]]=mat
  present=np.bincount(cl.ravel(),minlength=9)
  rows.append(dict(config_id=ids[-1],variant=variant,tpi_threshold=t,slope_flat_degrees=s,tri_flat_m=r,local_window=l,regional_window=g,num_classes=int((present>0).sum()),agreement_original_pct=100*np.mean(cl==baseline),agreement_variant_baseline_pct=100*np.mean(cl==vb),changed_pct=100*np.mean(cl!=baseline),edge_agreement_pct=100*np.mean(cl[edge]==baseline[edge]),interior_agreement_pct=100*np.mean(cl[~edge]==baseline[~edge]),regional_mean_coverage=float(np.mean(maps[f'coverage_{g}'])),edge_fraction=float(edge.mean())))
  dists += [dict(config_id=ids[-1],class_id=k,count=int(present[k]),percentage=100*present[k]/cl.size) for k in range(9)]
 stability_maps={v:stability([c for c,(vv,*_) in zip(classes,configurations()) if vv==v],variant_baseline[v]) for v in ('conventional','detrended')}
 return pd.DataFrame(rows),pd.DataFrame(dists),matrices,stability_maps,classes

def run_sensitivity(static_path='data/static.npz',output_dir='feature_engineering/outputs/sensitivity',boundary_path='feature_engineering/outputs/boundary_features.npz'):
 st=load_static(static_path);cfg=TerrainConfig(); maps,_=compute_terrain_features(st['dem'],st['wrf_lats'],st['wrf_lons'],cfg)
 p=Path(boundary_path)
 if not p.exists(): raise FileNotFoundError('Ejecutar primero boundary_features para generar TPI experimental')
 with np.load(p,allow_pickle=False) as z: exp={str(n):z['features_raw'][...,i] for i,n in enumerate(z['feature_names'])}
 for w in (3,5,9,15): maps[f'detrended_tpi_{w}']=exp[f'detrended_tpi_{w}'];maps[f'coverage_{w}']=exp[f'coverage_{w}']
 cb=classify_landforms(maps,cfg)[0]; db=dict(maps);db['tpi_3']=maps['detrended_tpi_3'];db['tpi_15']=maps['detrended_tpi_15'];dbase=classify_landforms(db,cfg)[0]
 rows,dist,mats,stabs,cls=evaluate(maps,cb,{'conventional':cb,'detrended':dbase},maps['coverage_15'])
 out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);(out/'maps').mkdir(exist_ok=True)
 rows.to_csv(out/'sensitivity_results.csv',index=False);dist.to_csv(out/'class_distributions.csv',index=False)
 np.savez_compressed(out/'transition_matrices.npz',**{k:v for k,v in mats.items()});np.savez_compressed(out/'spatial_stability.npz',**{f'{v}_{k}':a for v,d in stabs.items() for k,a in d.items()})
 # Marginal parameter summaries average over all remaining factorial settings.
 baseline=rows.query("variant=='conventional' and tpi_threshold==1 and slope_flat_degrees==2 and tri_flat_m==50 and local_window==3 and regional_window==15").iloc[0]
 marginal=[]
 for param,values in [('tpi_threshold',THRESHOLDS),('slope_flat_degrees',SLOPES),('tri_flat_m',TRIS),('local_window',LOCALS),('regional_window',REGIONALS)]:
  for value in values:
   hit=rows[(rows.variant=='conventional')&(rows[param]==value)]
   marginal.append(dict(parameter=param,value=value,mean_change_pct=float(hit.changed_pct.mean()),mean_agreement_pct=float(hit.agreement_original_pct.mean()),factorial_context='marginal mean over remaining factorial settings; descriptive association'))
 pd.DataFrame(marginal).to_csv(out/'parameter_sensitivity.csv',index=False)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for v,d in stabs.items():
  for k in ('modal_frequency','entropy','unique_categories','baseline_agreement'):
   fig,ax=plt.subplots(figsize=(7,8));im=ax.imshow(d[k],origin='lower');ax.set_title(f'{v}: {k}');fig.colorbar(im,ax=ax);fig.savefig(out/'maps'/f'{v}_{k}.png',dpi=120);plt.close(fig)
 for param in ('tpi_threshold','slope_flat_degrees','tri_flat_m','local_window','regional_window'):
  g=pd.DataFrame(marginal).query('parameter==@param');fig,ax=plt.subplots();ax.plot(g.value,g.mean_change_pct,marker='o');ax.set(xlabel=param,ylabel='Cambio medio vs baseline (%)');fig.savefig(out/'maps'/f'marginal_{param}.png');plt.close(fig)
 meta={'configurations_per_variant':240,'total':480,'edge_definition':'fixed mask coverage_15 < 1','stability':'per-cell modal frequency across parameter configurations; ties lowest class ID; entropy natural log nats; not calibrated confidence','baseline':'conventional, threshold=1, slope=2, TRI=50, local=3, regional=15','dimensions':{'transition_per_config':[9,9],'maps':[70,35]},'class_rules':'Original deterministic classifier unchanged; detrended substitutes only selected local/regional TPI before classifier standardization.'}
 (out/'sensitivity_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 (out/'sensitivity_report.md').write_text('# Terrain sensitivity report\n\n480 configurations processed. Metrics are descriptive, not predictive. Edge mask is fixed from coverage_15 < 1. Modal ties resolve to the lowest class ID. Frequencies are not calibrated probabilities. Inspect CSV/NPZ and maps for class transitions and edge/interior comparisons. Missing flat/plateau classes follow the baseline conjunction of neutral standardized TPI plus both low-slope and low-TRI tests; aggregated DEM and domain standardization can make this intersection empty. Factorial averages are associations, not causal effects. No meteorological optimum is selected.\n',encoding='utf-8')
 return rows,dist,mats,stabs
if __name__=='__main__': print(run_sensitivity()[0].shape)
