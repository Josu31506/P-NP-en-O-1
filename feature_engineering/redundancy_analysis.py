"""Diagnóstico estadístico local; nunca elimina canales automáticamente."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage,fcluster,dendrogram
from scipy.spatial.distance import squareform

def load_bundle(root='feature_engineering/outputs'):
 root=Path(root);bundle={}
 for group,file in [('terrain','terrain_features.npz'),('boundary','boundary_features.npz'),('hessian','hessian_features.npz')]:
  with np.load(root/file,allow_pickle=False) as z: bundle[group]={k:z[k].copy() for k in z.files}
 ref=bundle['terrain']
 for group,item in bundle.items():
  if item['features_raw'].shape[:2]!=ref['features_raw'].shape[:2] or not np.array_equal(item['wrf_lats'],ref['wrf_lats']) or not np.array_equal(item['wrf_lons'],ref['wrf_lons']): raise ValueError(f'Grilla/coordenadas incompatibles: {group}')
  if len(set(item['feature_names'].astype(str)))!=len(item['feature_names']): raise ValueError(f'Nombres duplicados: {group}')
  if not np.isfinite(item['features_raw']).all() or not np.isfinite(item['features_normalized']).all(): raise ValueError(f'No finitos: {group}')
  methods=item.get('normalization_method')
  if methods is not None:
   rebuilt=(item['features_raw']-item['normalization_mean'])/item['normalization_scale']
   for i,m in enumerate(methods.astype(str)):
    if m=='identity': rebuilt[...,i]=item['features_raw'][...,i]
   if not np.allclose(rebuilt,item['features_normalized'],rtol=2e-5,atol=2e-5): raise ValueError(f'Raw/normalized incompatibles: {group}')
 return bundle

def analyze(bundle,output_dir):
 out=Path(output_dir);maps=out/'maps';maps.mkdir(parents=True,exist_ok=True)
 items=[];arrays=[];names=[];binary=[]
 for group in ('terrain','boundary','hessian'):
  d=bundle[group]
  for i,n in enumerate(d['feature_names'].astype(str)):
   a=d['features_raw'][...,i].astype(float);u,c=np.unique(a,return_counts=True);constant=len(u)==1;near=np.std(a)<1e-8*max(abs(np.mean(a)),1)
   ismask=('mask' in n or 'coverage' in n or 'distance_to_boundary_cells'==n);items.append(dict(group=group,name=n,variance=float(np.var(a)),std=float(np.std(a)),unique_values=len(u),modal_fraction=float(c.max()/a.size),constant=constant,near_constant=bool(near),type='binary_or_mask' if ismask else 'continuous'))
   if group=='terrain' and n in ('aspect_degrees','aspect_flat_mask'): continue
   if ismask: binary.append(dict(group=group,name=n,unique_values=len(u),modal_fraction=float(c.max()/a.size)));continue
   arrays.append(a.ravel());names.append(n)
 X=np.column_stack(arrays);keep=np.std(X,axis=0)>1e-12;X=X[:,keep];names=[n for n,k in zip(names,keep) if k]
 pear=pd.DataFrame(np.corrcoef(X,rowvar=False),index=names,columns=names);spear=pd.DataFrame(spearmanr(X,axis=0).statistic,index=names,columns=names)
 pairs=[]
 for i in range(len(names)):
  for j in range(i):
   if abs(pear.iloc[i,j])>.90:pairs.append(dict(feature_a=names[j],feature_b=names[i],pearson=pear.iloc[i,j],spearman=spear.iloc[i,j],over_090=True,over_095=abs(pear.iloc[i,j])>.95,over_099=abs(pear.iloc[i,j])>.99))
 dist=1-np.abs(pear.to_numpy());np.fill_diagonal(dist,0);Z=linkage(squareform(dist,checks=False),method='average') if len(names)>1 else np.empty((0,4));cl=fcluster(Z,.1,criterion='distance') if len(names)>1 else np.ones(1,int)
 pd.DataFrame(items).to_csv(out/'feature_inventory.csv',index=False);pd.DataFrame(binary).to_csv(out/'binary_and_masks.csv',index=False);pear.to_csv(out/'pearson_correlation.csv');spear.to_csv(out/'spearman_correlation.csv');pd.DataFrame(pairs).to_csv(out/'highly_correlated_pairs.csv',index=False)
 pd.DataFrame({'feature':names,'cluster':cl}).to_csv(out/'feature_clusters.csv',index=False)
 for frame,title,path in [(pear,'Pearson correlation','pearson_heatmap.png'),(spear,'Spearman correlation','spearman_heatmap.png')]:
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(18,16));im=ax.imshow(frame,cmap='RdBu_r',vmin=-1,vmax=1);ax.set_xticks(range(len(names)),names,rotation=90,fontsize=6);ax.set_yticks(range(len(names)),names,fontsize=6);ax.set_title(title);fig.colorbar(im,ax=ax);fig.savefig(maps/path,dpi=130);plt.close(fig)
 fig,ax=plt.subplots(figsize=(18,8));dendrogram(Z,labels=names,leaf_rotation=90,leaf_font_size=6,ax=ax);ax.set_title('Average linkage; distance=1-|Pearson r|');fig.tight_layout();fig.savefig(maps/'feature_dendrogram.png',dpi=130);plt.close(fig)
 math=[['gradient_magnitude,slope_degrees','No lineal: slope=atan(magnitud)·180/pi'],['dh_dx,dh_dy,aspect_sin,aspect_cos','Reconstructibles mediante dirección atan2(-dx,-dy); circular no lineal'],['laplacian,d2h_dx2,d2h_dy2','Exacta: Laplacian=xx+yy'],['Hessian eigenvalues,determinant','Exacta a precisión numérica: det=λmin·λmax; traza=λmin+λmax'],['elevation,mean_w,TPI_w','TPI excluye centro; media incluye centro: relación con elevación y vecinos, no duplicado exacto'],['coverage_w,distance_to_boundary','Estadísticamente vinculados a geometría de borde, relación determinista espacial'],['one-hot categories','Dependencia exacta: sum(onehot)=1; canales mutuamente excluyentes']]
 report='# Redundancy diagnostics\n\nPearson and Spearman use raw continuous channels; aspect angle and masks excluded. Hierarchical clusters use distance 1-|Pearson r| and average linkage; cut at 0.10 (|r|>=0.90). Correlation is descriptive, not a deletion rule.\n\nMath relationships:\n'+''.join(f'- {a}: {b}\n' for a,b in math)+'\nConstant channels: '+', '.join(x['name'] for x in items if x['constant'])+'\n\nHigh correlations indicate potential redundancy only; transformations may help a model. Validate with supervised temporal ablations. One-hot class distributions are not independent labels.\n'
 (out/'redundancy_report.md').write_text(report,encoding='utf-8')
 return items,pairs,cl

def run(root='feature_engineering/outputs'):
 from .feature_sets import feature_set_inventory
 b=load_bundle(root);out=Path(root)/'redundancy';out.mkdir(parents=True,exist_ok=True)
 inv=feature_set_inventory(b)
 (out/'feature_sets_inventory.json').write_text(json.dumps(inv,indent=2),encoding='utf-8')
 return analyze(b,out)
if __name__=='__main__':run()
