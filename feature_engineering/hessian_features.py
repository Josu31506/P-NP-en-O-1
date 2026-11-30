"""Indicadores experimentales de la Hessiana topográfica aproximada.

No son curvaturas principales exactas de una superficie 3D: se diagonaliza la
Hessiana de elevación en coordenadas métricas locales sobre grilla aproximada.
"""
from pathlib import Path
import json
import numpy as np

NAMES=('hessian_eigenvalue_min','hessian_eigenvalue_max','hessian_determinant','hessian_anisotropy')
def hessian_descriptors(d2h_dx2,d2h_dy2,d2h_dxdy,epsilon=1e-12):
    """Calcula eigvalsh, determinante y anisotropía; unidades m^-1, m^-2, 1."""
    xx,yy,xy=np.broadcast_arrays(np.asarray(d2h_dx2,float),np.asarray(d2h_dy2,float),np.asarray(d2h_dxdy,float))
    if xx.ndim!=2 or not all(np.isfinite(a).all() for a in (xx,yy,xy)):
        raise ValueError('Segundas derivadas deben ser matrices 2D finitas')
    if not np.isfinite(epsilon) or epsilon<=0: raise ValueError('epsilon debe ser positivo y finito')
    H=np.empty(xx.shape+(2,2),dtype=float);H[...,0,0]=xx;H[...,1,1]=yy;H[...,0,1]=H[...,1,0]=xy
    eig=np.linalg.eigvalsh(H)
    lo,hi=eig[...,0],eig[...,1]
    denom=np.abs(lo)+np.abs(hi)
    anis=np.divide(np.abs(np.abs(hi)-np.abs(lo)),denom,out=np.zeros_like(denom),where=denom>epsilon)
    det=xx*yy-xy*xy
    out=np.stack([lo,hi,det,anis],axis=-1)
    if not np.isfinite(out).all(): raise ValueError('Hessiana produjo valores no finitos')
    return out

def compute_hessian_features(derivative_maps,epsilon=1e-12):
    required=('d2h_dx2','d2h_dy2','d2h_dxdy')
    missing=set(required)-derivative_maps.keys()
    if missing: raise ValueError(f'Faltan derivadas: {sorted(missing)}')
    raw=hessian_descriptors(*(derivative_maps[k] for k in required),epsilon)
    return {n:raw[...,i] for i,n in enumerate(NAMES)}, raw

def save_hessian_features(raw,lats,lons,output_dir,epsilon=1e-12):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    mean=raw.mean((0,1));std=raw.std((0,1));scale=np.where(std>epsilon,std,1.)
    norm=(raw-mean)/scale
    # anisotropy stays naturally in [0,1], with zero convention if both eigenvalues ~0.
    i=NAMES.index('hessian_anisotropy');norm[...,i]=raw[...,i];mean[i]=0;scale[i]=1
    np.savez_compressed(out/'hessian_features.npz',features_raw=raw.astype(np.float32),features_normalized=norm.astype(np.float32),feature_names=np.array(NAMES),wrf_lats=np.asarray(lats),wrf_lons=np.asarray(lons),normalization_mean=mean,normalization_scale=scale)
    metadata={'schema_version':1,'feature_names':list(NAMES),'shape':list(raw.shape),'units':{'hessian_eigenvalue_min':'m^-1','hessian_eigenvalue_max':'m^-1','hessian_determinant':'m^-2','hessian_anisotropy':'1'},'formulas':{'eigenvalues':'eigvalsh([[d2h_dx2,d2h_dxdy],[d2h_dxdy,d2h_dy2]]) ascending','determinant':'d2h_dx2*d2h_dy2-d2h_dxdy^2','anisotropy':'abs(abs(lambda_max)-abs(lambda_min))/(abs(lambda_max)+abs(lambda_min)); zero if denominator <= epsilon'},'epsilon':epsilon,'normalization':'z-score spatial per channel; anisotropy preserved on natural [0,1] scale','limitations':'Approximate Hessian eigenvalues of elevation field, not exact principal curvatures of a 3D surface; coordinates use local spherical metric and approximate rectilinear grid. Extrema require gradient and broader context.'}
    (out/'hessian_features_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata

def run(static_path='data/static.npz',output_dir='feature_engineering/outputs'):
    import pandas as pd
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .terrain_features import load_static,compute_terrain_features
    from .config import TerrainConfig
    from .landform_classifier import classify_landforms
    st=load_static(static_path)
    maps,_=compute_terrain_features(st['dem'],st['wrf_lats'],st['wrf_lons'],TerrainConfig())
    _,raw=compute_hessian_features(maps)
    out=Path(output_dir);meta=save_hessian_features(raw,st['wrf_lats'],st['wrf_lons'],out)
    classes,_,_=classify_landforms(maps,TerrainConfig())
    rows=[]
    for cid in range(9):
        mask=classes==cid
        if mask.any():
            for k,n in enumerate(NAMES): rows.append(dict(class_id=cid,feature=n,count=int(mask.sum()),mean=float(raw[...,k][mask].mean()),std=float(raw[...,k][mask].std())))
    pd.DataFrame(rows).to_csv(out/'hessian_by_landform_class.csv',index=False)
    for k,n in enumerate(NAMES):
        fig,ax=plt.subplots(figsize=(7,8),layout='constrained');lim=np.max(np.abs(raw[...,k]))
        im=ax.imshow(raw[...,k],origin='lower',extent=[st['wrf_lons'][0],st['wrf_lons'][-1],st['wrf_lats'][0],st['wrf_lats'][-1]],cmap='RdBu_r' if k<3 else 'viridis',vmin=-lim if k<3 else 0,vmax=lim if k<3 else 1);ax.set_title(n);ax.set_xlabel('Longitud');ax.set_ylabel('Latitud');fig.colorbar(im,ax=ax,label=meta['units'][n]);fig.savefig(out/f'{n}.png',dpi=130);plt.close(fig)
    pd.DataFrame([dict(feature=n,units=meta['units'][n],min=raw[...,i].min(),max=raw[...,i].max(),mean=raw[...,i].mean(),std=raw[...,i].std()) for i,n in enumerate(NAMES)]).to_csv(out/'hessian_summary.csv',index=False)
    return raw
if __name__=='__main__': run()
