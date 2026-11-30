"""Diagnósticos experimentales de cobertura y TPI sin alterar los 33 canales base."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import convolve
from .terrain_features import validate_grid, neighborhood_statistics, detrended_tpi

WINDOWS=(3,5,9,15)
def compute_boundary_features(dem,lats,lons,windows=WINDOWS,earth_radius_m=6_371_008.8):
    h,lat,lon=validate_grid(dem,lats,lons); ny,nx=h.shape
    phi,lam=np.deg2rad(lat),np.deg2rad(lon)
    # Distancias acumuladas entre centros en las filas/columnas extremas; nearest domain edge.
    dx=earth_radius_m*np.cos(phi[:,None])*np.diff(lam)[None,:]
    dy=earth_radius_m*np.diff(phi)
    xdist=np.zeros((ny,nx)); xdist[:,1:]=np.cumsum(dx,axis=1)
    ydist=np.zeros((ny,nx)); ydist[1:,:]=np.cumsum(np.broadcast_to(dy[:,None],(ny-1,nx)),axis=0)
    dist_m=np.minimum.reduce([xdist,xdist[:,-1,None]-xdist,ydist,ydist[-1,None,:]-ydist])
    # Cell distance is grid steps to nearest outer row/column (zero at boundary centers).
    dist_cells=np.minimum.reduce([np.broadcast_to(np.arange(ny)[:,None],(ny,nx)),np.broadcast_to((ny-1-np.arange(ny))[:,None],(ny,nx)),np.broadcast_to(np.arange(nx)[None,:],(ny,nx)),np.broadcast_to((nx-1-np.arange(nx))[None,:],(ny,nx))]).astype(np.float32)
    result={'distance_to_boundary_cells':dist_cells,'distance_to_boundary_m':dist_m}
    for w in windows:
        if w<3 or w%2!=1: raise ValueError('Ventanas deben ser impares >=3')
        result[f'coverage_{w}']=neighborhood_statistics(h,w)['coverage'].astype(np.float32)
        result[f'detrended_tpi_{w}']=detrended_tpi(h,lat,lon,w,earth_radius_m).astype(np.float32)
    if not all(np.isfinite(v).all() for v in result.values()): raise ValueError('Características de borde no finitas')
    return result

def save_boundary_features(features,lats,lons,output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    names=list(features); raw=np.stack([features[n] for n in names],axis=-1).astype(np.float32)
    mean=raw.mean((0,1)); std=raw.std((0,1)); scale=np.where(std>1e-12,std,1.)
    norm=(raw-mean)/scale
    meta={'schema_version':1,'feature_names':names,'units':{**{f'coverage_{w}':'fraction' for w in WINDOWS},'distance_to_boundary_cells':'grid cells','distance_to_boundary_m':'m',**{f'detrended_tpi_{w}':'m residual' for w in WINDOWS}},'distance':'minimum distance between cell centers along gridded rows/columns to outermost cell centers; cells counts grid index steps','detrended_tpi':'center elevation minus fitted intercept a; least squares h=a+bx+cy on available noncentral cells, local spherical metric x/y centered at target; rank/condition validated','normalization':'per-channel z-score; constant channel scale=1','normalization_mean':mean.tolist(),'normalization_scale':scale.tolist(),'orientation':'row 0 south, column 0 west'}
    np.savez_compressed(out/'boundary_features.npz',features_raw=raw,features_normalized=norm.astype(np.float32),feature_names=np.array(names),wrf_lats=np.asarray(lats),wrf_lons=np.asarray(lons),normalization_mean=mean,normalization_scale=scale)
    (out/'boundary_features_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return raw,norm,meta

def run(static_path='data/static.npz',output_dir='feature_engineering/outputs'):
    from .terrain_features import load_static,compute_terrain_features
    from .config import TerrainConfig
    import pandas as pd
    st=load_static(static_path); base,_=compute_terrain_features(st['dem'],st['wrf_lats'],st['wrf_lons'],TerrainConfig())
    exp=compute_boundary_features(st['dem'],st['wrf_lats'],st['wrf_lons'])
    raw,norm,meta=save_boundary_features(exp,st['wrf_lats'],st['wrf_lons'],output_dir)
    out=Path(output_dir); rows=[]; edge=exp['distance_to_boundary_cells']<7; interior=~edge
    for w in WINDOWS:
        original=base[f'tpi_{w}']; corrected=exp[f'detrended_tpi_{w}']
        rows.append(dict(window=w,original_edge_mean=float(original[edge].mean()),original_edge_std=float(original[edge].std()),original_interior_mean=float(original[interior].mean()),detrended_edge_mean=float(corrected[edge].mean()),detrended_edge_std=float(corrected[edge].std()),detrended_interior_mean=float(corrected[interior].mean()),edge_cells=int(edge.sum())))
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for a,z,title in [(ax[0],original,f'TPI {w} conventional'),(ax[1],corrected,f'TPI {w} detrended')]:
            im=a.imshow(z,origin='lower',extent=[st['wrf_lons'][0],st['wrf_lons'][-1],st['wrf_lats'][0],st['wrf_lats'][-1]],cmap='RdBu_r');a.set_title(title);a.set_xlabel('Lon');a.set_ylabel('Lat');fig.colorbar(im,ax=a,label='m')
        fig.savefig(out/f'tpi_boundary_{w}.png',dpi=130);plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'boundary_tpi_comparison.csv',index=False)
    np.savez_compressed(out/'boundary_features.npz',features_raw=raw,features_normalized=norm.astype(np.float32),feature_names=np.array(list(exp)),wrf_lats=st['wrf_lats'],wrf_lons=st['wrf_lons'],normalization_mean=raw.mean((0,1)),normalization_scale=np.where(raw.std((0,1))>1e-12,raw.std((0,1)),1.))
    return exp,rows
if __name__=='__main__': run()
