"""Analyze validation prediction bundles by weather and terrain conditions.

Reads only local prediction bundles created by run_architecture_comparison or
run_advanced_hpo. All tables/maps go to ignored train/outputs/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train.models.cnn_terrain import _terrain_bundle
from train.utils.data import VARS, load_data, make_folds

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_INPUT=ROOT/"train/outputs/advanced_terrain_comparison"
DEFAULT_OUT=ROOT/"train/outputs/advanced_error_analysis"


def _summarize(pred,true,times,mask,group_name,group_value,model,fold,seed):
    if not np.any(mask): return []
    error=pred[mask]-true[mask]
    rows=[]
    for i,var in enumerate(VARS):
        rows.append({"model":model,"fold":fold,"seed":seed,"group":group_name,
                     "bin":str(group_value),"variable":var,"n_observations":int(mask.sum()),
                     "rmse":float(np.sqrt(np.mean(error[...,i]**2))),
                     "bias":float(np.mean(error[...,i]))})
    return rows


def analyze(input_dir:Path,out:Path):
    out.mkdir(parents=True,exist_ok=True)
    train,_=load_data(); folds=dict(make_folds(train,["F1","F2","F3","F4"]))
    terrain,names=_terrain_bundle(train,"terrain_geometry")
    dem=train.static.dem
    slope=terrain[names.index("slope_degrees")]
    elevation_edges=np.quantile(dem,[0,.2,.4,.6,.8,1]); slope_edges=np.array([0,5,15,30,np.inf])
    bundles=sorted(input_dir.glob("*_predictions.npz"))+sorted(input_dir.glob("pred_trial*_*.npz"))
    rows=[]
    spatial_dir=out/"spatial_maps"; spatial_dir.mkdir(exist_ok=True)
    for path in bundles:
        stem=path.stem
        if "_predictions" in stem:
            pieces=stem.removesuffix("_predictions").rsplit("_",2)
            model,fold,seed=pieces[0],pieces[1],int(pieces[2].removeprefix("seed"))
        else:
            # finalist filename: pred_trial{n}_{fold}_seed{s}
            pieces=stem.split("_"); model=f"trial_{pieces[1].removeprefix('trial')}"
            fold=pieces[2]; seed=int(pieces[3].removeprefix("seed"))
        if fold not in folds: continue
        with np.load(path,allow_pickle=False) as z:
            pred=z["prediction"].astype(np.float32); true=z["truth"].astype(np.float32)
            times=z["times"].astype(str)
        if pred.shape!=true.shape or pred.ndim!=4 or pred.shape[1:]!=(70,35,4):
            raise ValueError(f"Invalid validation arrays in {path}: pred={pred.shape}, truth={true.shape}")
        if not np.isfinite(pred).all() or not np.isfinite(true).all(): raise ValueError(f"Non-finite values in {path}")
        hour=np.array([int(t[-2:]) for t in times])
        masks=[("overall","all validation cells",np.ones((len(times),70,35),dtype=bool))]
        for i in range(len(elevation_edges)-1):
            upper=elevation_edges[i+1]+(1e-9 if i==len(elevation_edges)-2 else 0)
            cells=(dem>=elevation_edges[i])&(dem<=upper)
            masks.append(("elevation",f"{elevation_edges[i]:.1f}..{elevation_edges[i+1]:.1f} m",
                          np.broadcast_to(cells,(len(times),70,35))))
        for i in range(len(slope_edges)-1):
            cells=(slope>=slope_edges[i])&(slope<slope_edges[i+1])
            masks.append(("slope",f"{slope_edges[i]}..{slope_edges[i+1]} deg",
                          np.broadcast_to(cells,(len(times),70,35))))
        for h in sorted(set(hour.tolist())):
            masks.append(("hour_utc",f"{h:02d}",np.broadcast_to((hour==h)[:,None,None],(len(times),70,35))))
        wind=np.sqrt(true[...,2]**2+true[...,3]**2)
        q=np.quantile(wind,[0,.25,.5,.75,1])
        for i in range(len(q)-1):
            masks.append(("wind_magnitude",f"{q[i]:.4g}..{q[i+1]:.4g} m/s",(wind>=q[i])&(wind<q[i+1] if i<3 else wind<=q[i+1])))
        for group,label,mask in masks:
            rows.extend(_summarize(pred,true,times,mask,group,label,model,fold,seed))
        signed=pred-true
        spatial=signed.mean(axis=0)
        np.savez_compressed(spatial_dir/f"{stem}_mean_bias_map.npz",mean_bias=spatial,
                            rmse=np.sqrt(np.mean(signed**2,axis=0)),wrf_lats=train.static.wrf_lats,
                            wrf_lons=train.static.wrf_lons)
        fig,axes=plt.subplots(1,4,figsize=(16,4),layout="constrained")
        for i,ax in enumerate(axes):
            image=ax.imshow(spatial[...,i],origin="lower",cmap="coolwarm")
            ax.set_title(f"{VARS[i]} mean bias")
            fig.colorbar(image,ax=ax,shrink=.8)
        fig.suptitle(f"{model} {fold} seed {seed}; diagnostic")
        fig.savefig(spatial_dir/f"{stem}_mean_bias_map.png",dpi=140); plt.close(fig)
    frame=pd.DataFrame(rows)
    frame.to_csv(out/"metrics_by_condition.csv",index=False)
    by_var=frame[frame.group=="overall"] if not frame.empty else pd.DataFrame()
    by_var.to_csv(out/"metrics_by_variable.csv",index=False)
    frame[frame.group=="elevation"].to_csv(out/"metrics_by_elevation.csv",index=False)
    (out/"README.txt").write_text(
        "Private diagnostic outputs. Metrics stratify validation prediction errors by static elevation/slope, UTC hour, and true wind magnitude. These are diagnostics, not model-selection criteria. F3 has previously been consulted; F4 overlaps F3. No held-out Kaggle labels or external data are used.\n",encoding="utf-8")
    return frame


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input-dir",type=Path,default=DEFAULT_INPUT)
    p.add_argument("--output-dir",type=Path,default=DEFAULT_OUT);args=p.parse_args()
    result=analyze(args.input_dir,args.output_dir)
    print(f"analyzed_files={len(list(args.input_dir.glob('*_predictions.npz')))+len(list(args.input_dir.glob('pred_trial*_*.npz')))} condition_rows={len(result)} output={args.output_dir}")

if __name__=="__main__":main()
