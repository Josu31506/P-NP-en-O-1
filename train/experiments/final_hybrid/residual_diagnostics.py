"""Private OOF residual diagnostics by terrain and meteorological context.

All reported metrics use official evaluation hours. Meteorological context bins
use only pre-fold GFS inputs to determine their thresholds; physical units for
those archived GFS channels remain unverified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from train.experiments.final_hybrid.assemble_proxy import PHASE92
from train.experiments.final_hybrid.audit import validate_oof_ensemble_manifest, validate_oof_manifest
from train.experiments.final_hybrid.metrics import OFFICIAL_HOURS
from train.utils.data import DATA_DIR, FOLDS, VARS, load_data, make_folds
from train.utils.metrics import OFFICIAL_CLIM_RMSE

MIN_GROUP_N = 5_000


def bilinear_gfs_to_wrf(field: np.ndarray, static) -> tuple[np.ndarray, np.ndarray]:
    """Sample a GFS grid at WRF coordinates with grid_sample zero padding.

    Uses the same endpoint normalization and align-corners geometry as the
    archived UVNet geographic sampler. Returns sampled values and in-domain
    mask; it does not claim extrapolated values are physically meaningful.
    """
    a = np.asarray(field, dtype=np.float64)
    if a.shape[-2:] != (len(static.gfs_lats), len(static.gfs_lons)):
        raise ValueError("field trailing dimensions must match the GFS grid")
    if a.ndim != 2:
        raise ValueError("field must be a single 2D grid")
    ny, nx = a.shape
    rr = (np.asarray(static.wrf_lats, dtype=np.float64) - static.gfs_lats[0]) / (static.gfs_lats[-1] - static.gfs_lats[0]) * (ny - 1)
    cc = (np.asarray(static.wrf_lons, dtype=np.float64) - static.gfs_lons[0]) / (static.gfs_lons[-1] - static.gfs_lons[0]) * (nx - 1)
    r, c = np.meshgrid(rr, cc, indexing="ij")
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    r1, c1 = r0 + 1, c0 + 1
    fr, fc = r - r0, c - c0
    out = np.zeros(r.shape, dtype=np.float64)
    for ri, rw in ((r0, 1.0-fr), (r1, fr)):
        for ci, cw in ((c0, 1.0-fc), (c1, fc)):
            valid = (ri >= 0) & (ri < ny) & (ci >= 0) & (ci < nx)
            out[valid] += a[ri[valid], ci[valid]] * rw[valid] * cw[valid]
    inside = (r >= 0) & (r <= ny-1) & (c >= 0) & (c <= nx-1)
    return out.astype(np.float32), inside


def quantile_labels(values: np.ndarray, reference: np.ndarray, name: str, quantiles=(.2,.4,.6,.8)):
    """Categorize values using quantiles from the training-only reference."""
    v = np.asarray(values, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    if not ref.size or not np.isfinite(v).all():
        raise ValueError(f"invalid values for {name} quantile bins")
    edges = np.unique(np.quantile(ref, quantiles))
    codes = np.digitize(v, edges, right=True)
    labels = [f"{name}_q{i+1}" for i in range(edges.size+1)]
    return codes.astype(np.uint8), labels, edges.tolist()


def terrain_maps(static, terrain_root: Path) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(terrain_root.resolve()))
    from feature_engineering.config import TerrainConfig
    from feature_engineering.terrain_features import compute_terrain_features
    maps, _ = compute_terrain_features(static.dem, static.wrf_lats, static.wrf_lons, TerrainConfig())
    required = ("elevation", "slope_degrees", "aspect_degrees", "aspect_flat_mask")
    if any(name not in maps for name in required):
        raise ValueError("terrain_geometry implementation lacks required documented channels")
    return {name: np.asarray(maps[name]) for name in required}


def _static_bins(values: np.ndarray, name: str, quantiles=(.2,.4,.6,.8)):
    edges = np.unique(np.quantile(np.asarray(values, dtype=np.float64), quantiles))
    codes = np.digitize(values, edges, right=True).astype(np.uint8)
    labels = [f"{name}_q{i+1}" for i in range(edges.size+1)]
    return codes, labels, edges.tolist()


def _context_for_fold(split, eval_idx: np.ndarray, terrain: dict[str,np.ndarray]):
    x_train = np.asarray(split.X[split.train_indices], dtype=np.float32)
    t_train = np.asarray(split.times[split.train_indices], dtype=str)
    x_eval = np.asarray(split.X[eval_idx], dtype=np.float32)
    t_eval = np.asarray(split.times[eval_idx], dtype=str)
    static = split.static
    maps = {}
    meta = {}
    for name in ("elevation", "slope_degrees"):
        codes, labels, edges = _static_bins(terrain[name], name)
        maps[name] = np.broadcast_to(codes, (len(t_eval), *codes.shape))
        meta[name] = {"labels":labels,"training_reference_edges":edges}
    aspect = np.mod(terrain["aspect_degrees"], 360.0)
    flat = terrain["aspect_flat_mask"].astype(bool)
    aspect_code = (np.floor((aspect + 22.5) / 45.0).astype(np.uint8) % 8)
    aspect_code[flat] = 8
    maps["aspect"] = np.broadcast_to(aspect_code, (len(t_eval), *aspect_code.shape))
    meta["aspect"] = {"labels":["N","NE","E","SE","S","SW","W","NW","flat"],
        "convention":"downslope aspect; 0 deg north, clockwise; sourced from verified terrain_geometry formulas"}

    # GFS thresholds are fitted on pre-fold inputs only. The X channel ordering
    # follows the dataset's documented RH,T,U,V order; units remain unverified.
    train_speed = np.hypot(x_train[...,2], x_train[...,3])
    speed_ref = train_speed.reshape(-1)
    rh_ref = x_train[...,0].reshape(-1)
    hours_train = np.asarray([int(t[-2:]) for t in t_train])
    gfs_clim = np.empty((24, *x_train.shape[1:]), dtype=np.float32)
    gfs_sd = np.empty((24, 4), dtype=np.float64)
    for hour in range(24):
        pick = hours_train == hour
        if not pick.any():
            raise ValueError(f"no training examples for hour {hour}")
        gfs_clim[hour] = x_train[pick].mean(axis=0)
        gfs_sd[hour] = x_train[pick].std(axis=(0,1,2)).astype(np.float64) + 1e-6
    train_anom_parts=[]
    for start in range(0,len(x_train),128):
        xt=x_train[start:start+128]
        ht=hours_train[start:start+128]
        z=(xt-gfs_clim[ht])/gfs_sd[ht,None,None,:]
        train_anom_parts.append(np.sqrt(np.mean(z*z,axis=-1)).reshape(-1))
    anom_ref=np.concatenate(train_anom_parts)

    context_speed=[]; context_rh=[]; context_anom=[]; context_dir=[]; inside_masks=[]
    for i,stamp in enumerate(t_eval):
        hour=int(stamp[-2:])
        sampled=[]
        in_domain=None
        for ch in range(4):
            plane, inside=bilinear_gfs_to_wrf(x_eval[i,...,ch],static)
            sampled.append(plane)
            in_domain=inside if in_domain is None else (in_domain & inside)
        sampled=np.stack(sampled,axis=-1)
        speed=np.hypot(sampled[...,2],sampled[...,3])
        rh=sampled[...,0]
        z=(x_eval[i]-gfs_clim[hour])/gfs_sd[hour]
        az,_=bilinear_gfs_to_wrf(np.sqrt(np.mean(z*z,axis=-1)),static)
        context_speed.append(speed);context_rh.append(rh);context_anom.append(az)
        context_dir.append(np.arctan2(sampled[...,3],sampled[...,2]))
        inside_masks.append(in_domain)
    speed=np.asarray(context_speed); rh=np.asarray(context_rh); anom=np.asarray(context_anom); direction=np.asarray(context_dir)
    maps["wind_speed"],l_speed,e_speed=quantile_labels(speed,speed_ref,"wind_speed")
    maps["humidity_raw"],l_rh,e_rh=quantile_labels(rh,rh_ref,"humidity_raw")
    maps["anomaly_intensity"],l_anom,e_anom=quantile_labels(anom,anom_ref,"standardized_gfs_anomaly")
    maps["wind_direction"]=(np.floor((direction+np.pi)/(2*np.pi/8)).astype(np.uint8)%8)
    calm=np.quantile(speed_ref,.1); maps["wind_direction"][speed<=calm]=8
    maps["month"]=np.broadcast_to(np.asarray([int(t[4:6]) for t in t_eval],dtype=np.uint8)[:,None,None],speed.shape)
    maps["hour"]=np.broadcast_to(np.asarray([int(t[-2:]) for t in t_eval],dtype=np.uint8)[:,None,None],speed.shape)
    extreme_threshold=float(np.quantile(anom_ref,.9))
    maps["extreme_anomaly"]=(anom>=extreme_threshold).astype(np.uint8)
    meta.update({
        "wind_speed":{"labels":l_speed,"train_input_quantile_edges":e_speed,"units":"not verified; relative bins"},
        "humidity_raw":{"labels":l_rh,"train_input_quantile_edges":e_rh,"units":"not verified; relative bins"},
        "wind_direction":{"labels":["sector_0","sector_1","sector_2","sector_3","sector_4","sector_5","sector_6","sector_7","calm"],
            "formula":"atan2(raw V,raw U), 8 mathematical sectors; sign/compass convention unverified","calm_threshold_train_p10":float(calm)},
        "anomaly_intensity":{"labels":l_anom,"train_input_quantile_edges":e_anom,"units":"dimensionless input z-score RMS; hourly climatology and scale use pre-fold X only"},
        "extreme_anomaly":{"threshold_train_p90":extreme_threshold,"definition":"top decile of standardized GFS input anomaly intensity in pre-fold training inputs"},
        "month":{"labels":["01","02","03","04","05","06","07","08","09","10","11","12"]},
        "hour":{"labels":[f"{i:02d}" for i in range(24)]},
        "wrf_cell_inside_gfs_domain_fraction":float(np.mean(inside_masks)),
        "gfs_input_channel_order":list(VARS),
        "gfs_input_units":"unverified; all meteorological binning except standardized anomaly is relative",
    })
    return maps, meta


def grouped_diagnostics(f15: np.ndarray, h03: np.ndarray, truth: np.ndarray,
                        times: np.ndarray, groups: dict[str,np.ndarray]) -> list[dict]:
    times=np.asarray(times,dtype=str)
    official=np.isin(np.asarray([int(t[-2:]) for t in times]),OFFICIAL_HOURS)
    rows=[]
    for factor,labels in groups.items():
        labels=np.asarray(labels)
        if labels.shape!=f15.shape[:3]: raise ValueError(f"{factor}: group map shape mismatch")
        category_values=np.unique(labels[official])
        for category in category_values:
            mask=(labels==category)&official[:,None,None]
            n=int(mask.sum())
            if n==0: continue
            for i,var in enumerate(VARS):
                ef=f15[...,i][mask].astype(np.float64)-truth[...,i][mask]
                eh=h03[...,i][mask].astype(np.float64)-truth[...,i][mask]
                rf=float(np.sqrt(np.mean(ef*ef))); rh=float(np.sqrt(np.mean(eh*eh)))
                rows.append({"factor":factor,"group":str(int(category)),"variable":var,"n":n,
                    "f15_rmse":rf,"h03_rmse":rh,"h03_minus_f15_rmse":rh-rf,
                    "h03_normalized_rmse":rh/OFFICIAL_CLIM_RMSE[var],
                    "f15_normalized_rmse":rf/OFFICIAL_CLIM_RMSE[var],
                    "h03_lower_absolute_error_fraction":float(np.mean(np.abs(eh)<np.abs(ef))),
                    "adequate_n":bool(n>=MIN_GROUP_N),"favored":"H03" if rh<rf else "F15"})
    return rows


def run(terrain_root: Path, output: Path):
    train, _ = load_data()
    static=train.static
    terrain=terrain_maps(static,terrain_root)
    fold_splits=dict(make_folds(train,["F1","F2","F3"]))
    all_results={}; group_meta={}
    for fold in ("F1","F2","F3"):
        split=fold_splits[fold]; idx=split.eval_indices
        f_item=validate_oof_ensemble_manifest(PHASE92/"ensembles"/"MULTISEED-012"/fold/"manifest.json",repo_root=Path(__file__).resolve().parents[3],data_dir=DATA_DIR)
        h_items=[]
        for seed in (0,1,2):
            candidates=list((PHASE92/"h03"/"oof").glob("*/manifest.json"))
            p=None
            for candidate in candidates:
                m=json.loads(candidate.read_text(encoding="utf-8"))
                if m.get("identity",{}).get("fold")==fold and m.get("identity",{}).get("seed")==seed and m.get("identity",{}).get("component")=="h03:terrain_geometry": p=candidate;break
            if p is None: raise FileNotFoundError(f"H03 {fold} seed{seed} manifest missing")
            h_items.append(validate_oof_manifest(p,repo_root=Path(__file__).resolve().parents[3],data_dir=DATA_DIR))
        h_pred=np.mean(np.stack([x["prediction"].astype(np.float64) for x in h_items]),axis=0).astype(np.float32)
        if not np.array_equal(f_item["times"],np.asarray(split.times[idx],dtype=str)):
            raise ValueError(f"{fold}: official OOF times do not align with loaded input features")
        if not np.array_equal(f_item["truth"],np.asarray(split.Y_eval,dtype=np.float32)):
            raise ValueError(f"{fold}: official OOF truth does not align with loaded validation targets")
        context,meta=_context_for_fold(split,idx,terrain)
        all_results[fold]=grouped_diagnostics(f_item["prediction"],h_pred,f_item["truth"],f_item["times"],context)
        group_meta[fold]=meta
        print(f"[residual] {fold}: groups={len(all_results[fold])} official_times={int(np.isin([int(t[-2:]) for t in f_item['times']],OFFICIAL_HOURS).sum())}",flush=True)
    output.mkdir(parents=True,exist_ok=True)
    payload={"schema_version":1,"unit_conventions":"Terrain units are taken from the verified terrain_geometry contract; GFS meteorological physical units/sign conventions are not confirmed, so dynamic groups use relative bins or explicitly provisional orientation.","min_group_n":MIN_GROUP_N,
       "selection":"F1/F2 only; F3 diagnostic only","group_metadata":group_meta,"results":all_results}
    (output/"residual_groups_private.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    import csv
    with (output/"residual_groups_private.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["fold",*all_results["F1"][0].keys()])
        writer.writeheader()
        for fold in ("F1","F2","F3"):
            for row in all_results[fold]: writer.writerow({"fold":fold,**row})
    return payload


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--terrain-root",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=PHASE92.parent/"phase_9_3")
    args=ap.parse_args()
    run(args.terrain_root,args.output)

if __name__=="__main__":main()
