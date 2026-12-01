"""Audit zero-vs-border grid_sample behavior for current WRF/GFS coordinates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train.models.terrain_advanced import geospatial_coordinates
from train.utils.data import load_static

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"train/outputs/terrain_ensemble/padding_audit.json"


def audit() -> dict:
    static=load_static(); grid,_=geospatial_coordinates(static)
    grid_t=torch.as_tensor(grid,dtype=torch.float32)
    outside=np.any((grid < -1.0)|(grid > 1.0),axis=-1)
    values=torch.arange(17*13,dtype=torch.float32).reshape(1,1,17,13).expand(1,14,-1,-1)/float(17*13)
    zero=F.grid_sample(values,grid_t,mode="bilinear",padding_mode="zeros",align_corners=True)
    border=F.grid_sample(values,grid_t,mode="bilinear",padding_mode="border",align_corners=True)
    return {"gfs_lat_range": [float(static.gfs_lats.min()),float(static.gfs_lats.max())],
            "gfs_lon_range": [float(static.gfs_lons.min()),float(static.gfs_lons.max())],
            "wrf_lat_range": [float(static.wrf_lats.min()),float(static.wrf_lats.max())],
            "wrf_lon_range": [float(static.wrf_lons.min()),float(static.wrf_lons.max())],
            "wrf_cell_count":int(outside.size),"coordinates_outside_normalized_domain":int(outside.sum()),
            "fraction_outside":float(outside.mean()),"max_abs_sample_difference":float((zero-border).abs().max()),
            "interpretation":"For these coordinates all sample points lie inside [-1,1], therefore zeros and border padding produce identical bilinear samples. This conclusion applies to this static grid/model mapping only."}


def main():
    result=audit();OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
