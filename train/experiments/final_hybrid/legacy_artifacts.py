"""Audit historical prediction lineage against official fold data."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from train.utils.data import DATA_DIR,FOLDS,load_data,make_folds

ROOT=Path(__file__).resolve().parents[3]
ORIGINAL=Path(r'C:\Users\josue\P-NP-en-O-1')
OUT=ROOT/'train'/'outputs'/'phase_9_1'

def sha256(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def audit_npz(path:Path,fold_data:dict[str,object],*,require_config:bool)->dict:
 with np.load(path,allow_pickle=False) as z:
  keys=set(z.files);pred=z['prediction'].copy() if 'prediction' in keys else None
  truth=z['truth'].copy() if 'truth' in keys else None
  times=z['times'].astype(str) if 'times' in keys else None
  config=json.loads(str(z['config_json'].item())) if 'config_json' in keys else None
 if pred is None or truth is None or times is None:return {'path':str(path),'status':'unusable','missing_arrays':True}
 matches=[]
 for fold,(expected_times,expected_truth) in fold_data.items():
  if np.array_equal(times,expected_times) and np.array_equal(truth,expected_truth):matches.append(fold)
 alignment=len(matches)==1 and pred.shape==truth.shape and np.isfinite(pred).all()
 config_ok=(config is not None) if require_config else config is not None
 result={'path':str(path),'sha256':sha256(path),'fold_by_arrays':matches[0] if len(matches)==1 else None,
  'alignment_verified_against_official_data':bool(alignment),'finite':bool(np.isfinite(pred).all()),
  'prediction_shape':list(pred.shape),'has_saved_config':config_ok,'config':config,
  'validation_start':str(times[0]),'validation_end':str(times[-1]),
  'source_commit_or_execution_manifest':False}
 if config:
  result['config_seed']=config.get('seed')
  result['config_device']=config.get('device')
 return result

def run_audit()->dict:
 train,_=load_data();folds=dict(make_folds(train,['F1','F2','F3']))
 fold_data={name:(np.asarray(split.times_eval,dtype=str),np.asarray(split.Y_eval,dtype=np.float32)) for name,split in folds.items()}
 root=ORIGINAL/'train'/'outputs'
 h03=[]
 for fold in ('F1','F2','F3'):
  for seed in (0,1,2):
   p=root/'phase_6_1'/'terrain_heads'/f'H03_{fold}_seed{seed}.npz' if seed==0 else root/'phase_8'/'h03_predictions'/f'H03_{fold}_seed{seed}.npz'
   if p.exists(): h03.append(audit_npz(p,fold_data,require_config=True))
 for fold in ('F1','F2'):
  p=root/'phase_8'/'h03_predictions'/f'H03_{fold}_seed012_mean.npz'
  if p.exists(): h03.append(audit_npz(p,fold_data,require_config=False))
 st01=[]
 for fold in ('F1','F2','F3'):
  for seed in (0,1,2):
   p=root/'spatiotemporal'/'predictions'/f'ST01_{fold}_seed{seed}.npz'
   if p.exists(): st01.append(audit_npz(p,fold_data,require_config=True))
 report={'source_dataset_sha256':{n:sha256(DATA_DIR/n) for n in ('static.npz','train.npz')},
  'fold_cutoffs_from_current_tracked_make_folds':{f.name:{'train_end_exclusive':f.val_start,'validation_start':f.val_start,'validation_end_exclusive':f.val_end} for f in FOLDS if f.name in ('F1','F2','F3')},
  'h03':h03,'st01':st01,
  'other_requested_candidates':{'S06':'no raw OOF prediction artifact found in local outputs',
   'E09':'only blend-grid summaries found; no raw OOF prediction artifact',
   'E10-B':'only summary metrics found; no raw OOF prediction artifact'},
  'historical_execution_lineage':'NPZ arrays are checked against official truth/timestamps. Config/result records are corroborating evidence where present, but no immutable run manifest/source commit is embedded in the old H03/ST01 files.',
  'selection_rule':'F3 is diagnostic only; artifacts without saved config and corroborating execution record are ineligible for causal candidate comparison.'}
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'legacy_artifact_audit_private.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 return report
if __name__=='__main__':
 r=run_audit();print(json.dumps({'h03_count':len(r['h03']),'st01_count':len(r['st01']),
 'h03_aligned':sum(x['alignment_verified_against_official_data'] for x in r['h03']),
 'st01_aligned':sum(x['alignment_verified_against_official_data'] for x in r['st01'])},indent=2))
