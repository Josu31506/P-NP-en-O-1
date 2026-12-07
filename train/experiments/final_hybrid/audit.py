"""Evidence-backed OOF artifact validation and candidate comparison."""
from __future__ import annotations
import hashlib, json, re, subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from train.models import MODELS
from train.utils.data import FOLDS, VARS
from train.utils.metrics import OFFICIAL_CLIM_RMSE
from train.experiments.final_hybrid.metrics import evaluate_pooled
from train.experiments.final_hybrid.validation import paired_block_bootstrap

_SHA=re.compile(r'^[0-9a-f]{64}$')
_COMMIT=re.compile(r'^[0-9a-f]{40}$')


def sha256(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
 return h.hexdigest()


def canonical_sha(value:object)->str:
 return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,default=str).encode()).hexdigest()


def _git_blob_sha(repo_root:Path,commit:str,relative_path:str)->str|None:
 """Hash a source file at its recorded commit without checking out that tree."""
 if not _COMMIT.fullmatch(str(commit)) or Path(relative_path).is_absolute() or '..' in Path(relative_path).parts:
  return None
 result=subprocess.run(['git','show',f'{commit}:{relative_path}'],cwd=repo_root,
                       capture_output=True,check=False)
 if result.returncode:
  return None
 return hashlib.sha256(result.stdout).hexdigest()


def _verify_source_hash(repo_root:Path,commit:str,relative_path:str,expected:str)->None:
 """Accept exact current bytes or an immutable Git blob preserving the run code."""
 path=repo_root/relative_path
 current=sha256(path) if path.is_file() else None
 if current==expected:
  return
 if _git_blob_sha(repo_root,commit,relative_path)==expected:
  return
 # Some early Phase 9.1 runs recorded their pre-implementation HEAD while the
 # runner itself was an untracked working file. Phase 9.1 later committed that
 # exact runner. Resolve the recorded fingerprint to any immutable local Git
 # blob so those verified seed-0 artifacts remain reusable after runner edits.
 history=subprocess.run(['git','log','--all','--format=%H','--',relative_path],
                        cwd=repo_root,capture_output=True,text=True,check=False)
 if history.returncode==0:
  for candidate in history.stdout.splitlines():
   if _git_blob_sha(repo_root,candidate,relative_path)==expected:
    return
 raise ValueError(f'source fingerprint mismatch: {relative_path}')

@lru_cache(maxsize=2)
def _official_training_arrays(train_npz_path:str)->tuple[np.ndarray,np.ndarray]:
 with np.load(train_npz_path,allow_pickle=False) as archive:
  times=archive['times'].astype(str)
  truth=archive['Y'].astype(np.float32)
 return times,truth


def validate_outer_blocks(blocks:list[tuple[str,np.ndarray]])->None:
 """Require chronological, unique, pairwise-disjoint validation windows."""
 seen=set(); prev=None
 for name,times in blocks:
  t=np.asarray(times,dtype=str)
  if t.ndim!=1 or not len(t) or len(set(t.tolist()))!=len(t):
   raise ValueError(f'{name}: timestamps empty or duplicated')
  if np.any(t[:-1]>=t[1:]): raise ValueError(f'{name}: timestamps not strictly chronological')
  if prev is not None and t[0]<=prev: raise ValueError(f'outer blocks overlap or out of order at {name}')
  overlap=seen.intersection(t.tolist())
  if overlap: raise ValueError(f'outer block duplicated timestamps: {sorted(overlap)[:3]}')
  seen.update(t.tolist()); prev=t[-1]


def validate_oof_manifest(manifest_path:Path,*,repo_root:Path,data_dir:Path,
                          expected_fold:str|None=None)->dict:
 """Verify source hashes, split cutoff, truth/times, variables and outputs."""
 m=json.loads(manifest_path.read_text(encoding='utf-8'))
 if m.get('schema_version')!=1 or m.get('kind')!='causal_oof_training' or not m.get('proxy'):
  raise ValueError('OOF manifest schema/kind/proxy incompatible')
 identity=m.get('identity')
 if not isinstance(identity,dict) or canonical_sha(identity)!=m.get('identity_sha256'):
  raise ValueError('experiment identity hash mismatch')
 if m.get('fold') not in {f.name for f in FOLDS} or (expected_fold and m['fold']!=expected_fold):
  raise ValueError('fold mismatch')
 if not isinstance(m.get('seed'),int) or tuple(m.get('official_variable_order',()))!=VARS:
  raise ValueError('seed or variable order incompatible')
 if identity.get('component')!=m.get('identity',{}).get('component') or identity.get('config')!=m.get('configuration') or int(identity.get('seed',-1))!=m.get('seed') or int(m['configuration'].get('seed',-2))!=m.get('seed'):
  raise ValueError('identity/configuration mismatch')
 if identity.get('git_commit')!=m.get('source_commit') or not _COMMIT.fullmatch(str(m.get('source_commit',''))):
  raise ValueError('source commit missing or invalid')
 for key in ('model_source_sha256','runner_source_sha256','metric_source_sha256'):
  if not _SHA.fullmatch(str(m.get(key,''))): raise ValueError(f'invalid source code fingerprint {key}')
 model_manifest_record=m.get('model_manifest')
 if model_manifest_record:
  model_manifest_path=manifest_path.parent/Path(model_manifest_record['path'])
  if (not model_manifest_path.is_file() or sha256(model_manifest_path)!=model_manifest_record.get('sha256')
      or model_manifest_record.get('sha256')!=m.get('model_manifest_sha256')):
   raise ValueError('model manifest fingerprint mismatch')
 else:
  model_manifest=repo_root/'models'/'manifest.json'
  if not model_manifest.is_file() or sha256(model_manifest)!=m.get('model_manifest_sha256'):
   raise ValueError('model manifest fingerprint mismatch')
 for name,expected in m.get('source_dataset_sha256',{}).items():
  src=data_dir/name
  if not src.is_file() or sha256(src)!=expected: raise ValueError(f'dataset fingerprint mismatch: {name}')
 required={'static.npz','train.npz'}
 if set(m.get('source_dataset_sha256',{}))!=required: raise ValueError('training dataset inventory incomplete')
 comp=m['identity']['component']; model_name=m.get('model_registry_name')
 revisions=m.get('source_revisions')
 if revisions:
  if not isinstance(revisions,dict) or not revisions:
   raise ValueError('source revision inventory is invalid')
  for relative,record in revisions.items():
   if not isinstance(record,dict) or not _COMMIT.fullmatch(str(record.get('commit',''))):
    raise ValueError(f'invalid source revision record: {relative}')
   _verify_source_hash(repo_root,record['commit'],relative,record.get('sha256',''))
  model_source_path=m.get('model_source_path','train/models/cnn_terrain.py')
  if revisions.get(model_source_path,{}).get('sha256')!=m.get('model_source_sha256'):
   raise ValueError('external model source is absent from source revision inventory')
  runner_record=next((v for k,v in revisions.items() if Path(k).as_posix().endswith('train/experiments/final_hybrid/h03_oof_runner.py')),None)
  metric_record=next((v for k,v in revisions.items() if Path(k).as_posix().endswith('train/experiments/final_hybrid/metrics.py')),None)
  if not runner_record or runner_record.get('sha256')!=m.get('runner_source_sha256'):
   raise ValueError('H03 runner missing from source revision inventory')
  if not metric_record or metric_record.get('sha256')!=m.get('metric_source_sha256'):
   raise ValueError('metric module missing from source revision inventory')
 else:
  if model_name not in MODELS: raise ValueError('unknown model registry identity')
  import inspect
  source=Path(inspect.getfile(MODELS[model_name])).resolve()
  try: model_relative=source.relative_to(repo_root).as_posix()
  except ValueError: model_relative=''
  if not model_relative:
   if sha256(source)!=m['model_source_sha256']: raise ValueError('model source hash differs from current code')
  else:
   _verify_source_hash(repo_root,m['source_commit'],model_relative,m['model_source_sha256'])
  _verify_source_hash(repo_root,m['source_commit'],'train/experiments/final_hybrid/oof_runner.py',m['runner_source_sha256'])
  _verify_source_hash(repo_root,m['source_commit'],'train/experiments/final_hybrid/metrics.py',m['metric_source_sha256'])
 p=manifest_path.parent/Path(m['prediction']['path'])
 ck=manifest_path.parent/Path(m['checkpoint']['path'])
 for label,path in [('prediction',p),('checkpoint',ck)]:
  if not path.is_file() or sha256(path)!=m[label]['sha256']:
   raise ValueError(f'{label} fingerprint mismatch')
 if identity.get('dataset_sha256')!=m.get('source_dataset_sha256'):
  raise ValueError('identity dataset hash mismatch')
 fold=next(f for f in FOLDS if f.name==m['fold'])
 source_times,source_truth=_official_training_arrays(str((data_dir/'train.npz').resolve()))
 train_times=source_times[source_times<fold.val_start]
 valid_mask=(source_times>=fold.val_start)&(source_times<fold.val_end)
 expected_times=source_times[valid_mask]; expected_truth=source_truth[valid_mask]
 if not len(train_times) or not len(expected_times): raise ValueError('empty fold split from official train dataset')
 if (m.get('train_time_count')!=len(train_times) or m.get('train_time_start')!=train_times[0]
     or m.get('train_time_end')!=train_times[-1] or train_times[-1]>=fold.val_start
     or canonical_sha(train_times.tolist())!=m.get('train_times_sha256')):
  raise ValueError('training cutoff/timestamp evidence mismatch')
 if m.get('validation_start')!=expected_times[0] or m.get('validation_end')!=expected_times[-1]:
  raise ValueError('validation range mismatch with official fold')
 if m.get('validation_times')!=expected_times.tolist(): raise ValueError('validation timestamps mismatch')
 with np.load(p,allow_pickle=False) as z:
  prediction=z['prediction'].copy(); truth=z['truth'].copy(); times=z['times'].astype(str)
  variables=tuple(z['variables'].astype(str)); climate=z['climatology'].copy()
  experiment_id=str(z['experiment_id'].item())
 if prediction.shape!=expected_truth.shape or truth.shape!=expected_truth.shape or climate.shape!=expected_truth.shape:
  raise ValueError('prediction/truth/climatology dimensions mismatch')
 if not all(np.isfinite(a).all() for a in (prediction,truth,climate)):
  raise ValueError('nonfinite OOF prediction/truth/climatology')
 if not np.array_equal(times,expected_times) or not np.array_equal(truth,expected_truth):
  raise ValueError('prediction truth/timestamps misaligned with official split')
 if variables!=VARS or experiment_id!=m['identity_sha256']:
  raise ValueError('prediction variable order or identity mismatch')
 if hashlib.sha256(truth.tobytes()).hexdigest()!=m.get('validation_truth_sha256'):
  raise ValueError('truth array hash mismatch')
 return {'manifest':m,'manifest_path':manifest_path,'prediction_path':p,
         'prediction':prediction,'truth':truth,'times':times,'climatology':climate,'variables':variables}



def validate_oof_ensemble_manifest(manifest_path:Path,*,repo_root:Path,data_dir:Path)->dict:
 """Validate a frozen F15 seed ensemble or a mean of seeds 0, 1 and 2."""
 m=json.loads(manifest_path.read_text(encoding='utf-8'))
 seed=m.get('seed')
 if m.get('schema_version')!=1 or m.get('kind')!='causal_oof_ensemble' or m.get('proxy') not in {f'F15-PROXY-S{x}' for x in (0,1,2)}|{'F15-MULTISEED-012'}:
  raise ValueError('ensemble manifest schema/kind/proxy incompatible')
 if seed not in (0,1,2,'012') or (seed=='012')!=(m.get('proxy')=='F15-MULTISEED-012'):
  raise ValueError('ensemble seed identity incompatible')
 if canonical_sha(m.get('identity'))!=m.get('identity_sha256'):
  raise ValueError('ensemble identity hash mismatch')
 if tuple(m.get('variables',()))!=VARS or m.get('seed')!=seed:
  raise ValueError('ensemble variable order/seed incompatible')
 if sha256(repo_root/'models'/'manifest.json')!=m.get('model_manifest_sha256'):
  raise ValueError('ensemble model manifest hash mismatch')
 for name,expected in m.get('source_dataset_sha256',{}).items():
  if sha256(data_dir/name)!=expected: raise ValueError(f'ensemble dataset hash mismatch: {name}')
 sources=m.get('source_manifests',{})
 required_source_count=3 if seed=='012' else 16
 if len(sources)!=required_source_count: raise ValueError(f'ensemble requires {required_source_count} sources, found {len(sources)}')
 verified={}
 for key,record in sources.items():
  path=Path(record['path'])
  if not path.is_file() or sha256(path)!=record.get('sha256'):
   raise ValueError(f'component manifest changed/missing: {key}')
  if seed=='012':
   item=validate_oof_ensemble_manifest(path,repo_root=repo_root,data_dir=data_dir)
   if item['manifest']['seed']!=int(key[1:]) or item['manifest']['fold']!=m['fold']:
    raise ValueError(f'multiseed source identity mismatch: {key}')
   if item['manifest']['identity_sha256']!=m['identity'].get('inputs',{}).get(key):
    raise ValueError(f'multiseed source identity fingerprint mismatch: {key}')
   if item['manifest']['prediction']['sha256']!=m.get('source_prediction_hashes',{}).get(key):
    raise ValueError(f'multiseed source prediction fingerprint mismatch: {key}')
  else:
   item=validate_oof_manifest(path,repo_root=repo_root,data_dir=data_dir,expected_fold=m['fold'])
   if item['manifest']['identity']['component']!=key or item['manifest']['seed']!=seed:
    raise ValueError(f'component identity mismatch: {key}')
   if item['manifest']['identity_sha256']!=m['identity'].get('inputs',{}).get(key):
    raise ValueError(f'component identity fingerprint mismatch: {key}')
   if item['manifest']['prediction']['sha256']!=m.get('source_prediction_hashes',{}).get(key):
    raise ValueError(f'component prediction fingerprint mismatch: {key}')
  verified[key]=item
 ref=next(iter(verified.values()))
 for key,item in verified.items():
  if not np.array_equal(item['times'],ref['times']) or not np.array_equal(item['truth'],ref['truth']) or not np.array_equal(item['climatology'],ref['climatology']):
   raise ValueError(f'ensemble source component misaligned: {key}')
 predpath=manifest_path.parent/Path(m['prediction']['path'])
 if not predpath.is_file() or sha256(predpath)!=m['prediction'].get('sha256'):
  raise ValueError('ensemble prediction hash mismatch')
 with np.load(predpath,allow_pickle=False) as z:
  pred=z['prediction'].copy(); truth=z['truth'].copy(); times=z['times'].astype(str)
  clim=z['climatology'].copy(); vars=tuple(z['variables'].astype(str))
  eid=str(z['experiment_id'].item())
  base_prediction=z['base_prediction'].copy() if 'base_prediction' in z else None
 if pred.shape!=truth.shape or pred.shape!=clim.shape or pred.shape!=tuple(m.get('prediction_shape',())):
  raise ValueError('ensemble prediction/truth/climatology dimensions mismatch')
 if not all(np.isfinite(a).all() for a in (pred,truth,clim)):
  raise ValueError('ensemble contains nonfinite arrays')
 if not np.array_equal(times,ref['times']) or not np.array_equal(truth,ref['truth']) or not np.array_equal(clim,ref['climatology']):
  raise ValueError('ensemble truth/timestamps/climatology misaligned')
 if vars!=VARS or eid!=m['identity_sha256']:
  raise ValueError('ensemble variable order or identity mismatch')
 if seed=='012':
  expected=np.mean(np.stack([verified[k]['prediction'].astype(np.float64) for k in ('S0','S1','S2')]),axis=0).astype(np.float32)
  if not np.array_equal(pred,expected): raise ValueError('multiseed ensemble differs from exact mean of seed ensembles')
  seed_bases=[verified[k].get('base_prediction') for k in ('S0','S1','S2')]
  if all(x is not None for x in seed_bases):
   expected_base=np.mean(np.stack([x.astype(np.float64) for x in seed_bases]),axis=0).astype(np.float32)
   if base_prediction is None or not np.array_equal(base_prediction,expected_base):
    raise ValueError('multiseed base prediction differs from exact mean of per-seed base predictions')
 if m.get('validation_times')!=times.tolist() or m.get('validation_start')!=times[0] or m.get('validation_end')!=times[-1]:
  raise ValueError('ensemble timestamp metadata mismatch')
 if m.get('train_time_end')>=m.get('validation_start'):
  raise ValueError('ensemble temporal leakage metadata')
 if hashlib.sha256(truth.tobytes()).hexdigest()!=m.get('validation_truth_sha256'):
  raise ValueError('ensemble truth hash mismatch')
 return {'manifest':m,'manifest_path':manifest_path,'prediction_path':predpath,'prediction':pred,
         'truth':truth,'times':times,'climatology':clim,'variables':vars,'base_prediction':base_prediction}


def validate_oof_artifact(manifest_path:Path,*,repo_root:Path,data_dir:Path,expected_fold:str|None=None)->dict:
 kind=json.loads(manifest_path.read_text(encoding='utf-8')).get('kind')
 if kind=='causal_oof_ensemble':
  result=validate_oof_ensemble_manifest(manifest_path,repo_root=repo_root,data_dir=data_dir)
  if expected_fold and result['manifest']['fold']!=expected_fold: raise ValueError('fold mismatch')
  return result
 return validate_oof_manifest(manifest_path,repo_root=repo_root,data_dir=data_dir,expected_fold=expected_fold)

def compare_oof_manifests(candidate_paths:list[Path],baseline_paths:list[Path],*,repo_root:Path,data_dir:Path)->dict:
 """Pair causal prediction artifacts, recompute fixed-denominator metrics and bootstrap."""
 if len(candidate_paths)!=len(baseline_paths) or not candidate_paths: raise ValueError('candidate/baseline fold inventories differ')
 cand=[validate_oof_artifact(p,repo_root=repo_root,data_dir=data_dir) for p in candidate_paths]
 base=[validate_oof_artifact(p,repo_root=repo_root,data_dir=data_dir) for p in baseline_paths]
 by_c={x['manifest']['fold']:x for x in cand}; by_b={x['manifest']['fold']:x for x in base}
 if by_c.keys()!=by_b.keys(): raise ValueError('candidate/baseline folds differ')
 order=[f.name for f in FOLDS if f.name in by_c]
 validate_outer_blocks([(fold,by_c[fold]['times']) for fold in order])
 blocks=[]; report={}; all_pred=[]; all_base=[]; all_truth=[]; all_times=[]
 for fold in order:
  c,b=by_c[fold],by_b[fold]
  if not np.array_equal(c['times'],b['times']) or not np.array_equal(c['truth'],b['truth']):
   raise ValueError(f'{fold}: truth/timestamps differ between candidate and F15 proxy')
  if not np.array_equal(c['climatology'],b['climatology']): raise ValueError(f'{fold}: fold climatology mismatch')
  blocks.append((c['prediction'],c['truth'],c['climatology'],c['times']))
  blocks_b=[(b['prediction'],b['truth'],b['climatology'],b['times'])]
  mc=evaluate_pooled([blocks[-1]]); mb=evaluate_pooled(blocks_b)
  report[fold]={'candidate':mc,'baseline':mb,'delta_official':mc['score_official']-mb['score_official'],
      'rmse_delta_by_variable':{v:mc['rmse'][v]-mb['rmse'][v] for v in VARS}}
  all_pred.append(c['prediction']);all_base.append(b['prediction']);all_truth.append(c['truth']);all_times.extend(c['times'].tolist())
 validate_outer_blocks([('pooled',np.asarray(all_times,dtype=str))])
 pooled=evaluate_pooled(blocks); pooled_base=evaluate_pooled([(by_b[f]['prediction'],by_b[f]['truth'],by_b[f]['climatology'],by_b[f]['times']) for f in order])
 residual_c=np.concatenate([(c['prediction']-c['truth']).reshape(-1,4) for c in cand],axis=0)
 residual_b=np.concatenate([(b['prediction']-b['truth']).reshape(-1,4) for b in base],axis=0)
 corr={v:(float(np.corrcoef(residual_c[:,i],residual_b[:,i])[0,1]) if np.std(residual_c[:,i])>0 and np.std(residual_b[:,i])>0 else None) for i,v in enumerate(VARS)}
 p=np.concatenate(all_pred); b=np.concatenate(all_base); y=np.concatenate(all_truth); t=np.asarray(all_times)
 boot={str(days):paired_block_bootstrap(b,p,y,t,block_days=days,replicates=2000,seed=20261207) for days in (2,4)}
 return {'folds':report,'candidate_pooled':pooled,'baseline_pooled':pooled_base,
         'pooled_official_gain':pooled['score_official']-pooled_base['score_official'],
         'residual_error_correlations':corr,'paired_bootstrap':boot,
         'historical_periods_potentially_exposed':True,'candidate_manifests':[str(p) for p in candidate_paths],
         'baseline_manifests':[str(p) for p in baseline_paths]}
