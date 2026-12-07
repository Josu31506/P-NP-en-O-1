from __future__ import annotations
import hashlib, inspect, json, shutil
from pathlib import Path
import numpy as np
import pytest
from train.models import MODELS
from train.experiments.final_hybrid.audit import (
 canonical_sha, sha256, validate_oof_manifest, validate_outer_blocks,
)
from train.experiments.final_hybrid.validation import plan_nested_expanding_folds, promotion_gates


def _write_synthetic_oof(tmp_path:Path, *, fold='F1'):
 repo=tmp_path/'repo'; data=repo/'data'; data.mkdir(parents=True)
 (repo/'models').mkdir(); shutil.copy2(Path('models/manifest.json'),repo/'models'/'manifest.json')
 runner=repo/'train'/'experiments'/'final_hybrid'; runner.mkdir(parents=True)
 shutil.copy2(Path('train/experiments/final_hybrid/oof_runner.py'),runner/'oof_runner.py')
 shutil.copy2(Path('train/experiments/final_hybrid/metrics.py'),runner/'metrics.py')
 times=np.array(['2024033121','2024040100','2024040103'])
 y=np.arange(12,dtype=np.float32).reshape(3,1,1,4)
 np.savez(data/'train.npz',times=times,Y=y)
 np.savez(data/'static.npz',stub=np.array([1],dtype=np.int8))
 dataset={n:sha256(data/n) for n in ('static.npz','train.npz')}
 model_manifest_sha=sha256(repo/'models'/'manifest.json')
 config={'seed':0,'device':'cuda','epochs':1,'val_frac':0.0}
 model_src=Path(inspect.getfile(MODELS['cnn_specialists'])).resolve()
 model_sha=sha256(model_src)
 runner_sha=sha256(runner/'oof_runner.py'); metric_sha=sha256(runner/'metrics.py')
 commit='1cb7e7a9f16a21b4d2dcd6535798fd87e538c205'
 identity={'proxy':'F15-PROXY-S0','component':'base:spec','fold':fold,'seed':0,'config':config,
  'dataset_sha256':dataset,'model_manifest_sha256':model_manifest_sha,
  'template_checkpoint_config_source_sha256':'a'*64,'model_source_sha256':model_sha,
  'runner_source_sha256':runner_sha,'metrics_source_sha256':metric_sha,'git_commit':commit}
 eid=canonical_sha(identity); valid_times=times[1:]; truth=y[1:].copy(); prediction=truth+0.25; climate=truth+2
 exp=repo/'train'/'outputs'/'phase_9_1'/'oof'/eid;exp.mkdir(parents=True)
 np.savez_compressed(exp/'prediction.npz',prediction=prediction,truth=truth,times=valid_times,
   variables=np.asarray(('RH','T','U','V')),climatology=climate,experiment_id=np.asarray(eid))
 (exp/'model.pt').write_bytes(b'checkpoint')
 train_times=times[:1]
 manifest={'schema_version':1,'kind':'causal_oof_training','proxy':'F15-PROXY-S0',
  'identity':identity,'identity_sha256':eid,'source_dataset_sha256':dataset,
  'model_manifest_sha256':model_manifest_sha,'source_commit':commit,
  'model_source_sha256':model_sha,'runner_source_sha256':runner_sha,
  'metric_source_sha256':metric_sha,'configuration':config,'model_registry_name':'cnn_specialists',
  'fold':fold,'seed':0,'train_time_count':1,'train_time_start':train_times[0],
  'train_time_end':train_times[-1],'train_times_sha256':canonical_sha(train_times.tolist()),
  'validation_times':valid_times.tolist(),'validation_truth_sha256':hashlib.sha256(truth.tobytes()).hexdigest(),
  'validation_start':valid_times[0],'validation_end':valid_times[-1],
  'official_variable_order':['RH','T','U','V'],'prediction_shape':list(prediction.shape),
  'prediction':{'path':'prediction.npz','sha256':sha256(exp/'prediction.npz')},
  'checkpoint':{'path':'model.pt','sha256':sha256(exp/'model.pt')}}
 (exp/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
 return repo,data,exp/'manifest.json',exp/'prediction.npz',manifest


def test_outer_blocks_reject_duplicate_overlap_and_wrong_order():
 a=np.array(['2024040100','2024040103']);b=np.array(['2024050100','2024050103'])
 validate_outer_blocks([('F1',a),('F2',b)])
 with pytest.raises(ValueError,match='overlap|duplicated'):
  validate_outer_blocks([('F1',a),('F2',np.array(['2024040103','2024040106']))])
 with pytest.raises(ValueError,match='overlap|out of order'):
  validate_outer_blocks([('F2',b),('F1',a)])
 with pytest.raises(ValueError,match='duplicated'):
  validate_outer_blocks([('F1',np.array(['2024040100','2024040100']))])


def test_nested_planner_rejects_overlapping_external_blocks():
 dates=np.arange(np.datetime64('2024-02-01T00'),np.datetime64('2024-05-10T00'),np.timedelta64(24,'h'))
 times=np.array([np.datetime_as_string(x,unit='h').replace('-','').replace('T','').replace(':','') for x in dates])
 with pytest.raises(ValueError,match='solapados'):
  plan_nested_expanding_folds(times,[('2024040100','2024042000'),('2024041500','2024050100')],inner_days=3,n_inner=2,min_inner_train_days=14)


def test_oof_manifest_checks_real_cutoff_alignment_and_dataset_identity(tmp_path):
 repo,data,manifest_path,pred_path,manifest=_write_synthetic_oof(tmp_path)
 result=validate_oof_manifest(manifest_path,repo_root=repo,data_dir=data,expected_fold='F1')
 assert result['manifest']['train_time_end']=='2024033121'
 with pytest.raises(ValueError,match='fold mismatch'):
  validate_oof_manifest(manifest_path,repo_root=repo,data_dir=data,expected_fold='F2')
 with np.load(pred_path,allow_pickle=False) as z:
  fields={k:z[k] for k in z.files}
 fields['times']=np.array(['2024040106','2024040109'])
 np.savez_compressed(pred_path,**fields)
 manifest['prediction']['sha256']=sha256(pred_path)
 manifest_path.write_text(json.dumps(manifest),encoding='utf-8')
 with pytest.raises(ValueError,match='misaligned'):
  validate_oof_manifest(manifest_path,repo_root=repo,data_dir=data)


def test_oof_manifest_rejects_wrong_dimensions_and_changed_dataset(tmp_path):
 repo,data,manifest_path,pred_path,manifest=_write_synthetic_oof(tmp_path)
 with np.load(pred_path,allow_pickle=False) as z: fields={k:z[k] for k in z.files}
 fields['prediction']=fields['prediction'][..., :3]
 np.savez_compressed(pred_path,**fields)
 manifest['prediction']['sha256']=sha256(pred_path)
 manifest_path.write_text(json.dumps(manifest),encoding='utf-8')
 with pytest.raises(ValueError,match='dimensions'):
  validate_oof_manifest(manifest_path,repo_root=repo,data_dir=data)
 repo,data,manifest_path,pred_path,manifest=_write_synthetic_oof(tmp_path/'second')
 (data/'train.npz').write_bytes(b'changed')
 with pytest.raises(ValueError,match='fingerprint mismatch'):
  validate_oof_manifest(manifest_path,repo_root=repo,data_dir=data)


def test_promotion_gate_rejects_caller_supplied_boolean_flags():
 with pytest.raises(TypeError):
  promotion_gates(leakage_free=True,reproducible=True,stable_across_seeds=True)


def _write_gate_dataset(root:Path):
 data=root/'data';data.mkdir(parents=True,exist_ok=True)
 times=np.array(['2024033121','2024040100','2024040300','2024040303',
                 '2024050100','2024050300','2024050303',
                 '2024060100','2024060300','2024060303'])
 y=np.ones((len(times),1,1,4),dtype=np.float32)
 np.savez(data/'train.npz',times=times,Y=y)
 np.savez(data/'static.npz',stub=np.array([1],dtype=np.int8))
 return data,times,y


def _write_gate_run(root:Path,data:Path,times:np.ndarray,y:np.ndarray,*,component:str,fold:str,seed:int,delta:float):
 from train.utils.data import FOLDS
 folddef=next(x for x in FOLDS if x.name==fold)
 train_times=times[times<folddef.val_start];mask=(times>=folddef.val_start)&(times<folddef.val_end)
 valid_times=times[mask];truth=y[mask].copy();prediction=truth+delta+np.arange(len(valid_times),dtype=np.float32).reshape(-1,1,1,1)*.01;climate=truth+3
 model_name='cnn_specialists' if component=='base:spec' else 'cnn_uv_v2'
 model_sha=sha256(Path(inspect.getfile(MODELS[model_name])).resolve())
 model_manifest_sha=sha256(root/'models'/'manifest.json')
 dataset={n:sha256(data/n) for n in ('static.npz','train.npz')}
 runner_sha=sha256(root/'train'/'experiments'/'final_hybrid'/'oof_runner.py')
 metric_sha=sha256(root/'train'/'experiments'/'final_hybrid'/'metrics.py')
 config={'seed':seed,'device':'cuda','epochs':1,'val_frac':0.0}
 identity={'proxy':'synthetic-candidate','component':component,'fold':fold,'seed':seed,'config':config,
  'dataset_sha256':dataset,'model_manifest_sha256':model_manifest_sha,
  'template_checkpoint_config_source_sha256':'b'*64,'model_source_sha256':model_sha,
  'runner_source_sha256':runner_sha,'metrics_source_sha256':metric_sha,
  'git_commit':'1cb7e7a9f16a21b4d2dcd6535798fd87e538c205'}
 eid=canonical_sha(identity);folder=root/'train'/'outputs'/'fixture'/eid;folder.mkdir(parents=True,exist_ok=True)
 predpath=folder/'prediction.npz';checkpoint=folder/'model.pt'
 np.savez_compressed(predpath,prediction=prediction,truth=truth,times=valid_times,
  variables=np.asarray(('RH','T','U','V')),climatology=climate,experiment_id=np.asarray(eid))
 checkpoint.write_bytes(f'{component}-{fold}-{seed}'.encode())
 manifest={'schema_version':1,'kind':'causal_oof_training','proxy':'synthetic-candidate',
  'identity':identity,'identity_sha256':eid,'source_dataset_sha256':dataset,'model_manifest_sha256':model_manifest_sha,
  'source_commit':identity['git_commit'],'model_source_sha256':model_sha,'runner_source_sha256':runner_sha,
  'metric_source_sha256':metric_sha,'configuration':config,'model_registry_name':model_name,
  'fold':fold,'seed':seed,'train_time_count':len(train_times),'train_time_start':train_times[0],
  'train_time_end':train_times[-1],'train_times_sha256':canonical_sha(train_times.tolist()),
  'validation_times':valid_times.tolist(),'validation_truth_sha256':hashlib.sha256(truth.tobytes()).hexdigest(),
  'validation_start':valid_times[0],'validation_end':valid_times[-1],
  'official_variable_order':['RH','T','U','V'],'prediction_shape':list(prediction.shape),
  'prediction':{'path':predpath.name,'sha256':sha256(predpath)},'checkpoint':{'path':checkpoint.name,'sha256':sha256(checkpoint)}}
 mp=folder/'manifest.json';mp.write_text(json.dumps(manifest),encoding='utf-8')
 return mp


def test_promotion_gates_recompute_metrics_from_hashed_three_fold_evidence(tmp_path):
 root=tmp_path/'repo';root.mkdir()
 (root/'models').mkdir();shutil.copy2(Path('models/manifest.json'),root/'models'/'manifest.json')
 code=root/'train'/'experiments'/'final_hybrid';code.mkdir(parents=True)
 shutil.copy2(Path('train/experiments/final_hybrid/oof_runner.py'),code/'oof_runner.py')
 shutil.copy2(Path('train/experiments/final_hybrid/metrics.py'),code/'metrics.py')
 data,times,y=_write_gate_dataset(root)
 candidate=[];baseline=[];seeds=[]
 for fold in ('F1','F2','F3'):
  candidate.append(_write_gate_run(root,data,times,y,component='base:spec',fold=fold,seed=0,delta=.25))
  baseline.append(_write_gate_run(root,data,times,y,component='base:uv',fold=fold,seed=0,delta=1.))
  for seed in (0,1,2):
   seeds.append(_write_gate_run(root,data,times,y,component='base:spec',fold=fold,seed=seed,delta=.25))
 # Repeat every candidate/fold identity for direct numerical reproducibility evidence.
 pairs=[]
 for index,original in enumerate(candidate):
  original=Path(original);original_dir=original.parent
  rerun_dir=root/'train'/'outputs'/'rerun'/f'fold{index}';rerun_dir.mkdir(parents=True)
  shutil.copy2(original_dir/'prediction.npz',rerun_dir/'prediction.npz')
  shutil.copy2(original_dir/'model.pt',rerun_dir/'model.pt')
  rerun_manifest=json.loads(original.read_text(encoding='utf-8'))
  (rerun_dir/'manifest.json').write_text(json.dumps(rerun_manifest),encoding='utf-8')
  pairs.append((original,rerun_dir/'manifest.json'))
 result=promotion_gates(candidate_manifests=candidate,baseline_manifests=baseline,
   seed_manifests=seeds,reproducibility_pairs=pairs,
   repo_root=root,data_dir=data)
 assert result['promote']
 assert result['checks']['leakage_free_and_provenance_verified']
 assert result['checks']['reproducible_numeric_rerun']
