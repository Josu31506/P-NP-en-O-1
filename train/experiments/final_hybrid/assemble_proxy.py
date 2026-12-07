"""Assemble the frozen F15 recipe from verified F15-PROXY-S0 OOF runs."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
import numpy as np
from train.utils.data import VARS,FOLDS
from train.experiments.final_hybrid.audit import validate_oof_manifest,sha256,canonical_sha
from train.experiments.final_hybrid.metrics import evaluate_pooled
from train.utils.metrics import OFFICIAL_CLIM_RMSE
from train.experiments.final_hybrid.validation import paired_block_bootstrap

ROOT=Path(__file__).resolve().parents[3]
OOF=ROOT/'train'/'outputs'/'phase_9_1'/'oof'
ENSEMBLES=ROOT/'train'/'outputs'/'phase_9_1'/'ensembles'
PHASE92=ROOT/'train'/'outputs'/'phase_9_2'
WEIGHT_FILE=ROOT/'train'/'experiments'/'final_ensemble'/'base_weights_holdout.json'
EXPERT_W={'RH':{6:.25,12:.30},'T':{6:.25,12:.30},'U':{6:.20,12:.25,24:.10},'V':{6:.20,12:.25,24:.10}}


def component_manifests(fold:str,seed:int=0)->dict[str,Path]:
 found={}
 roots=[OOF,PHASE92/'oof'/'f15']
 for base in roots:
  if not base.is_dir(): continue
  for p in base.glob('*/manifest.json'):
   doc=json.loads(p.read_text(encoding='utf-8'))
   if doc.get('fold')==fold and doc.get('seed')==seed and doc.get('proxy')==f'F15-PROXY-S{seed}':
    key=doc['identity']['component']
    if key in found: raise ValueError(f'duplicate completed run for {key}/{fold}')
    found[key]=p
 required={*(f'base:{n}' for n in ('spec','uv','rt','convlstm','unet','vae')),
   *(f'expert:{v}:{l}' for v,ls in [('RH',(6,12)),('T',(6,12)),('U',(6,12,24)),('V',(6,12,24))] for l in ls)}
 missing=required-set(found)
 if missing: raise RuntimeError(f'{fold}: proxy incomplete, missing {sorted(missing)}')
 return found


def assemble_fold(fold:str,*,seed:int=0,out_root:Path|None=None)->dict:
 manifests=component_manifests(fold,seed)
 verified={k:validate_oof_manifest(p,repo_root=ROOT,data_dir=Path(__import__('train.utils.data',fromlist=['DATA_DIR']).DATA_DIR)) for k,p in manifests.items()}
 ref=verified['base:spec']
 for key,item in verified.items():
  if not np.array_equal(item['times'],ref['times']) or not np.array_equal(item['truth'],ref['truth']) or not np.array_equal(item['climatology'],ref['climatology']):
   raise ValueError(f'{fold}/{key}: OOF alignment differs from reference')
 weights=json.loads(WEIGHT_FILE.read_text(encoding='utf-8'))
 base=np.zeros_like(ref['prediction'],dtype=np.float64)
 for channel,var in enumerate(VARS):
  w={k:float(v) for k,v in weights[var].items()}; total=sum(w.values())
  if total<=0: raise ValueError(f'empty historical base weights for {var}')
  for name,value in w.items():
   if value>0: base[...,channel]+=value/total*verified[f'base:{name}']['prediction'][...,channel]
 out=np.zeros_like(base)
 for channel,var in enumerate(VARS):
  mix=EXPERT_W[var]; base_weight=1-sum(mix.values())
  out[...,channel]=base_weight*base[...,channel]
  for lag,w in mix.items():
   out[...,channel]+=w*verified[f'expert:{var}:{lag}']['prediction'][...,channel]
 out[...,0]=np.clip(out[...,0],0,100)
 if not np.isfinite(base).all() or not np.isfinite(out).all(): raise ValueError('nonfinite ensemble prediction')
 input_doc={key:verified[key]['manifest']['identity_sha256'] for key in sorted(verified)}
 config={'proxy':f'F15-PROXY-S{seed}','fold':fold,'seed':seed,'base_rule':'base_weights_holdout.json normalized per variable',
  'base_weights_sha256':sha256(WEIGHT_FILE),'expert_rule':'F12: RH/T .45base+.25l6+.30l12; U/V .45base+.20l6+.25l12+.10l24',
  'inputs':input_doc,'variable_order':list(VARS)}
 eid=canonical_sha(config)
 if out_root is None:
  out_root=ENSEMBLES if seed==0 else PHASE92/'ensembles'/f'S{seed}'
 folder=out_root/fold
 folder.mkdir(parents=True,exist_ok=True)
 predpath=folder/f'f15_proxy_s{seed}.npz'; tmppath=folder/f'f15_proxy_s{seed}.partial.npz'
 np.savez_compressed(tmppath,prediction=out.astype(np.float32),base_prediction=base.astype(np.float32),
  truth=ref['truth'],times=ref['times'],variables=np.asarray(VARS),climatology=ref['climatology'],experiment_id=np.asarray(eid))
 os.replace(tmppath,predpath)
 manifest={
  'schema_version':1,'kind':'causal_oof_ensemble','proxy':f'F15-PROXY-S{seed}','fold':fold,'seed':seed,
  'identity':config,'identity_sha256':eid,'variables':list(VARS),
  'source_dataset_sha256':ref['manifest']['source_dataset_sha256'],
  'model_manifest_sha256':ref['manifest']['model_manifest_sha256'],
  'source_commit':ref['manifest']['source_commit'],
  'train_time_count':ref['manifest']['train_time_count'],'train_time_start':ref['manifest']['train_time_start'],
  'train_time_end':ref['manifest']['train_time_end'],'train_times_sha256':ref['manifest']['train_times_sha256'],
  'validation_times':ref['times'].tolist(),'validation_start':ref['times'][0],'validation_end':ref['times'][-1],
  'validation_truth_sha256':hashlib.sha256(ref['truth'].tobytes()).hexdigest(),
  'prediction_shape':list(out.shape),'prediction':{'path':predpath.name,'sha256':sha256(predpath),'bytes':predpath.stat().st_size},
  'source_manifests':{key:{'path':str(path),'sha256':sha256(path)} for key,path in manifests.items()},
  'source_prediction_hashes':{key:verified[key]['manifest']['prediction']['sha256'] for key in verified},
  'score':evaluate_pooled([(out,ref['truth'],ref['climatology'],ref['times'])]),
 }
 mpath=folder/'manifest.json'; mpath.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print(f'[assembled] {fold} official={manifest["score"]["score_official"]:.8f} pred={predpath}',flush=True)
 return manifest


def assemble_multiseed_fold(fold:str,*,out_root:Path|None=None)->dict:
 """Mean the three frozen per-seed final F15 predictions; no weight refit."""
 from train.experiments.final_hybrid.audit import validate_oof_ensemble_manifest
 from train.utils.data import DATA_DIR
 roots={0:ENSEMBLES,1:PHASE92/'ensembles'/'S1',2:PHASE92/'ensembles'/'S2'}
 verified={}
 for seed,root in roots.items():
  path=root/fold/'manifest.json'
  if seed and not path.is_file():
   assemble_fold(fold,seed=seed)
  if not path.is_file(): raise FileNotFoundError(path)
  verified[seed]=validate_oof_ensemble_manifest(path,repo_root=ROOT,data_dir=Path(DATA_DIR))
 ref=verified[0]
 for seed,item in verified.items():
  if item['manifest']['seed']!=seed or not np.array_equal(item['times'],ref['times']) or not np.array_equal(item['truth'],ref['truth']) or not np.array_equal(item['climatology'],ref['climatology']):
   raise ValueError(f'{fold}/seed{seed}: OOF alignment differs from S0')
 prediction=np.mean(np.stack([verified[s]['prediction'].astype(np.float64) for s in (0,1,2)]),axis=0).astype(np.float32)
 seed_bases=[verified[s].get('base_prediction') for s in (0,1,2)]
 base_prediction=np.mean(np.stack([x.astype(np.float64) for x in seed_bases]),axis=0).astype(np.float32) if all(x is not None for x in seed_bases) else None
 if not np.isfinite(prediction).all(): raise ValueError('nonfinite F15 multiseed mean')
 inputs={f'S{s}':verified[s]['manifest']['identity_sha256'] for s in (0,1,2)}
 config={'proxy':'F15-MULTISEED-012','fold':fold,'seed':'012','aggregation':'float64 mean of frozen seed ensemble predictions, cast float32',
  'inputs':inputs,'variable_order':list(VARS)}
 eid=canonical_sha(config)
 out_root=PHASE92/'ensembles'/'MULTISEED-012' if out_root is None else out_root
 folder=out_root/fold;folder.mkdir(parents=True,exist_ok=True)
 predpath=folder/'f15_multiseed_012.npz';tmp=folder/'f15_multiseed_012.partial.npz'
 arrays={'prediction':prediction,'truth':ref['truth'],'times':ref['times'],'variables':np.asarray(VARS),
  'climatology':ref['climatology'],'experiment_id':np.asarray(eid)}
 if base_prediction is not None: arrays['base_prediction']=base_prediction
 np.savez_compressed(tmp,**arrays)
 os.replace(tmp,predpath)
 m={'schema_version':1,'kind':'causal_oof_ensemble','proxy':'F15-MULTISEED-012','fold':fold,'seed':'012',
  'identity':config,'identity_sha256':eid,'variables':list(VARS),'source_dataset_sha256':ref['manifest']['source_dataset_sha256'],
  'model_manifest_sha256':ref['manifest']['model_manifest_sha256'],'source_commit':ref['manifest']['source_commit'],
  'train_time_count':ref['manifest']['train_time_count'],'train_time_start':ref['manifest']['train_time_start'],
  'train_time_end':ref['manifest']['train_time_end'],'train_times_sha256':ref['manifest']['train_times_sha256'],
  'validation_times':ref['times'].tolist(),'validation_start':ref['times'][0],'validation_end':ref['times'][-1],
  'validation_truth_sha256':hashlib.sha256(ref['truth'].tobytes()).hexdigest(),'prediction_shape':list(prediction.shape),
  'prediction':{'path':predpath.name,'sha256':sha256(predpath),'bytes':predpath.stat().st_size},
  'source_manifests':{f'S{s}':{'path':str(verified[s]['manifest_path']),'sha256':sha256(verified[s]['manifest_path'])} for s in (0,1,2)},
  'source_prediction_hashes':{f'S{s}':verified[s]['manifest']['prediction']['sha256'] for s in (0,1,2)},
  'score':evaluate_pooled([(prediction,ref['truth'],ref['climatology'],ref['times'])])}
 (folder/'manifest.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print(f'[assembled] {fold} F15-MULTISEED-012 official={m["score"]["score_official"]:.8f}',flush=True)
 return m


def assemble_all()->list[dict]: return [assemble_fold(f.name) for f in FOLDS if f.name in ('F1','F2','F3')]

if __name__=='__main__': assemble_all()
