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
WEIGHT_FILE=ROOT/'train'/'experiments'/'final_ensemble'/'base_weights_holdout.json'
EXPERT_W={'RH':{6:.25,12:.30},'T':{6:.25,12:.30},'U':{6:.20,12:.25,24:.10},'V':{6:.20,12:.25,24:.10}}


def component_manifests(fold:str)->dict[str,Path]:
 found={}
 for p in OOF.glob('*/manifest.json'):
  doc=json.loads(p.read_text(encoding='utf-8'))
  if doc.get('fold')==fold and doc.get('proxy')=='F15-PROXY-S0':
   key=doc['identity']['component']
   if key in found: raise ValueError(f'duplicate completed run for {key}/{fold}')
   found[key]=p
 required={*(f'base:{n}' for n in ('spec','uv','rt','convlstm','unet','vae')),
   *(f'expert:{v}:{l}' for v,ls in [('RH',(6,12)),('T',(6,12)),('U',(6,12,24)),('V',(6,12,24))] for l in ls)}
 missing=required-set(found)
 if missing: raise RuntimeError(f'{fold}: proxy incomplete, missing {sorted(missing)}')
 return found


def assemble_fold(fold:str,*,out_root:Path=ENSEMBLES)->dict:
 manifests=component_manifests(fold)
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
 config={'proxy':'F15-PROXY-S0','fold':fold,'seed':0,'base_rule':'base_weights_holdout.json normalized per variable',
  'base_weights_sha256':sha256(WEIGHT_FILE),'expert_rule':'F12: RH/T .45base+.25l6+.30l12; U/V .45base+.20l6+.25l12+.10l24',
  'inputs':input_doc,'variable_order':list(VARS)}
 eid=canonical_sha(config)
 folder=out_root/fold
 folder.mkdir(parents=True,exist_ok=True)
 predpath=folder/'f15_proxy_s0.npz'; tmppath=folder/'f15_proxy_s0.partial.npz'
 np.savez_compressed(tmppath,prediction=out.astype(np.float32),base_prediction=base.astype(np.float32),
  truth=ref['truth'],times=ref['times'],variables=np.asarray(VARS),climatology=ref['climatology'],experiment_id=np.asarray(eid))
 os.replace(tmppath,predpath)
 manifest={
  'schema_version':1,'kind':'causal_oof_ensemble','proxy':'F15-PROXY-S0','fold':fold,'seed':0,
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


def assemble_all()->list[dict]: return [assemble_fold(f.name) for f in FOLDS if f.name in ('F1','F2','F3')]

if __name__=='__main__': assemble_all()
