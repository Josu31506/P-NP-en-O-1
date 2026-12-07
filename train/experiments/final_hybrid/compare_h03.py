"""Fixed 10% H03 pilot against the F15-PROXY-S0 folds."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from train.utils.data import DATA_DIR,VARS
from train.experiments.final_hybrid.audit import validate_oof_ensemble_manifest,validate_oof_manifest
from train.experiments.final_hybrid.assemble_proxy import assemble_fold,component_manifests,ENSEMBLES
from train.experiments.final_hybrid.metrics import evaluate_pooled
from train.experiments.final_hybrid.validation import paired_block_bootstrap

ROOT=Path(__file__).resolve().parents[3]
LEGACY=Path(r'C:\Users\josue\P-NP-en-O-1\train\outputs')
OUT=ROOT/'train'/'outputs'/'phase_9_1'
ALPHA=.10

def _h03(fold:str,seed:int)->tuple[np.ndarray,np.ndarray,np.ndarray,dict]:
 p=(LEGACY/'phase_6_1'/'terrain_heads'/f'H03_{fold}_seed0.npz' if seed==0 else
    LEGACY/'phase_8'/'h03_predictions'/f'H03_{fold}_seed{seed}.npz')
 with np.load(p,allow_pickle=False) as z:
  pred=z['prediction'].astype(np.float32,copy=True);truth=z['truth'].astype(np.float32,copy=True)
  times=z['times'].astype(str);cfg=json.loads(str(z['config_json'].item())) if 'config_json' in z.files else None
 if cfg is not None and int(cfg.get('seed',-1))!=seed:raise ValueError(f'H03 seed/config mismatch: {p}')
 return pred,truth,times,cfg

def _score(pred,base,truth,climate,times):
 return evaluate_pooled([(pred,truth,climate,times)])

def _blend_report(baseline,pred,truth,climate,times):
 rmse={};deltas={};corr={}
 for i,var in enumerate(VARS):
  ec=(pred[...,i]-truth[...,i]).reshape(-1).astype(np.float64)
  eb=(baseline[...,i]-truth[...,i]).reshape(-1).astype(np.float64)
  corr[var]=float(np.corrcoef(ec,eb)[0,1]) if np.std(ec)>0 and np.std(eb)>0 else None
 metrics=_score(pred,baseline,truth,climate,times)
 base_metrics=_score(baseline,baseline,truth,climate,times)
 rmse={v:metrics['rmse'][v] for v in VARS}
 deltas={v:metrics['rmse'][v]-base_metrics['rmse'][v] for v in VARS}
 return {'metrics':metrics,'baseline_metrics':base_metrics,'score_delta':metrics['score_official']-base_metrics['score_official'],
  'rmse_delta_by_variable':deltas,'residual_correlation_vs_baseline':corr}

def run()->dict:
 results={};blocks={'final_mix':[],'base_only_mix':[]}
 seeds_by_fold={}
 for fold in ('F1','F2'):
  ensemble_path=ENSEMBLES/fold/'manifest.json'
  if not ensemble_path.is_file():assemble_fold(fold)
  item=validate_oof_ensemble_manifest(ensemble_path,repo_root=ROOT,data_dir=DATA_DIR)
  with np.load(item['prediction_path'],allow_pickle=False) as z:
   f15=z['prediction'].astype(np.float64);base=z['base_prediction'].astype(np.float64)
   truth=z['truth'].astype(np.float64);times=z['times'].astype(str);clim=z['climatology'].astype(np.float64)
  seed_preds=[];configs=[]
  for seed in (0,1,2):
   pred,y,t,cfg=_h03(fold,seed)
   if not (np.array_equal(t,times) and np.array_equal(y,truth)):
    raise ValueError(f'H03 {fold}/seed{seed} is not exactly aligned with official truth/timestamps')
   seed_preds.append(pred.astype(np.float64));configs.append(cfg)
  if any({k:v for k,v in c.items() if k!='seed'}!={k:v for k,v in configs[0].items() if k!='seed'} for c in configs[1:]):
   raise ValueError(f'H03 config differs across seeds in {fold}')
  h03=np.mean(np.stack(seed_preds),axis=0).astype(np.float32).astype(np.float64)
  mean_path=LEGACY/'phase_8'/'h03_predictions'/f'H03_{fold}_seed012_mean.npz'
  with np.load(mean_path,allow_pickle=False) as z:
   saved_mean=z['prediction'].astype(np.float64);mean_times=z['times'].astype(str);mean_truth=z['truth'].astype(np.float64)
  mean_difference=float(np.max(np.abs(saved_mean-h03)))
  if mean_difference>1e-6 or not np.array_equal(mean_times,times) or not np.array_equal(mean_truth,truth):
   raise ValueError(f'H03 saved seed mean not reproducible: {fold}, maxdiff={mean_difference}')
  baseline_final=f15.copy();candidate_final=(1-ALPHA)*f15+ALPHA*h03
  candidate_final[...,0]=np.clip(candidate_final[...,0],0,100)
  base_blend=(1-ALPHA)*base+ALPHA*h03
  # Preserve all F15 F12 expert weights after modifying only the base.
  mix={'RH':{6:.25,12:.30},'T':{6:.25,12:.30},'U':{6:.20,12:.25,24:.10},'V':{6:.20,12:.25,24:.10}}
  final_base_only=np.zeros_like(base_blend)
  component_paths=component_manifests(fold)
  expert={}
  for key,path in component_paths.items():
   if key.startswith('expert:'):
    expert[key]=validate_oof_manifest(path,repo_root=ROOT,data_dir=DATA_DIR)['prediction'].astype(np.float64)
  for i,var in enumerate(VARS):
   weights=mix[var];final_base_only[...,i]=(1-sum(weights.values()))*base_blend[...,i]
   for lag,w in weights.items():final_base_only[...,i]+=w*expert[f'expert:{var}:{lag}'][...,i]
  final_base_only[...,0]=np.clip(final_base_only[...,0],0,100)
  result={'baseline_f15_proxy':_score(f15,f15,truth,clim,times),
    'H03_seed_mean012':_score(h03,f15,truth,clim,times),
    'strategy_A_final_mix_alpha_0_10':_blend_report(f15,candidate_final,truth,clim,times),
    'strategy_B_base_only_mix_alpha_0_10_preserve_F12_experts':_blend_report(f15,final_base_only,truth,clim,times),
    'seed_scores_strategy_A':{str(s):_score((1-ALPHA)*f15+ALPHA*p,f15,truth,clim,times)['score_official'] for s,p in zip((0,1,2),seed_preds)},
    'h03_saved_mean_max_abs_difference':mean_difference,
    'configuration':configs[0],
    'lineage_class':'data/config/results corroborated; execution source hash and train-cutoff manifest absent; exploratory only'}
  results[fold]=result
  for name,pred in [('final_mix',candidate_final),('base_only_mix',final_base_only)]:blocks[name].append((pred,truth,clim,times))
  seeds_by_fold[fold]=result['seed_scores_strategy_A']
 # F3 is held back from selection and evaluated only as a frozen diagnostic.
 f3_path=ENSEMBLES/'F3'/'manifest.json'
 if f3_path.is_file():
  f3_item=validate_oof_ensemble_manifest(f3_path,repo_root=ROOT,data_dir=DATA_DIR)
  with np.load(f3_item['prediction_path'],allow_pickle=False) as z:
   f3_base=z['base_prediction'].astype(np.float64);f3_final=z['prediction'].astype(np.float64)
   f3_truth=z['truth'].astype(np.float64);f3_times=z['times'].astype(str);f3_clim=z['climatology'].astype(np.float64)
  h03_f3,h03_truth,h03_times,h03_cfg=_h03('F3',0)
  if not (np.array_equal(h03_truth,f3_truth) and np.array_equal(h03_times,f3_times)):
   raise ValueError('H03 F3 diagnostic does not align with official validation truth/timestamps')
  h03_f3=h03_f3.astype(np.float64)
  f3_final_blend=(1-ALPHA)*f3_final+ALPHA*h03_f3;f3_final_blend[...,0]=np.clip(f3_final_blend[...,0],0,100)
  f3_base_blend=(1-ALPHA)*f3_base+ALPHA*h03_f3
  f3_mix={'RH':{6:.25,12:.30},'T':{6:.25,12:.30},'U':{6:.20,12:.25,24:.10},'V':{6:.20,12:.25,24:.10}}
  f3_experts={key:validate_oof_manifest(path,repo_root=ROOT,data_dir=DATA_DIR)['prediction'].astype(np.float64)
   for key,path in component_manifests('F3').items() if key.startswith('expert:')}
  f3_base_only=np.zeros_like(f3_base_blend)
  for i,var in enumerate(VARS):
   f3_base_only[...,i]=(1-sum(f3_mix[var].values()))*f3_base_blend[...,i]
   for lag,w in f3_mix[var].items():f3_base_only[...,i]+=w*f3_experts[f'expert:{var}:{lag}'][...,i]
  f3_base_only[...,0]=np.clip(f3_base_only[...,0],0,100)
  f3_diagnostic={'H03_seed0_score':_score(h03_f3,f3_final,f3_truth,f3_clim,f3_times),
   'F15_PROXY_S0_score':_score(f3_final,f3_final,f3_truth,f3_clim,f3_times),
   'strategy_A_alpha_0_10':_blend_report(f3_final,f3_final_blend,f3_truth,f3_clim,f3_times),
   'strategy_B_alpha_0_10':_blend_report(f3_final,f3_base_only,f3_truth,f3_clim,f3_times),
   'config_available':h03_cfg is not None,'role':'diagnostic only; no selection or coefficient fitting'}
 else:
  f3_diagnostic={'status':'F15 proxy F3 ensemble not yet available','role':'diagnostic only'}
 pooled={}
 for name,pairs in blocks.items():
  candidate=evaluate_pooled(pairs)
  baseline=evaluate_pooled([(np.load(ENSEMBLES/f/'f15_proxy_s0.npz')['prediction'],
    np.load(ENSEMBLES/f/'f15_proxy_s0.npz')['truth'],np.load(ENSEMBLES/f/'f15_proxy_s0.npz')['climatology'],
    np.load(ENSEMBLES/f/'f15_proxy_s0.npz')['times'].astype(str)) for f in ('F1','F2')])
  pooled[name]={'candidate':candidate,'baseline':baseline,'official_gain':candidate['score_official']-baseline['score_official'],
    'bootstrap_2day':paired_block_bootstrap(np.concatenate([np.load(ENSEMBLES/f/'f15_proxy_s0.npz')['prediction'] for f in ('F1','F2')]),
       np.concatenate([x[0] for x in pairs]),np.concatenate([x[1] for x in pairs]),np.concatenate([x[3] for x in pairs]),block_days=2,replicates=2000,seed=9),
    'bootstrap_4day':paired_block_bootstrap(np.concatenate([np.load(ENSEMBLES/f/'f15_proxy_s0.npz')['prediction'] for f in ('F1','F2')]),
       np.concatenate([x[0] for x in pairs]),np.concatenate([x[1] for x in pairs]),np.concatenate([x[3] for x in pairs]),block_days=4,replicates=2000,seed=9)}
 out={'candidate':'H03 multiseed mean; alpha fixed at 0.10 before comparison',
  'baseline':'F15-PROXY-S0, historical base weights frozen, F12 experts frozen',
  'folds':results,'pooled_F1_F2':pooled,'F3':f3_diagnostic,
  'promotion_status':'not eligible: F15 proxy is one seed; old H03 lacks immutable execution/cutoff manifest; no independent holdout',
  'candidate_prediction_manifest':'legacy artifacts aligned to official truth/times; no output was regenerated from these older candidate predictions',
  'bootstrap_limit':'only two exposed outer blocks; intervals are exploratory and cannot establish independent generalization'}
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'h03_fixed_alpha_private.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 return out

if __name__=='__main__':
 r=run();print(json.dumps({f:{'baseline':v['baseline_f15_proxy']['score_official'],
  'final_mix':v['strategy_A_final_mix_alpha_0_10']['metrics']['score_official'],
  'final_delta':v['strategy_A_final_mix_alpha_0_10']['score_delta'],
  'base_only':v['strategy_B_base_only_mix_alpha_0_10_preserve_F12_experts']['metrics']['score_official'],
  'base_only_delta':v['strategy_B_base_only_mix_alpha_0_10_preserve_F12_experts']['score_delta']} for f,v in r['folds'].items()},indent=2),flush=True)
