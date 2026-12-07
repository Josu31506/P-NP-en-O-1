"""Reentrant chronological F15-PROXY-S0 training and artifact writer."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from train.models import MODELS
from train.utils.data import DATA_DIR, VARS, climatology, hour_of_day, load_data, make_folds
from train.experiments.final_hybrid.metrics import evaluate_pooled

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "train" / "outputs" / "phase_9_1" / "oof"
PROXY_ID = "F15-PROXY-S0"
FOLDS = ("F1", "F2", "F3")
BASE_NAMES = ("spec", "uv", "rt", "convlstm", "unet", "vae")
EXPERT_KEYS = (
    ("RH", 6), ("RH", 12), ("T", 6), ("T", 12),
    ("U", 6), ("U", 12), ("U", 24),
    ("V", 6), ("V", 12), ("V", 24),
)


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha(value: object) -> str:
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def _model_spec(key: str, seed: int = 0) -> tuple[str, dict, Path]:
    if key.startswith('base:'):
        name=key.split(':',1)[1]
        if name not in BASE_NAMES:
            raise ValueError(f'base component unknown: {name}')
        path=ROOT/'models'/'base'/name/'seed0.pt'
        model_name={"spec":"cnn_specialists","uv":"cnn_uv_v2","rt":"cnn_rt_anomaly",
                    "convlstm":"convlstm","unet":"unet","vae":"vae_per_var"}[name]
    elif key.startswith('expert:'):
        _,var,lag=key.split(':')
        var=var.upper(); lag=int(lag)
        if (var,lag) not in EXPERT_KEYS:
            raise ValueError(f'expert configuration unsupported: {key}')
        dirs=sorted((ROOT/'models'/'experts'/var.lower()).glob(f'l{lag}_*'))
        if len(dirs)!=1:
            raise FileNotFoundError(f'{key}: se esperaba una carpeta checkpoint, encontradas={len(dirs)}')
        path=dirs[0]/'seed0.pt'; model_name='cnn_uv_v2'
    else:
        raise ValueError(f'component must be base:<name> or expert:<VAR>:<lag>: {key}')
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    config=dict(checkpoint['config'])
    config['seed']=int(seed)
    config['device']='cuda'
    config['val_frac']=0.0
    config.pop('progress_log',None)
    return model_name,config,path


def list_components()->list[str]:
    return [*(f'base:{n}' for n in BASE_NAMES),*(f'expert:{v}:{lag}' for v,lag in EXPERT_KEYS)]


def _prediction_path(experiment_id:str)->Path:
    return OUTPUT/experiment_id/'prediction.npz'


def _validate_reusable(folder:Path,identity:dict)->dict|None:
    manifest_path=folder/'manifest.json'
    pred_path=folder/'prediction.npz'
    ckpt_path=folder/'model.pt'
    if not manifest_path.exists() and not pred_path.exists() and not ckpt_path.exists():
        return None
    if not (manifest_path.is_file() and pred_path.is_file() and ckpt_path.is_file()):
        raise RuntimeError(f'partial artifact exists; refusing overwrite: {folder}')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('identity_sha256')!=_canonical_sha(identity):
        raise RuntimeError(f'existing artifact has different experiment identity: {folder}')
    for label,path in [('prediction',pred_path),('checkpoint',ckpt_path)]:
        recorded=manifest.get(label,{}).get('sha256')
        if not recorded or sha256(path)!=recorded:
            raise RuntimeError(f'{label} artifact hash mismatch: {path}')
    return manifest


def train_one(split, fold:str, key:str, *, seed:int, commit:str, dataset_hashes:dict[str,str],
              manifest_hash:str, code_hashes:dict[str,str], out_root:Path=OUTPUT)->dict:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requerida; no iniciar entrenamiento en CPU')
    model_name,config,seed0_checkpoint=_model_spec(key,seed)
    cls=MODELS[model_name]
    source=Path(inspect.getfile(cls)).resolve()
    source_sha=sha256(source)
    experiment={
        'proxy':f'F15-PROXY-S{seed}','component':key,'fold':fold,'seed':int(seed),'config':config,
        'dataset_sha256':dataset_hashes,'model_manifest_sha256':manifest_hash,
        'template_checkpoint_config_source_sha256':sha256(seed0_checkpoint),
        'model_source_sha256':source_sha,'runner_source_sha256':code_hashes['runner'],
        'metrics_source_sha256':code_hashes['metrics'],'git_commit':commit,
    }
    experiment_id=_canonical_sha(experiment)
    folder=out_root/experiment_id
    folder.mkdir(parents=True,exist_ok=True)
    reused=_validate_reusable(folder,experiment)
    if reused:
        print(f'[resume] {key}/{fold} verified id={experiment_id[:12]}',flush=True)
        return reused
    train_times=np.asarray(split.times[split.train_indices],dtype=str)
    valid_times=np.asarray(split.times[split.eval_indices],dtype=str)
    if train_times[-1]>=valid_times[0]:
        raise ValueError(f'leakage: train end={train_times[-1]}, validation start={valid_times[0]}')
    truth=np.asarray(split.Y_eval,dtype=np.float32)
    if truth.shape!=(len(valid_times),70,35,4) or not np.isfinite(truth).all():
        raise ValueError(f'invalid validation truth: shape={truth.shape}')
    model=cls(**config)
    if hasattr(model,'_progress_model'):
        model._progress_model=PROXY_ID
    print(f'[train] model={key} fold={fold} seed={seed} config={json.dumps(config,sort_keys=True)}',flush=True)
    print(f'[train] device={torch.cuda.get_device_name(0)} train={train_times[0]}..{train_times[-1]} valid={valid_times[0]}..{valid_times[-1]} n={len(train_times)}/{len(valid_times)}',flush=True)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    started=time.perf_counter(); wall_start=time.time()
    model.fit(split)
    torch.cuda.synchronize(); fit_seconds=time.perf_counter()-started
    pred_started=time.perf_counter()
    prediction=np.asarray(model.predict(split),dtype=np.float32)
    torch.cuda.synchronize(); predict_seconds=time.perf_counter()-pred_started
    peak_vram=int(torch.cuda.max_memory_allocated())
    if prediction.shape!=truth.shape or not np.isfinite(prediction).all():
        raise ValueError(f'invalid predictions {key}/{fold}: shape={prediction.shape}')
    climate=climatology(split.Y[split.train_indices],train_times).astype(np.float32)
    baseline=climate[hour_of_day(valid_times)]
    metrics=evaluate_pooled([(prediction,truth,baseline,valid_times)])
    pred_path=folder/'prediction.npz'; temp_pred=folder/'prediction.partial.npz'
    np.savez_compressed(temp_pred,prediction=prediction,truth=truth,times=valid_times,
       variables=np.asarray(VARS,dtype=str),climatology=baseline,
       experiment_id=np.asarray(experiment_id),config_json=np.asarray(json.dumps(config,sort_keys=True)))
    os.replace(temp_pred,pred_path)
    checkpoint_path=folder/'model.pt'; temp_checkpoint=folder/'model.partial.pt'
    model.save(temp_checkpoint); os.replace(temp_checkpoint,checkpoint_path)
    manifest={
      'schema_version':1,'kind':'causal_oof_training','proxy':f'F15-PROXY-S{seed}',
      'identity':experiment,'identity_sha256':_canonical_sha(experiment),
      'source_dataset_sha256':dataset_hashes,'model_manifest_sha256':manifest_hash,
      'source_commit':commit,'model_source_sha256':source_sha,
      'runner_source_sha256':code_hashes['runner'],'metric_source_sha256':code_hashes['metrics'],
      'configuration':config,'model_registry_name':model_name,'fold':fold,'seed':int(seed),
      'train_time_count':len(train_times),'train_time_start':train_times[0],
      'train_time_end':train_times[-1],'train_times_sha256':_canonical_sha(train_times.tolist()),
      'validation_times':valid_times.tolist(),'validation_truth_sha256':hashlib.sha256(truth.tobytes()).hexdigest(),
      'validation_start':valid_times[0],'validation_end':valid_times[-1],
      'official_variable_order':list(VARS),'prediction_shape':list(prediction.shape),
      'prediction':{'path':pred_path.name,'sha256':sha256(pred_path),'bytes':pred_path.stat().st_size},
      'checkpoint':{'path':checkpoint_path.name,'sha256':sha256(checkpoint_path),'bytes':checkpoint_path.stat().st_size},
      'metrics':metrics,'fit_seconds':fit_seconds,'predict_seconds':predict_seconds,
      'wall_start_epoch':wall_start,'wall_end_epoch':time.time(),'peak_vram_bytes':peak_vram,
      'device':torch.cuda.get_device_name(0),'python':platform.python_version(),
      'torch':torch.__version__,'numpy':np.__version__,
      'training_seed_evidence':{'config_seed':config['seed'],'seeded_model_config':getattr(model,'config',{}).get('seed')==int(seed)},
    }
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'[saved] model={key} fold={fold} seed={seed} official={metrics["score_official"]:.8f} fit={fit_seconds:.1f}s predict={predict_seconds:.1f}s vram={peak_vram} path={folder}',flush=True)
    del model
    torch.cuda.empty_cache()
    return manifest


def run(*,fold_names:list[str],components:list[str],budget_minutes:float,out_root:Path=OUTPUT,
        seeds:list[int]|None=None)->dict:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requerida')
    train,_=load_data()
    manifest_path=ROOT/'models'/'manifest.json'
    model_manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    dataset_hashes={n:sha256(DATA_DIR/n) for n in ('static.npz','train.npz')}
    manifest_hash=sha256(manifest_path)
    import train.experiments.final_hybrid.metrics as metrics_module
    code_hashes={'runner':sha256(Path(__file__).resolve()),'metrics':sha256(Path(inspect.getfile(metrics_module)).resolve())}
    commit=os.popen('git rev-parse HEAD').read().strip()
    fold_map=dict(make_folds(train,fold_names))
    missing=set(fold_names)-set(fold_map)
    if missing: raise ValueError(f'folds unavailable: {sorted(missing)}')
    unknown=set(components)-set(list_components())
    if unknown: raise ValueError(f'unknown components: {sorted(unknown)}')
    seeds=[0] if seeds is None else [int(x) for x in seeds]
    if len(set(seeds))!=len(seeds) or not seeds or any(x not in (0,1,2) for x in seeds):
        raise ValueError('seeds must be a unique non-empty subset of 0,1,2')
    started=time.monotonic(); results=[]; stopped=False
    total=len(components)*len(fold_names)*len(seeds)
    # Order by fold first so the initial work makes a complete external block possible.
    ordered=[(fold,seed,key) for fold in fold_names for seed in seeds for key in components]
    print(f'[cuda] available=True device={torch.cuda.get_device_name(0)} budget_minutes={budget_minutes} total_tasks={total}',flush=True)
    for idx,(fold,seed,key) in enumerate(ordered,1):
        if (time.monotonic()-started)>=budget_minutes*60:
            print(f'[budget] stop before task {idx}/{total}; completed={len(results)}',flush=True); stopped=True; break
        print(f'[progress] completed={len(results)}/{total} start {key}/{fold}/seed{seed}',flush=True)
        results.append(train_one(fold_map[fold],fold,key,seed=seed,commit=commit,dataset_hashes=dataset_hashes,
            manifest_hash=manifest_hash,code_hashes=code_hashes,out_root=out_root))
    summary={'proxy':PROXY_ID,'requested_folds':fold_names,'requested_components':components,'requested_seeds':seeds,
       'completed':len(results),'total_requested':total,'budget_minutes':budget_minutes,
       'elapsed_seconds':time.monotonic()-started,'stopped_by_budget':stopped,
       'gpu':torch.cuda.get_device_name(0),'dataset_sha256':dataset_hashes,'model_manifest_sha256':manifest_hash,
       'runs':[{'component':x['identity']['component'],'fold':x['fold'],'seed':x['seed'],'experiment_id':x['identity_sha256'],
                'score_official':x['metrics']['score_official'],'fit_seconds':x['fit_seconds'],'peak_vram_bytes':x['peak_vram_bytes']} for x in results]}
    out_root.mkdir(parents=True,exist_ok=True)
    (out_root/'run_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'[complete] {len(results)}/{total} tasks, elapsed={summary["elapsed_seconds"]:.1f}s, stopped_by_budget={stopped}',flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folds',default='F1,F2,F3')
    ap.add_argument('--components',default=','.join(list_components()),help='comma-separated component identities')
    ap.add_argument('--budget-minutes',type=float,default=60.)
    ap.add_argument('--seeds',default='0',help='comma-separated model seeds, e.g. 1,2; seed 0 is not rerun when omitted')
    ap.add_argument('--out',type=Path,default=OUTPUT)
    a=ap.parse_args()
    run(fold_names=[x for x in a.folds.split(',') if x],components=[x for x in a.components.split(',') if x],
        budget_minutes=a.budget_minutes,out_root=a.out,seeds=[int(x) for x in a.seeds.split(',') if x])

if __name__=='__main__': main()
