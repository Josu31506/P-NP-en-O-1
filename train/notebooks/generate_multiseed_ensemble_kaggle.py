"""Generate the standalone, resumable multiseed Kaggle notebook."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from train.notebooks.bundle_support import load_bundled_sources

OUT=Path(__file__).with_name("multiseed_ensemble_kaggle.ipynb")
SOURCES=("feature_engineering/__init__.py","feature_engineering/config.py",
 "feature_engineering/terrain_features.py","feature_engineering/landform_classifier.py",
 "feature_engineering/build_features.py","feature_engineering/feature_sets.py",
 "feature_engineering/boundary_features.py","feature_engineering/hessian_features.py",
 "train/__init__.py","train/models/__init__.py","train/models/base.py",
 "train/models/cnn_terrain.py","train/models/resnet_terrain.py","train/models/terrain_advanced.py",
 "train/models/terrain_transformer.py","train/utils/__init__.py","train/utils/data.py",
 "train/utils/metrics.py","train/utils/common.py","train/multiseed_ensemble.py")

def cell(source, kind="code"):
    if kind=="markdown": return {"cell_type":"markdown","metadata":{},"source":source.splitlines(keepends=True)}
    return {"cell_type":"code","execution_count":None,"id":hashlib.sha1(source.encode()).hexdigest()[:12],"metadata":{},"outputs":[],"source":source.splitlines(keepends=True)}

def main():
    bundled=load_bundled_sources(ROOT,SOURCES)
    specs=[
      {"id":"M1","name":"M1_geometry40","module":"train.models.cnn_terrain","class":"CNNTerrain","config":{"width":64,"epochs":40,"batch_size":32,"lr":.002,"weight_decay":.0001,"val_frac":0.,"seed":0,"device":"auto","terrain_set":"terrain_geometry"}},
      {"id":"M2","name":"M2_geometry_hpo26","module":"train.models.cnn_terrain","class":"CNNTerrain","config":{"width":128,"epochs":100,"batch_size":64,"lr":.0003049543880269472,"weight_decay":.0014291961380649045,"val_frac":0.,"seed":0,"device":"auto","terrain_set":"terrain_geometry"}},
      {"id":"M3","name":"M3_resnet_hpo11","module":"train.models.resnet_terrain","class":"ResNetTerrain","config":{"width":32,"epochs":70,"batch_size":64,"lr":.0013178098369042584,"weight_decay":2.9178272754933623e-05,"val_frac":0.,"seed":0,"device":"auto","encoder_blocks":2,"decoder_blocks":4,"normalization":"none","dropout":.18653965556040036}},
      {"id":"M4","name":"M4_transformer_hpo17","module":"train.models.terrain_transformer","class":"TerrainTransformer","config":{"embedding_dim":64,"attention_heads":8,"transformer_layers":1,"mlp_ratio":4,"decoder_width":96,"decoder_blocks":1,"dropout":.16727386652705786,"positional_encoding":"geographic","epochs":82,"batch_size":64,"lr":.0005627653891530769,"weight_decay":7.997501408611187e-05,"val_frac":0.,"seed":0,"device":"auto"}},
    ]
    config='''# Configuración editable\nMODE="train"  # train | combine_saved_predictions\nEXPERIMENT="S06"  # S00 | S05 | S06 | S07 | CUSTOM\nSAVE_INDIVIDUAL_PREDICTIONS=True\nSAVE_PRIVATE_CHECKPOINTS=False\nRETRAIN_INCOMPATIBLE=False\n# Ilustrativo uniforme; no contiene coeficientes E05. Para S00/S05/S06 pega la matriz privada aquí.\nARCHITECTURE_WEIGHTS=[.25,.25,.25,.25]\nUSE_PRIVATE_E05_WEIGHTS=False\nMODEL_SEEDS_CUSTOM={"M1":[0],"M2":[0],"M3":[0],"M4":[0]}\nOUTPUT_CSV="/kaggle/working/multiseed_submission.csv"\nMODEL_SPECS='''+repr(specs)
    setup="\n".join([
      "import os,sys,json,hashlib", "from pathlib import Path", "import numpy as np,pandas as pd,torch",
      "BUNDLED="+repr(bundled),
      "WORK=Path('/kaggle/working/terrain_multiseed_source') if Path('/kaggle/working').exists() else Path.cwd()/'terrain_multiseed_source'",
      "for rel,source in BUNDLED.items():",
      "    p=WORK/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(source,encoding='utf-8')",
      "sys.path.insert(0,str(WORK))",
      "DATA_ROOT=Path('/kaggle/input') if Path('/kaggle/input').exists() else Path.cwd()/'data'",
      "needed={'train.npz','test.npz','static.npz','sample_submission.csv'}",
      "candidates=[p for p in [DATA_ROOT,*([d for d in DATA_ROOT.rglob('*') if d.is_dir()] if DATA_ROOT.exists() else [])] if p.is_dir() and needed.issubset({x.name for x in p.iterdir() if x.is_file()})]",
      "if len(candidates)!=1: raise RuntimeError(f'Expected one official data directory, got {candidates}')",
      "DATA_DIR=candidates[0];os.environ['DATA_DIR']=str(DATA_DIR)",
      "from train.utils.data import load_data",
      "train_split,test_split=load_data();sample=pd.read_csv(DATA_DIR/'sample_submission.csv')",
      "assert sample.columns.tolist()==['id','RH','T','U','V'] and len(sample)==646800 and sample.id.is_unique",
      "DEVICE='cuda' if torch.cuda.is_available() else 'cpu'",
      "RUN_DIR=Path('/kaggle/working/multiseed_predictions');RUN_DIR.mkdir(parents=True,exist_ok=True)",
    ])
    runtime=Path(__file__).with_name("multiseed_kaggle_runtime.py").read_text(encoding="utf-8")
    cells=[cell("# Ensemble por arquitectura y seed\n\nS00/S05/S06/S07 tienen mapas explícitos de seeds. Se promedian primero las seeds dentro de cada arquitectura. Los coeficientes privados E05 no están incluidos.","markdown"),cell(config),cell(setup),cell(runtime)]
    notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
    OUT.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Wrote",OUT)

if __name__=="__main__": main()
