from __future__ import annotations

from types import SimpleNamespace
import json
from pathlib import Path

import optuna
import pandas as pd

from train import run_advanced_hpo


def test_architecture_spaces_cover_expected_choices_and_configs_validate():
    trial=optuna.create_study(direction="maximize").ask()
    resnet=run_advanced_hpo.suggest(trial,"resnet")
    assert resnet["val_frac"]==0.0 and 20<=resnet["epochs"]<=120
    assert resnet["width"] in (32,48,64,96,128)
    trial.study.tell(trial,0.0)
    trial=optuna.create_study(direction="maximize").ask()
    transformer=run_advanced_hpo.suggest(trial,"transformer")
    assert transformer["embedding_dim"] % transformer["attention_heads"]==0
    assert transformer["positional_encoding"] in ("geographic","learned_2d")


def test_search_persists_and_exports_resumable_study(monkeypatch,tmp_path):
    monkeypatch.setattr(run_advanced_hpo,"load_data",lambda:(object(),None))
    monkeypatch.setattr(run_advanced_hpo,"make_folds",lambda train,names:[(n,object()) for n in names])
    monkeypatch.setattr(run_advanced_hpo,"prepare_terrain_cache",lambda *a:None)
    monkeypatch.setattr(run_advanced_hpo,"clear_terrain_cache",lambda:None)
    monkeypatch.setattr(run_advanced_hpo,"_cleanup",lambda:None)
    monkeypatch.setattr(run_advanced_hpo,"_metrics",lambda model,split,device:{
      "score":.1,"score_3h":.2,"rmse":{},"ratio":{},"bias":{},"rmse_3h":{},
      "ratio_3h":{},"bias_3h":{},"fit_seconds":.01,"predict_seconds":.01,
      "parameters":10,"peak_vram_bytes":None})
    args=SimpleNamespace(architecture="resnet",output_dir=tmp_path,storage=tmp_path/"study.sqlite3",
        study_name="synthetic-resnet",search_seed=4,train_seed=2,folds=["F1"],device="cpu",trials=2)
    study=run_advanced_hpo.run_search(args)
    assert len(study.trials)==2
    assert all(t.value==.2 for t in study.trials)
    out=tmp_path/"resnet"
    assert (tmp_path/"study.sqlite3").is_file()
    assert (out/"resnet_hpo_trials.csv").is_file()
    assert (out/"resnet_best_config.json").is_file()
    assert (out/"resnet_optimization_history.png").is_file()
    frame=pd.read_csv(out/"resnet_hpo_trials.csv")
    assert len(frame)==2 and set(frame["status"])=={"complete"}


def test_kaggle_notebooks_are_standalone_code_without_outputs():
    root=Path(__file__).resolve().parents[1]/"notebooks"
    for name in ("resnet_terrain_kaggle.ipynb","terrain_transformer_kaggle.ipynb"):
        notebook=json.loads((root/name).read_text(encoding="utf-8"))
        assert notebook["nbformat"]==4
        assert notebook["cells"] and all(cell["outputs"]==[] and cell["execution_count"] is None
                                          for cell in notebook["cells"])
        for i,cell in enumerate(notebook["cells"]):
            compile("".join(cell["source"]),f"{name}:cell{i}","exec")
        source="".join("".join(cell["source"]) for cell in notebook["cells"])
        assert "BUNDLED" in source and "646800" in source
        assert "git clone" not in source.lower()
