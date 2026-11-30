# CNNTerrain Hyperparameter Optimization

This experiment optimizes `CNNTerrain` with a fixed `terrain_geometry` set. It does not change the original `CNN` implementation, the existing competitive notebook, the weather loss, or the training scheduler.

## Search space and objective

The Optuna study uses a seeded `TPESampler` and maximizes the arithmetic mean of official `score_3h` on F1 and F2. Each trial trains a fresh model on each fold with `val_frac=0`; statistics, hourly climatology and anomaly scales are calculated only from that fold's training indices. `OneCycleLR` keeps the existing implementation's step count, calculated from the trial's batch size and training sample count. No epoch pruning is used.

`terrain_set` is fixed to `terrain_geometry`. Width is selected from 32, 48, 64, 96, 128; batch size from 16, 32, 64; learning rate and weight decay are logarithmic over 1e-4–5e-3 and 1e-6–1e-2. Epoch candidates are 20, 30, ..., 120, plus 21 for the historical run. Reference configurations at 21 and 40 epochs with width 64, batch size 32, learning rate 0.002 and weight decay 0.0001 are enqueued first. The epoch list explicitly includes 21 because it cannot be represented by a regular 10-step integer range.

## Local usage

Run commands from the repository root with its `.venv` active:

```powershell
.\.venv\Scripts\python.exe -m train.run_hpo --mode search --trials 50
.\.venv\Scripts\python.exe -m train.run_hpo --mode finalists --study-name cnn-terrain-geometry --top-k 5 --finalist-seeds 0 1 2 --include-f4
```

Search uses F1/F2 and persists `hpo_study.sqlite3`; running the same command resumes the study until it reaches the target trial count. A smoke run uses a distinct database and smaller target:

```powershell
.\.venv\Scripts\python.exe -m train.run_hpo --mode search --trials 2 --folds F1 --study-name cnn-terrain-geometry-smoke --storage train\outputs\cnn_terrain_hpo\smoke.sqlite3
```

The two smoke trials are the queued 21- and 40-epoch references; this is a workflow check, not an optimization result. Search exports `hpo_trials.csv`, `best_config.json`, `search_summary.json`, `optimization_history.png`, `hyperparameter_importance.json` and the SQLite database. Finalist evaluation freezes its ranking before F3, evaluates the top configurations with seeds 0, 1 and 2 on F3, and optionally reports overlapping F4 as a diagnostic. Its controlled references are the original CNN and Geometry at 40 epochs, with the same seeds and fixed-duration protocol. It writes per-seed metrics and mean/standard deviation summaries.

All artifacts are under ignored `train/outputs/cnn_terrain_hpo/`. CUDA OOM trials receive a recorded status and a low objective value; GPU allocations and Python objects are released between fits. The static terrain feature bundle is cached by content identity and reused across trials and folds.

## Standalone Kaggle notebook

Import [`cnn_terrain_hpo_kaggle.ipynb`](cnn_terrain_hpo_kaggle.ipynb), attach the competition dataset containing `train.npz`, `test.npz`, `static.npz` and `sample_submission.csv`, then use Run All. The notebook bundles the repository source using the generator below and has no Git, credential, or network dependency. It detects Optuna before starting. If the Kaggle image lacks it, attach a competition-policy-approved Kaggle Input containing Optuna and all compatible dependency wheels, then set `OPTUNA_WHEEL_DIR` to that directory; the notebook uses pip `--no-index` and will otherwise stop with an actionable error.

The notebook defaults to 50 trials, search seed 0, training seed 0, F1/F2, top five, finalist seeds 0/1/2 and submission generation enabled. It selects the final configuration by F1/F2 only; F3/F4 results do not feed selection. It trains from scratch on all official training data, predicts test without reading labels, and writes `/kaggle/working/submission.csv` with the sample IDs in their original order. No Kaggle score is reported before an external submission.

Sync the embedded code after source changes:

```powershell
.\.venv\Scripts\python.exe train\notebooks\generate_cnn_terrain_hpo_kaggle.py
```

## Scientific and runtime limitations

The search optimizes temporal validation, not the public leaderboard. Five finalists across three seeds and F3/F4 are compute-intensive; F4 overlaps F3 and is diagnostic only. Selecting a model based on F3 would make F3 non-independent, so the notebook preserves the F1/F2 ranking. The HPO smoke study and local metrics are private artifacts, not evidence of a competitive improvement. Optuna's PED-ANOVA importance is a model-based estimate, not a causal attribution. The historical internal 15% validation leakage does not apply in HPO because `val_frac=0`; weather normalization and climatology use only the external fold's train samples.
