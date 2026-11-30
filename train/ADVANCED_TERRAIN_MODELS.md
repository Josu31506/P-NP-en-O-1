# Advanced Terrain Models

This experiment adds two registered models while leaving the existing `CNN`
and `CNNTerrain` implementations intact:

- `ResNetTerrain` (`resnet_terrain`): residual GFS encoder, geographic
  `grid_sample` to the WRF grid, fusion with the seven-channel
  `terrain_geometry` set and eight learnable spatial maps, residual decoder,
  four-channel output.
- `TerrainTransformer` (`terrain_transformer`): CNN embedding of 221 GFS
  positions, global multi-head self-attention, geographic or learned 2D
  positional representation, geographic `grid_sample`, and the same static
  terrain/spatial-map fusion and four-channel residual decoder.

Both implement the repository `Model` API and return physical RH, T, U, and V
predictions. They normalize weather channels from training indices only,
compute hourly climatology and anomaly scales from training targets only, use
AdamW and OneCycleLR, and use the same three-lag windows and folds as existing
models. Weather input has 14 channels: 12 values from three observed input
times plus sine/cosine hour channels. No target observations, external data,
pre-trained weights, or new loss terms enter either architecture.

## Spatial and architectural conventions

GFS latitude descends in stored row order and WRF latitude ascends; longitudes
ascend west to east. `geospatial_coordinates()` maps using actual coordinate
endpoints and `align_corners=True`. Each grid's stored row orientation is
preserved. Out-of-grid interpolation uses border padding. No resize operation
replaces geographic sampling.

ResNet blocks use two 3x3 convolutions, GELU, an identity or 1x1 projection
skip, optional GroupNorm, and optional dropout. BatchNorm is not used. The
Transformer attends globally across 221 GFS tokens, rather than 2,450 WRF output
cells. `embedding_dim` must be divisible by `attention_heads`. Attention does
not by itself establish better meteorological generalization.

## Commands

Run tests and official-data one-epoch integration smoke:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m train.run_architecture_comparison --folds F1 --epochs-cap 1
```

The epoch cap checks model/data integration only; its scores must not rank
models. Full reference comparison (M0 CNN, M1 Geometry-40, M2 Optuna trial 26,
M3 ResNet, M4 Transformer) on F1/F2:

```powershell
.\.venv\Scripts\python.exe -m train.run_architecture_comparison --folds F1 F2
```

Run separate resumable Optuna studies with objective
`mean(score_3h_F1, score_3h_F2)`. A target of 50 includes two queued controlled
references: Geometry-compatible 40 epochs and the trial-26 common
hyperparameters adapted to each architecture. Set a smaller `--trials` for an
incomplete run. The search seed selects configurations; the model seed is
fixed and is not optimized. SQLite studies are reused when commands repeat.

```powershell
.\.venv\Scripts\python.exe -m train.run_advanced_hpo --architecture resnet --trials 50
.\.venv\Scripts\python.exe -m train.run_advanced_hpo --architecture transformer --trials 50
```

If interrupted, rerun the same command and storage path. To freeze top-five
F1/F2 rankings before F3 and evaluate seeds 0/1/2:

```powershell
.\.venv\Scripts\python.exe -m train.run_advanced_hpo --architecture resnet --mode finalists
.\.venv\Scripts\python.exe -m train.run_advanced_hpo --architecture transformer --mode finalists
```

F4 can be included with `--include-f4` for diagnosis because it overlaps the
latter part of F3. F3 was consulted in prior project experiments and is not an
entirely independent research set. F1/F2 tune the objective; the Kaggle
leaderboard is not an objective.

For variable, terrain, hour, wind, and spatial diagnostics:

```powershell
.\.venv\Scripts\python.exe -m train.analyze_advanced_errors
```

Regenerate the standalone Kaggle notebooks after HPO so their first-cell
defaults use a locally selected configuration when available:

```powershell
.\.venv\Scripts\python.exe train/notebooks/generate_advanced_terrain_kaggle.py
```

The notebooks embed required Python sources, locate official Kaggle inputs,
and train from scratch without cloning or network access. They write a
sample-ordered 646,800-row `submission.csv`, config and training metrics, with
an optional private checkpoint in Kaggle working storage.

SQLite studies, configs, predictions, submissions, checkpoints, tables, and
maps stay in ignored private `train/outputs/`. No competition dataset or
prediction file is tracked.

## Open limitations

- The two architectures still require complete 50-trial studies and three-seed
  finalist runs before any performance conclusion.
- Unit and smoke tests establish interfaces, gradients, checkpoint round-trip,
  seeded reproducibility, training-only transforms and grid orientation; they
  do not establish meteorological value.
- The terrain set is the existing approximate `terrain_geometry`; geographic
  interpolation uses supplied one-dimensional coordinate arrays, not a
  projected WRF mesh.
- Positional encodings are search choices, not a separate causal study. No soft
  landform representation is introduced.
- Validation strata may be noisy for rare conditions; error maps do not prove
  a causal terrain effect.
- F3 has prior exposure and F4 overlaps F3. No Kaggle-score improvement is
  claimed.
