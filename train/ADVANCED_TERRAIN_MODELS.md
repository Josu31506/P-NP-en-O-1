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

### Padding comparability audit

`CNNTerrain` uses zero padding while the advanced ResNet and Transformer use
border padding in `grid_sample`. The official WRF sampling coordinates were
audited against the GFS interpolation domain before extending the advanced
studies: all coordinates are inside the domain, and none lies exactly on its
boundary. Thus, the two padding modes select the same interpolation behavior
for the audited grid; only floating-point roundoff can differ. Existing studies
and SQLite trials retain their original model definitions. Do not change the
padding mode mid-study, since that would mix evaluation protocols. For a grid
with out-of-domain coordinates, comparisons must first use the same coordinate
mask/domain and explicitly align padding behavior; keep any historical runs
separate rather than rewriting them.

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

## Measured experiment snapshot

The existing F1/F2 SQLite studies were resumed (20 complete trials per
architecture, including two earlier trials); no study was reset. The objective
is the arithmetic mean of `score_3h` on F1 and F2. The prior CNN Geometry HPO
reference is 0.190511. The best ResNet result was 0.168788 (trial 11: F1
0.127682, F2 0.209893; 70 epochs, batch 64, width 32, encoder blocks 2,
decoder blocks 4, no normalization, dropout 0.18654, learning rate
0.00131781, weight decay 0.00002918). The best Transformer result was 0.170703
(trial 17: F1 0.134680, F2 0.206725; 82 epochs, batch 64, embedding 64, 8
attention heads, 1 transformer layer, MLP ratio 4, decoder width 96, 1 decoder
block, dropout 0.16727, geographic positional encoding, learning rate
0.00056277, weight decay 0.00007998). Both remained below the reference by
0.021724 and 0.019808 respectively; these are validation metrics, not Kaggle
scores.

Across F1/F2 trials, recorded fit time summed to 2,687.4 s for ResNet and
4,751.2 s for Transformer. Maximum per-trial allocated VRAM was 1,122.5 MiB and
1,996.3 MiB respectively. ResNet's best-so-far rose from 0.161335 after the
initial trials to 0.168788 by trial 11, with no later improvement through trial
19; this is a plateau in this 20-trial sample. Transformer trial scores began at 0.143340 and 0.120497; its best-so-far was
0.143340 after the initial trials, 0.154631 by trial 6, and 0.170703 at trial
17, so it had a late improvement rather than stable convergence. Loss curves alone do not
establish validation convergence.

The F1/F2 top-five rankings were frozen before F3. All five configurations per
architecture were evaluated on F3 with seeds 0, 1 and 2, and validation
predictions were retained in ignored `train/outputs/`. Mean `score_3h` over
seeds (standard deviation in parentheses) was:

| Architecture | Trial | F3 mean (SD) |
| --- | ---: | ---: |
| ResNet | 11 | 0.351825 (0.003645) |
| ResNet | 12 | 0.349221 (0.002188) |
| ResNet | 15 | 0.348664 (0.001031) |
| ResNet | 8 | 0.347501 (0.003195) |
| ResNet | 4 | 0.341470 (0.001397) |
| Transformer | 19 | 0.354663 (0.004821) |
| Transformer | 17 | 0.351511 (0.001307) |
| Transformer | 13 | 0.341996 (0.003365) |
| Transformer | 18 | 0.346493 (0.002490) |
| Transformer | 6 | 0.334569 (0.003932) |

F3 is diagnostic because it has prior exposure in project experiments. F4 was
not run. The studies were not extended to 50 trials: the measured fit cost and
GPU time for the required 20-trial studies plus 30 F3 seed evaluations already
consumed a substantial multi-hour run; an equivalent 50-trial search and F4
runs require a separate compute budget. The best F1/F2 configurations were
used to regenerate the output-free Kaggle notebooks. No Kaggle submissions
were run and no leaderboard improvement is claimed.

## Open limitations

- The two 20-trial F1/F2 studies and top-five three-seed F3 evaluations are
  complete. A 50-trial search and F4 diagnosis remain deferred; current scores
  do not establish generalization or meteorological benefit.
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
