# Phase 6.2 — Candidate Selection and E08

This phase compares already trained candidates and constructs offline ensemble
diagnostics. It does not add a forecasting architecture, train on Kaggle, or
claim an improvement in competition performance.

## Candidate pool and selection protocol

The E08 pool contains the frozen E05 and multiseed S06 spatial ensembles,
T01/T06 temporal CNN candidates, ST01 ConvGRU, ConvLSTM and Conv3D candidates,
the H02/H03 terrain heads, and the selected L02 loss ablation. F1 and F2 are
used for fitting and transfer checks. F3 is an exposed, previously used fold
and is reported only as a diagnostic. F4 is optional and was not needed for
this selection protocol.

All scores use the exact second-moment form of the official normalized-RMSE
objective. The code evaluates incremental E08-A/E08-B blends, greedy E08-C
selection, per-variable simplex E08-D fits, and a reduced E08-E candidate.
Simplex fits are evaluated per variable and regularized toward the E05 anchor
or a uniform weight vector. Transfer checks fit on one of F1/F2 and evaluate
on the other. F3 never participates in choosing a candidate or its weights.

The analysis also records per-variable normalized RMSE and bias, then groups
diagnostics by UTC hour, elevation, slope, and observed wind-speed quantiles.
These are descriptive diagnostics; they do not demonstrate independent
geographic or meteorological validity.

## F3 artifact handling

S06 F3 reconstruction must use seed 0 plus seeds 1 and 2 for each of M1–M4.
The resolver raises an error if a requested seed is absent. For M3/M4, the
seed-1/2 files are archived HPO finalist predictions. The audit checks their
shape, finite values, timestamps and truth against the official F3 split, and
checks the frozen trial records and filename convention. Those legacy NPZ
files do not contain embedded model/fold/seed/config metadata, so they are not
cryptographically self-describing. New finalist artifacts include those
identity fields.

The new F3 diagnostics for T06, H02, ConvLSTM, Conv3D and L02 are generated
from the existing model classes and frozen configurations. H03 reuses its
previous seed-0 diagnostic. All predictions, tables, weights, manifests,
hashes and derived data remain under ignored `train/outputs/`.

## Commands

From the repository root, using the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe -m train.audit_phase_6_2_inputs
.\.venv\Scripts\python.exe -m train.analyze_temporal_blends
.\.venv\Scripts\python.exe -m train.analyze_temporal_e07
.\.venv\Scripts\python.exe -m train.bootstrap_temporal_blends
.\.venv\Scripts\python.exe -m train.run_phase_6_2_f3
.\.venv\Scripts\python.exe -m train.analyze_e08
.\.venv\Scripts\python.exe -m train.notebooks.generate_advanced_terrain_kaggle
.\.venv\Scripts\python.exe -m train.notebooks.generate_temporal_cnn_kaggle
```

To keep corrected outputs separate from the historical Phase 6.1 artifacts,
set `TERRAIN_PHASE_OUTPUT` to `train/outputs/phase_6_2` before running the
analysis commands. Notebook generators require the private HPO manifests and
configs that are intentionally excluded from Git.

## Kaggle notebooks and limits

Standalone ResNet, Transformer and T06 notebooks are generated from the
locally frozen HPO configuration. They contain no fitted blend coefficients,
predictions, checkpoints, data, or Kaggle score. A score remains unknown until
an actual Kaggle submission is evaluated.

F1/F2 have already influenced model and ensemble selection, so their transfer
results are exploratory. F3 has also been repeatedly inspected and must not be
treated as an untouched test set. No new architecture was implemented, no
model was trained on F4, and no claim of meteorological improvement follows
from these diagnostics.
