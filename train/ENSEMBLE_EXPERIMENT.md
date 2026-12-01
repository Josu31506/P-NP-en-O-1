# Weather prediction ensemble experiment

`train/run_ensemble.py` validates archived fold bundles before combining them:
required keys, finite arrays, `(time, 70, 35, 4)` dimensions, exact fold times,
and exact truth equality. Bundles do not contain sample IDs, so the timestamps
are checked against the chronological fold indices from the local dataset; the
shared `RH, T, U, V` order and WRF/GFS row orientation follow the repository
data contract.

Implemented recipes: E01 equal-weight M1/M2 CNN; E02 four-model uniform
average; E03 seed average when same-trial seed predictions are available; E04
shared constrained simplex weights; E05 per-variable constrained weights; and
E06 all two- and three-model subsets. E04/E05/E06 use SciPy SLSQP with
nonnegative weights that sum to one and official `score_3h` on F1/F2. A
`1e-4` squared-distance penalty toward uniform weights regularizes near-ties.
Weights are fit jointly on F1/F2 and frozen before the optional F3 diagnostic.

F1/F2 had already been used in model development. F3 was also consulted in
earlier research, so it is diagnostic and not an independent estimate. F4
overlaps F3 and is not used for selection. ResNet HPO is identified by trial 11
and Transformer HPO by trial 17; older reference bundles remain labeled as
references, not HPO finalists.

Private metrics include fold scores, per-variable RMSE/MAE/bias, error
correlations, prediction dispersion, and strata by hour, elevation, slope, and
domain-mean wind speed. Metrics, frozen weights, and blended predictions remain
under ignored `train/outputs/terrain_ensemble/`.

The current-grid padding audit is runnable with:

```powershell
.\.venv\Scripts\python.exe -m train.audit_grid_sample_padding
```

It finds 0 of 2,450 WRF coordinates outside the GFS normalized domain and
zero maximum difference between bilinear `grid_sample` with `zeros` and
`border` padding for the supplied grid. This is specific to the current static
coordinates.

Run generation, F1/F2 fitting, then frozen F3 diagnosis:

```powershell
.\.venv\Scripts\python.exe -m train.run_ensemble
.\.venv\Scripts\python.exe -m train.run_ensemble --evaluate-f3
```

The offline Kaggle notebook is generated with:

```powershell
.\.venv\Scripts\python.exe train\notebooks\generate_terrain_ensemble_kaggle.py
```

It supports either combining existing submission CSVs (exact ID order, schema,
uniqueness, finiteness, and 646,800 rows checked) or standalone training using
the recorded best model configurations. It embeds source files, makes no
network requests, and starts with an editable config cell. No Kaggle score or
meteorological uplift is claimed.
