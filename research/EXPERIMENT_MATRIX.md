# Phase 5.1 experiment matrix

This file records experiment definitions and completion state. Private metrics,
prediction bundles, fit coefficients and model weights are intentionally kept
under ignored `train/outputs/` and are not committed.

## Ensemble experiments (branch `experiment/terrain-ensemble`)

| ID | Definition | State |
|---|---|---|
| E01 | M1/M2 uniform 0.5/0.5 | Existing F1/F2 and F3 diagnostic results preserved. |
| E02 | Four-model uniform weights | Existing F1/F2 and F3 diagnostic results preserved; used as uniform comparator. |
| E03 | M3/M4 multi-seed F3 diagnostics | Existing diagnostic output preserved. F3 is not an untouched test set. |
| E04 | Four-model shared simplex, direct official score on F1/F2 | Existing results preserved as the prior shared-weight reference. |
| E05 | Four-model per-variable simplex, prior frozen weights | Existing reference retained; weights remain local/private. |
| E06 | Enumerated two-/three-model shared subsets | Existing results preserved. |
| E07 | Four-model per-variable simplex maximizing mean official `score_3h` over F1/F2 using precomputed error second moments | Implemented and run without retraining. Regularization levels `0`, `0.001`, `0.01`, `0.05`; F1→F2 and F2→F1 transfer; frozen E05/E07/uniform applied to diagnostic F3. Private results are under `train/outputs/terrain_ensemble_e07/`. |

The generated future-use notebook is `train/notebooks/terrain_ensemble_kaggle_v2.ipynb`;
the notebook already running in Kaggle was not overwritten. Its evaluator
supports shared and per-variable simplex weights and checks shape, finiteness,
non-negativity and sums. It contains no fitted private coefficients.

## Physics-guided feature screen (branch `experiment/physics-guided-cnn`)

All screen runs use F1/F2 and seed 0, width 64, `terrain_geometry`, 40 epochs,
batch size 32, learning rate 0.002, weight decay 0.0001 and `val_frac=0.0`.
P00–P08 retain their historical identifiers and results. P09/P10 were added as
new IDs and executed with the same configuration on the RTX 5060 Laptop GPU.

| ID | Dynamic feature mode | State |
|---|---|---|
| P00 | `none` | Existing baseline, F1/F2. |
| P01 | `wind` | Existing F1/F2 screen. |
| P02 | `thermodynamic` | Existing F1/F2 screen. |
| P03 | `gradients_advection` | Existing F1/F2 screen. |
| P04 | `temporal` | Existing F1/F2 screen. |
| P05 | `wind_thermodynamic` | Existing F1/F2 screen. |
| P06 | `wind_gradients` | Existing F1/F2 screen. |
| P07 | `thermodynamic_gradients` | Existing F1/F2 screen. |
| P08 | `full` | Existing F1/F2 screen. |
| P09 | `orographic` | Executed on F1/F2. Adds five local wind/DEM-gradient channels. No consistent U/V improvement; not advanced to HPO or F3. |
| P10 | `full_orographic` | Executed on F1/F2. Adds the five local channels to the P08 full dynamic set. Degraded both folds; not advanced. |

Private per-fold metrics, predictions, runtime and VRAM are preserved only in
`train/outputs/physics_guided_orographic_phase51/`. P00–P08 are not rerun.

## Non-neural reference baselines

| ID | Reference | Fit/data rule | State |
|---|---|---|---|
| B00 | Hour-of-day, per-cell climatology | Fold training timestamps only | Evaluated F1/F2. |
| B01 | Bilinear GFS-to-WRF interpolation | Forecast-valid-time GFS input and official static coordinates | Evaluated F1/F2. |
| B02 | Affine calibrated bilinear GFS | One slope/intercept per variable fit only on fold training indices | Evaluated F1/F2. |

The implementation is `train/reference_baselines.py`; private score/RMSE and
calibration coefficients are in ignored `train/outputs/reference_baselines/`.
These baselines do not train a neural network. The affine reference is a
simple diagnostic, not a claim of an optimal statistical postprocessor.

## Proposed, not implemented

| ID | Hypothesis | Required control before implementation |
|---|---|---|
| L03/L04 | Predict residuals from bilinear or train-calibrated GFS | Confirm channel units, valid-time alignment, forecast lead and interpolation support first. |
| L05 | Independent static-terrain encoder | Match parameter budget and retain the current late-fusion baseline. |
| L06 | Weather/terrain multi-branch fusion with a small gate or dilation | One fusion mechanism at a time; monitor overfit on only 2,450 target cells. |
| L07 | RH/T and U/V specialist output heads | Keep a shared-backbone control and score each variable plus official mean. |
| L08 | Joint vector normalization of U/V | Train-only scale and inverse transform; test low-wind behavior. |
| L09 | Directional auxiliary wind loss | Define calm-wind mask and report component, speed and angle metrics. |
| L10 | Wind-conditioned upstream terrain features | Analytic tests for direction reversal, planar DEM, ridge, valley, boundary coverage and calm winds. |

No new complete architecture, Optuna search, external dataset or pretrained
weight was added in this phase. The P09/P10 screen is an input-feature ablation,
not proof of meteorological improvement.
