# Physics-guided CNN feature experiment

`train/models/physics_guided_cnn.py` defines an experimental `PhysicsGuidedCNN`
without changing `CNN`, `CNNTerrain`, `ResNetTerrain`, or
`TerrainTransformer`. The `dynamic_features="none"` execution delegates to
`CNNTerrain`; regression tests compare both forward outputs exactly. Augmented
models keep the same encoder/decoder and target definition. This is feature
augmentation only: there is no PINN or physics-derived training loss.

## Dynamic feature calculations

Feature extraction happens in physical units before scaling. Means and scales
are fitted from training indices for each fold; validation/test observations do
not contribute. The input channels are `RH` in percent, `T` in kelvin, and `U/V`
in m s-1.

| Feature group | Formula/interpretation | Units |
|---|---|---|
| Wind | `sqrt(U²+V²)`, direction unit components; divergence `dU/dx+dV/dy`; vorticity `dV/dx-dU/dy`; stretching `dU/dx-dV/dy`; shear `dV/dx+dU/dy` | m s-1, dimensionless, then s-1 |
| Thermodynamics | Magnus saturation vapor pressure, `ea=es*RH/100`, VPD=`es-ea`, inverse-Magnus dewpoint | hPa, hPa, hPa, K |
| GFS gradients | `dT/dx`, `dT/dy` using geographic coordinate spacing | K m-1 |
| Scalar advection | `-(U*dq/dx+V*dq/dy)` for temperature and RH | K s-1 and % s-1 |
| Temporal | Differences at `t-(t-1)` and `t-(t-2)` for four input variables; missing-hour flags | field unit per 1 or 2 h; flags dimensionless |
| Orographic interaction | GFS U/V bilinearly interpolated onto WRF; signed ascent proxy, normal and tangent wind components, positive windward exposure, and alignment cosine | m s-1 (the signed ascent also scales with slope); dimensionless cosine |

The east/north spacings use a regional tangent-plane approximation, including
the cosine-of-latitude correction for eastward distance. Coordinate vectors may
be descending, and derivatives use coordinate-aware one-sided edge stencils.
This regional approximation is reasonable only over the current limited
domain. The vapor-pressure equations assume Kelvin and percent RH and are
approximations; no pressure-derived features are introduced. Interpolation does
not create fine-scale weather information. The orographic ascent projection is
not vertical wind or rainfall.

Dynamic features are calculated on the native GFS grid. Orographic interaction
uses WRF-resolution topography and interpolated wind only; this module does not
differentiate interpolated weather fields at WRF scale. Temporal tendencies use
the existing causal three-time window and never look forward. Missing lags are
flagged while preserving the repository's existing nearest-hour window policy.

## Screening protocol

The P00-P08 fixed screen is run with 40 epochs, seed 0, width 64, batch size 32,
the existing geometry set, and F1/F2. P00 is the unchanged CNNTerrain control.
The candidate groups are none, wind, thermodynamic, gradients/advection,
temporal, wind+thermodynamic, wind+gradients, thermodynamic+gradients, and full.
F3 is not used for feature selection. The observed screen did not show a
reproducible F1/F2 improvement over P00, so a second HPO pass was not launched.
The separate WRF-orographic decoder path passed a one-epoch integration smoke
run but was not part of the P00-P08 ranking. No weather prediction uplift is
claimed.

Run all P00-P08 configurations on the local official data:

```powershell
.\.venv\Scripts\python.exe -m train.run_physics_screen
```

Metrics and validation predictions stay in ignored `train/outputs/`. The
training script accepts explicit subsets of groups/folds for a shorter run; it
does not alter SQLite studies or existing prediction bundles.

## Kaggle notebook

Regenerate the offline standalone notebook:

```powershell
.\.venv\Scripts\python.exe train\notebooks\generate_physics_guided_cnn_kaggle.py
```

The notebook's configuration cell exposes epochs, seed, device, terrain set,
and `dynamic_features`. It embeds code and discovers the provided dataset
locally, with no network access or dependency installation. Since the screen
did not establish a better dynamic set, the published default remains the
`none` control; changing it is an explicit new experiment. Submission IDs and
variable ordering are checked against the provided sample submission. Model
weights are not bundled.

Tests use analytic synthetic winds, planes, thermodynamics, advection, temporal
gaps, interpolation, train-only normalization, network forward/backward,
checkpoint serialization, and exact no-dynamic forward parity. Dataset
artifacts and raw prediction products are local/private.
