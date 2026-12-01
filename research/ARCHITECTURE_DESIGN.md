# Phase 5.1 design: directional terrain and learning strategy

## Current model and local evidence

The current deterministic `CNNTerrain` predicts RH, T, U and V anomalies from
three consecutive GFS snapshots (four meteorological channels per snapshot),
time-of-day encoding, and the existing static terrain features. `PhysicsGuidedCNN`
preserves the original path for `dynamic_features="none"`; other modes add
fold-train-normalized coarse-grid dynamic channels before the CNN encoder.
P09 adds five 70�35 WRF-grid channels computed from bilinearly interpolated
GFS wind and physical DEM gradients. These are interaction proxies, not
observed vertical velocity or resolved flow. P10 combines those channels with
the full 25-channel dynamic feature set.

The P09/P10 screen used `terrain_geometry`, width 64, 40 epochs, batch 32,
learning rate 0.002, weight decay 0.0001, seed 0 and no internal validation,
with F1/F2 evaluated under the same chronological split as P00�P08. P09's
aggregate improvement over P00 was small and was not reflected consistently in
U/V; P10 degraded both folds. Therefore neither is selected for HPO or F3.
This is evidence against expanding the current pointwise wind/terrain products
alone; it is not evidence that directional upstream terrain is useless.

## Directional DEM descriptors to test

Use only the official DEM, official grid coordinates and forecast-time GFS
u/v. Interpolate u/v from GFS to the WRF grid with the existing coordinate
logic; do not use target WRF winds. All descriptors are diagnostics/features,
not physical simulations.

1. **Upstream slope and exposure by scale.** Convert the local wind direction
   to an upstream unit vector `d = -[u,v]/max(speed, eps)`. For a small set of
   fixed radii, sample DEM along the upstream ray and calculate the maximum
   positive terrain rise per horizontal distance relative to the target cell.
   Include a separate count/coverage channel for valid samples.
2. **Upwind obstacle/barrier.** For sampled upstream cells `k`, compute
   `max_k((z_k-z_0)/distance_k)` and a nonnegative maximum height-over-target
   indicator. Keep the signed slope and positive barrier distinct. A single
   maximum is sensitive to one DEM cell, so also test a robust upper quantile
   or log-sum-exp only as a separate ablation.
3. **Multiscale exposure/protection.** Compute directional statistics over
   nested 3-, 6-, 12- and 24-km ranges, or distance-decayed aggregates
   `sum(w_k * dz_k) / sum(w_k)`. Label these as grid-scale terrain context,
   not sheltering measured from a flow solver.
4. **Directional relative elevation.** At each radius, contrast the target DEM
   with upstream and crosswind sectors. A sector TPI is `z_0 - mean(z_sector)`;
   sector availability must be included near borders. Do not pad by inventing
   elevations beyond the domain.
5. **TPI � wind direction.** Interact existing multiscale TPI with the unit
   wind vector or its sine/cosine. Keep raw TPI and direction channels too, so
   the model can choose not to use the interaction.
6. **Valley-channeling proxy.** Derive the local valley axis from the DEM
   Hessian/eigenvectors or a neighborhood structure tensor, then project the
   wind onto the axis. A valley-depth/curvature weight can gate the alignment.
   This is only a geometric alignment proxy; it does not observe channelized
   boundary-layer flow.

### Efficient implementation

For the 70�35 grid, precompute DEM geometry and coordinates once. For each
forecast wind direction, use vectorized integer grid offsets on 3-km cells or
bilinear DEM sampling. Compute rays on an eight- or sixteen-direction table,
then linearly interpolate the two neighboring direction bins. Reuse DEM
samples and distance arrays across timesteps; only wind direction changes.
Avoid Python loops over every cell and timestep if an offset-stack can express
the operation. Use float32 outputs and retain float64 only for calculations
whose numerical stability requires it.

### Boundaries and physical limits

- The target grid is 70�35 at about 3-km spacing: even the largest feasible
  directional radius covers only a limited regional context. A coarse DEM
  cannot resolve buildings, forest structure, narrow ridges, gap jets, or
  microscale roughness.
- Wind direction is interpolated from much coarser GFS cells. It is a
  forecast-conditioned direction estimate, not a local observation; at low
  speed direction is ill-conditioned. Add a calm/low-speed mask or confidence
  channel and test thresholds using training data only.
- At domain edges, rays are truncated. Normalize aggregates by valid-sample
  weights and provide coverage; never wrap, reflect, replicate or extrapolate
  DEM elevations.
- Directional terrain descriptors proxy geometric exposure and alignment.
  They do not directly observe pressure gradients, stability, turbulent mixing,
  surface roughness, thermal slope flows, blocking, or actual vertical motion.
- Since the WRF target itself is a model output, successful prediction would
  establish emulation of this target and score, not independent geographical
  validation.

## Controlled learning strategy matrix

Implement only one conceptual change per experiment. Freeze the chronological
F1/F2 folds, seed set, training budget, terrain input set and official score.
Use F3 only after a change is repeatably competitive on both development folds.

| ID | Strategy | Controlled contrast | Evidence / decision gate |
|---|---|---|---|
| L00 | Current climatological-anomaly CNN | Existing `CNNTerrain` recipe | Reference; preserve as the matched baseline. |
| L01 | Non-neural GFS bilinear | Interpolate the forecast-valid-time GFS channels to WRF grid | Measured locally; do not assume it is a strong baseline. |
| L02 | Train-only calibrated GFS | Fit per-channel affine correction on fold training timestamps only | Measured locally; a negative result can indicate target/lead-time mismatch or stronger time-of-day structure. |
| L03 | Residual to interpolated GFS | Model predicts `WRF - GFS_interp`, add residual to GFS at inference | Only proceed if targets and input are in the same units, valid times and support. Keep calibration fixed from train only. |
| L04 | Residual to calibrated GFS | Same model as L03, with L02 calibration fixed from fold train | Compare against L03 and L00 with no architecture changes. |
| L05 | Independent terrain encoder | Separate static terrain encoder, fuse at decoder/multiple scales | Inspired by AIRE-ANDINO and terrain fusion papers; test against late concatenation with identical parameter budget. |
| L06 | Multibranch wind/terrain fusion | Separate dynamic weather and static/directional terrain branches with gated or attention fusion | Wind-Topo/TCWDM/TerraWind motivate the mechanism. Start with a small gate/dilation, not a full reproduction. |
| L07 | RH/T and U/V specialist heads | Shared encoder with separate thermodynamic and vector-wind heads, then fully separate model only if warranted | Dupuy et al. found output/loss tradeoffs; compare channelwise errors and the official four-variable mean. |
| L08 | Vector wind normalization | Normalize U/V together by fold-training wind-speed scale; invert before scoring | Direction-informed published methods support this; calculate all scales on train only, preserve calm cases. |
| L09 | Directional auxiliary loss | Add `1-cos(theta_pred-theta_true)` or vector cosine penalty to wind loss | Report speed, component RMSE and direction metrics. Mask/weight near-calm samples to avoid undefined direction. Tune one scalar on F1/F2 only. |
| L10 | Directional DEM features | Add directional ray descriptors to L00 after deterministic implementation tests | Require analytic plane/ridge/valley and boundary tests before training. Compare P09 as the local-interaction control. |

### Recommended order

1. Keep L00 and non-neural L01/L02 side-by-side; fix any time/units mismatch
   before interpreting a weak GFS reference.
2. L03, then L04, because they isolate the meaning of predicting corrections
   relative to the forecast input. Reject them if their fixed reference is
   systematically worse and the score is not improved over L00.
3. L07 and L08 as separate changes; both can be evaluated without a new spatial
   encoder. Add L09 only after vector metrics and a calm-wind mask are defined.
4. L05 as the first architectural comparison. Then a small L06 fusion gate if
   the terrain branch contributes across both folds.
5. Implement L10 only after its geometry and edge behavior are tested. A
   directional descriptor is a feature hypothesis, not a new physical model.

All normalization, calibration, thresholds and early stopping must be fitted
using the fold's training indices. Report P00-equivalent epochs, parameter
count, training time and peak VRAM. No external datasets or pretrained weights
are needed for these comparisons.
