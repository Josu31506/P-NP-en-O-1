# E08 prediction reuse notebooks

These notebooks combine previously generated predictions. The extended ensemble notebook does not import model classes or train members.

## Generate notebooks

From the repository root, using the existing environment:

```powershell
.\.venv\Scripts\python.exe -m train.notebooks.generate_extended_ensemble_kaggle
.\.venv\Scripts\python.exe -m train.notebooks.generate_multiseed_ensemble_kaggle
.\.venv\Scripts\python.exe -m train.notebooks.generate_convgru_terrain_kaggle
```

## Reuse Kaggle outputs

For the highest precision, retain the NPZ prediction artifacts and their generated manifests. Download or attach these private files to the Kaggle input used by the E08 notebook:

- S06: `S06_combined_predictions.npz`, or `S06_architecture_seed_means.npz`, or all twelve `M{1..4}_seed{0..2}_predictions.npz` files plus `S06_run_manifest.json`.
- ST01: `convgru_seed{0,1,2}_predictions.npz`.
- S06 architecture means and individual predictions require the frozen private S06 per-variable weights JSON. Keep that file private. A combined S06 NPZ already contains the resulting ensemble predictions and needs no weight file.

In the E08 notebook's configuration cell set `S06_MODE` to `combined_npz`, `architecture_means`, or `individual_npz`; use `ST01_MODE="seed_npz"`. Set the corresponding paths and attach the private S06 weight JSON when needed. The frozen outer blend is 70% S06 + 30% ST01. `ALPHA` accepts one scalar or four values ordered RH,T,U,V; 0.30 is the previously evaluated scalar endpoint.

CSV is a fallback when the three ST01 seed NPZs or S06 NPZs are unavailable. Set both modes to `csv`, provide each CSV and its `.manifest.json` sidecar, and note that CSV source values already have three-decimal precision. Legacy CSVs without dataset and checksum sidecars are rejected.

The notebook checks the official four-file dataset identity, expected timestamps derived from the ordered official sample IDs, `(time,70,35,4)` dimensions, finiteness, RH/T/U/V order, prediction checksums, and exact final ID order. It writes `extended_ensemble_submission.csv` with exactly 646800 rows and a local provenance sidecar. Predictions, weights, model checkpoints, and generated submissions must remain in Kaggle's private working area.

The multiseed and ConvGRU notebooks print flushed model/seed progress, epoch duration, cumulative duration, device/CUDA identity and VRAM, plus saved prediction/checkpoint locations. These are logging-only changes; model architectures and training hyperparameters are unchanged.
