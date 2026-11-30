# CNN + Terrain Feature Engineering experiment

This experiment adds `cnn_terrain` beside Fabricio's unchanged `cnn` model. The CNN encoder, three hourly windows, UTC hour channels, georeferenced `grid_sample`, weather normalization and hourly climatology are preserved. The decoder receives a selected static terrain tensor and the original eight learned static maps.

## Local run

From the repository root, use the repository environment and all four competition files under `data/`:

```powershell
.\.venv\Scripts\python.exe -m pytest train\tests feature_engineering\tests -q
.\.venv\Scripts\python.exe -m train.run_terrain_experiment --mode smoke --terrain-set terrain_morphology
```

The short command above is a technical smoke check only; metrics go to ignored `train/outputs/cnn_terrain/` and do not alter Fabricio's run history. The prescribed first comparison is `.\.venv\Scripts\python.exe -m train.run_terrain_experiment --mode compare --terrain-set terrain_morphology`, which runs the original `cnn` and `cnn_terrain` on F4 with width 64, 25 epochs, batch size 32, learning rate 0.002, weight decay 0.0001, validation fraction 0.15 and seed 0. F4 is diagnostic and overlaps F3; compare it only within that protocol. Run F1/F2/F3 separately for the primary temporal comparison. The original CNN computes weather normalization and climatology before its internal chronological 15% split; the terrain model deliberately retains the same historical behavior.

To generate a full local submission without editing experiment history, open the notebook in Jupyter launched from the repository root and use its default configuration. It trains with all of `train.npz`, then writes the CSV and private run records into ignored `train/outputs/cnn_terrain/`.

Generated outputs, metrics, submissions and checkpoints are private and ignored by Git.

## Kaggle notebook

Import [`cnn_terrain_kaggle.ipynb`](cnn_terrain_kaggle.ipynb) into a Kaggle notebook. Attach the competition dataset containing `train.npz`, `test.npz`, `static.npz` and `sample_submission.csv`, then use **Run All**. No repository clone, network access, token, credential, local path or pretrained weight is needed. The notebook finds a single input directory containing all four files and writes its submission and run records under `/kaggle/working/`.

The checked-in notebook defaults to `terrain_morphology`, seed 0, width 64, batch size 32, learning rate 0.002, weight decay 0.0001, 25 validation epochs, 21 final epochs, `RUN_VALIDATION=False` and `QUICK=False`. By default it fits from scratch on all official training data and writes a complete `submission.csv`; no test labels are read. `RUN_VALIDATION=True` runs a paired CNN/CNNTerrain F4 diagnostic. `QUICK=True` runs only two final epochs and is never a competitive result.

To sync the notebook's embedded Python source after a code change:

```powershell
..\.venv\Scripts\python.exe train\notebooks\generate_cnn_terrain_kaggle.py
```

The generator reads the repository's actual modules as UTF-8 and rebuilds the notebook's bundled source cell, preventing hand-maintained duplicate implementations.

## Advanced architectures

The standalone ResNet Terrain and Terrain-Aware Transformer notebooks are
generated from source after the local HPO search:

- [`resnet_terrain_kaggle.ipynb`](resnet_terrain_kaggle.ipynb)
- [`terrain_transformer_kaggle.ipynb`](terrain_transformer_kaggle.ipynb)
- Generator: [`generate_advanced_terrain_kaggle.py`](generate_advanced_terrain_kaggle.py)

They embed the required Python modules, use only the official competition
files attached as Kaggle input, do not clone the repository or access the
network, and write private artifacts under `/kaggle/working/`.

## Feature sets

| Set | Channels | Decoder input at width 64 |
| --- | ---: | ---: |
| `terrain_basic` | 1 | 73 |
| `terrain_geometry` | 7 | 79 |
| `terrain_morphology` | 16 | 88 |
| `terrain_full` | 32 | 104 |
| `terrain_full_landforms` | 41 | 113 |
| `terrain_morphology_experimental` | 30 | 102 |
| `terrain_full_experimental` | 55 | 127 |

The `elevation` channel always uses the original CNN's DEM z-score. Other terrain channels use their feature engineering normalization. The selected set has unique names; the DEM is included only once. Static channels are registered buffers, while the eight learned maps use `expand` and are not copied per sample.

## Results and limits

No Kaggle score is known until a generated file is submitted on Kaggle. Local training/validation results must be written to ignored `train/outputs/` or `train/history/cnn_terrain/`; they are not included in this documentation or Git. This integration does not claim meteorological improvement. Landform classes are heuristic, terrain coordinates use the existing approximate spherical/rectilinear conventions, and boundary/Hessian channels are exploratory. F4 overlaps F3. The internal 15% split inherits the reference CNN's statistics-before-split methodology. Model comparisons should use identical folds, seeds, windows, training budgets and reported metrics.
