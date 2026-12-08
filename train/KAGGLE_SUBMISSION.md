# F15 Kaggle submission notebook

`train/submission_notebook.ipynb` rebuilds the F15 ensemble from the official
competition training arrays and writes a submission. Its default
`TRAIN_MODE=True` trains 18 base checkpoints (six families × three seeds) and
30 variable/lag specialists (ten configurations × three seeds), then validates
the 48-member safe bundle before inference.

## Run on Kaggle

1. Download or import `train/submission_notebook.ipynb` from this repository.
2. Attach the official competition dataset containing `train.npz`, `test.npz`,
   `static.npz`, and `sample_submission.csv` as a Kaggle Input. The notebook
   fails closed if it cannot identify exactly one complete input directory.
3. Enable Internet so Kaggle can clone this public repository and install any
   missing small dependencies. Select a GPU accelerator for a practical run.
4. Run all cells. Training reads `train.npz` labels only through the existing
   F15 training runners. `test.npz` is used only for inference; no alternative
   data source or training dataset is downloaded.
5. Save a Kaggle notebook version after completion. Download
   `/kaggle/working/f15_submission_artifacts/submission_f15.csv`, its JSON
   manifest, and `f15_submission_bundle.zip`. The ZIP contains the CSV, manifest,
   and the 48 safe checkpoints produced in that run; it never contains dataset
   arrays, raw training logs, or Kaggle credentials.

`train/requirements-f15-kaggle.txt` lists dependencies beyond PyTorch. Kaggle's
CUDA PyTorch distribution is detected and retained rather than replaced. The
notebook records actual dependency versions and checkpoint/CSV SHA-256 values.

Set `TRAIN_MODE=False` only when you have attached an authorized complete F15
safe bundle as a Kaggle Input and set `F15_SAFE_BUNDLE_DIR` in the bootstrap
cell. This inference-only option does not train or access `train.npz` labels.

The full 48-network training was not run locally as part of publishing this
notebook. CUDA kernels and library builds may prevent bitwise-identical weights
across Kaggle sessions; the saved bundle is the exact set of checkpoints used
by that run's CSV. The notebook does not submit to Kaggle automatically.
