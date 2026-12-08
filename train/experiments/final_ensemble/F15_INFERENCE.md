# F15 frozen inference runtime

This inference module loads the frozen F15 recipe: six base model families × three seeds and ten variable/lag specialists × three seeds (48 checkpoints total). It calls the existing model implementations for feature engineering, saved normalization/climatology, spatial projection, and ensemble weighting. It does not open `train.npz`, read `Y`, fit statistics, tune weights, or train.

Input contract: `X (N,17,13,4)`, `[RH,T,U,V]`, hourly UTC validity times, and official `static.npz`. Output: `(N,70,35,4)` in the same channel order. Historical lag behavior is preserved: each unavailable lag is filled with the current GFS sample. Supply the current sample and up to 23 prior hourly samples; `context.filled_lag_count_by_model` reports fills. Across a product request, the output series may include both this context and the forecast horizon. Do not label all output timestamps as future forecast hours.

## Environment

Tested with CPython `3.12.10`, NumPy `2.5.5`, pandas `3.1.1`, and PyTorch `2.14.1+cu130` on Windows 11 with an NVIDIA RTX 5060 Laptop GPU. The lockfile pins the inference dependencies and transitive versions. The CUDA wheel comes from the official PyTorch CUDA 13.0 index. Linux x86_64 and Windows x86_64 wheels are listed for CPython 3.12.

From the repository root:

```powershell
uv sync --project train/experiments/final_ensemble --locked --all-groups
uv run --project train/experiments/final_ensemble python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run --project train/experiments/final_ensemble python -m pytest -q train/experiments/final_ensemble/test_f15_inference.py train/tests/test_safe_checkpoint_io.py
```

The product validated exact same-device parity on CUDA. Automatic device selection now fails clearly when CUDA is unavailable. CPU remains an explicit diagnostic option (`device="cpu"`); it is not covered by the accepted parity tolerance. Python code and model weights must both be authorized for use; this repository currently has no root `LICENSE`/`COPYING` file, so confirm redistribution rights before publishing this runtime or its derivatives.

## Build the private safe bundle

The original `.pt` files are trusted local checkpoints containing NumPy arrays. Convert them without overwriting their sources:

```powershell
uv run --project train/experiments/final_ensemble --locked python -m train.experiments.final_ensemble.prepare_safe_bundle
```

By default, 48 safe copies and a private manifest are written under `train/outputs/phase_10/safe_bundle/`, which is ignored by Git. The manifest records source and converted SHA-256 values; conversion supports 312 stored NumPy arrays used by configuration/normalization. Safe copies load through `torch.load(weights_only=True)`. Do not commit or upload either checkpoint set or the generated bundle without separate permission.

## Run inference

```powershell
uv run --project train/experiments/final_ensemble --locked python -m train.experiments.final_ensemble.f15_inference `
  --input <gfs-input.npz> --static data/static.npz `
  --output <private-output-dir> --device cuda
```

The CLI reads only the input GFS `X` and `times`, plus the static arrays. It does not access WRF targets or full train/test archives. Use an empty, private output directory. Prediction arrays and manifests are not versioned.

Programmatic entry point:

```python
from train.experiments.final_ensemble.f15_inference import F15Inference, load_static_npz

runner = F15Inference(
    device="cuda",
    base_dir="train/outputs/phase_10/safe_bundle/models/base",
    expert_dir="train/outputs/phase_10/safe_bundle/models/experts",
)
static = load_static_npz("data/static.npz")
result = runner.predict(X, times, static, variables=("RH", "T", "U", "V"))
```

The loader prefers `seedN.safe.pt`. Original `.pt` files remain supported only as trusted local legacy files and use their historical loader; never load untrusted pickle checkpoints.

## Submission identity

Local evidence links the reconstructed CSV hash to these checkpoint hashes and recipe; it does not prove that CSV was uploaded. The local score log records `0.49318` for the filename `submission_baseweighted_f12.csv`, which is not available here for byte comparison. A repository metadata field `kaggle_ref=59417394` does not establish a Kaggle submission ID or an exact file association. The original submitted CSV was not present in the inspected worktrees. Therefore neither the historical score nor any other Kaggle score is attributed to this reconstructed model. Obtain team confirmation and a Kaggle-side artifact/record match before designating F15 definitive.

The architecture, checkpoint values, weights, and training methodology are unchanged by this runtime contribution.

The generated product manifest distinguishes `trainingRevision` (the frozen experiment source, `a39cea9ffee1cf3fa80b2fec204986aea01fbb63`) from `runtimeRevision` (the checked-out runner revision that generated the bundle). This prevents the integration commit from being mislabeled as the revision that trained the existing checkpoints.
