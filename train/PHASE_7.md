# Phase 7: recurrent HPO and specialized ensembles

This phase builds on the frozen E08-B reference (S06 plus ST01). Its previously confirmed public score is 0.47757; this is a historical Kaggle result, not a score produced by local validation or by this branch. F1 and F2 have already been exposed during model development, and F3 is reserved for post-selection diagnostics. None of these folds should be described as an untouched generalization set.

## ConvGRU search

`run_convgru_hpo.py` creates or resumes the private Optuna study `convgru_f1_f2_tpe_v1` in `train/outputs/phase_7/convgru_hpo.sqlite3`. The first trial is the existing ST01 control and reuses its cached F1/F2 predictions and recorded runtime metadata. Subsequent trials use TPE and the implemented search dimensions in the module. The study optimizes the official `score_3h` mean on F1/F2, records fold metrics, fit time, parameter count and peak CUDA allocation, and stores raw validation predictions under the ignored output directory. A repeated run resumes the same SQLite study; do not delete the database to restart it.

The ConvGRU supports one to three recurrent layers and dropout up to 0.25. The default one-layer module retains the original `cell.*` state-dict names and ST01 configuration. Availability masks leave all recurrent states unchanged for missing timestamps. This adds experimental configurations without changing the original default model contract.

Run or resume locally with:

```powershell
.\.venv\Scripts\python.exe -m train.run_convgru_hpo --trials 20 --timeout-seconds 3600
```

`--trials` is the target total number of trials, including the control and all trials already in SQLite. Optuna checks the timeout between trials, so a long trial can extend the wall time. If the target is not reached, the database and completed trial records remain available for a later resume. Kaggle is not used to select hyperparameters.

Finalist evaluation ranks only completed trials by F1/F2. It reuses cached seed-0 predictions and trains seeds 1 and 2 where time permits. F3 is evaluated only after this ranking and remains diagnostic. Seed-level predictions and their private provenance stay under `train/outputs/phase_7/`.

## Ensemble analyses

`analyze_phase_7_ensembles.py` reuses the existing three-seed M1–M4, ST01 and H03 prediction files. It verifies matching timestamps and truth before calculating:

- E09 scalar alpha grid from 0.00 to 0.60 in steps of 0.05, variable-specific alpha values with an explicit quadratic penalty centered on 0.30, and F1-to-F2/F2-to-F1 transfer.
- E10 incremental H03 mixtures for S06, E08-B and the F1/F2-selected E09 mixture, at H03 weights from 0.05 to 0.30. It also records per-variable residual correlation to describe complementarity.

F3 must not be used to choose alpha or H03 weight. E08-B's previously evaluated 0.30 alpha is retained as a reference; because 0.30 was the upper endpoint of the earlier grid, any endpoint optimum is not evidence that the unconstrained optimum is exactly 0.30.

The E11 comparison should report actual member counts and parameter metadata where archived. Do not infer deployed latency from an untrained model or treat synthetic timing as production inference. Report missing checkpoint sizes or timing as unavailable.

Run the local ensemble diagnostics with:

```powershell
.\.venv\Scripts\python.exe -m train.analyze_phase_7_ensembles
```

All quantitative outputs are private, ignored files in `train/outputs/phase_7/`. Do not commit datasets, raw predictions, checkpoints, SQLite databases, blend coefficients, detailed private metrics, or diagnostic maps.

## Kaggle handoff

Standalone notebooks must bundle only the sources they import, work offline with Kaggle's installed environment, validate the official dataset and submission ordering, and log progress with flushed output. They must load any experiment-specific private ensemble coefficients from user-supplied Kaggle input or a private local artifact. Do not embed validation predictions, private weights, or validation-derived coefficients into a public notebook. A notebook run has no Kaggle score until its submission has actually been evaluated by Kaggle.

## Limitations

- F1/F2, F3 and F4 have been used during the wider experiment history; validation scores are exploratory and do not establish independent generalization.
- The recurrent HPO budget can yield fewer trials than the target because configuration cost varies sharply with sequence length, width and layer count.
- Three-seed finalist evaluation is expensive and may be limited by the remaining compute budget.
- E09 transfers across only two exposed folds. Per-variable weights can overfit a small number of validation periods.
- H03 has fewer independent seeds than the principal S06/ST01 ensembles, so an incremental local gain requires cautious interpretation.
- Bootstrap intervals on F3 are diagnostic only and cannot undo prior exposure to that fold.
- No result here demonstrates improved meteorological skill on a genuinely untouched test period. No new Kaggle score is implied by local metrics.
