# Historial de corridas

Este directorio lo llena `train/run_train.py` y `train/run_test.py`.

```text
history/
├── runs.csv                 # una fila por corrida, append-only
├── cnn/
│   ├── weights.pt           # pesos del último run_test (gitignored)
│   ├── weights.json         # de qué corrida salieron
│   ├── public_scores.csv    # un registro por envío a Kaggle
│   └── 2026-11-29/
│       └── 14.08.05/
│           ├── train.log
│           ├── config.json
│           ├── summary.json
│           ├── F1/metrics.json
│           ├── F2/metrics.json
│           └── F3/metrics.json
```

- `runs.csv`, los JSON y `public_scores.csv` se versionan.
- `weights.pt` está en el `.gitignore`.
- El `train.log` se puede seguir en vivo con `tail -f` mientras entrena.
