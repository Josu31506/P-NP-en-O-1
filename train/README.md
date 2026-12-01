# `train/` · pipeline de experimentos

La CNN guiada por características físicas está descrita en
[PHYSICS_GUIDED_CNN.md](PHYSICS_GUIDED_CNN.md).

El ensemble meteorológico está descrito en la rama hermana
`experiment/terrain-ensemble`; esta rama experimental es independiente y parte
del mismo estado base.

```text
train/
├── run_train.py          # entrena en F1/F2/F3 y guarda el historial
├── run_test.py           # entrena con todo el train y genera submission.csv
├── models/               # arquitecturas intercambiables
├── utils/
│   ├── data.py           # .npz, folds, ventanas, climatología
│   ├── metrics.py        # score, RMSE, ratios, sesgo
│   └── common.py         # configuración, JSON, git, runs.csv
├── history/
└── submission.csv
```

Este directorio separa tres cosas:

1. **Datos y métricas** (`utils/`): carga los `.npz`, arma las ventanas `t-2, t-1, t` y mide el score.
2. **Modelos** (`models/`): cada arquitectura es una clase intercambiable con el mismo contrato.
3. **Corridas** (`run_train.py`) y **submission final** (`run_test.py`).

## Comandos

```bash
# Evaluar un modelo en los 3 folds (F1, F2, F3)
python -m train.run_train --model cnn

# Cambiar hiperparámetros sin tocar código
python -m train.run_train --model cnn --set epochs=15 --set width=32 --note "más ancho"

# Prueba rápida de un solo fold
python -m train.run_train --model cnn --set epochs=1 --set width=16 --folds F1 --note smoke

# Modelo trivial para comprobar que el pipeline da score ~0
python -m train.run_train --model climatology --note sanity

# Entrenar con todo el train y generar train/submission.csv
python -m train.run_test --model cnn

# Usar una corrida concreta como base
python -m train.run_test --model cnn --run 2026-11-29/14.08.05

# Probar sin pisar models/modelo.pt
python -m train.run_test --model cnn --out /tmp/submission.csv --no-publish
```

## Contrato de un modelo

`train/models/base.py` define la interfaz. Un modelo nuevo solo necesita:

```python
class MiModelo(Model):
    def fit(self, split): ...       # usa split.X_train / split.Y_train
    def predict(self, split): ...   # devuelve (n, 70, 35, 4) en unidades físicas
    def save(self, path): ...
    @classmethod
    def load(cls, path): ...
```

Y registrarse en `train/models/__init__.py`:

```python
MODELS = {
    "climatology": Climatology,
    "cnn": CNN,
    "unet": UNetModel,    # U-Net con skips sobre la grilla WRF + DEM
    "vae": VAE,           # VAE condicional puro: latente por celda GFS + DEM
    "vae_cnn": VAECNN,    # experimento anterior: VAE sobre Y + CNN GFS->latente
    "mimodelo": MiModelo,
}
```

El runner no conoce las arquitecturas: solo pide `MODELS[nombre]`.

## Folds

Ventana expansiva, siempre hacia adelante:

| Fold | Entrena | Valida |
|---|---|---|
| F1 | feb–mar | abril |
| F2 | feb–abr | mayo |
| F3 | feb–may | junio |
| F4 | feb–16 jun | 16–30 jun (solo diagnóstico) |

`F4` no corre por defecto: se pide con `--folds F1,F2,F3,F4`. Si se corre, sí entra en `score_mean` y en la mediana de épocas, así que esa corrida **no** es comparable con las de 3 folds: úsala solo como diagnóstico.

El test oficial (`2024-07-02` a `2024-08-04`) **no se toca**. No tiene `Y`, así que no se puede calcular score local: solo se registra el score público de Kaggle.

## Historial

```text
train/history/
├── runs.csv                    # una fila por corrida (append-only)
├── cnn/
│   ├── weights.pt              # pesos del último run_test (gitignored)
│   ├── weights.json            # de qué corrida salieron
│   ├── public_scores.csv       # un registro por envío a Kaggle
│   └── 2026-11-29/
│       └── 14.08.05/
│           ├── train.log       # epoch por epoch
│           ├── config.json
│           ├── summary.json
│           ├── F1/metrics.json
│           ├── F2/metrics.json
│           └── F3/metrics.json
```

`runs.csv` y los JSON se versionan. `weights.pt` y `train/submission.csv` no.

## Métricas

- `score`: la métrica oficial, `1 - mean(RMSE_v / RMSE_clim_v)`. **Manda**: decide el mejor run.
- `score_3h`: la misma, solo con horas 00, 03, …, 21 UTC (como evalúa Kaggle). Se usa como desempate.
- `ratio_v`: RMSE del modelo / RMSE de la climatología. Menor es mejor; 1.0 = climatología.
- `bias_v`: sesgo medio (`pred - true`). Útil para `T` y `RH`.

## Cómo se elige el mejor run

`run_test` filtra `runs.csv` por modelo (solo corridas con los 3 folds) y toma el mayor `score_mean`. Si dos corridas difieren en menos de `0.01`, desempata en este orden:

1. mayor `score_3h_mean`
2. mayor `score_F3` (junio, el mes más parecido al test)
3. menor `score_std` (más estable entre folds)
4. menor promedio de `ratio_U` y `ratio_V`
5. menor sesgo absoluto medio de `T` y `RH`
6. menor `duration_s` (modelo más rápido)

## Notas

- La climatología de cada fold se calcula **solo con su train**. El modelo nunca ve `Y_eval`.
- La CNN usa una validación interna (último 15 % del train del fold) para elegir la mejor época. El fold de evaluación queda intacto.
- En `run_test` se entrena con todo el train, usando como `epochs` la mediana de las mejores épocas de los folds.
