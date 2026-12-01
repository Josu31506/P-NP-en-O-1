# `train/` · pipeline de experimentos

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

# Diagnóstico reciente separado (F4: 16–30 de junio)
python -m train.run_train --model cnn --folds F4 --note f4-reciente

# CNN con features derivadas del relieve (pendiente, orientación, curvatura, ...)
python -m train.run_train --model cnn_terrain --save-preds --note "relieve"

# Cambiar hiperparámetros sin tocar código
python -m train.run_train --model cnn --set epochs=15 --set width=32 --note "más ancho"

# VAE independiente por variable (4 entrenamientos por fold; ~4x el tiempo de vae)
python -m train.run_train --model vae_per_var --save-preds --note "vae una por variable"

# Prueba rápida de un solo fold
python -m train.run_train --model cnn --set epochs=1 --set width=16 --folds F1 --note smoke

# Modelo trivial para comprobar que el pipeline da score ~0
python -m train.run_train --model climatology --note sanity

# LightGBM por variable: aprende la corrección espacial/temporal sobre GFS interpolado
python -m train.run_train --model lightgbm --note "lightgbm-residual"

# ConvLSTM: procesa t-2, t-1 y t como secuencia recurrente
python -m train.run_train --model convlstm --note "convlstm-temporal"

# Fourier Neural Operator condicionado por coordenadas y DEM
python -m train.run_train --model fno --note "fno-dem"

# Validar aparte en el bloque inmediatamente anterior al test
python -m train.run_train --model lightgbm --folds F4 --note "lightgbm-f4"

# Entrenar con todo el train y generar train/submission.csv
python -m train.run_test --model cnn

# Usar una corrida concreta como base
python -m train.run_test --model cnn --run 2026-11-29/14.08.05

# Probar sin pisar models/modelo.pt
python -m train.run_test --model cnn --out /tmp/submission.csv --no-publish

# Guardar las predicciones de cada fold junto a sus métricas
python -m train.run_train --model cnn --save-preds --note "diagnóstico"
```

Por defecto, una corrida **no guarda las predicciones**: conserva las métricas, configuración y logs. `--save-preds` es una opción explícita que agrega `F*/pred.npy` al directorio local de esa corrida para análisis externo; el pipeline no los consume para seleccionar un modelo. Esos arrays pueden ocupar mucho espacio y no se versionan en Git. Los comandos anteriores que incluyen `--save-preds` lo hacen de forma intencional para diagnóstico.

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
    "cnn_terrain": CNNTerrain,  # CNN + pendiente/orientación/curvatura/diferencia DEM
    "cnn_terrain_season": CNNTerrainSeason,  # + día del año y anomalía GFS horaria
    "cnn_terrain_doy": CNNTerrainDOY,  # solo + día del año
    "unet": UNetModel,    # U-Net con skips sobre la grilla WRF + DEM
    "vae": VAE,           # VAE condicional puro: latente por celda GFS + DEM
    "vae_cnn": VAECNN,    # experimento anterior: VAE sobre Y + CNN GFS->latente
    "vae_per_var": VAEPerVar,  # cuatro VAE independientes, una por variable
    "lightgbm": LightGBMDownscaler,  # GBDT por variable sobre residuo de GFS interpolado
    "convlstm": ConvLSTM,  # ConvLSTM sobre la secuencia t-2, t-1, t
    "fno": FNO,  # Fourier Neural Operator condicionado por DEM y coordenadas
    "mimodelo": MiModelo,
}
```

El runner no conoce las arquitecturas: solo pide `MODELS[nombre]`.

`lightgbm` usa un regresor por variable. Cada árbol recibe valores de las cuatro
variables GFS en las cuatro esquinas coarse que rodean cada celda WRF, sus
interpolaciones bilineales en los tres tiempos, tendencias temporales, relieve,
coordenadas y fase del año. Predice el residuo respecto a GFS interpolado. Para
limitar memoria, entrena con hasta 250 000 pares hora-celda muestreados; se puede
ajustar con `--set max_samples=...`. Requiere `lightgbm` (incluido en
`requirements.txt`).

`convlstm` procesa los tres pasos horarios en orden mediante una celda recurrente
con convoluciones; reutiliza la normalización, selección de épocas y decoder
espacial condicionado por DEM de la CNN. `fno` aplica bloques espectrales en la
grilla GFS e incluye hora, coordenadas y DEM antes del operador, además de
condicionar el decoder WRF con relieve y coordenadas. Ambos usan el mismo
entrenamiento y métrica del runner.

El progreso de entrenamiento usa líneas con campos consistentes: modelo,
variable, etapa, iteración, pérdida, score de validación y tiempo transcurrido.
Los campos que no aplican a un modelo o etapa se omiten.

## Folds

Ventana expansiva, siempre hacia adelante:

| Fold | Entrena | Valida |
|---|---|---|
| F1 | feb–mar | abril |
| F2 | feb–abr | mayo |
| F3 | feb–may | junio |
| F4 | feb–16 jun | 16–30 jun (solo diagnóstico) |

`F4` no corre por defecto: se pide con `--folds F4` para medir el bloque más reciente como diagnóstico separado. Si se incluye junto con F1/F2/F3, **no entra en el score agregado ni en `best_run`**: se conserva aparte (solapa con F3). Su RMSE de climatología en horas 3h también se registra para explicar el denominador del skill score.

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

- `score`: la métrica oficial, `1 - mean(RMSE_v / RMSE_clim_v)`, en las 24 horas.
- `score_3h`: la misma, solo con horas 00, 03, …, 21 UTC (como evalúa Kaggle). **Manda**: ordena `best_run`.
- En `summary.json` y `runs.csv`, el agregado de F1/F2/F3 combina errores cuadrados y calcula RMSE una vez sobre todas las observaciones OOF. No promedia skill scores normalizados por mes. Además, cada fold selecciona actualizaciones en su validación interna y luego reentrena con todo el train disponible del fold antes de puntuar. El protocolo se identifica como `pooled_refit_oof_rmse_v1`; filas viejas quedan fuera de `best_run`.
- `ratio_v`: RMSE del modelo / RMSE de la climatología. Menor es mejor; 1.0 = climatología.
- `rmse_clim_3h`: RMSE del baseline climatológico en las horas 3h; junto a `rmse_3h` y `ratio_3h` permite separar el error del modelo del efecto del denominador.
- `bias_v`: sesgo medio (`pred - true`). Útil para `T` y `RH`.
- `alpha_scores`: `score` de `clim + α·(pred − clim)` para `α ∈ {0, 0.5, 0.75, 0.9, 1, 1.1, 1.25}`. Es reporte obligatorio de finalistas; `α=1` es el modelo sin contracción. Nunca reemplaza al score principal.

## Cómo se elige el mejor run

`best_run` solo acepta corridas con **exactamente F1, F2 y F3** y ordena por `score_3h_mean`, no por `score`. Si el primero no supera al segundo en más de `0.003` **y** en más de `2·SEM` (SEM de la diferencia por fold), la elección se declara ambigua y `run_test` pide `--run` explícito. En caso de diferencia clara, el desempate es:

1. mayor `score_F3` (junio, el mes más parecido al test)
2. menor `score_std` (más estable entre folds)
3. menor promedio de `ratio_U` y `ratio_V`
4. menor sesgo absoluto medio de `T` y `RH`
5. menor `duration_s` (modelo más rápido)

Las filas antiguas de `runs.csv` no tienen `score_3h_F*`; el SEM se estima con `score_F*` y, si no hay ventaja medible, hay que pasar `--run`. El encabezado se migra automáticamente al append siguiente.

## Notas

- La climatología del **fold** se calcula solo con su train. El modelo nunca ve `Y_eval`.
- La climatología de la **validación interna** (último 15 % del train del fold) se calcula solo con `tr_pos`. Antes incluía `Y_val` y contagiaba la elección de época (fuga corregida 2026-11-30).
- Cada `metrics.json` guarda `best_updates = best_epoch × pasos_por_epoca`. `run_test` transfiere **actualizaciones**, no épocas: `epochs = round(best_updates / pasos_con_todo_el_train)`. Así el modelo final recibió el mismo número de pasos del optimizador que el punto validado.
- `vae_per_var` guarda actualizaciones **por variable** y `run_test` entrena cada VAE con su propia épocas (`epochs_per_var`), en vez de aplicar una mediana global.
- `--set epochs=...` sigue teniendo prioridad sobre el presupuesto calculado.
- `run_test` imprime y guarda en `weights.json` el reporte de finalistas: contracción hacia climatología por fold y F4 separado.
