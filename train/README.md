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

# Dos especialistas CNN: RH/T y U/V (el viento se predice conjuntamente)
python -m train.run_train --model cnn_specialists --note "especialistas-termo-viento"

# Ensamble de especialistas por ventanas expansivas ponderadas (F1/F2/F3/CURRENT)
python -m train.run_train --model cnn_specialists_fold_ensemble --folds F1,F2,F3 --note "fold-weighted"

# Variante enfocada en V: misma rama U/V, pérdida V ponderada y selección por score V
python -m train.run_train --model cnn_specialists_v_focus --set v_loss_weight=2 --folds F1,F2,F3,F4 --note "uv-vfocus-w2"

# Diagnóstico cercano al test para el baseline CNN U/V actual
python -m train.run_train --model cnn_specialists --folds F4 --note "uv-baseline-f4"

# Ajustar exclusivamente V; las otras variables quedan en climatología
python -m train.run_train --model cnn_single_var --set target_var=V --note "cnn-solo-v"

# V como anomalía: GFS por climatología horaria, tres lags y dirección del viento
python -m train.run_train --model v_anomaly_cnn --note "v-anomalia-temporal"

# Fourier Neural Operator condicionado por coordenadas y DEM
python -m train.run_train --model fno --note "fno-dem"

# Validar aparte en el bloque inmediatamente anterior al test
python -m train.run_train --model lightgbm --folds F4 --note "lightgbm-f4"

# Entrenar una vez con todo el train, guardar el modelo y generar el CSV
python -m train.run_test --model cnn

# Reutilizará el checkpoint si corrida, configuración, datos y código coinciden
python -m train.run_test --model cnn

# Ignorar el checkpoint local y volver a entrenar
python -m train.run_test --model cnn --force-retrain

# Generar la submission del ensamble ponderado sin publicar sus pesos
python -m train.run_test --model cnn_specialists_fold_ensemble --out /tmp/opencode/sub_cnn_spec_fold_weighted.csv --no-publish

# Enviar el CSV generado a Kaggle
kaggle competitions submit -c hackathon-ia-pucp-2026 -f /tmp/opencode/sub_cnn_spec_fold_weighted.csv -m "cnn specialists fold weighted"

# Usar una corrida concreta como base
python -m train.run_test --model cnn --run 2026-11-29/14.08.05

# Probar sin pisar models/modelo.pt
python -m train.run_test --model cnn --out /tmp/submission.csv --no-publish

# Guardar las predicciones de cada fold junto a sus métricas
python -m train.run_train --model cnn --save-preds --note "diagnóstico"

# Guardar el modelo refit de cada fold para inferencia o ensamblaje posterior
python -m train.run_train --model cnn_specialists --folds F1,F2,F3 --save-models --note "specialists-modelos"
```

Por defecto, `run_train` **no guarda predicciones ni checkpoints**: conserva las métricas, configuración y logs. `--save-preds` agrega `F*/pred.npy` al directorio local de la corrida para análisis externo; el pipeline no los consume para seleccionar un modelo. Esos arrays pueden ocupar mucho espacio y no se versionan en Git.

`--save-models` es otra opción explícita: guarda el modelo final, después de la selección interna y el refit del fold, como `F*/model.pt`, y registra la ruta en `metrics.json`. No se activa por defecto para evitar acumular checkpoints en todas las corridas.

`run_test` guarda el ajuste final con todo el train en `train/history/<modelo>/weights.pt`. En ejecuciones posteriores reutiliza ese checkpoint únicamente si coinciden corrida, configuración, presupuesto, datos de entrenamiento y código del pipeline; si falta o no coincide, vuelve a entrenar. `--force-retrain` fuerza un ajuste nuevo.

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
    "cnn_specialists": CNNSpecialists,  # CNN separadas para RH/T y U/V
    "cnn_specialists_fold_ensemble": CNNSpecialistsFoldEnsemble,  # specialists con ventanas expansivas ponderadas
    "cnn_single_var": CNNSingleVar,  # una salida; otros canales usan climatología
    "v_anomaly_cnn": VAnomalyCNN,  # anomalía GFS horaria + lags/dirección; aprende residuo WRF V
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

`v_anomaly_cnn` es un especialista para V. Ajusta una climatología horaria GFS
por celda coarse usando solo las horas de entrenamiento del fold, entrega a la
CNN las anomalías de RH/T/U/V en `t-2`, `t-1` y `t`, y agrega la dirección del
viento como componentes unitarias U/V. La salida aprende el residuo respecto a
la climatología horaria y espacial WRF de V; RH/T/U quedan en esa climatología.
Las horas de entrenamiento sin ambos lags se omiten, para que el modelo no
aprenda de ventanas completadas artificialmente por persistencia. En test, se
generan los cuatro canales del submission: V viene del modelo y RH/T/U quedan
en el baseline climatológico.

`convlstm` procesa los tres pasos horarios en orden mediante una celda recurrente
con convoluciones; reutiliza la normalización, selección de épocas y decoder
espacial condicionado por DEM de la CNN. `fno` aplica bloques espectrales en la
grilla GFS e incluye hora, coordenadas y DEM antes del operador, además de
condicionar el decoder WRF con relieve y coordenadas. Ambos usan el mismo
entrenamiento y métrica del runner.

`cnn_specialists` separa el tronco compartido de la CNN en dos expertos con la
misma arquitectura: uno aprende RH/T y el otro U/V. Cada salida conserva dos
canales para que las variables del grupo se aprendan conjuntamente. La
comparación con `cnn` evalúa si separar variables termodinámicas y dinámicas
reduce interferencia entre tareas; no impone todavía una restricción física
explícita sobre el viento.

`cnn_specialists_fold_ensemble` promedia especialistas entrenados con ventanas
expansivas F1 (hasta marzo), F2 (hasta abril), F3 (hasta mayo) y `CURRENT` (todo
el train disponible en ese fit). Los pesos por defecto F1/F2/F3/CURRENT son
0.10/0.15/0.25/0.50 y se normalizan entre miembros disponibles. Se pueden
ajustar con `--set fold_weights=F1=0.1,F2=0.15,F3=0.25,CURRENT=0.5`. En
validación externa, cada miembro usa solo datos anteriores a su ventana y
`CURRENT` usa únicamente el train del fold; al generar la submission, `CURRENT`
incluye todo el train, incluido junio.

`cnn_specialists_v_focus` conserva exactamente esos expertos y enfoca la rama
U/V en V: multiplica por `v_loss_weight` (por defecto 2) la pérdida normalizada
de V respecto a U y elige su época usando el score interno de V. La rama RH/T
mantiene la pérdida y selección estándar. El runner sigue guardando tanto el
score oficial como el score por variable; F4 continúa siendo diagnóstico.

`cnn_single_var` entrena una salida para `target_var` (`RH`, `T`, `U` o `V`;
por defecto `V`) y rellena los otros tres canales con climatología horaria del
train del fold. Esto permite medir el ratio de la variable objetivo sin
interferencia de las pérdidas de los demás canales. Para medir su aprendizaje,
usa `score_3h_by_variable[target_var]`; el `score_3h` agregado se conserva para
comparar el submission completo con la métrica oficial, e incluye los tres
canales que quedaron en climatología.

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
- `score_by_variable` y `score_3h_by_variable`: `1 - RMSE_var / RMSE_clim_var` para RH/T/U/V, tanto por fold como en el OOF agrupado. Para juzgar un especialista de V, mira `score_3h_by_variable.V`; el score oficial sigue promediando las cuatro variables.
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
