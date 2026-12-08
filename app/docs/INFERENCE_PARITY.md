# Paridad de inferencia F15

## Resultado actual

Se validó una comparación local de la misma entrada entre el runner F15 original y el adaptador de producto en CUDA: las salidas coincidieron exactamente. También se compararon las copias seguras y sus originales: 66 NPZ/198 arrays, sin diferencias numéricas; los 48 hashes de checkpoints coinciden con el manifiesto privado de conversión.

La prueba CPU/CUDA no satisface el criterio fijado antes de comparar (`atol=0.001`, `rtol=1e-5`): la diferencia absoluta máxima reportada fue 0.004508972 unidades físicas. Por ello, el flujo de producto validado usa CUDA. No se atribuye al CSV local el score histórico 0.49318.

El vínculo de estos pesos con la submission oficial sigue sin verificarse: el CSV original/submission no está disponible para esa comprobación, y el registro privado indica identidad histórica no verificada. La paridad computacional entre dos implementaciones no acredita una submission, calidad meteorológica ni superioridad sobre GFS. El estado del modelo se mantiene provisional.

## Evidencia ejecutada

La última ejecución integral en checkout limpio es el release `20261208T043238Z-31c761ac`: GFS descargado a `2026-12-08T04:27:22Z`, dataset `open-meteo-gfs-2026-12-07T05:00`, modelo `f15-a7cd748e2ac5c72a`, run `62c08499-23ba-465e-932a-63c283ff652e`, bundle SHA-256 `6dc4f502398e25b29e61ffa8e0ad0ccaf19c8e6ffc15e621a7fbfcb4dcac038f`. Solicitadas y devueltas 221/221 celdas; distancias de asociación mediana 6.028 km, P95 13.556 km y máxima 20.074 km, bajo el máximo de 21 km; sin duplicados. Pronóstico e inferencia reportaron 47 horas UTC consecutivas, entrada `(47,17,13,4)` y salida `(47,70,35,4)`. `sourceForecastEmissionAt` es nulo: la hora de descarga no se interpreta como ciclo de emisión. La adquisición inicial fue real; la versión final de bundle/manifiesto repitió inferencia desde caché con cero solicitudes. Se conservaron tres releases; GBIF reportó 2,156 resultados descargados y 58 registros sanitizados/asociados.

- F15 congelado: 48 checkpoints del bundle local; `windowHours=24`; política nativa `repeat_current`.
- Entrada de la ejecución live: 47 tiempos UTC consecutivos, forma `(47,17,13,4)`, canales `[RH,T,U,V]`; son 23 horas previas de contexto y 24 marcas desde la hora actual, no 47 horas futuras.
- Salida: `(47,70,35,4)` con resolución WRF; el release conservó hashes, IDs de fuente y timestamps. El manifiesto no infiere el ciclo de emisión GFS a partir de `downloadedAt`.
- Adaptador AndesGuardian y runner original, mismo input y CUDA: igualdad exacta en la comparación registrada.
- Pruebas controladas de backend y recorrido browser cubren carga, provenance, timestamps, dimensiones y rutas UI.

### Diferencia CPU/CUDA por variable

Medición adicional reproducida sobre el release GFS real activo de Open-Meteo descargado `2026-12-08T03:04:58Z` (hora local Lima: `2026-12-07 22:04:58`), usando los mismos 47 tiempos y entradas en ambos dispositivos. Se cargó el runner original F15 y sus 48 checkpoints locales; `static.npz` fue lectura solamente. Salida comparada: `(47,70,35,4)`. Las cifras describen esta entrada y estas versiones, no una tolerancia aceptada:

| Variable | Unidad | MAE | RMSE | Máximo absoluto |
|---|---:|---:|---:|---:|
| RH | % | 0.00048305 | 0.00063711 | 0.00382996 |
| T | K | 0.00006403 | 0.00008358 | 0.00048828 |
| U | m/s | 0.00008737 | 0.00012236 | 0.00098681 |
| V | m/s | 0.00008868 | 0.00011906 | 0.00098896 |

Tiempo transcurrido incluyendo carga de checkpoints e inferencia para esos 47 tiempos: CUDA 5.265 s; CPU 13.724 s en esta repetición. La comparación sigue sin pasar el criterio previo de `atol=0.001`, `rtol=1e-5`: RH supera el máximo absoluto permitido. No se cambiaron pesos ni tolerancia, y el producto no selecciona CPU silenciosamente.

### Asociación con submission

El manifiesto privado confirma 48 hashes fuente y 48 copias seguras; los 312 arrays NumPy de configuración/normalización se restauraron, y las 66 salidas NPZ/198 arrays comparadas coinciden. `base_weights_holdout.json` y la receta del manifiesto concuerdan. El CSV local reconstruido de 646,800 filas tiene SHA-256 `9dba31770f0458b6f644cdec5f08ddca9792a81bda5db87478628823439963fc`, IDs/orden oficiales y valores redondeados exactamente iguales a la inferencia actual.

Esto acredita la asociación CSV reconstruido ↔ pesos/runtime actuales, pero no su envío a Kaggle. La submission original no está en los worktrees inspeccionados. El registro `public_scores.csv` asocia el score 0.49318 al nombre `submission_baseweighted_f12.csv`, archivo ausente localmente; `models/manifest.json` registra `kaggle_ref=59417394`, sin evidencia suficiente de que sea el ID de submission o de que señale al CSV reconstruido. No hay evidencia local de un envío con score 0.49317. Hasta que el equipo coteje el artefacto/registro de Kaggle, no se atribuye ningún score a F15 reconstruido.

No se incorporan pesos, CSV, datasets ni salidas meteorológicas al repositorio.

## Criterios pendientes para cierre

1. Obtener del equipo identificador de submission y CSV autorizado, verificar su SHA-256 y confirmar la asociación de los checkpoints exactos con esa corrida. No reconstruir ni atribuir el score histórico en su lugar.
2. Cotejar el CSV histórico con la submission de Kaggle. En esta rama el runner F15 se distribuye bajo `train/`; el bundle de checkpoints permanece externo y no se debe publicar sin autorización.
3. Repetir la comparación original/adaptador en un entorno limpio y aprobado con el bundle final, registrar errores absolutos/relativos por variable y conservar manifiestos.
4. Revisar tolerancias/dispositivo con responsables del modelo. CPU no debe presentarse como paridad aceptada con el umbral actual.

Los pasos locales están en [F15_INFERENCE.md](F15_INFERENCE.md). No ejecutar entrenamiento para satisfacer estos criterios.
