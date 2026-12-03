# Resultados: mezcla convexa por canal

## Pregunta

¿Los pesos no negativos por canal, ajustados con predicciones de meses
anteriores, mejoran la mezcla uniforme de cuatro arquitecturas en un mes
cronológicamente posterior?

La respuesta de estas tres pruebas es **no**. El peso optimizado mejora el
ajuste a los folds usados para aprenderlo, pero no mejora la métrica 3h del
fold retenido en ninguno de los tres cortes. No se generó ni envió una
submission.

## Protocolo

- Se mezclan las predicciones de `cnn_specialists`, ConvLSTM, U-Net y
  `vae_per_var`; se ajusta un vector de pesos por canal (`RH`, `T`, `U`, `V`).
- Para cada canal, los pesos son no negativos y suman uno; se obtienen por
  mínimos cuadrados restringidos sobre predicciones de folds anteriores.
- El fold retenido no participa en el ajuste. Los scores comparados son los
  `score_3h` del evaluador del repositorio.
- Baselines: promedio uniforme de los cuatro modelos y patrón fijo de estilo
  cross-architecture. Este último usa como proxy `cnn_specialists`, no
  reconstruye el `hybrid_ens_uv` que participó en la submission pública.
- Todos los miembros usan seed 0. Para F1 y F2 se guardaron predicciones en
  corridas regeneradas con la misma configuración que sus corridas F3.

## Validación temporal

| Folds de ajuste | Fold retenido | Pesos aprendidos | Uniforme | Diferencia vs. uniforme | Crossarch-style |
|---|---|---:|---:|---:|---:|
| F1 (abril) | F2 (mayo) | 0.215934 | 0.216825 | −0.000892 | 0.235227 |
| F2 (mayo) | F3 (junio) | 0.374346 | 0.380908 | −0.006562 | 0.373927 |
| F1+F2 (abril+mayo) | F3 (junio) | 0.377413 | 0.380908 | −0.003494 | 0.373927 |

El patrón fijo crossarch-style supera a ambos blends aprendidos en F1→F2, pero
también es solo un proxy local y no es evidencia de una mejora pública. En
F2→F3 y F1+F2→F3, la mezcla uniforme es la mejor de estas alternativas. En
particular, sumar abril al ajuste reduce la desventaja del blend aprendido en
junio, pero no la elimina.

### Selección discreta del mejor modelo por canal

Como contraste de menor complejidad, en cada split se eligió por canal el
miembro con menor RMSE en las horas usadas para ajustar (3-hour subset), y se
aplicó esa selección al fold posterior. La selección de un único miembro no
fue consistente:

| Folds de selección | Fold retenido | Miembro RH / T / U / V | Selección discreta | Uniforme | Crossarch-style |
|---|---|---|---:|---:|---:|
| F1 | F2 | ConvLSTM / VAE / VAE / VAE | 0.219353 | 0.216825 | 0.235227 |
| F2 | F3 | Specialists / Specialists / Specialists / Specialists | 0.360791 | 0.380908 | 0.373927 |
| F1+F2 | F3 | Specialists / VAE / Specialists / Specialists | 0.361771 | 0.380908 | 0.373927 |

La selección discreta mejora marginalmente al promedio uniforme en F1→F2,
pero pierde en ambos cortes que retienen F3. En F2→F3 el mejor modelo previo
para los cuatro canales resulta ser Specialists, y aun así su score queda
0.0201 por debajo del promedio uniforme. Añadir F1 cambia la elección de T,
pero no recupera esa diferencia. Esto coincide con la inestabilidad ya vista
en los pesos convexos; no hay evidencia para reemplazar el ensemble por
selección dura de modelos.

### Pesos por canal

Cada celda muestra `Specialists / ConvLSTM / U-Net / VAE`, redondeado a tres
decimales. Los valores exactos están en los JSON enlazados más abajo.

| Canal | F1→F2 | F2→F3 | F1+F2→F3 |
|---|---|---|---|
| RH | 0.000 / 0.507 / 0.239 / 0.255 | 0.550 / 0.113 / 0.000 / 0.338 | 0.423 / 0.291 / 0.000 / 0.285 |
| T | 0.000 / 0.184 / 0.184 / 0.632 | 0.550 / 0.020 / 0.000 / 0.430 | 0.256 / 0.145 / 0.000 / 0.599 |
| U | 0.000 / 0.428 / 0.088 / 0.483 | 0.767 / 0.024 / 0.157 / 0.052 | 0.549 / 0.116 / 0.144 / 0.190 |
| V | 0.203 / 0.292 / 0.184 / 0.321 | 0.661 / 0.187 / 0.144 / 0.009 | 0.577 / 0.197 / 0.144 / 0.082 |

La fuerte variación de pesos según el periodo de ajuste, junto con la falta de
ganancia en todos los holdouts, apunta a inestabilidad temporal. En junio, el
blend aprendido con F1+F2 queda por debajo del uniforme sobre todo en RH
(0.584925 vs. 0.590228) y T (0.502854 vs. 0.510642); U y V cambian mucho menos.

## Corridas de predicción

| Miembro | F1 | Score F1 3h | F2 | Score F2 3h | F3 |
|---|---|---:|---|---:|---|
| Specialists | `2026-12-02/14.29.43` | 0.1095 | `2026-12-02/13.55.24` | 0.2355 | `2026-12-01/23.56.19` |
| ConvLSTM | `2026-12-02/14.33.56` | 0.1274 | `2026-12-02/14.05.04` | 0.2071 | `2026-12-01/20.36.42` |
| U-Net | `2026-12-02/14.37.24` | 0.1046 | `2026-12-02/14.11.42` | 0.0242 | `2026-12-01/20.46.01` |
| VAE por variable | `2026-12-02/14.42.30` | 0.1292 | `2026-12-02/14.20.55` | 0.2203 | `2026-12-01/20.58.31` |

Los scores F1/F2 son métricas individuales de cada corrida, no estimaciones
del score combinado. El score F2 3h de U-Net, 0.0242, es una anomalía
importante: casi iguala la climatología y advierte que este miembro cambia
mucho entre periodos.

## Comandos reproducibles

Ejecutar desde la raíz del repositorio:

```bash
.venv/bin/python -m train.experiments.ensemble_stacking.probe_convex_blend \
  --member specialists cnn_specialists/2026-12-02/13.55.24 cnn_specialists/2026-12-01/23.56.19 \
  --member convlstm convlstm/2026-12-02/14.05.04 convlstm/2026-12-01/20.36.42 \
  --member unet unet/2026-12-02/14.11.42 unet/2026-12-01/20.46.01 \
  --member vae_per_var vae_per_var/2026-12-02/14.20.55 vae_per_var/2026-12-01/20.58.31 \
  --fit-folds F1 --heldout-fold F2 \
  --fit-member specialists F1 cnn_specialists/2026-12-02/14.29.43 \
  --fit-member convlstm F1 convlstm/2026-12-02/14.33.56 \
  --fit-member unet F1 unet/2026-12-02/14.37.24 \
  --fit-member vae_per_var F1 vae_per_var/2026-12-02/14.42.30 \
  --out train/experiments/ensemble_stacking/results/convex_blend_f1_to_f2.json
```

Para F1+F2→F3 se usa el mismo comando, con estos cambios:

```text
--fit-folds F1,F2 --heldout-fold F3
--out train/experiments/ensemble_stacking/results/convex_blend_f1_f2_to_f3.json
```

Las corridas F2→F3 están documentadas en
[`README.md`](./README.md); sus pesos y métricas exactos están en
[`convex_blend_f2_to_f3.json`](./results/convex_blend_f2_to_f3.json).
Resultados adicionales:

- [`convex_blend_f1_to_f2.json`](./results/convex_blend_f1_to_f2.json)
- [`convex_blend_f1_f2_to_f3.json`](./results/convex_blend_f1_f2_to_f3.json)

## Conclusión y decisión

No usar los pesos aprendidos para una submission: no superan el promedio
uniforme en ninguno de los cortes temporales, y el ensayo no replica el blend
cross-architecture ganador de Kaggle. La mejora in-sample no es evidencia
suficiente; las diferencias entre meses y el comportamiento anómalo del
U-Net hacen especialmente arriesgado seleccionar pesos por un único fold.

El mejor score público propio sigue siendo **0.47861**. Este experimento no
produjo un candidato nuevo ni modifica ese resultado.
