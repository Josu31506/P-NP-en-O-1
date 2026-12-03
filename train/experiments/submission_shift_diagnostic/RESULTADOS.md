# Diagnóstico de diferencia entre submissions

## Alcance y artefactos comparados

No se ejecutó ningún fit ni se envió una submission. Se cargaron los
checkpoints locales guardados para `cnn_specialists_fold_ensemble` y
`cnn_specialists` recency seed 2, y se reconstruyeron sus predicciones para
test en memoria. La reproducción del CSV `train/submission_rec_s2.csv`
coincide después del redondeo oficial a tres decimales.

El checkpoint del fold ensemble está registrado con score público 0.41709 y
el de recency seed 2 con 0.45329. El CSV público de fold se registró en
`/tmp/opencode/sub_cnn_spec_fold_weighted.csv`, pero esa ruta ya no existe.
El mejor Specialists e18 (0.45839) tampoco tiene un CSV o checkpoint local.
`train/submission.csv` es una submission VAE anterior (score registrado
0.44866), no el Specialists e18. Por ello:

- Se comparan predicciones exactas del fold ensemble con recency seed 2,
  disponibles en el workspace.
- No se puede comparar la predicción test exacta del fold contra e18, ni
  calcular errores públicos por canal: las etiquetas WRF de test no están
  disponibles.
- La diferencia pública 0.45839→0.41709 es −0.04130. La comparación disponible
  recency seed 2→fold es −0.03620 (0.45329→0.41709), no exactamente la misma
  pareja.

## Evidencia local por canal

La comparación OOF más próxima es el Specialists seed 0
(`cnn_specialists/2026-12-01/01.41.59`) frente al fold ensemble
(`cnn_specialists_fold_ensemble/2026-12-02/07.48.09`). En los folds
combinados, el score pooled 3h baja 0.00448, de 0.27576 a 0.27128. Esa caída
no se reparte uniformemente:

| Canal | Specialists seed 0 | Fold ensemble | Diferencia |
|---|---:|---:|---:|
| RH | 0.46769 | 0.47198 | +0.00429 |
| T | 0.36220 | 0.33752 | **−0.02469** |
| U | 0.17477 | 0.17765 | +0.00289 |
| V | 0.09839 | 0.09799 | −0.00041 |

En F3 (junio), el score 3h del fold ensemble baja 0.00774 respecto del
Specialists seed 0. El patrón vuelve a señalar T:

| Canal | Specialists seed 0 F3 | Fold ensemble F3 | Diferencia |
|---|---:|---:|---:|
| RH | 0.56561 | 0.57832 | +0.01271 |
| T | 0.47580 | 0.43767 | **−0.03813** |
| U | 0.22782 | 0.22854 | +0.00072 |
| V | 0.14918 | 0.14289 | −0.00629 |

Es evidencia de que T explica gran parte del deterioro **local** del fold
ensemble; no prueba que T explique por sí solo el score público.

## Diferencia entre predicciones de test disponibles

Las siguientes diferencias son `fold ensemble − recency seed 2`. MAE y
correlación describen cuánto difieren las salidas, no cuál es más acertada.
La salida del ensemble queda altamente correlacionada con la de recency,
pero se observan desplazamientos específicos:

| Canal | Diferencia media | MAE | Correlación |
|---|---:|---:|---:|
| RH | +0.820 | 3.943 puntos | 0.969 |
| T | +0.397 | 0.528 K | 0.996 |
| U | +0.019 | 0.604 m/s | 0.950 |
| V | −0.012 | 0.561 m/s | 0.943 |

RH tiene la mayor divergencia absoluta; T tiene un desplazamiento medio
positivo consistente (aprox. +0.32 a +0.46 K por semana). En RH, U y V la
dispersión espacial/temporal de la diferencia también es relevante. Sin
targets WRF no es posible convertir estos cambios de predicción en pérdida
por canal.

### Evolución semanal de la divergencia (MAE)

| Semana | RH | T | U | V |
|---|---:|---:|---:|---:|
| 2–7 julio | 3.390 | 0.429 | 0.473 | 0.455 |
| 8–14 julio | 3.418 | 0.453 | 0.562 | 0.545 |
| 15–21 julio | **4.960** | **0.636** | **0.748** | **0.655** |
| 22–28 julio | 3.557 | 0.573 | 0.612 | 0.572 |
| 29 julio–4 agosto | 4.374 | 0.536 | 0.606 | 0.561 |

La diferencia entre modelos alcanza su máximo en la semana del 15–21 de julio,
pero luego baja o se estabiliza; **no crece monótonamente con el tiempo**.
Esto no descarta drift de la verdad, porque solo se comparan dos predictores,
no sus errores.

## Auditoría de lags y huecos

`make_windows` localiza cada lag por timestamp exacto. Si falta `t-1` o `t-2`,
usa el frame de la hora actual (`X[t]`) para esa posición; no usa `X[i-1]` ni
el siguiente frame disponible. La versión guardada en el commit de los
experimentos ya hacía esta búsqueda exacta con el mismo fallback; el cambio
posterior solo parametrizó el número de lags.

- Train tiene 281 horas ausentes dentro de su rango, repartidas en 13
  intervalos; los dos huecos largos son 20–25 marzo (121 h) y 24–27 abril
  (96 h). También faltan los días 31 de mayo y 22 de junio.
- Test tiene un día ausente: 31 de julio (24 h).
- De las 264 horas que aparecen en la submission de 3 h, solo dos timestamps
  tienen alguno de los dos lags ausentes: el inicio de test (`2024070200`) y
  el reinicio después del hueco (`2024080100`). Solo el segundo es un hueco
  interno; juntos representan 2/264 timestamps, y el día posterior al hueco
  aporta 1/264.
- La divergencia entre fold y recency en esos dos timestamps no es
  excepcional en todos los canales: la MAE conjunta es menor que el resto
  para T/U/V y solo algo mayor para RH. Son solo dos tiempos, así que no
  permiten una conclusión estadística.

No se encontró un bug de “tomar otro frame” ni evidencia de que el hueco de
test explique una caída global de 0.041. El comportamiento de rellenar con la
hora actual puede cambiar la forma del historial en unos pocos timestamps,
pero es el mismo en train, validación e inferencia.

## RH por miembro y referencia de nivel

Se calcularon las medias de dominio de RH sobre las 792 horas de test
disponibles, antes del muestreo de tres horas usado por el CSV. Los promedios
en la cadencia del submission son muy cercanos. El GFS RH recalculado localmente
también alcanza su mínimo en la semana del 15–21 de julio: 64.01 sobre las
horas completas (64.21 en los timestamps puntuados), cercano pero no idéntico
al 63.4 de la referencia compartida; la diferencia puede depender de la
definición del dominio o del muestreo.

| Semana | GFS RH | F1 | F2 | F3 | CURRENT | Fold ponderado | Recency s2 | Fold − recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2–7 julio | 74.39 | 65.42 | 65.57 | 60.63 | 61.11 | 62.09 | 61.22 | +0.87 |
| 8–14 julio | 73.75 | 67.02 | 65.87 | 60.48 | 63.22 | 63.31 | 63.25 | +0.06 |
| 15–21 julio (más seco) | **64.01** | **52.81** | **51.22** | **46.41** | **46.61** | **47.87** | **45.73** | **+2.15** |
| 22–28 julio | 69.67 | 63.48 | 62.89 | 56.92 | 58.50 | 59.26 | 58.31 | +0.95 |
| 29 julio–4 agosto | 69.72 | 60.68 | 61.12 | 56.51 | 58.18 | 58.46 | 58.04 | +0.42 |

En cada una de las cinco semanas, F1 y F2 predicen mayor RH medio que los
miembros más recientes F3/CURRENT. La separación es especialmente clara
durante la semana seca: F1/F2 predicen 51.86 de media ponderada entre ambos,
frente a 46.54 para F3/CURRENT. Los pesos configurados asignan 25% a F1+F2;
su media general de test es 61.45 frente a 56.94 de F3/CURRENT. Aritméticamente,
esa porción antigua levanta la media de dominio del fold ensemble alrededor
de 1.13 puntos en todo test y 1.33 puntos en la semana seca respecto de la
media normalizada de los dos miembros más recientes. Esto cuantifica su
contribución a la predicción, **no** demuestra que el valor más bajo sea más
correcto ni constituye una submission reponderada.

Medias generales de los modelos frente al abanico lineal aproximado
compartido:

| Salida | RH medio test |
|---|---:|
| F1 | 61.81 |
| F2 | 61.21 |
| F3 | 56.05 |
| CURRENT | 57.39 |
| Fold ponderado | 58.07 |
| Recency seed 2 | 57.17 |
| RH→RH lineal, todo train (referencia) | 64.5 |
| RH→RH lineal, solo junio (referencia) | 57.7 |
| Vapor + T lineal, todo train (referencia) | 54.9 |

Tanto el fold ponderado como recency seed 2 caen cerca de la referencia
RH→RH ajustada solo en junio; ninguno justifica elegirla como verdad. F1/F2 se
acercan más a la referencia RH→RH de todo train. La predicción pública e18
(0.45839) no se pudo ubicar: su CSV/checkpoint no está en este workspace.

### Interpretación

La hipótesis del usuario queda **reforzada como hipótesis de mapeo desactualizado**:
los miembros de ventanas antiguas predicen sistemáticamente RH más alto, y el
contraste aumenta cuando GFS RH cae al mínimo. Esto coincide con que el fold
ensemble (que les da 25% del peso) predice +2.15 puntos de RH medio frente a
recency seed 2 durante esa semana. Pero no demuestra un sesgo respecto de WRF
ni que excluirlos aumente el score público; no hay targets de test y las tres
referencias de nivel también difieren casi 10 puntos.

Como decisión de modelado, un futuro ensemble final debería priorizar refits
con todo el train y diversidad de semillas/arquitecturas, en vez de asignar
peso sustancial a miembros que solo vieron ventanas antiguas. Esta conclusión
se apoya en la diferencia de distribución entre miembros, no en una validación
supervisada de test.

## Conclusión

Hay dos señales complementarias: **T en validación local** explica gran parte
de su pequeña pérdida pooled, mientras que **RH entre los miembros de test**
muestra la diferencia de distribución más alineada con el score público bajo.
El segundo hallazgo sostiene la sospecha sobre las ventanas antiguas, pero no
resuelve cuál predicción RH es más acertada.

Los lags no parecen ser la explicación principal: las claves se buscan por
timestamp, el fallback no toma otro frame, y solo un timestamp de la
submission está junto al hueco interno de test. Para cerrar la atribución
pública por canal hace falta recuperar el CSV del Specialists e18 (o sus
predicciones/checkpoint) y comparar contra el checkpoint fold guardado; aun
así, sin targets test solo se mediría divergencia, no error.

Resultados numéricos reproducibles:
[`cached_fold_vs_recency_s2.json`](./results/cached_fold_vs_recency_s2.json).
El script carga checkpoints y no entrena:
[`analyze_cached_predictions.py`](./analyze_cached_predictions.py).
