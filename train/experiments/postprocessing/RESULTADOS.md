# Resultados: correctores residuales de `hybrid_ens`

Ejecución: `results/2026-12-02/correctors.json`. Se reutilizó la caché OOF
`/tmp/opencode/ens_cache`; no se reentrenó ninguno de los seis modelos base.
La composición fue RH/U/V = media de `cnn_specialists` seeds 0–2 y T = media
de `cnn_uv_v2` seed 0 y `cnn_rt_anomaly` seeds 0–1.

El corrector se seleccionó en F2, se ajustó de nuevo con F1+F2 y se evaluó en
F3. Los tres métodos predicen `delta = WRF - hybrid_ens`; el alpha aplicado se
seleccionó en F2. Métrica: score oficial en horas 3-horarias.

| Variante | Selección en F2 | Score F3 | Delta vs base |
|---|---|---:|---:|
| `hybrid_ens` sin corrección | — | 0.37821 | — |
| Ridge residual por variable | penalty 1, alpha 1 | **0.38005** | **+0.00184** |
| LightGBM residual por variable | alpha 1; 20/256/39/346 árboles RH/T/U/V | 0.33407 | −0.04414 |
| CNN residual espacial | 1 época, alpha 1 | 0.36208 | −0.01614 |

Ridge mejoró ligeramente en F3, principalmente por T (+0.00828); RH mejoró
0.00137 y U/V empeoraron levemente. No basta para considerarlo una mejora
confirmada con un solo fold de evaluación. LightGBM y la CNN residual
empeoraron el agregado. La CNN eligió su primera época en F2, señal de que esta
prueba pequeña no justificó más capacidad.

Conclusión: conservar Ridge como único candidato para una validación adicional;
no avanzar LightGBM ni esta CNN residual sin cambiar y volver a validar su
formulación. No se generó una submission nueva ni se consultó el score público.

## Ridge con alpha por variable y estabilidad del residuo

Se mantuvo `penalty=1` y se seleccionó alpha independientemente por variable en
F2; el Ridge se volvió a ajustar con F1+F2 y se evaluó en F3. Los alphas
seleccionados fueron RH=1.25, T=1.25, U=1.25 y V=0.75. El score F3 fue 0.37983
(+0.00162 sobre el baseline), ligeramente inferior al Ridge con alpha global
1.0 (0.38005). Por variable, el cambio de score F3 fue RH +0.00119, T +0.00943,
U −0.00330 y V −0.00084. La ganancia de T no se transfiere igual a U/V.

El residuo conserva autocorrelación espacial lag-1 alta dentro de cada fold
(aprox. 0.81–0.89), pero el mapa de sesgo por celda cambia mucho entre meses:
correlación F1–F2 de 0.60 para RH y 0.57 para T, y cercana a cero entre F2 y
F3 para las cuatro variables. También cambian los sesgos medios de RH entre
folds (predicción sobreestimada en F1/F2 y subestimada en F3). Esto explica por
qué un corrector espacial puede ver estructura dentro de un mes y aun así no
transferir al siguiente: la estructura no es suficientemente estacionaria.

`oracle_cell_bias_fraction` explica descriptivamente entre 3.6% y 21.8% del
error al usar el promedio residual de cada celda calculado sobre el mismo fold.
No es una estimación desplegable: usa las etiquetas del fold evaluado y sirve
solo como techo diagnóstico. No se generó ni envió una submission.

## Ablación por canal: T primero

Se entrenó Ridge residual con penalty=1, se seleccionaron alphas por canal en
F2 y se reajustó con F1+F2. Se aisló primero T; dado que T mejoró en F3, se
probaron después RH, U y V de a un canal, cada uno añadido a T (sin acumular
entre sí los otros canales). Los alphas seleccionados en F2 fueron RH=1.25,
T=1.25, U=1.25 y V=0.75.

| Variante | Score F3 | Delta vs base | Delta vs T-only |
|---|---:|---:|---:|
| `hybrid_ens` sin corrección | 0.37821 | — | — |
| Solo T | **0.38057** | **+0.00236** | — |
| T + RH | **0.38087** | **+0.00265** | +0.00030 |
| T + U | 0.37974 | +0.00153 | −0.00083 |
| T + V | 0.38036 | +0.00215 | −0.00021 |

El efecto aislado principal es T: su score por variable subió de 0.52861 a
0.53804. Añadir RH a T aportó una mejora adicional pequeña; U y V redujeron
parte de la ganancia, aunque sus combinaciones con T siguieron sobre el
baseline. Todas las predicciones se mantienen en float32 al calcular la
métrica, igual que el baseline. Los resultados están guardados en
`results/2026-12-02/ridge_channel_ablation.json`.

### Barrido ampliado de alpha para T

Se amplió la grilla hasta alpha=4 y se seleccionó solo según el score de T en
F2. El máximo de F2 fue alpha=1.25 (0.362962); alpha=1.5 quedó prácticamente
empatado (0.362961), y los valores mayores empiezan a empeorar. Reajustando
con F1+F2, alpha=1.25 obtuvo 0.38057 en el score agregado de F3 y 0.53804 en
T, una mejora de +0.00236 sobre el baseline.

La curva de F3, solo como diagnóstico, alcanza su máximo cerca de alpha=2
(0.38087 agregado, +0.00030 frente a alpha=1.25), pero ese valor no debe
seleccionarse con F3: hacerlo convertiría el fold de evaluación en validación.
El barrido completo se guarda en
`results/2026-12-02/ridge_t_alpha_sweep.json`.

F3 es un único fold de diagnóstico. No se debe escoger una combinación final
entre estas usando solo F3 ni generar una submission todavía: hace falta
confirmar el resultado en otro periodo temporal no usado para seleccionar los
alphas.

## Señal GFS que queda en los residuos OOF de U/V

Se correlacionó el residuo del ensamble (`WRF - hybrid_ens`) con GFS U/V actual
en las horas evaluadas por la métrica (cada 3 h). Además de la correlación
bruta, se quitó en cada fold el promedio por celda y hora UTC de ambas series
para separar una asociación dinámica aproximada de la estructura media
espacial/horaria.

| Residuo vs GFS | F1 bruto / centrado | F2 bruto / centrado | F3 bruto / centrado |
|---|---:|---:|---:|
| U vs U | −0.101 / −0.009 | −0.117 / +0.015 | −0.008 / +0.050 |
| U vs V | −0.073 / −0.044 | −0.100 / −0.017 | −0.032 / +0.009 |
| V vs U | −0.059 / −0.036 | −0.032 / +0.005 | +0.032 / +0.020 |
| V vs V | −0.062 / −0.009 | −0.022 / +0.047 | +0.057 / +0.038 |

Hallazgo nuevo: después de quitar promedios por celda/hora, todas las
correlaciones quedan pequeñas (|r| ≤ 0.051) y varias cambian de signo entre
folds. En cambio, el análisis previo encontró correlación de 0.212–0.250 entre
la anomalía de GFS V y la anomalía del objetivo WRF V. Esto sugiere que existe
señal marginal en GFS V, pero el residuo del ensamble conserva poca asociación
lineal simple con GFS U/V actual: el ensamble podría ya estar aprovechando esa
parte de la señal, o lo que queda requiere otras variables/relaciones no
lineales. La correlación no permite distinguir esas explicaciones por sí sola.

Esto concuerda con las pruebas de correctores en F3: Ridge apenas cambió U/V
(U −0.00059, V −0.00169 en score por variable), mientras LightGBM y la CNN
residual empeoraron ambos canales. La autocorrelación espacial de los residuos
dentro de cada fold es alta (~0.83 para U y ~0.84 para V), pero la correlación
entre mapas de sesgo F2–F3 es solo 0.100 para U y 0.108 para V. Hay estructura
espacial, pero poca estabilidad mensual para aprender una corrección fija.

Es un diagnóstico, no una prueba causal ni una estimación de mejora: centrar
por celda/hora usa las medias del propio fold de validación y solo se probaron
GFS U/V actuales, sin lags ni todas las interacciones. Los valores se
reproducen con `probe_wind_residual_correlations.py`; salida:
`results/2026-12-02/wind_residual_correlations.json`.

Implicación práctica: no parece prometedor seguir con calibradores lineales
sencillos de U/V sobre GFS actual. Para mejorar esos canales, conviene
experimentar en el modelo base con señal temporal/derivadas y representación
conjunta del viento, y medir por fold si captura información que sobreviva al
ensamble actual.

## Transferencia de Ridge T-only a `hybrid_crossarch`

Se evaluó la misma corrección T-only sobre el F3 OOF de `hybrid_crossarch`,
cuyo T coincide con el de `hybrid_ens`. El Ridge (penalty=1, alpha T=1.25)
se ajustó con los residuos OOF F1+F2 de `hybrid_ens`; RH/U/V de `hybrid_crossarch`
se usaron en las features espaciales de F3. El score 3-horario pasó de
0.38654 a 0.38889 (+0.00236); T pasó de 0.52861 a 0.53804 y los otros canales
no cambiaron. Redondeado a 3 decimales, el resultado se conserva. Diagnóstico
reproducible: `probe_crossarch_t_correction.py`, salida
`results/2026-12-02/crossarch_t_correction.json`.

La transferencia se comprobó en un solo fold: no existen residuos
crossarch-específicos F1/F2 para entrenar y el corrector se ajustó con la
referencia `hybrid_ens`. Por ello es un experimento, no una mejora confirmada.
Se generó `sub_crossarch_t_ridge.csv` desde el submission CrossArch de 0.47783
aplicando exclusivamente la corrección T, con el mismo ajuste F1+F2 usado en
la evaluación F3. Kaggle la procesó como submission `59260930`: score público
0.47861, +0.00078 frente al CrossArch original (0.47783). Es una mejora
pequeña y todavía experimental: un único resultado público y una sola
validación temporal no prueban que se generalice. El reporte de construcción

## Escala de anomalía por canal: validación prequential

Se evaluó `clim + s * (pred - clim)` con un escalar independiente por canal,
estimado por mínimos cuadrados solo en folds anteriores y aplicado al fold
siguiente. Se usaron exclusivamente horas UTC múltiplo de 3 y la climatología
horaria/celda calculada en el train de cada fold:

- F1 ajusta `s` para evaluar F2.
- F1+F2 ajustan `s` para evaluar F3.

No se entrenaron modelos ni se usaron predicciones/targets de test. Las series
se validaron por configuración y seed antes de cargarse. Se probaron tres
series OOF existentes: `cnn_specialists` width64 con `recency_tau=60`, y
`cnn_uv_v2` width64 con div/vort con y sin advección. Este es un experimento
con las predicciones de esas corridas; no es una validación del ensemble
público `hybrid_ens_uv` width80, cuya caché OOF no está disponible.

### Escalas aprendidas

| Serie | Folds de ajuste → evaluación | s RH | s T | s U | s V |
|---|---|---:|---:|---:|---:|
| Specialists recency60 width64 | F1 → F2 | 0.797 | 0.729 | 0.863 | 0.761 |
| Specialists recency60 width64 | F1+F2 → F3 | 0.994 | 1.031 | 0.823 | 0.809 |
| CNN UV2 div/vort | F1 → F2 | — | — | 0.846 | 0.724 |
| CNN UV2 div/vort | F1+F2 → F3 | — | — | 0.823 | 0.761 |
| CNN UV2 div/vort+advección | F1 → F2 | — | — | 0.899 | 0.699 |
| CNN UV2 div/vort+advección | F1+F2 → F3 | — | — | 0.837 | 0.763 |

U y V quedan por debajo de 1 en todas las calibraciones y sus factores son
relativamente estables por serie. RH/T no: la escala de RH pasa de 0.797 a
0.994 y la de T de 0.729 a 1.031. Esto impide justificar un factor fijo
general para los cuatro canales con estos datos.

### Métricas agrupadas en F2+F3

El score por canal es `1 - RMSE(pred) / RMSE(climatología)`. Para Specialists
se muestran los cuatro canales y su promedio oficial; para CNN UV2 solo U/V,
que son sus únicas salidas aprendidas.

| Serie/canal | Score s=1 | Score calibrado | Δ |
|---|---:|---:|---:|
| Specialists recency60 width64 — RH | 0.5064 | 0.4963 | −0.0101 |
| Specialists recency60 width64 — T | 0.4273 | 0.4094 | −0.0179 |
| Specialists recency60 width64 — U | 0.1816 | 0.1868 | +0.0052 |
| Specialists recency60 width64 — V | 0.1158 | 0.1190 | +0.0032 |
| **Specialists recency60 width64 — media de 4 canales** | **0.3078** | **0.3029** | **−0.0049** |
| CNN UV2 div/vort — U | 0.1706 | 0.1744 | +0.0038 |
| CNN UV2 div/vort — V | 0.1043 | 0.1103 | +0.0061 |
| **CNN UV2 div/vort — media U/V** | **0.1374** | **0.1424** | **+0.0049** |
| CNN UV2 div/vort+advección — U | 0.1705 | 0.1725 | +0.0020 |
| CNN UV2 div/vort+advección — V | 0.1047 | 0.1090 | +0.0042 |
| **CNN UV2 div/vort+advección — media U/V** | **0.1376** | **0.1408** | **+0.0031** |

La ganancia de U/V es modesta. En la variante con advección, la calibración U
mejora F2 pero pierde 0.0024 en score U en F3; V mejora en ambos folds. Para
Specialists, las escalas estimadas en F1 degradan RH/T al aplicarse a F2; al
combinar F2 para calibrar F3, esas dos escalas cambian y el promedio F2+F3 de
los cuatro canales acaba peor, pese a pequeñas mejoras en U/V.

### Conclusión

- La hipótesis de que las anomalías predichas de viento están algo
  sobredimensionadas tiene señal repetible: `s < 1` para U/V en las tres
  series, con mejoras pequeñas en dos variantes UV2.
- No conviene aplicar un escalado común a RH/T/U/V: la calibración Specialists
  reduce el score agrupado, principalmente al contraer RH y T.
- No trasladar aún estos factores a `hybrid_ens_uv`: falta su predicción OOF
  completa y las arquitecturas/corridas evaluadas no son ese ensemble.
- F2/F3 ya han sido consultados durante el desarrollo de otros modelos; aunque
  aquí la escala se ajusta temporalmente sin usar el fold evaluado, esto sigue
  siendo evidencia exploratoria y no un holdout final independiente.

El código reproducible es `probe_channel_anomaly_scale.py`; la salida completa,
incluidas configuraciones, factores y métricas por fold, está en
`results/2026-12-02/channel_anomaly_scale_prequential.json`. Comando:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.postprocessing.probe_channel_anomaly_scale
``` El reporte de construcción
está en `results/2026-12-02/crossarch_submission_build.json`.
