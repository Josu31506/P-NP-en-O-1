# Resultados: anomalías de V y features derivadas

**Ejecución:** `results/20261201_084948`  
**Comando:** `python3 -m train.experiments.v_residual_features.analyze_v_residuals`  
**Alcance:** análisis descriptivo de F1, F2 y F3. No se entrenaron modelos ni se calcularon scores predictivos.

## Conclusión ejecutiva

El resultado no es que V sea impredecible: es que su señal útil queda oculta al mirar valores crudos. GFS V actual cruda correlaciona solo 0.027–0.082 con la anomalía de V WRF, pero al restar la climatología horaria y espacial de GFS, la correlación queda entre **0.212 y 0.250 en los tres folds**. El signo y el orden temporal se mantienen también en `t-1`/`t-2`, y la dirección del viento aporta una señal secundaria reproducible. Esto da una hipótesis específica y medible para el siguiente modelo: aprender el residuo/anomalía y conservar la estructura temporal del viento, en vez de pedirle al modelo que vuelva a aprender desde cero el patrón medio de cada hora y celda. Es señal predictiva potencial, no una ganancia de score demostrada.

## Hallazgos principales

### La anomalía de V GFS es la señal lineal más consistente

Correlación de Pearson en las particiones de validación, con climatologías ajustadas solo sobre el train del fold:

| Fold | GFS V actual cruda vs. V WRF anómala | Anomalía GFS V vs. anomalía WRF V | Anomalía GFS U vs. anomalía WRF V | Unidad V del viento vs. anomalía WRF V |
|---|---:|---:|---:|---:|
| F1 | 0.082 | **0.212** | 0.119 | 0.154 |
| F2 | 0.027 | **0.217** | 0.086 | 0.154 |
| F3 | 0.066 | **0.250** | 0.087 | 0.191 |

La correlación aumenta al comparar anomalías en lugar de niveles crudos: quitar la climatología horaria y espacial revela mejor la variación de V que GFS sí comparte con WRF. Los lags también conservan señal, pero menor: GFS V en `t-1` correlaciona 0.199, 0.200 y 0.241 en F1/F2/F3; en `t-2`, 0.176, 0.168 y 0.222. Esto sugiere persistencia real del estado del viento, aunque no demuestra cuánto mejora un predictor que la use.

La dirección aporta información complementaria: `wind_t_unit_v` da 0.154/0.154/0.191. En cambio, la magnitud del viento (`wind_t_speed`) es débil y negativa (−0.037/−0.031/−0.043). Esto apunta a que la componente/dirección importa más que la rapidez para explicar linealmente las anomalías de V.

### Las demás variables GFS tienen asociaciones secundarias

- RH GFS actual anómala: 0.034/0.109/0.088.
- Temperatura GFS actual anómala: −0.027/−0.040/−0.096.
- Cambios de una hora de U y V: correlaciones pequeñas, aproximadamente entre 0.003 y 0.030 en estos folds.
- Gradientes, divergencia y vorticidad suelen ser modestos; la mayor asociación destacable aquí es divergencia actual en F3 (0.074).
- Las componentes de viento proyectadas sobre pendiente (`downslope`, `cross_slope`) están cerca de cero o son débiles (hasta alrededor de −0.037). No aparece una señal lineal robusta de esas proyecciones.

Son correlaciones marginales: features correlacionadas entre sí pueden aportar información condicional aunque su correlación individual sea baja; también pueden tener efectos no lineales que Pearson no detecta.

### La topografía no muestra una asociación estable con el tamaño del error

Correlación espacial en las celdas de validación entre los estadísticos del residuo V y los features estáticos:

| Estadístico espacial del residuo V | Feature | F1 | F2 | F3 |
|---|---|---:|---:|---:|
| Media firmada | latitud normalizada | 0.217 | 0.207 | 0.186 |
| Media absoluta | DEM normalizado | **0.479** | −0.114 | −0.041 |
| RMS | DEM normalizado | **0.472** | −0.105 | −0.045 |
| Media absoluta | latitud normalizada | 0.062 | −0.314 | −0.361 |
| RMS | latitud normalizada | 0.085 | −0.317 | −0.369 |

La relación DEM–magnitud del error, fuerte en F1, no se reproduce en F2/F3 y no justifica por sí sola una corrección por altura. La media firmada del residuo sí tiene correlación positiva con latitud en los tres folds, pero es una asociación espacial agregada: puede reflejar estructura geográfica del dominio o sesgo residual. La relación de latitud con el tamaño del error cambia de signo tras F1. Conviene tratar estos resultados como una hipótesis para un análisis espacial por bloques, no como una regla correctiva ya validada.

### Las relaciones entre variables objetivo son moderadas y cambian por fold

Correlaciones de anomalías en validación:

| Par de variables | F1 | F2 | F3 |
|---|---:|---:|---:|
| V–U | 0.168 | 0.074 | 0.081 |
| V–T | −0.119 | −0.178 | −0.199 |
| V–RH | 0.044 | 0.141 | 0.078 |

U y T pueden aportar contexto a V, pero estas correlaciones no indican que añadirlas a un modelo necesariamente mejore el score. La relación V–U es más marcada en F1 y se reduce después.

## Lags incompletos y huecos temporales

| Partición | Horas | Lags completos | Incompletos | Porcentaje incompleto |
|---|---:|---:|---:|---:|
| Train completo | 2935 | 2908 | 27 | 0.92% |
| Test | 792 | 788 | 4 | 0.51% |
| F1 train / validación | 903 / 617 | 895 / 604 | 8 / 13 | 0.89% / 2.11% |
| F2 train / validación | 1520 / 719 | 1499 / 717 | 21 / 2 | 1.38% / 0.28% |
| F3 train / validación | 2239 / 696 | 2216 / 692 | 23 / 4 | 1.03% / 0.57% |

Las 27 filas incompletas del train y las 4 del test se excluyeron de las correlaciones que usan ventanas. Los huecos más grandes registrados son 121 horas entre el 20 y el 26 de marzo y 96 horas entre el 23 y el 28 de abril. También faltan 24 horas entre el 30 de mayo y el 1 de junio, entre el 21 y el 23 de junio, y entre el 30 de julio y el 1 de agosto en test; cerca del 1 de abril hay un hueco menor de 2 horas. En F1, 13 horas de validación tienen al menos un lag ausente, la fracción más alta (2.11%).

`train.utils.data.make_windows` rellena un lag ausente con el X de la hora actual. El análisis evitó incluir esos casos en las asociaciones de lags, pero la rutina de ventanas usada por los modelos sigue generando ese relleno. La incidencia es pequeña globalmente, aunque localizada en cortes temporales concretos; no explica por sí sola una diferencia global de score. Si se aborda, se debería decidir explícitamente cómo representar la ausencia (por ejemplo, indicadores de lag faltante o una máscara), y usar el mismo tratamiento en train, validación y test.

## Lectura y siguiente paso

Este análisis sí identifica una hipótesis concreta para un nuevo experimento de modelado: estimar V WRF como climatología más un residuo aprendido a partir de anomalías GFS, con componente V actual y lags, dirección del viento y U como candidatos. La climatología y cualquier transformación deben ajustarse dentro de cada fold. La topografía puede probarse como interacción o corrector espacial regularizado, pero los resultados actuales no respaldan una corrección lineal simple por DEM.

Para atribuir ganancia, el experimento debería compararse con la misma validación temporal y score existente mediante ablaciones: baseline actual, anomalías GFS, dirección, variables cruzadas, y relieve/interacciones. Las correlaciones de este informe no son scores y no permiten afirmar aún que ninguna feature mejore predicción.

## Archivos fuente

- `feature_anomaly_correlations.csv`: correlaciones por feature, fold y partición.
- `terrain_residual_correlations.csv`: asociaciones espaciales con residuo firmado, absoluto y RMS.
- `variable_correlations.csv`: correlaciones crudas y de anomalías entre objetivos.
- `lag_coverage.csv`, `time_gaps.csv`: cobertura temporal y saltos detectados.
- `manifest.json`: configuración de esta ejecución.
