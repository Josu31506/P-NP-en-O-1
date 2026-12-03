# Resultados: análisis descriptivo de V

Ejecución: `results/20261201_083259/` · folds temporales F1/F2/F3 · 40 000
muestras hora-celda por partición. No se entrenaron modelos ni se calcularon
scores de predicción.

## Auditoría y cobertura temporal

- No hay valores no finitos en `train.X`, `test.X`, `train.Y` ni DEM.
- Las variables de entrada tienen cambio de distribución agregado entre
  train y test: RH media 79.25 → 70.20 % (mediana 84 → 77), T 288.38 →
  286.82 K, U −0.44 → −0.87 m/s. V conserva casi la misma media (1.06 →
  1.01 m/s), pero su desviación aumenta 2.42 → 2.82 m/s. Las estadísticas
  mezclan cobertura espacial y estacional distintas; describen el cambio, no
  identifican su causa.
- Hay 281 horas ausentes en los timestamps de train, repartidas en 13 huecos;
  el mayor salto es de 122 h (2024-03-20 22 UTC → 2024-03-26 00 UTC). En test
  falta un bloque de 24 h (2024-07-30 23 UTC → 2024-08-01 00 UTC). No hay
  timestamps duplicados.
- Contando también el inicio del archivo, 27 horas de train y 4 de test carecen
  de al menos uno de los rezagos exactos `t-1`/`t-2`. `make_windows` sustituye
  cada rezago ausente por el X de la hora actual, lo que crea ventanas con
  persistencia artificial en las primeras horas tras un hueco. Esto afecta a
  modelos temporales y features de tendencia; no se debe interpretar esas
  ventanas como historia meteorológica observada.

| Train: inicio → siguiente dato (UTC) | Salto | Horas ausentes |
|---|---:|---:|
| 2024-03-04 20 → 2024-03-05 00 | 4 h | 3 |
| 2024-03-05 20 → 2024-03-06 00 | 4 h | 3 |
| 2024-03-20 22 → 2024-03-26 00 | 122 h | 121 |
| 2024-03-31 21 → 2024-04-01 00 | 3 h | 2 |
| 2024-04-15 04 → 2024-04-15 06 | 2 h | 1 |
| 2024-04-17 22 → 2024-04-18 00 | 2 h | 1 |
| 2024-04-23 23 → 2024-04-28 00 | 97 h | 96 |
| 2024-04-28 12 → 2024-04-28 14 | 2 h | 1 |
| 2024-04-28 14 → 2024-04-28 17 | 3 h | 2 |
| 2024-04-29 21 → 2024-04-30 00 | 3 h | 2 |
| 2024-05-17 05 → 2024-05-17 07 | 2 h | 1 |
| 2024-05-30 23 → 2024-06-01 00 | 25 h | 24 |
| 2024-06-21 23 → 2024-06-23 00 | 25 h | 24 |

Test: `2024-07-30 23 → 2024-08-01 00` (25 h; 24 horas ausentes).

## Asociaciones con V

Correlación de anomalías en la validación temporal. Son asociaciones lineales
descriptivas; no miden aporte predictivo condicional ni causalidad.

| Entrada/features de GFS → anomalía V WRF | F1 | F2 | F3 | Lectura |
|---|---:|---:|---:|---|
| V bilineal actual | 0.076 | 0.015 | 0.075 | Señal positiva, modesta e inestable |
| RH bilineal actual | 0.036 | 0.071 | 0.110 | Positiva y creciente hacia F3 |
| T bilineal actual | −0.002 | −0.026 | −0.037 | Negativa, débil |
| U bilineal actual | 0.028 | −0.033 | −0.002 | Casi nula e inconsistente |
| Componente unitaria V actual | 0.092 | 0.040 | 0.095 | Dirección lleva señal positiva |
| Rapidez actual | −0.071 | −0.109 | −0.113 | Relación negativa repetible |
| V GFS cruda (sin quitar climatología) | 0.379 | 0.329 | 0.324 | La correlación total es mucho mayor que con anomalías |

Las features GFS de esa tabla permanecen en sus valores originales; solo se
restó la climatología horaria por celda al objetivo WRF V. Por tanto, la
correlación pequeña de GFS V con la anomalía de WRF V señala asociación lineal
modesta con el residual, pero **no** es una correlación entre anomalías X/Y ni
prueba que la estructura espacial/horaria explique toda la diferencia. Para
medir eso exactamente hay que residualizar también las features GFS con
estadísticas calculadas solo en el train de cada fold. La rapidez, dirección y
RH merecen una prueba de aporte condicional; correlaciones simples no bastan.

Las anomalías de las variables WRF entre sí muestran V–T de −0.115, −0.183 y
−0.213 en F1/F2/F3; V–U de 0.178, 0.078 y 0.090; V–RH de 0.027, 0.137 y
0.086. Hay relación residual más consistente con T y menor/variable con U y RH,
pero esto es una asociación entre objetivos WRF, no una feature disponible en
test. Las features de entrada GFS correspondientes son las que deben probarse
en modelos futuros.

El DEM, la pendiente y la orientación tienen correlaciones lineales débiles con
la anomalía de V. Esto **no** descarta interacciones no lineales o espaciales:
el resumen por feature no evalúa su aporte conjunto.

## Implicaciones para el siguiente experimento

1. Antes de atribuir mejoras a arquitectura, manejar explícitamente la validez
   de `t-1`/`t-2` y el tiempo desde la última observación. Para validación
   histórica se puede excluir o marcar las filas posteriores a huecos; para
   test no se deben descartar horas, así que el modelo necesita recibir la
   máscara/duración del hueco o una regla de fallback igual en train e
   inferencia.
2. Probar si RH, rapidez/dirección y T aportan información **condicional** a V
   con una ablación temporal, midiendo `ratio_V_3h` en folds. Pearson no puede
   resolverlo.
3. Tratar el cambio de distribución train/test como posible factor de
   dificultad estacional, no como una prueba de causalidad del score público.

## Archivos de salida

- `data_audit.csv`
- `feature_correlations_v.csv`
- `variable_correlations.csv`
- `feature_distributions.csv`
- `manifest.json`
