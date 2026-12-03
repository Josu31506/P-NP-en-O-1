# Cambios mensuales de WRF

Ejecución: `results/2026-12-02/monthly_wrf.json`. Se calcularon estadísticas
en horas UTC cada 3 h, coincidentes con las horas del score. Para cada mes, la
anomalía se define respecto a la media WRF de esa hora y celda dentro del mismo
mes; es descriptiva, no un predictor que pueda usarse directamente en test.

## Cambios entre abril y junio

| Variable | Media abr. | Media may. | Media jun. | Std. anomalía abr. | Std. anomalía may. | Std. anomalía jun. |
|---|---:|---:|---:|---:|---:|---:|
| RH (%) | 80.81 | 71.75 | 61.26 | 8.05 | 11.59 | 15.05 |
| T (K) | 283.18 | 283.22 | 282.06 | 0.93 | 1.04 | 1.22 |
| U (m/s) | −0.322 | −0.473 | −0.498 | 1.62 | 1.74 | 2.01 |
| V (m/s) | −0.359 | −0.349 | −0.384 | 1.30 | 1.41 | 1.58 |

El mayor cambio de nivel está en RH: baja unos 19.5 puntos porcentuales en
dos meses. Para U/V las medias de abril a junio se mantienen relativamente
cerca, pero la desviación de las anomalías aumenta: cerca de 24% en U y 22%
en V. T también aumenta su variabilidad anómala. Esto apunta a un cambio de
escala/régimen además del cambio de nivel de RH.

La forma de la climatología horaria por celda es bastante estable para T/U/V:
correlación abril–mayo de 0.984/0.915/0.885, y mayo–junio de
0.997/0.966/0.966. En RH es menor (0.723 en abril–mayo). Contrástese con la
correlación de los mapas de sesgo del ensamble entre F2 y F3: solo 0.115 en T,
0.100 en U y 0.108 en V (ver el análisis de correctores). Por tanto, la
climatología WRF espacial puede ser estable mientras el error del modelo por
celda no lo es; una corrección fija por celda no se deduce de estos datos.

## Implicaciones y límites

- En el CNN actual, el objetivo ya se representa respecto a una climatología
  hora/celda estimada con train y se escala con una desviación anómala global
  por canal. No sería una prueba nueva simplemente volver a restar la
  climatología; una hipótesis específica sería adaptar de forma regularizada
  la escala de anomalías al régimen reciente, y medirla con validación
  temporal.
- Los scores OOF por fold cambian también porque aumenta el volumen de train
  disponible de F1 a F3; no se puede atribuir esa diferencia solo a la
  estacionalidad.
- El dataset de test va del 2 de julio al 4 de agosto de 2024, pero sus
  etiquetas WRF no están disponibles. El análisis previo detecta shift en
  entradas GFS, pero no permite afirmar cómo cambió el objetivo WRF en test.
- Solo se dispone de una secuencia anual; mes, estación y régimen meteorológico
  están confundidos. Una adaptación mensual necesita validación walk-forward
  y no debe elegirse mirando el score de test.

La tabla completa, cuantiles, comparaciones para los demás pares de meses y
scores OOF se encuentran en `results/2026-12-02/monthly_wrf.json`.

## Prueba de escala mensual para U/V

Se escaló la anomalía de la predicción OOF alrededor de la climatología del
fold, solo para U/V. Los factores se estimaron con las etiquetas WRF del train
de cada fold: (1) `carry_month_scale`, desviación anómala del último mes sobre
la desviación agrupada de meses train; (2) extrapolación lineal de esa
desviación en escala logarítmica. Como control, se escogió una contracción fija
por canal en F2 (alpha U=0.85, V=0.90) y se aplicó sin cambios a los otros
folds. No se usaron etiquetas del mes evaluado para calcular los factores.

| Fold | Baseline | Último mes | Tendencia | Alpha fijo F2 |
|---|---:|---:|---:|---:|
| F1 / abril | 0.15436 | 0.15524 (+0.00088) | 0.15646 (+0.00210) | 0.15615 (+0.00179) |
| F2 / mayo | 0.24365 | 0.24515 (+0.00150) | 0.24314 (−0.00051) | 0.24522 (+0.00157) |
| F3 / junio | 0.37821 | 0.37861 (+0.00040) | 0.37730 (−0.00092) | 0.37832 (+0.00011) |

El carry-forward mejora el agregado en los tres folds, pero su ganancia en F3
es pequeña. En F3, U/V pasan de 0.24575/0.16124 a 0.24602/0.16256 con
carry-forward; el alpha fijo da 0.24364/0.16380. La extrapolación de tendencia
no transfiere: pierde en F2 y F3. Todos los factores carry-forward de U/V son
menores que 1, por lo que la regla actúa como contracción (en F3: U=0.902,
V=0.968).

Conclusión: hay una señal preliminar a favor de reducir la amplitud de las
predicciones U/V, pero no se ha demostrado una ventaja específica de adaptación
estacional frente a una contracción fija. La diferencia es pequeña y F3 es el
único fold posterior a la selección de alpha fijo. No justifica por sí sola
una submission ni permite cerrar la brecha pública. Resultados y factores por
fold: `results/2026-12-02/monthly_wind_scale.json`.
