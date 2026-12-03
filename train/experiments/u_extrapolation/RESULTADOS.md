# Resultados: diagnóstico de extrapolación de U

Ejecución: `results/20261202_225222/` · folds temporales F1/F2/F3. No se
entrenaron modelos; para test solo se hizo inferencia con checkpoints locales
existentes. No se generó una submission.

## Desplazamiento de la entrada GFS U

La media horaria de U GFS promediada sobre el dominio pasa de **−0.441 m/s**
en train a **−0.867 m/s** en test; las medianas son −0.486 y −0.900 m/s.
Respecto a los percentiles de la media horaria de train (p1=−1.130,
p5=−0.984), en test **32.07%** de las horas queda por debajo de p1 y
**43.06%** por debajo de p5; ninguna queda por encima de p95. El cambio está
concentrado en julio: media −0.923 m/s y 36.49% bajo el p1 de train. Agosto
tiene pocas horas y no representa un bloque comparable.

El 32.07% es una medida de **medias de dominio**, no de cada valor de entrada.
Calculando p1–p99 por celda GFS con todo train, solo **6.09%** de las celdas-
hora de test queda fuera de su intervalo histórico (julio 6.28%; las pocas
horas de agosto 4.73%). Por tanto, sí hay un desplazamiento agregado y más
intenso que en F1–F3, pero no equivale a que un tercio de las entradas
espaciales esté extrapolando.

| Validación | Media GFS U | Horas bajo p1 del prefijo de train | Horas bajo p5 |
|---|---:|---:|---:|
| F1 / abril | −0.441 | 0.65% | 3.89% |
| F2 / mayo | −0.573 | 2.78% | 15.30% |
| F3 / junio | −0.571 | 6.47% | 17.10% |
| Test | −0.867 | 32.07% | 43.06% |

## Desempeño OOF en colas

Se calcularon scores de U con la métrica normalizada respecto de la
climatología del train de cada fold, usando solo horas UTC múltiplo de 3. La
cola inferior se define por debajo del p5 de la media horaria de GFS U
calculado en el prefijo de entrenamiento.

En F3, la cola inferior contiene **41 horas puntuables**, frente a 232 horas
totales:

| Modelo / grupo F3 | Score U 3h | RMSE U | RMSE climatología | Sesgo |
|---|---:|---:|---:|---:|
| `cnn_uv_v2`, todas | 0.225 | 1.719 | 2.218 | −0.138 |
| `cnn_uv_v2`, bajo p5 | 0.302 | 1.791 | 2.565 | −0.016 |
| Specialist width 80 seed 0, todas | 0.232 | 1.704 | 2.218 | −0.038 |
| Specialist width 80 seed 0, bajo p5 | 0.296 | 1.804 | 2.565 | +0.060 |

La RMSE absoluta es algo mayor en la cola baja, pero el score relativo no cae:
la climatología también empeora más en ese subconjunto. No es evidencia de que
la cola mejore causalmente el modelo. Para las observaciones fuera de p1–p99,
F3 solo tiene 16 horas puntuables; F2 tiene 7 y F1 tiene 1. Las colas altas
tienen como máximo 4 horas en F3. Esas muestras pequeñas hacen inestables los
scores extremos. En F2, por ejemplo, el score fuera de p1–p99 es 0.086 con
solo 7 horas.

## Predicciones de test con modelos ya guardados

La media espacial de las predicciones U en test es −1.094 m/s para el promedio
de Specialists seeds 0–2 (miembros: −1.081, −1.074 y −1.128) y −1.085 m/s para
`cnn_uv_v2`. La desviación de las predicciones sobre celdas y horas es 2.81 y
2.73 m/s, respectivamente, cercana a 2.95 m/s de la U WRF de train. Entre
1.65% y 1.90% de las predicciones cae fuera de p1–p99 de la U WRF de train.
Esto no muestra un colapso plano ni una explosión evidente, pero **no mide
exactitud en test**: allí no hay targets WRF.

La correlación entre la media horaria de GFS U y la media horaria predicha es
aproximadamente 0.74–0.76 en test para esos modelos; la pendiente descriptiva
es 1.62–1.72. No parece que las redes ignoren el desplazamiento agregado. Esta
relación temporal no prueba que su respuesta sea correcta fuera del período de
train.

## Conclusión y siguiente paso

- Se confirma el cambio de régimen en la **media de dominio** de U, más fuerte
  en test que en cualquiera de F1–F3.
- La medida por celda reduce la lectura de “extrapolación”: la mayor parte de
  las entradas locales de test permanece dentro de p1–p99 históricos.
- En las colas bajas observadas en validación, los modelos no muestran una
  pérdida clara de score normalizado; la RMSE cruda sube modestamente. No se
  puede trasladar ese resultado sin más al test, cuya cola baja es más intensa.
- Los modelos guardados producen distribuciones parecidas y no se aplanan
  claramente. Sin etiquetas de test, no se puede decidir si el desplazamiento
  de su media es una corrección adecuada o un sesgo.
- **No añadí ni entrené un modelo nuevo.** El diagnóstico no demuestra que
  introducir un camino lineal vaya a mejorar. Una prueba posterior debería
  simular el régimen más severo con validación temporal y reportar a la vez
  score normalizado, RMSE absoluta, sesgo y cantidad de horas por cola.

## Archivos

- `gfs_domain_shift.csv`: medias por hora y porcentajes fuera de umbral.
- `cellwise_ood.csv`: extrapolación GFS U medida celda por celda.
- `oof_tail_metrics.csv`: métricas OOF por fold y cola.
- `prediction_distributions.csv`: distribuciones de predicciones OOF y test.
- `domain_response.csv`: respuesta agregada entre entrada GFS y salida.
- `manifest.json`: fuentes y definiciones de la ejecución.
