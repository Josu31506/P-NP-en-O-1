# Análisis de anomalías de V y features derivadas

Este experimento amplía la auditoría descriptiva de `v_downscaling`. No implementa ni ajusta modelos, no calcula un score predictivo y no crea predicciones.

## Qué mide

- Correlación entre features de entrada y anomalías de V WRF por hora del día y celda.
- Correlación entre anomalías de las features GFS y anomalías de V WRF. La climatología de las features se calcula dentro de cada fold usando solo sus horas de entrenamiento con lags `t-1` y `t-2` presentes. La climatología de Y usa únicamente etiquetas del train del fold.
- Cobertura de ventanas temporales completas para cada partición y lista de saltos temporales. Las filas con lags faltantes se excluyen de las correlaciones que usan las ventanas; así no se confunde el relleno por persistencia de `make_windows` con una observación real de los lags.
- Asociación espacial entre relieve/coordenadas y estadísticas de los residuos V de validación. Es una medida descriptiva entre celdas, no una atribución causal.
- Correlación entre anomalías de las cuatro variables objetivo.

Reutiliza las features de la auditoría anterior: interpolación bilineal y esquinas GFS, viento vectorial, unidad/dirección, componentes respecto a pendiente, cambios y aceleración temporal, gradientes, divergencia, vorticidad, relieve, coordenadas y ciclo horario/anual.

## Ejecución

Desde la raíz del repositorio:

```bash
python3 -m train.experiments.v_residual_features.analyze_v_residuals
```

Por defecto analiza F1–F3. F4 se puede incluir explícitamente, pero se solapa con F3 y es solo diagnóstico:

```bash
python3 -m train.experiments.v_residual_features.analyze_v_residuals --folds F1,F2,F3,F4
```

Los archivos se guardan bajo `results/<timestamp>/`. `RESULTADOS.md` queda reservado para documentar e interpretar la salida real de una ejecución.

## Salidas

- `feature_anomaly_correlations.csv`: correlaciones de feature cruda/anomalía con V anómala, por fold y partición.
- `terrain_residual_correlations.csv`: relación espacial de relieve con media firmada, media absoluta y RMS del residuo V.
- `variable_correlations.csv`: correlación entre variables objetivo en valores crudos y anomalías.
- `lag_coverage.csv`, `time_gaps.csv`: cobertura de lags y horas ausentes.
- `data_audit.csv`, `manifest.json`: rangos/calidad general y parámetros del análisis.

Las correlaciones son exploratorias: las celdas vecinas y horas consecutivas están autocorrelacionadas, y una asociación baja por sí sola no descarta interacciones no lineales. Las features estáticas, temporales y dinámicas aparecen juntas; para inferencias, priorizar `pearson_feature_anomaly_vs_v_anomaly` y revisar las familias de features con cautela.
