# Diseño espaciotemporal

## Invariantes de datos

- Predictor GFS por instante: `(17, 13, 4)`; salida WRF: `(70, 35, 4)` con orden `RH,T,U,V`.
- Ventanas causales de 1–24 h: `(N,L,17,13,4)`, tiempo más antiguo primero y el actual al final.
- Solo se emparejan horas exactas. Timestamps duplicados o fuera de orden producen error.
- Las horas ausentes son ceros con `available=False`; no se rellenan con observaciones posteriores ni se repiten automáticamente valores actuales.
- Los objetivos WRF nunca entran en el constructor temporal.
- Las estadísticas de entrada, climatología y escala de anomalía se ajustan sobre índices de entrenamiento del fold.
- Para predecir un periodo futuro, `TemporalCNN` conserva la historia GFS usada en fit y la combina con las entradas de inferencia, sin acceder a objetivos futuros.

## TemporalCNN implementada

1. Concatenar `4L` canales de predictor GFS.
2. Concatenar `L` mapas de máscara de disponibilidad y dos mapas de hora sinusoidal.
3. Aplicar dos convoluciones 2D con GELU sobre la grilla GFS.
4. Remuestrear mediante `grid_sample` a coordenadas WRF.
5. Concatenar los canales Terrain Geometry y ocho mapas espaciales aprendibles.
6. Decodificar anomalías de cuatro variables y añadir la climatología horaria entrenada.

La CNN no tiene mecanismo recurrente: es una concatenación temporal causal. Este diseño es una ablación controlada del contexto de entrada, no una implementación de ConvLSTM, ConvGRU o Conv3D.

## Matriz ejecutada y pendiente

| ID | Ventana | Estado |
|---|---:|---|
| T00 | Control CNN histórica de 3 instantes | Predicciones históricas alineadas, F1/F2 |
| T01 | 3 h + máscaras | Ejecutada, seed 0, F1/F2 |
| T02 | 1 h + máscara | Ejecutada, seed 0, F1/F2 |
| T03 | 6 h + máscaras | Ejecutada, seed 0, F1/F2 |
| T04 | 12 h + máscaras | Ejecutada, seed 0, F1/F2 |
| T05 | 24 h + máscaras | Ejecutada, seed 0, F1/F2 |
| T06 | Revisión HPO trial 26 en mejor ventana | Pendiente |
| ST01 | ConvGRU | Implementado y ejecutado, una configuración/seed, F1/F2 |
| ST02–ST04 | ConvLSTM, Conv3D, atención temporal | No implementados/pendientes |

Configuración T01–T05: width 64, 40 épocas, batch 32, LR 0.002, weight decay 0.0001, seed 0, `terrain_geometry`, `val_frac=0`. Las métricas se calculan sobre horas cada tres horas. Un único seed por ventana no permite afirmar robustez multisemilla.

## Causalidad entre particiones

Los folds son cronológicos. La construcción consulta solo timestamps no posteriores al instante objetivo. En evaluación, las entradas GFS del propio periodo evaluado pueden servir como historia de horas anteriores, pues son predictores disponibles; sus `Y` no se consultan. En inferencia de Kaggle, la fuente debe proveer o permitir reconstruir los lags solicitados. El dataset local no trae metadatos de emisión ni horizonte de pronóstico, por lo que la disponibilidad operativa de 6/12/24 h permanece sin verificar.

## Extensiones no implementadas

ConvLSTM sobre GFS, convolución 3D causal, encoder topográfico independiente, atención ligera, cabezas termodinámica/dinámica, P09 con HPO, validación incremental en F3 y diferencias por bloques de días. Deben incorporarse como experimentos independientes, usando el mismo fold, seed, inputs y presupuesto. ConvGRU se implementó como adaptación propia y quedó por debajo de T01 y E05 individualmente.
