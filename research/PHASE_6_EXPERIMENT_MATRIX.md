# Fase 6 — Matriz de experimentos

| ID | Pregunta | Folds | Semillas | Estado |
|---|---|---|---|---|
| S00 | E05 congelado, modelos seed 0 | F1/F2 y diagnóstico F3 | 0 | Recalculado desde predicciones privadas verificadas/alineadas |
| S01–S04 | Media de semillas por arquitectura | F1/F2; F3 diagnóstico | 0,1,2 | S01/S02 con M1/M2; S03/S04 reutilizan seed 0 y 1/2 entrenadas para F1/F2, y predicciones archivadas para F3 |
| S05 | Pesos originales E05 con M1/M2 promediadas | F1/F2; F3 diagnóstico | 0,1,2 | Ejecutado |
| S06 | Pesos originales E05 con las cuatro arquitecturas promediadas | F1/F2; F3 diagnóstico | 0,1,2 | Ejecutado; F3 incluye predicciones ya archivadas |
| S07 | Peso uniforme entre arquitecturas y media de semillas | F1/F2; F3 diagnóstico | 0,1,2 | Ejecutado |
| S08 | Pesos regularizados por variable | — | — | Diferido; no se ajustaron pesos sobre la evaluación |
| T00–T05 | Ablación causal de ventana de entrada | F1/F2 | 0 | Ejecutada para cinco longitudes; T00 reutiliza salida histórica alineada |
| T06 | Repetir mejores ventanas con HPO trial 26 | — | — | Pendiente |
| ST01 | ConvGRU | F1/F2 | 0 | Ejecutado; una configuración |
| ST02–ST04 | ConvLSTM, Conv3D y atención temporal | — | — | Diferido; no implementado |
| ES02–ES08 | Incorporar temporal/otros modelos a E05 | — | — | Pendiente hasta disponer de candidatos con validación multisemilla |

## Restricciones de interpretación

F1/F2 fueron usados previamente en HPO y selección de E05. F3 se usa solo como diagnóstico de predicciones preexistentes y también está expuesto a decisiones previas. Ningún resultado de esta matriz es un Kaggle score. El score público 0.47077 es un dato reportado por el usuario y no se reenvió ninguna submission.
