# Fase 6 — Informe de experimentos ejecutados

## Estado y reproducibilidad

E05 se conserva como referencia congelada (M1 Geometry 40, M2 HPO trial 26, M3 ResNet trial 11 y M4 Transformer trial 17, seed 0). Sus pesos exactos y provenance están en artefactos locales ignorados por Git. La puntuación pública 0.47077 es reportada por el usuario; no se validó Kaggle. El commit de entrenamiento que originó esos pesos no pudo recuperarse. No se sustituyó E05 por E07 ni se publicaron pesos, predicciones o checkpoints.

Las nuevas predicciones se almacenan en `train/outputs/multiseed_ensemble/` y `train/outputs/temporal_windows/`; ambos directorios están ignorados. Los scripts permiten omitir resultados ya existentes y vuelven a verificar la identidad de datos/configuración antes de reutilizar predicciones.

## Ensemble multisemilla

Se completaron semillas 1 y 2 faltantes para M1/M2 en F1, F2 y F3, y para M3/M4 en F1/F2. Para F3 de M3/M4 se reutilizaron predicciones históricas disponibles. Las comparaciones verificaron alineación exacta de timestamps/verdad antes de combinar.

| Combinación | F1 | F2 | Media F1/F2 | Cambio frente a E05 local |
|---|---:|---:|---:|---:|
| S00 E05 seed 0 | 0.157308 | 0.246594 | 0.201951 | — |
| S05 pesos E05; M1/M2 media de 3 seeds | 0.160842 | 0.246605 | 0.203724 | +0.001773 |
| S06 pesos E05; M1–M4 media de 3 seeds | 0.162710 | 0.246608 | 0.204659 | +0.002708 |
| S07 uniforme por arquitectura, 3 seeds | 0.160268 | 0.243571 | 0.201920 | −0.000031 |

En F2, la ganancia de S05/S06 es prácticamente nula; la mejora media proviene principalmente de F1. F3 diagnóstico dio E05 0.378657, S05 0.382227, S06 0.384311 y S07 0.383307. No constituye un holdout independiente ni se usa para reajustar pesos. S01/S02/S03/S04 (arquitecturas individuales promediadas) se guardan en resultados privados.

La correlación de errores entre seeds/arquitecturas fue alta (aproximadamente 0.90–0.98 por variable), de modo que el promedio reduce variabilidad solo modestamente. S08, intervalos pareados por bloques diarios y optimización incremental ES quedan pendientes. No se amplió a cinco seeds: F2 no mostró ganancia marginal relevante.

## Ablación de ventanas temporales

Se ejecutó la configuración solicitada en CUDA: width 64, 40 épocas, batch 32, LR 0.002, weight decay 0.0001, seed 0, `terrain_geometry`, `val_frac=0`. El score es `score_3h`, con las horas cada tres horas. T00 usa la predicción histórica ya calculada; se verificó alineación de timestamps antes de puntuarla.

| ID | Horas | Parámetros | F1 | F2 | Media | Ajuste s F1/F2 | VRAM máxima aprox. |
|---|---:|---:|---:|---:|---:|---:|---:|
| T00 control histórico | 3 instantes; repetición histórica | 147,412 | 0.121621 | 0.215730 | 0.168675 | reutilizado | no registrado |
| T01 | 3 + máscara | 149,140 | 0.130380 | 0.216398 | **0.173389** | 11.0 / 15.4 | 0.95 GiB |
| T02 | 1 + máscara | 143,380 | 0.131294 | 0.211274 | 0.171284 | 9.4 / 15.3 | 0.95 GiB |
| T03 | 6 + máscaras | 157,780 | **0.134224** | 0.212020 | 0.173122 | 9.6 / 15.8 | 0.96 GiB |
| T04 | 12 + máscaras | 175,060 | 0.104136 | 0.187006 | 0.145571 | 9.8 / 17.1 | 0.97 GiB |
| T05 | 24 + máscaras | 209,620 | 0.071445 | 0.176391 | 0.123918 | 10.7 / 18.3 | 0.99 GiB |

La ventana de 3 h superó al control en 0.0047 de media; 6 h quedó 0.00027 por debajo de T01. T01 fue mejor que T00 en ambos folds, pero seed 0 y la selección sobre F1/F2 no permiten inferir generalización. 12 y 24 h deterioraron el score. La inferencia por fold tomó aproximadamente 0.12–0.30 s en la GPU medida; T01 usó ~1.02 GB de VRAM asignada en su pico reportado.

La grilla tiene 2,935 timestamps de train y 792 de test. Los timestamps están ordenados, pero los datos contienen cortes de hasta 122 h. En la evaluación F1, ventanas completamente disponibles fueron 97.89% (3 h), 94.98% (6 h), 89.14% (12 h) y 79.09% (24 h); F2 tuvo 99.72%, 99.30%, 98.47% y 96.80%. Las máscaras evitan imputar estados desconocidos, pero no modelan la hora de emisión ni horizonte GFS porque esa metadata no está en el dataset.

## Primer modelo espaciotemporal y combinación incremental

Se implementó ConvGRU sobre la grilla GFS, con encoder compartido, compuertas 3×3, estado oculto espacial, máscara que impide avanzar en timestamps faltantes y salida compatible con el decoder de `TemporalCNN`. Se evaluó la configuración fija width 64/40 épocas/batch 32/LR 0.002/seed 0/ventana 3 h en F1/F2.

| Modelo | F1 | F2 | Media | Parámetros | Fit F1/F2 | VRAM pico |
|---|---:|---:|---:|---:|---:|---:|
| ConvGRU | 0.113227 | 0.213714 | 0.163470 | 364,180 | 18.3 / 27.5 s | 1.05 GB |

Quedó debajo de TemporalCNN T01 (0.173389 media) y del E05 local (0.201951). Su error fue menos correlacionado con E05 (0.89–0.94 por variable); una mezcla exploratoria con 20% ConvGRU dio 0.160380 en F1 y 0.250586 en F2. Ese coeficiente se examinó en los mismos folds usados en selección; es optimista y no se validó en F3. No se recomienda ni se publica una matriz nueva de pesos.

## Multisemilla y costo

M1/M2 F1/F2 seeds 1/2 y F3 seeds 1/2 entrenados; M3/M4 F1/F2 seeds 1/2 entrenados. Los entrenamientos duraron aproximadamente 11–19 s por M1, 65–162 s por M2 según fold, 38–61 s por M3 y 68–115 s por M4. VRAM observada fue ~0.86 GB (M1), ~1.34 GB (M2), ~0.47 GB (M3) y ~0.82 GB (M4); valores exactos están en manifiestos privados. Inferencia por fold fue de ~0.17–0.27 s. E05 conserva una sola predicción por arquitectura, por eso la reducción de inferencia de combinar varias seeds no es gratuita.

## Interpretación y decisiones

- No hay evidencia suficiente para reemplazar E05 o enviar nuevas submission weights.
- S06 mejora el promedio local de F1/F2, pero la mejora F2 es casi cero y los errores de seeds son correlacionados; el tamaño de muestra efectivo es menor que el número de celdas de grilla.
- T01 es el candidato de ventana inicial para reevaluar con seeds 1 y 2 y con la configuración HPO M2. No hay comparación de bloques diarios ni validación Kaggle.
- ConvGRU se ejecutó con una configuración y seed; ConvLSTM, Conv3D, cabezas meteorológicas separadas, encoder topográfico nuevo, P09/HPO y evaluación incremental en F3 permanecen pendientes.
- F4 y scores Kaggle no se inventaron.

## Comandos de continuación

```powershell
.\.venv\Scripts\python.exe -m train.run_multiseed_predictions --models M1 M2 --folds F1 F2 F3 --seeds 0 1 2 --device cuda
.\.venv\Scripts\python.exe -m train.analyze_multiseed_ensemble
.\.venv\Scripts\python.exe -m train.run_temporal_screen --windows 3 6
```

Las siguientes tareas prioritarias son: añadir seeds 1/2 para T01 y T03; repetir T01 con M2 trial 26; evaluar incertidumbre pareada por días; verificar las fuentes operativas GFS; implementar y comparar una sola variante recurrente/Conv3D antes de extender el ensemble.

## Verificación de software

En la rama espaciotemporal: `pytest train/tests -q --tb=short` terminó con **64 passed**, 1 advertencia de Optuna por un evaluador experimental; `git diff --check` terminó sin errores. Los tests de ventanas, TemporalCNN/ConvGRU, checkpoint e importación aislada están incluidos. En la rama multisemilla, antes de separar los cambios temporales, la suite reportó **68 passed** con la misma advertencia.
