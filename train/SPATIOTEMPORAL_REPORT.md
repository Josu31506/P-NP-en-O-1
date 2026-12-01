# Experimentos de downscaling espaciotemporal

## Alcance y arquitectura

El módulo procesa una ventana meteorológica causal sobre GFS, remuestrea sus características a WRF con `grid_sample` y decodifica el resultado junto con Terrain Geometry. TemporalCNN y ConvGRU conservan la función objetivo original. ConvLSTM y Conv3D usan también el mismo flujo de ventanas, máscara de disponibilidad, mapeo geográfico y decodificador del terreno.

Las cabezas H01/H02/H03 separan variables por pares o de forma individual. El encoder topográfico experimental codifica las capas estáticas mediante convoluciones antes de la fusión. Las pérdidas L00–L03 comparan objetivos sobre anomalías y RMSE normalizado por escalas calculadas solo en el entrenamiento del fold. El criterio oficial `score_3h` no se modifica.

## Estado de experimentación

Se completaron estudios de ventana temporal, multisemilla, T06 con parámetros HPO, ConvLSTM, Conv3D, cabezas meteorológicas, pérdida por escala y encoder topográfico. Las mezclas temporales se seleccionaron solo en F1/F2; sus coeficientes permanecen locales. El bootstrap pareado usa días contiguos y varios tamaños de bloque. F3 se conserva como diagnóstico porque ya estuvo expuesto a decisiones experimentales.

La evaluación de las variantes de cuatro cabezas se ejecutó después de que H02 mostrara una señal inicial y no aportó evidencia suficiente para reemplazar H00. No se habilitó fusión multiescala o gating del terreno. Los resultados individuales no demuestran generalización ni mejora meteorológica.

## Validación y privacidad

La verificación inicial de la rama espaciotemporal reportó **64 pruebas**; la suite actual incorpora pruebas sintéticas nuevas y su total se informa en el registro de esta fase. La rama multisemilla tenía **54 pruebas** antes de esta consolidación. Las importaciones standalone se ejecutan desde directorios temporales aislados.

Predicciones sin redondear, métricas, artefactos de bootstrap, configuración E05/E07 y coeficientes permanecen bajo `train/outputs/`, ignorado por Git. El informe público no incluye estadísticas derivadas del dataset, pesos, fingerprints ni resultados de competencia. No se afirma una puntuación de Kaggle no verificada.

## Limitaciones

F1/F2 ya se utilizaron para desarrollo o selección; F3 es diagnóstico y no un holdout independiente. El experimento se restringe a la región y resolución disponibles. Las pérdidas L02/L03 calculan RMSE por minibatch, por lo que no equivalen al RMSE calculado sobre todo el conjunto y pueden variar con el tamaño y orden de minibatch. El bootstrap temporal preserva dependencia entre días, pero no sustituye validación geográfica externa.

## Comandos locales

```powershell
.\.venv\Scripts\python.exe -m train.run_t06_m2_comparison
.\.venv\Scripts\python.exe -m train.run_t06_extra_seeds
.\.venv\Scripts\python.exe -m train.run_temporal_architectures
.\.venv\Scripts\python.exe -m train.run_temporal_loss_ablation
.\.venv\Scripts\python.exe -m train.run_terrain_heads
.\.venv\Scripts\python.exe -m train.run_terrain_encoder
.\.venv\Scripts\python.exe -m train.analyze_temporal_blends
.\.venv\Scripts\python.exe -m train.analyze_temporal_e07
.\.venv\Scripts\python.exe -m train.bootstrap_temporal_blends
```

Para Kaggle, S06 utiliza `EXPERIMENT="S06"`, `MODE="train"`, `SAVE_INDIVIDUAL_PREDICTIONS=True` y el mapa preset de seeds 0, 1, 2 para M1–M4. Activa `USE_PRIVATE_E05_WEIGHTS=True` y carga localmente la matriz 4×4 `weights_fit_jointly_F1_F2` desde el archivo privado `train/outputs/terrain_ensemble/frozen_ensemble_configs.json`; el notebook publicado conserva pesos uniformes ilustrativos y no contiene esos coeficientes.
