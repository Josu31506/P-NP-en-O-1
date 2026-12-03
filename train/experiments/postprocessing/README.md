# Correctores del ensamble CNN

`run_correctors.py` reutiliza las predicciones OOF de `hybrid_ens` guardadas en
`/tmp/opencode/ens_cache`; no vuelve a entrenar sus seis modelos base. Requiere
las salidas de F1, F2 y F3, junto con los targets, tiempos y climatologías.

Compara tres correctores residuales:

1. Ridge por variable, con regularización y contracción seleccionadas en F2.
2. LightGBM por variable, con early stopping en F2 y contracción seleccionada allí.
3. CNN espacial pequeña, con época y contracción seleccionadas en F2.

Los correctores se ajustan en F1 para escoger sus hiperparámetros, se vuelven a
ajustar con F1+F2 y la comparación final se reporta en F3. De este modo F3 no
participa en la selección. Los resultados incluyen el baseline F3 de
`hybrid_ens` y se escriben en `results/2026-12-02/correctors.json`.

Desde la raíz del repositorio:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.postprocessing.run_correctors
```

Para comprobar alpha Ridge por canal y la estabilidad espacial/horaria del
residuo entre folds, sin repetir LightGBM ni la CNN:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.postprocessing.probe_ridge_alpha_stability
```

Para probar la corrección solo en T y, si mejora, añadir RH/U/V de a uno:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.postprocessing.probe_channel_ablation
```

Para extender el barrido de alpha de Ridge usando únicamente el score de T en
F2 para seleccionar el alpha:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.postprocessing.probe_t_alpha_sweep
```

Para analizar si queda señal lineal de GFS U/V en los residuos OOF de U/V:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.postprocessing.probe_wind_residual_correlations
```

Para estimar una escala de anomalía independiente por canal y medirla en el
siguiente fold temporal, sin reentrenar modelos:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.postprocessing.probe_channel_anomaly_scale
```

La escala de F2 se ajusta con F1; la de F3 con F1+F2. Solo se incluyen series
con configuración y seed compatibles entre folds. Los resultados no validan
automáticamente el ensemble público, cuya caché OOF no está disponible.
