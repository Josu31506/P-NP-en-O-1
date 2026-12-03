# Robustez de CNN Specialists

Este directorio contiene pruebas sobre F3 (junio), manteniendo fija la
arquitectura `cnn_specialists` width64 y el protocolo de puntuación local.
No se genera una submission.

## Pruebas incluidas

- **Selección por canal:** en `ensemble_stacking/probe_convex_blend.py` se
  selecciona el miembro con menor RMSE de entrenamiento, por variable, y se
  mide esa selección en el fold posterior. Se compara con el promedio uniforme
  y el blend convexo aprendido.
- **Bagging temporal:** se remuestrean bloques contiguos de siete días con
  reemplazo; cada miembro conserva la configuración y el presupuesto de épocas
  usados por sus corridas de seed comparables. Los tres modelos se promedian y
  se comparan con el promedio de tres seeds entrenadas con todos los datos.
- **Regularización:** ruido de entrada (0.05 en features normalizados),
  `Dropout2d(0.1)`, mixup (`alpha=0.2`) con muestras de la misma hora UTC y
  weight decay `1e-3` se prueban individualmente. Cada variante usa las épocas
  por especialista seleccionadas previamente en F3, sin una nueva selección
  contra el mes retenido.

Las pruebas de bagging y regularización son experimentos exploratorios en F3,
un fold ya utilizado en otras iteraciones. No son evidencia independiente ni
prueba directa de mejora en test público.

## Ejecución

Desde la raíz del repositorio:

```bash
.venv/bin/python -m train.experiments.cnn_robustness.run_ablation --mode all
```

Para acotar o reanudar por familia:

```bash
.venv/bin/python -m train.experiments.cnn_robustness.run_ablation --mode bagging
.venv/bin/python -m train.experiments.cnn_robustness.run_ablation --mode regularization
```

Por defecto, cada ejecución escribe el JSON con métricas y configuración en
un directorio timestamped bajo `results/`.

Los resultados y la interpretación están en
[`RESULTADOS.md`](./RESULTADOS.md).
