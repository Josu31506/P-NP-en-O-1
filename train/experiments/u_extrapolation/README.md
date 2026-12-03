# Diagnóstico de extrapolación de U

Este experimento comprueba si el desplazamiento de la media horaria de GFS U
implica degradación de los modelos en validación temporal. Es diagnóstico, no
entrena ni ajusta modelos, no calcula métricas de test (no hay etiquetas WRF) y
no genera una submission.

## Qué mide

- Distribución de la media horaria de U GFS sobre el dominio, comparando train,
  validaciones F1–F3 y test. Los umbrales de cada validación se ajustan solo con
  su prefijo de entrenamiento.
- Fracción de valores test fuera de p1–p99 de train **por celda GFS**, separada
  de la estadística de medias de dominio.
- RMSE, sesgo y score U de predicciones OOF guardadas, por colas baja/alta
  (p5/p95) de la media horaria GFS. El score usa solo horas UTC múltiplo de 3 y
  climatología calculada en el train del fold.
- Distribuciones de predicciones OOF y de inferencia test usando checkpoints ya
  guardados, más la relación descriptiva entre medias horarias de entrada y
  salida.

El score por cola es descriptivo y las horas están autocorrelacionadas; las
colas pequeñas, en especial la superior, no permiten conclusiones precisas. En
test solo se describen entradas y predicciones: sin `Y` no se puede evaluar
exactitud.

## Ejecución

Desde la raíz del repositorio:

```bash
.venv/bin/python -m train.experiments.u_extrapolation.analyze_u
```

Requiere los datos locales y los checkpoints/predicciones indicados en el
`manifest.json`. Cada ejecución crea un directorio con timestamp bajo
`results/`; `--out-dir` permite seleccionar uno explícitamente.
