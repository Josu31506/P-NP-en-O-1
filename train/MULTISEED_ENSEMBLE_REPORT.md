# Ensemble multisemilla — resultados locales

E05 permanece congelado: M1 Geometry 40, M2 CNN HPO trial 26, M3 ResNet trial 11 y M4 Transformer trial 17, todos seed 0. El 0.47077 público fue reportado por el usuario y no se verificó de nuevo en Kaggle. El origen de entrenamiento exacto de los pesos E05 no pudo recuperarse. No se publican ni cambian sus coeficientes.

Se generaron únicamente predicciones faltantes: M1/M2 seeds 1–2 para F1/F2/F3 y M3/M4 seeds 1–2 para F1/F2; para F3 de M3/M4 se reutilizaron archivos compatibles. Antes de combinar, se verificó igualdad exacta de timestamps, verdad y dimensiones.

| Ensamble | F1 | F2 | Media | F3 diagnóstico |
|---|---:|---:|---:|---:|
| S00 E05, seed 0 | 0.157308 | 0.246594 | 0.201951 | 0.378657 |
| S05 pesos E05; M1/M2 media de tres seeds | 0.160842 | 0.246605 | 0.203724 | 0.382227 |
| S06 pesos E05; las cuatro arquitecturas, media de tres seeds | 0.162710 | 0.246608 | 0.204659 | 0.384311 |
| S07 uniforme por arquitectura, media de tres seeds | 0.160268 | 0.243571 | 0.201920 | 0.383307 |

F1/F2 ya participaron en HPO y selección del ensemble; F3 es diagnóstico y no un holdout independiente. En F2 S05/S06 prácticamente empatan con E05. S08, regularización de pesos por variable y comparación por bloques diarios no se ejecutaron.

Las correlaciones de error entre semillas y arquitecturas son altas (aprox. 0.90–0.98 por variable). El promedio reduce algo de varianza, pero el beneficio observado no justifica aún elevar el costo de inferencia ni reemplazar E05. No se extendió a cinco semillas.

La suite de `train/tests` en esta rama terminó con **54 passed**, 1 advertencia de Optuna por el evaluador PedANOVA experimental; `git diff --check` no reportó errores. Las pruebas de bundles realizan importaciones reales dentro de un directorio aislado.

Mediciones CUDA locales: M1 ~11–19 s/fit y ~0.86 GB VRAM; M2 ~65–162 s y ~1.34 GB; M3 ~38–61 s y ~0.47 GB; M4 ~68–115 s y ~0.82 GB. Inferencia por fold tomó ~0.17–0.27 s. Los tiempos dependen del fold/configuración y no incluyen una evaluación operativa de latencia. Los datos, predicciones y manifiestos están excluidos de Git bajo `train/outputs/`.

Comandos:

```powershell
.\.venv\Scripts\python.exe -m train.run_multiseed_predictions --models M1 M2 --folds F1 F2 F3 --seeds 1 2 --device cuda
.\.venv\Scripts\python.exe -m train.run_multiseed_predictions --models M3 M4 --folds F1 F2 --seeds 1 2 --device cuda
.\.venv\Scripts\python.exe -m train.analyze_multiseed_ensemble --folds F1 F2
```

El notebook standalone `train/notebooks/multiseed_ensemble_kaggle.ipynb` permite guardar predicciones individuales y checkpoints opcionales, recuperar predicciones guardadas y promediar primero por seed y luego por arquitectura. Incluye pesos uniformes de ejemplo; no contiene coeficientes E05 privados.
