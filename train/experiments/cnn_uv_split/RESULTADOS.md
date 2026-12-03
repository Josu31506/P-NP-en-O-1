# Separación de expertos U y V

## Pregunta

Comprobar si entrenar U y V con CNNs de una sola salida mejora el experto
conjunto U/V de `cnn_specialists`, manteniendo el resto de la configuración.

## Protocolo

- Validación temporal F1, F2 y F3, con los mismos intervalos y targets.
- `width=64`, `epochs=25`, `batch_size=32`, `lr=0.002`,
  `weight_decay=0.0001`, `val_frac=0.15`, `seed=0`.
- Referencia conjunta: `cnn_specialists`, corrida
  `train/history/cnn_specialists/2026-12-01/01.41.59`.
- Experto U independiente: `cnn_single_var`, corrida
  `train/history/cnn_single_var/2026-12-02/10.22.10`.
- Experto V independiente: corrida previa comparable
  `train/history/cnn_single_var/2026-12-01/07.59.02`.

El score combinado de la variante se reconstruyó sustituyendo los ratios de
U y V del modelo conjunto por los de sus respectivos modelos independientes,
manteniendo RH y T del modelo conjunto. Las ventanas de validación y los
1,661,100 elementos pooled de las tres corridas coinciden. No es una
submission ni una evaluación en el leaderboard.

## Score por canal (horas 3h)

Cada celda muestra `score del experto conjunto → score independiente`.

| Fold | U | V | Score total conjunto → U/V separados |
|---|---:|---:|---:|
| F1 | 0.1700 → 0.1879 | 0.0533 → 0.0517 | 0.1082 → 0.1122 |
| F2 | 0.1194 → 0.1098 | 0.0713 → 0.0565 | 0.2298 → 0.2237 |
| F3 | 0.2278 → 0.2289 | 0.1492 → 0.1418 | 0.3546 → 0.3530 |
| Pooled | U: 0.1748 → 0.1762 | V: 0.0984 → 0.0894 | **0.27576 → 0.27387** |

El score por canal es `1 - RMSE(modelo) / RMSE(climatología)`. El score total
pooled es `1 - media(ratios pooled por canal)`.

## Conclusión

- **Separar ambos canales no ayuda**: el score combinado pooled baja `0.00189`.
- **V separado es peor en los tres folds**, con mayor deterioro en F2.
- **U separado es irregular**: mejora F1 y F3 por poco, empeora F2. Al
  conservar el U/V conjunto para V y sustituir solo U, la ganancia pooled
  estimada sería apenas `+0.00035`.
- No hay evidencia suficiente para cambiar el modelo o crear una submission.
  La pequeña mejora pooled de U merece, como máximo, una prueba posterior en
  un ensamble completo antes de considerarla.

## Reproducir U independiente

```bash
PYTHONPATH=. .venv/bin/python -m train.run_train \
  --model cnn_single_var \
  --set target_var=U \
  --seed 0 \
  --folds F1,F2,F3 \
  --note uv-expert-split-u
```
