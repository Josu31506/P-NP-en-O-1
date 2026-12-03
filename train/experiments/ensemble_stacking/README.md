# Mezcla convexa por canal

Este diagnóstico ajusta pesos distintos para RH, T, U y V con las predicciones
OOF de folds anteriores y los evalúa en un fold cronológicamente posterior.
cada peso está entre 0 y 1 y los pesos de cada canal suman 1. También compara
contra el promedio uniforme, el patrón 50/50 tipo cross-architecture (50 % del
primer miembro y el resto repartido entre los otros; para T conserva solo el
primer miembro), cada miembro individual y la selección discreta del mejor
miembro por canal ajustada en los folds previos.

Las predicciones del fold de ajuste y del fold de prueba deben provenir de
corridas con la misma configuración y semilla. `run_train` guarda las
predicciones con `--save-preds`. Por ejemplo, para regenerar una predicción
F2 se usa el mismo comando/configuración de su corrida F3, cambiando
`--folds F3` por `--folds F2`.

Ejemplo de uso:

```bash
.venv/bin/python -m train.experiments.ensemble_stacking.probe_convex_blend \
  --member specialists cnn_specialists/2026-12-02/13.55.24 cnn_specialists/2026-12-01/23.56.19 \
  --member convlstm convlstm/2026-12-02/14.05.04 convlstm/2026-12-01/20.36.42 \
  --member unet unet/2026-12-02/14.11.42 unet/2026-12-01/20.46.01 \
  --member vae_per_var vae_per_var/2026-12-02/14.20.55 vae_per_var/2026-12-01/20.58.31 \
  --fit-folds F2 --heldout-fold F3 \
  --out train/experiments/ensemble_stacking/results/convex_blend_f2_to_f3.json
```

Los paths de cada miembro son relativos a `train/history/` e identifican las
carpetas de corrida. El script valida configuración, semilla, forma y valores
finitos antes de calcular los pesos. F3 no participa en el ajuste.

`--fit-folds F2 --heldout-fold F3` reproduce la evaluación mayo→junio.
`--fit-folds F1,F2 --heldout-fold F3` entrena los pesos con abril+mayo y
reserva junio. Se puede validar además abril→mayo con
`--fit-folds F1 --heldout-fold F2`; para incluir F1 se especifica una corrida
con `--fit-member NAME F1 RUN` por cada miembro.

Los resultados y los comandos completos de las tres validaciones temporales
están en [`RESULTADOS.md`](./RESULTADOS.md). Ningún candidato de este probe se
envió a Kaggle.

## Alcance

Esto prueba la mezcla convexa entre los modelos listados, no reconstruye
exactamente `hybrid_ens_uv` ni reemplaza la submission `hybrid_crossarch`.
Estas validaciones son diagnósticas: los miembros usan un Specialist de una
sola seed como proxy de la base híbrida. Un resultado favorable aún requeriría
una validación temporal adicional antes de justificar un envío público.
