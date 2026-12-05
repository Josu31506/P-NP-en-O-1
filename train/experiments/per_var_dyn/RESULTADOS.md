# Expertos dedicados por variable (F6–F9)

## Hipótesis

La métrica oficial es separable por variable:

```
score = 1 - mean_v(RMSE_v / C_v)
C = {RH: 25.360, T: 2.0652, U: 2.6776, V: 2.0876}
```

Cada variable aporta 1/4 del score, así que la forma correcta de "optimizar la
métrica" no es reponderar una pérdida multivariable (eso relega RH), sino
**entrenar un experto por variable** y mezclarlo con el ensamble existente.

## Receta del experto

`cnn_uv_v2` con:

- `out_vars=(VAR,)` — una sola variable
- `n_lags=6` (6 h de contexto; el ensamble base usa 3)
- `use_div_vort=True`, `use_advection=True`
- `width=96`, `epochs=16`, `val_frac=0`, `official_metric=True`
- seeds 0, 1, 2 (media de las tres)

El resto de canales de salida es climatología y se descarta; solo se usa el
canal de la variable.

## Resultados (score público, métrica oficial)

| Envío | Cambio | Público | Δ vs F3 |
|---|---|---:|---:|
| F3 | ensamble base (spec/uv/rt ×3 + trío ×3) | 0.47892 | — |
| F4 mix | + `uv` con pérdida 1/C mezclado 50/50 | 0.47950 | +0.00058 |
| F6 | + V dedicada 0.5 | 0.48207 | +0.00315 |
| F6b | + V dedicada 0.7 | 0.48114 | +0.00222 |
| F6c | + V dedicada 0.4 | 0.48212 | +0.00320 |
| F7 | + U dedicada 0.4 | 0.48431 | +0.00539 |
| F8 | + T dedicada 0.4 | 0.48647 | +0.00755 |
| **F9** | **+ RH dedicada 0.4** | **0.48855** | **+0.00963** |

Peso 0.4 = `final = 0.6 * base + 0.4 * experto`. En V el óptimo medido es
0.4 (0.48212) y 0.5 da 0.48207; 0.7 satura (0.48114). La curva es plana
entre 0.4 y 0.5.

## Por qué la pérdida 1/C multivariable no funciona

Medición aislada de `uv_v2` en F3 (seed 0, 9 épocas):

| Pérdida | Score oficial | RH ratio | U ratio | V ratio |
|---|---:|---:|---:|---:|
| uniforme | **0.4163** | 0.419 | 0.663 | 0.767 |
| × `1/C_v` | 0.4001 | 0.495 | 0.659 | 0.760 |

Mejora U/V pero destruye RH: el gradiente pondera más T y V y el modelo deja
de ajustar RH. Especializar evita el conflicto.

## Reproducción

```bash
# experto por variable (VAR en RH, T, U, V)
# script: train/experiments/per_var_dyn/train_dyn_var.py
PYTHONPATH=. .venv/bin/python train/experiments/per_var_dyn/train_dyn_var.py V 6 16 96

# ensamble: build_submission.py (usa los .npy de testpred_*)
PYTHONPATH=. .venv/bin/python train/experiments/per_var_dyn/build_submission.py
```

## Riesgos

- Los pesos 0.4 se eligieron sobre el 30 % público; el privado es el 70 %.
  La diferencia 0.4 vs 0.5 es 0.00005, dentro del ruido, así que el riesgo de
  sobreajuste del peso es bajo.
- El ensamble base no cambió: todas las ganancias vienen de añadir diversidad
  por variable, no de reemplazar la base.

## Siguiente paso

Expertos con `n_lags=12` (contexto de 12 h) para U/V, y luego T/RH, para
aportar diversidad temporal y reducir varianza de los expertos de 6 h.

## Expertos de 12 h y mezcla de escalas (F10)

Misma receta con `n_lags=12`. La base se reconstruyó desde el CSV versionado
`submission_final_crossarch_multiseed.csv` (el reboot borró los `.npy` de `/tmp`;
ahora los artefactos viven en `train/artifacts/preds/`, ignorado por git).

| Configuración | Público |
|---|---:|
| 12 h, peso 0.4 | 0.48955 |
| 12 h, peso 0.5 | 0.48972 |
| 12 h, peso 0.6 | 0.48888 |
| 6h 0.25 + 12h 0.25 | 0.49146 |
| **6h 0.25 + 12h 0.30** | **0.49171** |
| 6h 0.25 + 12h 0.35 | 0.49171 |

La mezcla de dos escalas temporales supera a cualquiera sola y cruza el 0.49.
El peso total satura en ~0.55-0.60. Diferencias <0.0003 son ruido del público.

## Artefactos

- `train/artifacts/preds/` (ignorado por git): `testpred_<var>_l6_s*.npy`,
  `testpred_<var>_l12_s*.npy`, `F3_repo.csv`, submissions finales.
- Regenerar: `train_dyn_var.py VAR NLAGS` y `build_submission.py SALIDA W6 W12`.

## Tercera escala (24 h) y capacidad (F11)

| Configuración | Público |
|---|---:|
| F10 (6h 0.25 + 12h 0.30) | 0.49171 |
| F11: U/V con 6h 0.20 + 12h 0.25 + 24h 0.10 | 0.49207 |

La tercera escala aporta +0.00036: real pero pequeño. El blending de pesos está
agotado; la brecha con el leaderboard (mediana 0.5031, líder 0.5340) es de
capacidad de modelo, no de mezcla.

Siguiente apuesta: expertos T y V con width 128 y 20 épocas (vs 96/16) y 3 seeds.

## Pesos guardados de las 30 redes expertas

`models/experts/<var>/l{6,12,24}_w*_e*/seed{0,1,2}.pt` (+ `.onnx` y `.stats.npz`):

- 6 h: RH, T, U, V — w96, 16 ép.
- 12 h: RH y U w96/16; T y V w128/20 (las del F12).
- 24 h: U y V — w96, 16 ép.

Regenerar: `MODEL_OUT=models/experts python train_dyn_var.py VAR LAGS EPOCHS WIDTH`.
Las predicciones nuevas de 6 h/24 h se escribieron en `train/artifacts/preds/v2/`
para no sobrescribir las del F12; el respaldo completo está en
`train/artifacts/preds/legacy_f12/`.
