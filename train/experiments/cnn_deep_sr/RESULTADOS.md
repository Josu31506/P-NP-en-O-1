# Backbone de super-resolución profundo (`cnn_deep_sr`)

## Pregunta

¿Una representación nueva del decodificador —más profunda y entrenada más
tiempo— cambia la estructura del error lo suficiente para acercarse a 0.5?
Motivación: el `cnn_sr` previo (dilataciones 1/2/4/8 a 70×35) colapsó
(score_3h F3 0.2823 vs CNN base 0.3467) porque destruyó la componente de gran
escala que la CNN captura.

## Diseño

`NetDeepSR` = **camino base idéntico al `Net` de la CNN** (encoder 17×13 →
`grid_sample` → decoder con DEM + campo estático) **+ rama de refinamiento
residual a 70×35** con dilataciones moderadas (1,2,1,2). La última capa de la
rama está inicializada en cero, así que al inicio `salida = base` y el
refinamiento solo puede sumar si reduce la pérdida. Contrato idéntico a `CNN`
(reusa todo el entrenamiento). 342k parámetros.

## Protocolo

- `width=64`, `refine_width=48`, `dilations=(1,2,1,2)`, `epochs=30`,
  `batch_size=32`, `lr=0.002`, `weight_decay=1e-4`, `val_frac=0.15`, `seed=0`.
- Validación temporal F1/F2/F3 con selector de holdout + refit (protocolo
  `pooled_refit_oof_rmse_v1`).
- Corrida: `train/history/cnn_deep_sr/2026-12-03/11.04.54`.

## Resultados

### Score por fold (3h)

| Fold | score_3h | RH | T | U | V |
|---|---:|---:|---:|---:|---:|
| F1 | 0.1310 | 0.150 | 0.131 | 0.183 | 0.060 |
| F2 | 0.2284 | 0.399 | 0.329 | 0.120 | 0.066 |
| F3 | 0.3521 | 0.570 | 0.483 | 0.226 | 0.130 |

Comparación F3 contra CNN base: **0.3521 vs 0.3467 → +0.0054**, sin colapso.
Ratio F3: RH 0.430, T 0.517, U 0.774, V 0.871 (CNN base: 0.439/0.518/0.782/0.874).
Mejora RH/U/V, T casi igual.

### Diversidad de error (F3)

Correlación de error de `deep_sr` vs otros miembros (por variable):

| vs | RH | T | U | V |
|---|---:|---:|---:|---:|
| convlstm | 0.878 | 0.917 | 0.938 | 0.942 |
| unet | 0.804 | 0.825 | 0.884 | 0.888 |
| vae_per_var | 0.830 | 0.863 | 0.916 | 0.924 |
| fno | 0.793 | 0.837 | 0.894 | 0.889 |
| cnn_terrain | 0.898 | 0.927 | 0.942 | 0.944 |

Alta correlación (0.80–0.94): es "más de lo mismo" en U/V. La diversidad útil
está en **T** (correlaciones 0.82–0.93 pero con señal complementaria).

### Aporte a ensambles (F3)

- `mean(convlstm,unet,vae)` = 0.3767 → `+deep_sr` = **0.3788** (+0.0021).
- Ensamble del especialista (3 seeds) = 0.3703 → `0.7*spec+0.3*deep_sr` = **0.3741** (+0.0038); el grueso en T (ratio 0.516→0.509) y RH.
- Crossarch proxy (T=spec, RH/U/V=.5 spec+.5 cross) = 0.3762:
  - `+deep_sr` solo en T (w=0.3) = **0.3779** (+0.0017).
  - `+deep_sr` en T (0.3) y RH (0.2) = **0.3782** (+0.0020).

## Conclusión

- La representación nueva **funciona** (supera a la CNN base sin colapsar),
  pero su error está demasiado correlacionado con los CNNs existentes.
- Aporte marginal al incumbente: **~+0.002 F3**, casi todo en **T**, que es
  justo el canal que el crossarch excluyó. Como los deltas F3→público
  transfieren ~1:1 (verificado con crossarch +0.0044→+0.0042), esto valdría
  ~+0.002 público → ~0.4806. **Por debajo del umbral de envío (≥0.01).**
- No cambia el techo: el cuello sigue en U/V, y todas las arquitecturas CNN
  comparten ese error (corr 0.87–0.95).

## Reproducir

```bash
PYTHONPATH=. .venv/bin/python -m train.run_train \
  --model cnn_deep_sr --folds F1,F2,F3 --set epochs=30 \
  --save-preds --save-models --note "deep_sr full 3 folds seed0"
```
