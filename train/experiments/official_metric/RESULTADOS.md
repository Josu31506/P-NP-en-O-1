# Métrica oficial con constantes fijas (corrección de escala)

## Qué cambió

La descripción de Kaggle confirma que el score usa **denominadores fijos**,
calculados con la climatología del test completo. Nuestra validación local
dividía por la climatología del fold:

```
score = 1 - mean_v( RMSE_v / C_v )
C = {RH: 25.360, T: 2.0652, U: 2.6776, V: 2.0876}
```

`train/utils/metrics.py` ahora expone `OFFICIAL_CLIM_RMSE`,
`OFFICIAL_HOURS` y `evaluate_official`; `run_train` guarda
`score_official_3h` en cada fold y `score_official_3h_mean` en el resumen.

## Denominadores: F3 vs leaderboard

| Var | Climatología F3 | Constante oficial | Ratio |
|---|---:|---:|---:|
| RH | 24.674 | 25.360 | 0.973 |
| T  | 2.0716 | 2.0652 | 1.003 |
| U  | 2.2179 | 2.6776 | 0.828 |
| V  | 1.8468 | 2.0876 | 0.885 |

La climatología de F3 **subestima** los denominadores de U y V. Por eso el
score local era más pesimista en viento que el leaderboard. La climatología
sobre F3 obtiene 0.078 en escala oficial (en el test real vale 0 por
definición); es un offset del período, no del modelo.

## Re-evaluación F3 (mismas predicciones)

| Modelo | Score fold | Score oficial | RH | T | U | V |
|---|---:|---:|---:|---:|---:|---:|
| climatología | 0.0000 | 0.0779 | 1.000 | 1.000 | 1.000 | 1.000 |
| cnn | 0.2114 | 0.2814 | 0.530 | 0.716 | 0.718 | 0.911 |
| cnn_affine | 0.2184 | **0.2881** | 0.528 | **0.698** | 0.713 | 0.909 |
| spec_base | 0.2840 | **0.3482** | 0.484 | 0.642 | 0.676 | **0.805** |
| spec_affine | 0.2814 | 0.3460 | 0.476 | 0.640 | 0.674 | 0.826 |
| spec x3 (OOF) | 0.3704 | 0.4291 | 0.405 | 0.518 | 0.620 | 0.740 |
| trio 1-seed | 0.3768 | **0.4356** | 0.401 | 0.492 | 0.624 | 0.741 |
| deep_sr | 0.3521 | 0.4129 | 0.419 | 0.518 | 0.641 | 0.770 |

(ratios oficiales; menor es mejor)

## ¿Cambia la composición final?

**No.** La métrica es separable por variable: cada RMSE_v solo se compara con
su propia constante. Minimizar el score equivale a minimizar cada RMSE_v por
separado, así que el ranking dentro de cada variable no cambia al pasar de
climatología-del-fold a constantes fijas.

Lo único que podría cambiar es una decisión que reparta un mismo peso entre
variables. El ensamble final usa `0.5·E + 0.5·trio` en RH/U/V. Barrido de ese
peso común en F3, reoptimizando el agregado:

| Métrica | w óptimo |
|---|---:|
| climatología del fold | 0.45 |
| constantes oficiales | 0.45 |

La curva es plana entre 0.40 y 0.50; `w=0.5` sigue siendo una elección válida.
(Proxy: faltan predicciones OOF multi-seed de `uv` y `rt`; se usaron las
predicciones OOF disponibles.)

## Decisiones cruzadas

- **`cnn_affine`**: con la escala oficial sigue ayudando al CNN débil
  (+0.0067) y sigue empeorando al especialista (−0.0022, pierde en V).
  Se mantiene descartado.
- **`deep_sr`**: su ventaja local no se reproduce (0.4129 < 0.4291 de spec x3)
  y en público restaba −0.022. Se mantiene fuera.
- **Ensamble final**: su `public_score = 0.47892` ya estaba medido con la
  métrica oficial, así que no hay que regenerar la submission. F3 sigue
  siendo el envío #1 y F2 el #2.

## Reproducción

```bash
python -m train.experiments.official_metric.recompute_f3
python -m unittest train.utils.test_metrics -v
```
