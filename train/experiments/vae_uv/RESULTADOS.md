# VAE con especialización para U/V

## Hipótesis

El `vae_per_var` existente ya separa RH, T, U y V, pero usa la misma anchura
32 y latente 8 para todos. Se compararon dos formas de dar más capacidad al
viento:

1. **U/V conjuntos:** RH y T siguen con un VAE individual; un único VAE con
   salida de dos canales predice U y V usando latente compartido de mayor
   capacidad.
2. **U/V independientes y ampliados:** conserva cuatro VAEs independientes,
   pero aumenta solo los modelos U/V a anchura 48 y latente 16.

La comparación usa los mismos folds y seed 0. Se seleccionan épocas con el
holdout interno de cada fold y se evalúa en el segmento externo intacto. Los
valores son score local 3h; no son scores públicos.

## Resultados

| Fold | Arquitectura | Score total | RH | T | U | V |
|---|---|---:|---:|---:|---:|---:|
| F2 | Base: independientes 32/8 | 0.220268 | 0.387635 | 0.337503 | 0.104589 | 0.051344 |
| F2 | U/V conjuntos 48/16 | 0.222804 | 0.387635 | 0.337503 | 0.108661 | 0.057417 |
| F2 | U/V independientes 48/16 | **0.224023** | 0.387635 | 0.337503 | **0.111919** | **0.059036** |
| F3 | Base: independientes 32/8 | 0.350234 | 0.550861 | 0.488140 | 0.226643 | 0.135293 |
| F3 | U/V conjuntos 48/16 | 0.349389 | 0.550861 | 0.488140 | 0.221624 | 0.136931 |
| F3 | U/V independientes 48/16 | **0.352201** | 0.550861 | 0.488140 | **0.231864** | **0.137938** |

Respecto a la base, los modelos U/V independientes 48/16 aumentan el score
total en **+0.003756 en F2** y **+0.001967 en F3**. U y V mejoran en ambos
folds; RH y T quedan exactamente iguales. El modelo conjunto mejora los dos
canales en F2, pero en F3 reduce U lo suficiente para bajar el score total
0.000845 respecto a la base. En estas pruebas, la capacidad adicional parece
útil y mantener expertos separados resulta más estable que compartir el
latente U/V.

## Configuración y corridas

Configuración común: seed 0, `epochs=25`, `batch_size=32`, `beta=1e-4`,
`use_dem=true`, `val_frac=0.15`; las épocas finales se seleccionan por el
procedimiento interno del runner. Los modelos RH/T de ambas variantes usan
anchura 32 y latente 8.

| Variante | Corrida | F2 score 3h | F3 score 3h |
|---|---|---:|---:|
| Base (referencia) | F2 `vae_per_var/2026-12-02/14.20.55`; F3 `vae_per_var/2026-12-01/20.58.31` | 0.220268 | 0.350234 |
| U/V conjuntos, anchura 48, latente 16 | `vae_per_var/2026-12-02/16.13.45` | 0.222804 | 0.349389 |
| U/V independientes, anchura 48, latente 16 | `vae_per_var/2026-12-02/16.26.46` | 0.224023 | 0.352201 |

Comandos reproducibles desde la raíz:

```bash
.venv/bin/python -m train.run_train \
  --model vae_per_var \
  --set joint_wind=true \
  --folds F2,F3 --seed 0 --save-preds \
  --note vae-joint-uv-w48-z16

.venv/bin/python -m train.run_train \
  --model vae_per_var \
  --set wind_width=48 --set wind_latent=16 \
  --folds F2,F3 --seed 0 --save-preds \
  --note vae-separate-uv-w48-z16
```

Los detalles por canal, RMSE, sesgos y épocas están en los directorios de
corrida de `train/history/vae_per_var/`. El modelo admite ambos modos sin
cambiar el nombre registrado ni el formato de salida.

## Conclusión y límites

La prueba más prometedora es la segunda: **mantener U y V separados y ampliar
solo su anchura/latente**. Es una mejora local coherente en dos folds, no una
mejora pública demostrada. Solo se usó seed 0, F1 aún no se ha probado para
esta configuración, y junio no representa todo el test de julio/agosto. No se
generó ni envió una submission.

Siguiente validación prudente: repetir la variante independiente ampliada en
otra seed o en un fold adicional antes de preparar un candidato para Kaggle.
