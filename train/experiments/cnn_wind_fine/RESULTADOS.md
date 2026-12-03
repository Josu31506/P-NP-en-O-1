# Modelo viento×terreno a escala fina + incremento (`cnn_wind_fine`)

## Pregunta

Ataque estructural al cuello de U/V: ¿darle a la red el GFS a escala fina
junto al terreno (interacción viento×terreno a 70×35) y predecir el
**incremento WRF−GFS** (target más estacionario) mejora el viento y transfiere
mejor al test?

Motivación del diagnóstico previo (F3, ensamble del especialista):

- El error de viento es de **patrón** (corr U 0.818, V 0.804), no de escala:
  recalibrar mejora solo +0.003 en U/V. `alpha_sweep` ya da alpha=1.
- El GFS remuestreado es **peor que la climatología** (ratio U 1.45, V 1.84,
  T 4.4): gran sesgo de altura/grilla.
- La CNN base codifica a 17×13 y solo ve el terreno al decodificar.

## Diseño

`NetWindFine`: remuestrea los 3 lags de GFS (12 canales) a 70×35, concatena
DEM + 6 derivadas de terreno + hora, y pasa por 3 convs a resolución completa.
Predice el incremento `WRF − baseline` normalizado; al predecir reañade el
baseline. `increment_base` configurable:

- `gfs`: baseline = GFS_up (incremento puro).
- `mix`: baseline = 0.5·GFS_up + 0.5·climatología.
- `clim`: baseline = climatología (equivale al target de anomalía estándar;
  sirve de control de arquitectura).

Reutiliza el loop de `CNN` (target sustituido en `fit`, baseline reañadido en
`predict`). `width=48`, `epochs=30`, `seed=0`.

## Resultados F3 (3h)

| Variante | score_3h | RH | T | U | V |
|---|---:|---:|---:|---:|---:|
| `gfs` (incremento puro) | 0.1637 | 0.686 | 0.726 | 0.952 | 0.982 |
| `mix` (50/50) | 0.1697 | 0.685 | 0.722 | 0.938 | 0.959 |
| `clim` (control arquitectura) | 0.1547 | 0.678 | 0.801 | 0.933 | 0.952 |
| **Especialista (referencia)** | **0.3608** | 0.432 | 0.516 | 0.765 | 0.844 |

La curva de validación del `gfs` sube a 0.199 y **platea en época 21**: no es
underfitting, es límite del enfoque.

### Diversidad (variante `gfs`)

Correlación de error vs especialista: RH 0.562, T 0.662, U 0.762, V 0.827.
Más decorrelacionada que los CNNs (0.87–0.95), pero demasiado débil: al
mezclarla en U/V el ratio **empeora** (w=0.2: U +0.011, V +0.006).

## Conclusión

- **Falla por arquitectura, no por target**: aun con el target estándar
  (`clim`), el Net a resolución completa da 0.155 vs 0.347 de la CNN base.
- Procesar a 70×35 desde la entrada **pierde el contexto de gran escala**. Es
  el mismo patrón de `unet` (0.434 público) y `cnn_sr` (colapso). La mejor
  arquitectura sigue siendo **codificar grueso (17×13) y decodificar fino
  (70×35)**.
- El target de incremento con baseline GFS tampoco ayuda: el sesgo del GFS es
  demasiado grande para corregirlo desde el terreno en 30 épocas.
- El ataque estructural a U/V **no supera al especialista** en ninguna variante.

## Reproducir

```bash
PYTHONPATH=. .venv/bin/python -m train.run_train \
  --model cnn_wind_fine --folds F3 --set epochs=30 --set width=48 \
  --set increment_base=gfs --save-preds --note "wind_fine gfs-increment F3"
```
