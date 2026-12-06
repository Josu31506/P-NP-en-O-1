# Ensamble final multi-seed (`final_crossarch_multiseed`)

## Resultado

**Público = 0.47892** (ref Kaggle `59316008`), **supera el protegido 0.47861**
por `+0.00031`. Es el mejor score reproducible del equipo.

## Composición

Base `E` (todo multi-seed):

| Var | Miembros |
|---|---|
| RH | `clip(mean(spec_e18 s0-2, uv s0-2), 0, 100)` |
| T  | `mean(uv s0-2, rt s0-2)` |
| U  | `mean(spec_e18 s0-2)` |
| V  | `mean(spec_e18 s0-2, uv s0-2)` |

Trío crossarch (multi-seed):

`trio = mean(convlstm s0-2, unet s0-2, vae_per_var s0-2)`

Final:

- RH, U, V = `0.5·E + 0.5·trio` (RH recortada a [0,100])
- T = `E` (el trío empeora T)

## Ablación pública (todos enviados hoy)

| Envío | Público | Δ |
|---|---:|---:|
| **F3 multi-seed completo** | **0.47892** | **+0.00031** vs protegido |
| F2 base multi-seed + trío 1-seed | 0.47811 | −0.00081 |
| F crossarch trío 1-seed | 0.47678 | −0.00214 |
| E base multi-seed sin trío | 0.47160 | −0.00732 |
| width80 (archivo superviviente) | 0.47155 | −0.00737 |
| A = F + deep_sr | 0.45522 | −0.02370 |
| B = greedy + deep_sr | 0.45280 | −0.02612 |

## Aprendizajes

- **`deep_sr` resta −0.022 en público** aunque mejore en F3: descartado.
- El **trío crossarch transfiere** (+0.005 sobre la base).
- El **multi-seed del trío** aporta +0.0008 (reducción de varianza, no ajuste de señal).
- El incumbente original no se reproducía porque sus `weights.pt` supervivientes
  eran refits de **una seed**, mientras el original era multi-seed.

## Métrica oficial

El `public_score` ya está en la escala real de Kaggle
(`1 - mean_v(RMSE_v / C_v)` con `C` fijo). La validación local usaba la
climatología del fold; al recalcular F3 con las constantes oficiales el orden
por variable no cambia (la métrica es separable). Ver
`train/experiments/official_metric/RESULTADOS.md`. La composición final no se
modifica.

## Reproducción

- `spec_e18`: `cnn_specialists(width=64, epochs=18, val_frac=0.0, seed=0/1/2)`.
- `uv_v2`: `cnn_uv_v2(width=64, epochs=9, val_frac=0.0, v_loss_weight=1.25, out_vars=RH,T,U,V, seed=0/1/2)`.
- `rt_anomaly`: `cnn_rt_anomaly(width=64, epochs=9, val_frac=0.0, out_vars=RH,T, seed=0/1/2)`.
- `convlstm`: `convlstm(width=64, epochs=23, val_frac=0.0, seed=0/1/2)`.
- `unet`: `unet(width=32, levels=3, epochs=25, val_frac=0.0, seed=0/1/2)`.
- `vae_per_var`: `vae_per_var(width=32, latent=8, epochs=20, val_frac=0.0, seed=0/1/2)`.

Scripts de construcción: `/tmp/opencode/build_trio_multiseed.py`. Predicciones de
test crudas en `/tmp/opencode/testpred_*.npy` (no versionadas).

## Pesos del pipeline completo (2026-12-05)

Se reentrenó la base con sus **3 seeds** y se guardaron los pesos de las **48
redes** del F12 (`models/base/` + `models/experts/`), que antes solo existían
como predicciones en `/tmp`.

- Base: 6 arquitecturas × 3 seeds (receta F3 de arriba).
- Expertos: 6 h (RH,T,U,V), 12 h (RH,U w96; T,V w128), 24 h (U,V) × 3 seeds.
- ONNX autocontenido + estadísticas `.npz` para servir desde JS/otros lenguajes.

**Validación de fidelidad**: se reconstruyó la submission solo desde los pesos
(`build_from_models.py --recipe f12`) y se comparó con el CSV original del F12:

| Var | RMSE diferencia | Correlación |
|---|---:|---:|
| RH | 0.336 | 0.99987 |
| T | 0.000 | 1.00000 |
| U | 0.107 | 0.99925 |
| V | 0.074 | 0.99951 |

La base sola reproduce el CSV base del repo con RMSE ≤ 0.13 y medias idénticas
(T/U/V exactas a 3 decimales). El pipeline es portable y fiel; la diferencia
restante viene del no-determinismo de CPU al reentrenar.

Detalle técnico: `np.mean(..., axis=0)` en float32 sobre ejes de ~2M elementos
acumula error visible en NumPy 2.5 (T mostraba 284.2 en vez de 282.0). Los
scripts de mezcla convierten a float64 antes de promediar.

## Mejoras medidas tras el F12 (2026-12-06)

- **F15 — base ponderada por variable** (`base_weights_holdout.json`): pesos
  convexos ajustados en un holdout cronológico 80/20 con validación por bloques.
  Público **0.49318** (+0.00072 sobre F12). Es el mejor envío.
- **F16 — base v3** (añade `convlstm3o`, ConvLSTM con pérdida oficial): público
  **0.49307**, sin mejora dentro del ruido.
- **ConvLSTM de contexto largo**: 6 h y 12 h empeoran; el de 3 h es el mejor.
- **Sesgo por celda/hora y escalado de anomalías**: se ven bien en junio pero no
  extrapolan a julio (validado por semanas); descartados.
- **Features de terreno** (pendiente, orientación, laplaciano, TPI) en el
  experto de V: mejora V de 1.6245 a 1.6188 (−0.35 %), concentrada en celdas de
  pendiente media/alta (−0.007 a −0.009). Efecto real pero demasiado pequeño
  para justificar reentrenar los 9 expertos de viento.

Conclusión: el pipeline está en un techo de ~0.493–0.494. Para 0.5 hace falta
una base sustancialmente mejor, no más ajustes de mezcla o features locales.
