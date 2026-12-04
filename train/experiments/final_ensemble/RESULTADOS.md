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
