# Resultados: robustez de CNN Specialists

## Resumen

Se evaluaron las hipótesis pendientes sobre F3 (junio): selección discreta por
canal, bagging temporal y regularización de CNN. No se generó ni envió una
submission. Todas las conclusiones son diagnósticas: F3 ya se había usado en
iteraciones anteriores y no representa una validación independiente.

## Calibración por canal ya probada

La hipótesis inicial de escalar las anomalías predichas se evaluó antes con
calibración prequential, ajustando solo en folds anteriores. En `cnn_uv_v2`,
el score U/V promedio agrupado F2+F3 subió +0.0049 sin advección y +0.0031 con
advección. En Specialists recency60, U/V mejoró ligeramente, pero RH/T
empeoró y el promedio de los cuatro canales bajó de 0.3078 a 0.3029. Por ello
no se aplicó una escala al candidato público; tampoco había OOF completo del
`hybrid_ens_uv`. El detalle está en
[`postprocessing/RESULTADOS.md`](../postprocessing/RESULTADOS.md).

## Selección de modelos por canal

Se eligió el miembro con menor RMSE en las horas de ajuste y se aplicó al fold
posterior. El resultado solo superó el promedio uniforme en F1→F2 (+0.0025);
en F2→F3 y F1+F2→F3 quedó 0.0201 y 0.0191 por debajo, respectivamente. La
selección tampoco superó el patrón cross-architecture proxy. Los miembros y
scores por canal están en
[`ensemble_stacking/RESULTADOS.md`](../ensemble_stacking/RESULTADOS.md).

## Bagging por bloques de días

Se remuestrearon bloques contiguos de siete días con reemplazo sobre el train
de F3. Se entrenaron tres miembros, con las seeds 0/1/2 y los presupuestos de
épocas por especialista seleccionados previamente para esas seeds. Cada
bootstrap incluyó el bloque más reciente para mantener el extremo temporal del
train y su ponderación por recencia. El baseline es el promedio de las tres
predicciones OOF de seed entrenadas con el train completo.

| Ensemble | Score 3h | RH | T | U | V |
|---|---:|---:|---:|---:|---:|
| Tres seeds, train completo | 0.370384 | 0.583603 | 0.483685 | 0.251128 | 0.163118 |
| Tres miembros bagged | 0.366263 | 0.584642 | 0.481694 | 0.243818 | 0.154897 |
| Diferencia | −0.004121 | +0.001039 | −0.001990 | −0.007311 | −0.008222 |

El bagging bajó la correlación media de error entre miembros en todos los
canales (por ejemplo, U: 0.952→0.923; V: 0.959→0.930), así que sí aportó
diversidad, pero no suficiente para compensar el menor score individual de sus
miembros. Las horas únicas de train por réplica fueron 1699, 1756 y 1307 de
2239.

## Regularización individual

Cada técnica se probó aislada sobre el mismo seed 0, con presupuestos fijos de
épocas por especialista de la corrida F3 base (20 para RH/T y 14 para U/V).
La entrada recibe ruido gaussiano con desviación 0.05 tras normalizar; dropout
es `Dropout2d(0.1)`; mixup usa `alpha=0.2` y mezcla únicamente muestras de la
misma hora UTC; weight decay sube de `1e-4` a `1e-3`.

| Variante | Score 3h | RH | T | U | V | Δ vs. baseline |
|---|---:|---:|---:|---:|---:|---:|
| Baseline seed 0 | 0.360791 | 0.568233 | 0.484221 | 0.234888 | 0.155823 | — |
| Ruido de entrada | 0.360170 | 0.568265 | 0.482376 | 0.234662 | 0.155376 | −0.000622 |
| Dropout 0.1 | 0.341953 | 0.578238 | 0.400295 | 0.234203 | 0.155075 | −0.018839 |
| Mixup 0.2 | 0.359051 | 0.570772 | 0.477112 | 0.234448 | 0.153872 | −0.001740 |
| Weight decay `1e-3` | 0.360810 | 0.568259 | 0.484257 | 0.234894 | 0.155829 | +0.000018 |

El aumento de weight decay es indistinguible del baseline en este fold. Ruido
y mixup reducen levemente el score. Dropout mejora RH, pero el deterioro de T
domina el resultado global. No hay soporte para adoptar ninguna de estas
variantes como reemplazo general.

## Conclusión para compartir

La selección de modelos por canal no fue estable entre meses. El bagging
temporal redujo correlación de errores, pero su ensemble perdió 0.0041 frente
al promedio de tres seeds entrenadas con todos los datos. Entre las
regularizaciones individuales, ninguna produjo una ganancia práctica;
dropout fue perjudicial en el score global, principalmente por T. Estos
resultados no demuestran que el bagging carezca de potencial con otro tamaño
de bloque o más miembros, ni que todas las intensidades de regularización
fallen: solo descartan estas configuraciones en la validación F3 disponible.

El JSON con métricas y configuraciones completas está en
[`results/20261202_232639/f3_ablation.json`](./results/20261202_232639/f3_ablation.json).
