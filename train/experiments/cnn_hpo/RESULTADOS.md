# Búsqueda acotada de hiperparámetros para CNN Specialists

## Objetivo y alcance

Evaluar si cambiar el ancho o el learning rate del componente `cnn_specialists`
mejora su validación temporal. Es un cribado del miembro CNN, no una
reconstrucción ni una evaluación local del ensemble público completo
`hybrid_ens`/`hybrid_ens_uv`; el resultado público del ensemble width 80 se
registra por separado más abajo.

La métrica reportada es `score_3h` local; no es comparable directamente con el
score público de Kaggle.

## Protocolo

Baseline histórico: `cnn_specialists`, seed 0, `width=64`, `epochs=25`,
`batch_size=32`, `lr=0.002`, `weight_decay=0.0001`, `val_frac=0.15`.
El runner selecciona las actualizaciones mediante su holdout interno y luego
refit en todo el train del fold.

Se cribaron cuatro cambios de a uno, con el mismo seed:

- `width`: 48 y 80, manteniendo el resto en defaults.
- `lr`: 0.001 y 0.003, manteniendo el resto en defaults.

Se seleccionó `width=80` por F2 (mayo), y luego se evaluó sin cambiar la
configuración en F3 (junio). F4 (16–30 de junio) se incluye como diagnóstico
adicional, pero es un subconjunto temporal de F3 y no cuenta como validación
independiente. El baseline es la corrida histórica de defaults, también seed 0.

## Resultados

| Configuración | F2 (screen) | Delta vs. base | F3 (confirmación) | Delta vs. base | F4 (diagnóstico) | Delta vs. base |
|---|---:|---:|---:|---:|---:|---:|
| Base: width 64, lr 0.002 | 0.22978 | — | 0.35460 | — | 0.32980 | — |
| width 48, lr 0.002 | 0.23152 | +0.00175 | — | — | — | — |
| **width 80, lr 0.002** | **0.23321** | **+0.00344** | **0.35743** | **+0.00283** | **0.33603** | **+0.00623** |
| width 64, lr 0.001 | 0.21826 | −0.01152 | — | — | — | — |
| width 64, lr 0.003 | 0.22654 | −0.00324 | — | — | — | — |

Corridas:

- Baseline: `cnn_specialists/2026-12-01/01.41.59` (F2/F3) y
  `cnn_specialists/2026-12-01/09.56.26` (F4).
- width 48: `cnn_specialists/2026-12-02/17.09.44/F2`.
- width 80, cribado: `cnn_specialists/2026-12-02/17.15.42/F2`.
- lr 0.001: `cnn_specialists/2026-12-02/17.27.29/F2`.
- lr 0.003: `cnn_specialists/2026-12-02/17.36.41/F2`.
- width 80, confirmación: `cnn_specialists/2026-12-02/17.45.34` (F3/F4).

## Seguimiento: comparación pareada por seed

Para comprobar si la señal de width 80 dependía de seed 0, se compararon
width 64 y 80 con las mismas seeds 0, 1 y 2 en F2/F3. Se mantuvieron
`epochs=25`, `batch_size=32`, `lr=0.002`, `weight_decay=0.0001` y `val_frac=0.15`.
Los resultados son `score_3h` local del componente `cnn_specialists`.

| Seed | F2 width 64 | F2 width 80 | Delta F2 | F3 width 64 | F3 width 80 | Delta F3 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.22978 | 0.23321 | +0.00344 | 0.35460 | 0.35743 | +0.00283 |
| 1 | 0.23233 | 0.23396 | +0.00164 | 0.35334 | 0.35620 | +0.00286 |
| 2 | 0.22501 | 0.22247 | −0.00255 | 0.35544 | 0.35655 | +0.00111 |
| **Media del delta** |  |  | **+0.00084** |  |  | **+0.00227** |

Width 80 mejora en F3 con las tres seeds y en F2 con dos de tres; en total,
5 de las 6 comparaciones pareadas son positivas. La excepción es seed 2 en F2,
donde width 80 pierde 0.00255. La media del delta sobre las seis comparaciones
es +0.00155. La evidencia favorece modestamente width 80 en el componente,
pero el efecto depende del seed y F2/F3 ya se usaron durante la selección.

Corridas nuevas:

- width 64, seed 1: `cnn_specialists/2026-12-02/20.12.02` (F2/F3).
- width 64, seed 2: `cnn_specialists/2026-12-02/20.32.14` (F2/F3).
- width 80, seed 1: `cnn_specialists/2026-12-02/20.53.52` (F2/F3).
- width 80, seed 2: `cnn_specialists/2026-12-02/21.24.07` (F2/F3).

## Submission del ensemble width 80

Se conservó la composición de `hybrid_ens_uv` y se reemplazaron los tres
Specialists por modelos width 80, con presupuestos por seed derivados de F2/F3:
RH/T 22/20/21 épocas y U/V 18/19/13 épocas para seeds 0/1/2, respectivamente.
Kaggle procesó la submission `59284176` con score público **0.47155**, frente
a **0.47362** del `hybrid_ens_uv` anterior (delta **−0.00207**). Esta variante
no mejora el resultado público previo y no reemplaza al incumbente.

El candidato completo también reentrenó RT seed 0 porque no había un checkpoint
final reutilizable. Por ello, la comparación de leaderboard corresponde al
candidato completo y no a una prueba causal aislada del ancho.

## Lectura y límites

La réplica por seeds refuerza la señal en F3, pero F2 es mixta y los folds ya
se usaron durante la selección. La mejora local del componente no se trasladó
al candidato completo enviado a Kaggle; su score quedó 0.00207 por debajo del
`hybrid_ens_uv` anterior. Esa comparación no permite atribuir el descenso solo
al ancho porque el refit cambió también los presupuestos de épocas y se
reentrenó RT seed 0.

El learning rate no mostró una mejora: ambos valores probados quedaron bajo el
baseline en F2. La búsqueda fue pequeña y no cubrió `weight_decay`,
`batch_size`, la arquitectura completa ni los pesos del ensemble.

Los scores `score_3h` de folds y el score público de Kaggle corresponden a
mediciones diferentes; el primero no predijo la dirección del resultado del
ensemble completo en el leaderboard.
