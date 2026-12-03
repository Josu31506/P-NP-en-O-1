# Cabeza afín por celda/canal (`cnn_affine`): resultado negativo

## Hipótesis (González-Abad y Gutiérrez)

Una capa final afín por punto y variable (`y = scale[celda,canal]·a + bias[celda,canal]`,
init identidad) puede mejorar la extrapolación a extremos frente a una convolución
pura, porque añade funciones por celda que la convolución no representa bien.

## Implementación

- `train/models/cnn_affine.py`: `AffineNet(Net)` añade `scale` y `bias` de forma
  `(1,70,35,n_out)` sobre la anomalía normalizada; `CNNAffine(CNN)` lo activa con
  `affine_head=True`.
- `cnn_specialists.py`: flag `affine_head` retrocompatible en el especialista.

## Resultados (F3, OOF; mismo seed/config)

### CNN simple
| Modelo | F3 | RH | T | U | V |
|---|---:|---:|---:|---:|---:|
| cnn | 0.2114 | 0.545 | 0.713 | 0.866 | 1.030 |
| cnn_affine | **0.2184** | 0.542 | **0.696** | 0.860 | 1.028 |

Mejora +0.0070, casi toda en T (RMSE en horas cálidas 1.290 → 1.253).

### Especialista
| Modelo | F3 | RH | T | U | V |
|---|---:|---:|---:|---:|---:|
| spec base | **0.2840** | 0.497 | 0.640 | 0.816 | 0.910 |
| spec_affine | 0.2814 | 0.489 | 0.638 | 0.814 | **0.933** |

Empeora el agregado (−0.0027): gana en RH/T/U pero **pierde en V**.

## Aporte al ensamble

Añadir `cnn_affine` al F3 del ensamble crossarch **empeora** T (ratio 0.491 → 0.499
con w=0.1 y peor con más peso). El miembro es demasiado débil frente al
especialista/trío.

## Conclusión

La cabeza afín **ayuda a un CNN débil pero no al modelo fuerte ni al ensamble**.
No se adopta. Confirma que la mejora de extremos del paper no se transfiere a
nuestro problema con estos datos, probablemente por sobreajuste de los 9 800
parámetros por celda en un régimen con pocas muestras.
