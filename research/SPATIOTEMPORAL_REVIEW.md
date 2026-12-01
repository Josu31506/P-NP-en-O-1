# Revisión espaciotemporal (Fase 6)

## Alcance y fuentes consultadas

Esta revisión separa mecanismos descritos en las referencias de las adaptaciones propias. No se afirma reproducir fielmente ninguno de los modelos publicados.

| Referencia | Mecanismo verificable | Relación con este proyecto | Límite de revisión |
|---|---|---|---|
| Shi et al. (2015), [ConvLSTM](https://arxiv.org/abs/1506.04214) | Sustituye transiciones densas LSTM por convoluciones entrada-estado y estado-estado para conservar estructura espacial. | Motiva ConvGRU/ConvLSTM sobre la grilla GFS antes del remuestreo a WRF. | No se implementó ni se midió ConvLSTM/ConvGRU en esta entrega. |
| Carhuancho et al. (2025), [AIRE para los Andes](https://doi.org/10.1016/j.aiig.2025.100143) | Trabajo de downscaling climático regional en los Andes como alternativa ligera a WRF; metadatos bibliográficos verificados en el registro PUCP. | Justifica evaluar métodos ligeros en la región. | El texto completo/código no se inspeccionó; no se atribuyen detalles de capas, pérdidas o hiperparámetros. |
| [Wind-Topo](https://doi.org/10.1002/qj.4265) | Downscaling de viento cerca de superficie condicionado por topografía compleja; evaluación de campos de viento de alta resolución. | Motiva conservar U/V como tarea conjunta y evaluar interacción con terreno. | La ficha y resumen fueron accesibles; no se reprodujeron datos ni configuraciones del estudio. |
| [TCWDM](https://doi.org/10.1029/2024JH000147) | El DOI fue localizado, pero el contenido y la identidad bibliográfica no pudieron confirmarse de forma suficiente en esta revisión. | Ninguna decisión de implementación se basa en él. | Requiere verificar título, método, suplemento y código antes de citar mecanismos concretos. |
| [JADNet](https://doi.org/10.1029/2026JH001275) | U-Net residual para downscaling conjunto, atención espacial y condicionamiento temporal mediante hora/día del año; evalúa además cabezas por variable. | Motiva como hipótesis futura la fusión temporal/topográfica y la especialización de variables. | Es una adaptación a otro dominio/resolución; no demuestra que esos componentes mejoren PUCP. No se reprodujo. |

## Principios de diseño derivados

- Procesar secuencias en el dominio GFS pequeño limita memoria; el remuestreo geográfico y la incorporación del terreno siguen después del resumen temporal.
- ConvGRU se implementó como primera adaptación recurrente y se evaluó con una configuración; ConvLSTM sigue como candidato sin implementar.
- Una CNN con canales concatenados es un control temporal menos complejo; su límite es que no impone recurrencia ni transición de estado.
- La entrada debe respetar timestamps y disponibilidad en tiempo de inferencia. Un índice consecutivo no garantiza una hora de separación.
- La secuencia no puede incluir objetivos WRF pasados. En una integración operativa, también hay que verificar hora de emisión, lead time y publicación efectiva de cada campo GFS.
- La separación RH/T frente a U/V y un encoder estático del terreno siguen como hipótesis de ablación, no como mejoras demostradas.

## Adaptación propia ya implementada

`TemporalCNN` concatena los campos GFS horarios en orden antiguo→actual, añade una máscara binaria por hora disponible, conserva el encoder convolucional, el `grid_sample`, Terrain Geometry, los mapas aprendibles, climatología horaria, anomalías normalizadas y pérdida MSE del modelo base. La ventana experimental se construye solo con timestamps exactos; horas faltantes producen ceros más máscara, sin copiar ni interpolar estados meteorológicos.

La máscara no resuelve por sí sola la diferencia entre “no observado” y “pronóstico no emitido”; esa semántica necesita la metadata de emisión/horizonte, que el dataset local no incluye.

## Lecturas pendientes

Confirmar el texto completo y los suplementos/códigos de AIRE-ANDINO, Wind-Topo, TCWDM y JADNet; estudiar con precisión la disponibilidad histórica y operativa de GFS; y comparar mecanismos recurrentes/3D bajo presupuestos pareados antes de describirlos como candidatos validados.
