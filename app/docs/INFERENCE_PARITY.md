# Paridad de inferencia F15

## Identidades que no deben confundirse

- **F15 original de Fabricio:** score público histórico `0.49318`, asociado a otra submission. No se necesita ese CSV para validar la submission reconstruida.
- **F15 reconstruido:** score público confirmado por el equipo `0.49317`; `f15_reconstructed.csv`, SHA-256 `9dba31770f0458b6f644cdec5f08ddca9792a81bda5db87478628823439963fc`.
- **Bundle de AndesView:** `f15-f9afd887ecb0b5a8`; ZIP local SHA-256 `219216d192b0a86a2cbd16416d4c94ee3de9f992be72f10a25e7f66b83c23f9e`.

El SHA del CSV y del ZIP fue comprobado localmente. Los 48 checkpoints del bundle seguro se asociaron a los 48 nombres del manifiesto privado y todos sus SHA fuente coincidieron. No se publicó el ZIP ni el CSV.

## Comparaciones ejecutadas

La comparación registrada entre runner original y adaptador AndesView, con el mismo input y CUDA, produjo salidas exactamente iguales para la muestra del flujo live. Las copias seguras y originales también fueron comparadas: 66 NPZ/198 arrays sin diferencias; los 312 arrays NumPy de configuración/normalización se restauraron. Esto valida esa ruta y conversión, pero no equivale a paridad del CSV completo de Kaggle.

En la comparación completa del CSV reconstruido local con una regeneración CUDA de `test.npz`:

- 646,800 filas; IDs y orden coincidentes.
- En la comparación registrada, 2,563,576 de 2,587,200 valores meteorológicos difieren; máximo absoluto `0.0010151367187631877`.
- El CSV regenerado no quedó conservado para repetir ahora su exportación y hash.

La inspección breve del CSV reconstruido confirma 646,800 filas, columnas `id,RH,T,U,V`, ningún valor vacío/no finito y que todos los valores meteorológicos son múltiplos exactos de `0.001`; su SHA-256 es el declarado arriba. Ese formato decimal por sí solo no permite explicar ni descartar la diferencia numérica registrada. Como el CSV regenerado no se conservó y no se dispone aquí de su arreglo previo a exportación, no es posible separar con certeza un efecto del cálculo de uno de la ruta de escritura. **El adaptador permanece provisional** hasta aclarar la paridad específica con la submission reconstruida. Esto no requiere cotejar el CSV histórico distinto de `0.49318`.

## Diferencia entre CPU y CUDA

La comparación CPU/CUDA sobre el mismo pronóstico live de 47 tiempos, usando runner original y checkpoints locales, excedió `atol=0.001`, `rtol=1e-5`; máximo absoluto reportado: `0.004508972` unidades físicas. Por ello, la ruta de producto configurada requiere CUDA; CPU queda como diagnóstico. No se modificaron tolerancias ni pesos para esta entrega.

En una medición por variable se observaron:

| Variable | Unidad | MAE | RMSE | Máximo absoluto |
|---|---:|---:|---:|---:|
| RH | % | 0.00048305 | 0.00063711 | 0.00382996 |
| T | K | 0.00006403 | 0.00008358 | 0.00048828 |
| U | m/s | 0.00008737 | 0.00012236 | 0.00098681 |
| V | m/s | 0.00008868 | 0.00011906 | 0.00098896 |

Estas cifras describen esa entrada y versiones; RH supera el máximo del criterio y no se presenta como tolerancia aprobada.

## Evidencia operativa

La ejecución live documentada procesó GFS real de Open-Meteo, 221/221 celdas sin duplicados, y produjo entrada `(47,17,13,4)` y salida `(47,70,35,4)` con timestamps UTC. El mismo pronóstico, F15 y variables se usaron en el mapa, indicadores y exposición. El modo IA debe permanecer no disponible si faltan los pesos autorizados, CUDA o validación del manifiesto.

No se incluyen pesos, CSV, datasets, cachés ni salidas meteorológicas en Git.
