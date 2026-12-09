# REPORTE_PRODUCTO — AndesView

## 1. ¿Qué modelo o arquitectura usaron?

Para downscaling meteorológico se preparó F15: ensemble congelado de 18 modelos base (seis familias × tres semillas) y 30 especialistas (diez combinaciones de variable/ventana × tres semillas), con entradas GFS de 17×13 y salidas WRF de 70×35. La receta está en `train/submission_notebook.ipynb`. El [Notebook F15 — ejecución en Kaggle](https://www.kaggle.com/code/josurenzo/f15-modelo-oficial) está publicado en su versión 1 y entrenó los 48 modelos, pero la ejecución falló al convertir los checkpoints a bundle seguro por un argumento incompatible (`CNNRTAnomaly.__init__()` recibió `use_terrain`). No alcanzó inferencia ni generó submission; por eso esta ejecución no confirma la finalización correcta ni la correspondencia entre sus pesos y una submission. F15 reconstruido se asocia, según resultado público confirmado por el equipo, al score 0.49317 y a `f15_reconstructed.csv` (SHA-256 `9dba31770f0458b6b644cdec5f08ddca9792a81bda5db87478628823439963fc`). F15 original de Fabricio obtuvo 0.49318 en otra submission; son resultados distintos. Los hashes de los 48 checkpoints están registrados en los manifiestos del ZIP descargable. En la reproducción CUDA local los IDs y el orden coinciden, pero 2,563,576 de 2,587,200 valores difieren en la comparación registrada (máximo absoluto 0.0010151367). La integración sigue provisional y no se afirma que el score sea reproducido por el runtime local. La descarga, el SHA-256, la extracción y la ejecución del modelo están en [`models/README.md`](models/README.md); los pesos no se incluyen en Git.

## 2. ¿Para quién es y qué problema le resuelve?

AndesView está pensado para guardaparques y personal de conservación de la Cordillera Blanca. Reúne el pronóstico, indicadores meteorológicos, relieve y ocurrencias documentadas en una vista territorial que ayuda a revisar dónde y cuándo conviene observar con mayor atención.

## 3. ¿Cuál es la propuesta de valor del producto?

Combina meteorología GFS real, downscaling F15 cuando se configura un bundle autorizado, indicadores reproducibles (VPD, FMI e índice F de Sharples), evolución horaria y contexto de biodiversidad con procedencia explícita.

## 4. ¿Por qué es diferente a algo usual?

Vincula capas y gráficos por timestamps UTC y conserva separadas las grillas GFS (17×13) y WRF (70×35). Expone origen, fecha de descarga, validez y limitaciones; el modo demostración se separa del modo de datos reales.

## 5. ¿Cómo usa el producto la salida de su modelo?

F15 transforma las cuatro variables `[RH, T, U, V]` desde GFS a la grilla WRF. La salida alimenta mapas y series horarias de meteorología, indicadores de peligro meteorológico y exposición agregada de registros de especies. Si el bundle o la inferencia no están disponibles, la IA se declara no disponible. Los indicadores no dependen de F15.

## 6. Limitaciones y próximos pasos

- F15 usa CUDA para la ruta validada; CPU no tiene paridad dentro de la tolerancia acordada.
- Queda pendiente cerrar la paridad numérica local entre los 48 checkpoints y el CSV reconstruido `0.49317`; no se necesita el CSV histórico separado de `0.49318`.
- Los pesos se distribuyen en [`F15_final_weights.zip` en Google Drive](https://drive.google.com/file/d/1vx2GEGkZ6RLg_-MF-AtqOBtLjzyWye9M/view?usp=sharing). El SHA-256 esperado es `219216d192b0a86a2cbd16416d4c94ee3de9f992be72f10a25e7f66b83c23f9e`; la descripción de los 48 checkpoints y las instrucciones de descarga, extracción y ejecución están en [`models/README.md`](models/README.md). La página mostró el archivo y la opción de descarga sin solicitar iniciar sesión.
- GFS es un producto global de resolución aproximada 27 km; el downscaling no añade observaciones locales.
- VPD/FMI/F son indicadores de peligro meteorológico, no probabilidades de incendio, ignición, propagación ni actividad observada.
- GBIF contiene sesgos de muestreo y limitaciones de ubicación/temporalidad; el mapa no representa ausencia biológica.
- Nombres de integrantes y video pitch: **[PENDIENTE de confirmación del equipo]**.
