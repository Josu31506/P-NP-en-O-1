# REPORTE_PRODUCTO — AndesView

## 1. ¿Qué modelo o arquitectura usaron?

Para downscaling meteorológico se preparó F15: ensemble congelado de 18 modelos base (seis familias × tres semillas) y 30 especialistas (diez combinaciones de variable/ventana × tres semillas), con entradas GFS de 17×13 y salidas WRF de 70×35. La receta de entrenamiento está en `train/submission_notebook.ipynb`. La versión del modelo se conserva como provisional: el registro del equipo asocia F15 al score público 0.49317 y a `f15_reconstructed.csv` (`9dba3177…963fc`), pero la copia local de procedencia registra 0.49318 para otro nombre y no trae el CSV histórico. La asociación no se verifica independientemente en esta entrega. Los pesos no se incluyen en Git.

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
- La identificación entre pesos y CSV histórico requiere cotejo con el registro de Kaggle y la submission original; no se atribuye el score 0.49317 a una reproducción verificada.
- El bundle local de pesos está preparado pero no se publica. La URL de Google Drive requiere carga manual y aprobación de redistribución.
- GFS es un producto global de resolución aproximada 27 km; el downscaling no añade observaciones locales.
- VPD/FMI/F son indicadores de peligro meteorológico, no probabilidades de incendio, ignición, propagación ni actividad observada.
- GBIF contiene sesgos de muestreo y limitaciones de ubicación/temporalidad; el mapa no representa ausencia biológica.
- Nombres de integrantes y video pitch: **[PENDIENTE de confirmación del equipo]**.
