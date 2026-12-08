# Contratos de datos

`contracts/weather.ts` define `WeatherForecast`; `frontend/src/features/weather/schema.ts` verifica la forma y la plausibilidad física antes del mapa.

`contracts/fire-weather.ts` define indicadores horarios UTC, agregados diarios `America/Lima` con cobertura completa/parcial y el conteo separado de días cálidos pronosticados para `FireWeatherForecast`. El provider valida ambas resoluciones oficiales, cardinalidad, índices y shape. Su `sourceForecastId` y `metadata.simulated` deben corresponder al forecast origen; el modo live verifica los archivos contra hashes del manifiesto raíz del release activo. Los indicadores VPD/FMI/F no dependen de un checkpoint neuronal.

`contracts/biodiversity.ts` define catálogo, registros sanitizados, producto de exposición y metadatos del forecast. La salida conserva ID/dataset/licencia/fecha/incertidumbre y celda, pero nunca coordenadas; el ID se omite si no existe asignación espacial inequívoca. Los hashes de especies, ocurrencias y exposición se registran en `biodiversity-manifest.json` y en el manifiesto live principal. Los IDs de forecast deben coincidir para permitir carga.

## Canal y ejes

- Entrada de producto oficial GFS: `H × 17 × 13 × 4`, canales `RH,T,U,V`; RH en %, temperatura en K, U/V en m/s.
- Exportación UI: `values[tiempo][celda][T,RH,U,V]`, aplanada en orden fila-major (norte a sur, oeste a este). Temperatura permanece en K y el selector la muestra en °C.
- Centro y polígono en EPSG:4326 orden `[longitud,latitud]`. La ubicación solicitada oficial permanece como centro de la celda de producto; la coordenada meteorológica devuelta por Open-Meteo se conserva como procedencia, no sustituye la oficial.
- Timestamps ISO-8601 UTC, consecutivos de hora a hora. `generatedAt` representa descarga/generación del artefacto, no inicialización del modelo. `downloadedAt` lo hace explícito. Open-Meteo no entregó el ciclo de inicialización GFS en estos campos.
- `null` representa ausencia; ningún cero se imputa. Se rechazan NaN/Inf, series incompletas, unidades inesperadas, fechas no consecutivas y valores físicos fuera de límites básicos.
- La salida IA conserva la grilla oficial WRF (70×35), orientación sur→norte, RH,T,U,V al entrar al adaptador y T,RH,U,V al exportar. `modelVersion`, `modelStatus`, `modelCheckpointSha256`, `trainingRevision`, `inferenceRunId`, `sourceForecastId` e `inferenceAt` permiten rastrear la predicción. La validez temporal es la del último instante de cada ventana completa; no se rellena una ventana corta.

## Coordenadas y asociación

Cada respuesta multi-ubicación se empareja posicionalmente con la solicitud, según el orden de coordenadas del API. Se registra por ubicación el centro meteorológico devuelto y la distancia geodésica. No se reordena por vecino más cercano: en el modo `land`, 7 de 221 centros devueltos estuvieron más cerca de otro centro GFS oficial, y ese reordenamiento asignaría valores a una celda equivocada. Cardinalidad, duplicados, distancia máxima, coordenadas faltantes y desplazamiento fuera de orden se validan antes de escribir caché.

## Geometría

Los centros proceden de `P-NP-en-O-1/data/static.npz`, revisión local de referencia `debaf729143a74c8a73f17b112ddf7eb6be81e12`; SHA-256 del archivo inspeccionado: `0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165`. El archivo no se copia al producto. GeoJSON contiene celdas identificadas por fila/columna. Límites de celda no venían en el archivo: son derivación reproducible de puntos medios y extrapolación en bordes. Ver [geometría oficial](OFFICIAL_GRID.md).

## Demostración

`frontend/public/data/demo` mantiene fixtures deterministas claramente marcados `simulated: true`; no se comparan científicamente con Open-Meteo. `frontend/public/data/live` se produce localmente y se excluye de Git; el manifiesto, forecast y coordenadas derivadas no se distribuyen sin autorización del dataset de competencia, y el pronóstico se regenera. El proveedor real rechaza fixtures simulados. `availability.ai` solo se activa después de validar y reemplazar `ai.json`, registrar su SHA-256 y relacionar su `sourceForecastId` con el GFS del manifiesto; la UI comprueba los hashes de ambos archivos, esos identificadores y versión de modelo.
