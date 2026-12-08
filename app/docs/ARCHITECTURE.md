# Arquitectura

## Flujo meteorológico

`static.npz` (repositorio de organizadores, lectura solamente) → paquete Python `andesguardian` (Hatchling/src layout) → API oficial Open-Meteo con `models=gfs_global` → validación y caché local → release completo `gfs.json`, indicadores, terreno, biodiversidad y manifiesto con hashes → copia de release y reemplazo atómico del puntero `manifest.json` → proveedores live con hash/Zod → vistas Leaflet. Releases anteriores se conservan; una falla antes del puntero mantiene activa la versión anterior.

El pipeline corre desde CLI; no se añadió FastAPI, base de datos ni entrenamiento. La inferencia futura se desacopla con `andesguardian.inference`: manifiesto con procedencia/hash, registro por entry points, protocolo de adaptador, ventanas UTC explícitas, validación de salida y exportación IA atómica. El inventario no encontró un checkpoint actual, así que el proveedor live consulta `manifest.json` y conserva IA no disponible. Nunca reemplaza una capa real ausente con fixtures.

## Geovisualización

El Canvas recibe celdas y centros oficiales GFS, con límites derivados a partir de puntos medios y extrapolación de extremos. La geometría WRF se exporta y valida, aunque todavía no hay valores WRF reales servidos por Open-Meteo. Se preservan orientación y orden fila-columna. La vista se encuadra a las celdas de la resolución cargada. El contorno discontinuo del área de estudio continúa siendo ilustrativo y está etiquetado como provisional.

Variable y hora cambian sin reconstruir el mapa. Las horas se guardan como ISO UTC; si una capa futura no tiene el instante exacto, no se le asigna otra hora. Las etiquetas se convierten a America/Lima.

## Caché y disponibilidad

La caché local de una hora se identifica por modelo, variables, horizonte, selección, elevación y lista de coordenadas. La clave es SHA-256; los JSON se reemplazan atómicamente. Las respuestas HTTP 429 reintentan cuatro veces con pausas exponenciales. Si una descarga falla, los artefactos publicados no se reemplazan. El frontend también muestra el tiempo de descarga y avisa cuando la descarga supera seis horas o la validez ya terminó.

## Componentes

- `backend/src/andesguardian/geography`: lectura segura de NumPy, geometría derivada y validación topológica de rejilla.
- `backend/src/andesguardian/weather`: cliente, asociación posicional Open-Meteo, rangos y caché.
- `backend/src/andesguardian/export`: conversión entre canales del producto oficial y el contrato de UI, exportación con hashes y manifiesto.
- `backend/src/andesguardian/fire_weather`: derivación empírica VPD/FMI/F y reporte de disponibilidad HDF no bloqueante.
- `backend/src/andesguardian/geography/terrain_context.py`: pendiente contextual WRF derivada desde el DEM oficial; no alimenta el índice.
- `frontend/src/services`: proveedores demo y live con validación runtime.
- `frontend/src/features/map`: mapa Leaflet, teselas OSM atribuidas, selección y capa Canvas.
- `frontend/src/features/fire-weather`: exploración horaria de indicadores GFS, diagnósticos del viento y pendiente contextual.

## Inferencia

La interfaz del adaptador recibe ventanas `(B,W,17,13,4)` con canales RH,T,U,V, tiempos UTC, estáticos declarados, dispositivo y configuración. Las ventanas incompletas se omiten; no se rellenan implícitamente. El adaptador debe reproducir normalización y desnormalización del entrenamiento y retornar `(B,70,35,4)` físico. El runtime valida, convierte canales a contrato del frontend, registra procedencia y solo después actualiza disponibilidad en el manifiesto. Sin modelo real no se publica `ai.json`. Ver [integración de modelos](MODEL_INTEGRATION.md) y [paridad](INFERENCE_PARITY.md).
