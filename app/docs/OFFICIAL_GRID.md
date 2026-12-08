# Grilla oficial

Fuente: `<ruta-local-dataset-oficial>\static.npz`, consultado sin modificarlo en la revisión local de referencia `debaf729143a74c8a73f17b112ddf7eb6be81e12`. El archivo no se redistribuye. SHA-256: `0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165`.

## Contenido inspeccionado

| Array | Forma/tipo | Rango | Orientación |
|---|---|---|---|
| `dem` | 70×35, float32 | 115,270–5,781,834 m reportados en fuente | alineado con WRF |
| `wrf_lats` | 70, float32 | −10.2642…−8.4031° | ascendente sur→norte; fila WRF 0 = sur |
| `wrf_lons` | 35, float32 | −78.0330…−77.1036° | oeste→este |
| `gfs_lats` | 17, float32 | −7.25…−11.25° | descendente norte→sur; fila GFS 0 = norte |
| `gfs_lons` | 13, float32 | −79…−76° | oeste→este |
| `vars` | 4, Unicode | RH,T,U,V | orden de entrada oficial |

La comprobación de forma, finitud y nombres usa `numpy.load(..., allow_pickle=False)`. Los centros están en vectores 1D, por lo que se interpreta como malla rectilínea. Separación GFS: 0.25°. Separación WRF mediana: 0.026973° latitud y 0.027336° longitud. El archivo no contiene límites explícitos de las celdas.

## Reconstrucción y controles

Cada eje se expande con puntos medios entre centros y extrapolación de medio espaciado en los extremos. Los polígonos GeoJSON llevan centros en propiedades y coordenadas `[lon,lat]`, cerrados. La orientación se decide por el orden real de los vectores y fila0 declarada; el código no invierte sin comprobar orientación. Las validaciones verifican 221 GFS, 2450 WRF, ids e índices únicos/coherentes, orientación, malla rectilínea, centro interior, anillos cerrados y bordes compartidos sin huecos/solapamientos.

Comando reproducible desde la raíz:

```powershell
uv run --project app/backend andesguardian inspect --static "<ruta-local-dataset-oficial>\static.npz"
uv run --project app/backend andesguardian export-geography --static "<ruta-local-dataset-oficial>\static.npz" --output app/frontend/public/data/live/geography
```

Los GeoJSON GFS y WRF se guardan localmente en `frontend/public/data/live/geography` al ejecutar el comando. No se versionan: `data/README.md` del organizador indica que la data de competencia no se sube a GitHub y no concede permiso explícito para redistribuir coordenadas derivadas. Son geometría derivada localmente de centros oficiales, no polígonos publicados por organizadores ni límites de áreas protegidas.
