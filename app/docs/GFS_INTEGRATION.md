# GFS real con Open-Meteo

El cliente usa el endpoint `https://api.open-meteo.com/v1/forecast`, `models=gfs_global`, las cuatro variables `temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m`, UTC y viento en m/s. Obtiene coordenadas GFS desde `static.npz`, en solicitudes por lotes de 50. La conversión de viento sigue `U=-ws·sin(wd)`, `V=-ws·cos(wd)`; Celsius se convierte a Kelvin.

## Diagnóstico de centros devueltos

La documentación oficial de Open-Meteo explica que `latitude` y `longitude` en la respuesta representan el centro de la celda meteorológica usada y pueden diferir de la solicitud; `cell_selection=land` (predeterminado) prefiere celdas terrestres de elevación parecida; `nearest` elige la celda más próxima; `elevation=nan` deshabilita el downscaling estadístico. Ver [GFS API: cell selection, elevation y respuesta de coordenadas](https://open-meteo.com/en/docs/gfs-api).

Muestra exploratoria de cinco centros (costa, sierra, vertiente oriental, norte y sur; ocho horas consultadas para comparar): los tres modos devolvieron 5/5 respuestas, sin centros repetidos. Modo original: diferencias geodésicas min 6.22 km, mediana 7.36 km, P95 8.27 km, máximo 8.47 km. `nearest` devolvió los mismos centros y las mismas cuatro variables en esa muestra. `nearest + elevation=nan` mantuvo centros, RH y viento, pero cambió temperatura hasta 8.1 °C en el primer instante de la muestra serrana. La petición multi-coordenada requiere una elevación `nan` por ubicación; pasar un solo `nan` devolvió HTTP 400, tratado como error de configuración en esta evaluación.

Tras encontrar 24 ubicaciones fuera de 10 km durante la adquisición completa, se compararon de forma dirigida esas 24 con `nearest`: mediana de distancia bajó de 13.55 a 4.70 km, máximo de 20.07 a 8.53 km, sin centros duplicados. En esas ubicaciones, diferencias máximas en el primer tiempo comparado: temperatura 2.8 °C, RH 16 puntos porcentuales, viento 1.38 m/s y dirección 206°. No se selecciona `nearest` solo por pasar una tolerancia: la referencia `app/gfs_forecast.py` deja el ajuste terrain-aware `land` por defecto; la ruta de producto mantiene ese contrato de entrada y sus valores. La modalidad `elevation=nan` se aleja aún más del downscaling de entrada habitual y no se elige.

Para las 221 respuestas del modo oficial original: cardinalidad 221/221, centros únicos, min 0.063 km, mediana 6.028 km, P95 13.556 km, máximo 20.074 km. 24 centros excedieron 10 km; no es precisión numérica. Es selección de celda `land` basada en terreno. Siete centros estuvieron más cerca de otro centro oficial que del solicitado; por ello las respuestas se asocian por orden de la lista multi-ubicación y no por reasignación del vecino más cercano. Los centros pedidos siguen siendo la referencia del mapa y los devueltos quedan en `manifest.json` para trazabilidad.

La tolerancia productiva es 21 km, frente a una media diagonal de celda oficial GFS de ~27 km (radio esquina 19.6 km como máximo en el dominio, más redondeo de coordenadas y selección `land`). Respuestas más alejadas, duplicadas, incompletas o desordenadas sobre ese soporte se rechazan; nunca se reemplazan los centros oficiales por los devueltos.

## Integridad, caché y actualización

Se exige estructura `H×17×13×4` en canales RH,T,U,V, misma lista de timestamps UTC en todas las ubicaciones, pasos horarios consecutivos, variables completas, valores finitos y rangos básicos. No se imputan ceros. La temperatura 2m se entrega al contrato del producto en K; el validador de UI expone la escala Celsius.

La caché SHA-256 cubre modelo, parámetros, coordenadas y horizonte; TTL inicial 3600s. Se escribe con reemplazo atómico y reintentos acotados para HTTP 429. Solo una respuesta íntegra se almacena. Una falla conserva artefactos previos; la interfaz muestra su descarga y los marca desactualizados tras 6 horas o al terminar validez. No se afirma ciclo de inicialización GFS: Open-Meteo `generationtime_ms` es rendimiento de respuesta, no run ID.

```powershell
uv sync --project app/backend
uv run --project app/backend andesguardian update --static "<ruta-local-dataset-oficial>\static.npz" --output app/frontend/public/data/live --cache "$env:LOCALAPPDATA\AndesGuardian\cache" --hours 24 --past-hours 2 --ttl 3600
```

El archivo no versionado `frontend/public/data/live/gfs.json` alimenta el modo GFS real local; el manifiesto registra fuente, tiempos, geometría, hashes, disponibilidad GFS/IA y distancias por punto. Actualizar con el mismo comando; la caché sirve en menos de una hora. `--cell-selection nearest` y `--elevation nan` existen para evaluación explícita, no son la configuración predeterminada.

Los datos descargados son solo para producto y no para entrenamiento/submissions. IA real, FastAPI, NASA FIRMS y motores científicos permanecen fuera de alcance.
