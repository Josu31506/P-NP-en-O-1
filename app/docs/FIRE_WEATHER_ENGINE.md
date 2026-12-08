# Motor de indicadores de peligro meteorológico

## Flujo y disponibilidad

`andesguardian refresh` construye un release aislado: descarga y valida GFS real, deriva `fire-weather.json`, pendiente WRF y exposición con registros sanitizados ya verificados. GBIF solo se consulta al indicar `--refresh-gbif`. Si se configura un manifiesto/checkpoint verificable, ejecuta inferencia real y deriva indicadores IA; de lo contrario, GFS queda disponible e IA no disponible. Publica todos los productos juntos al reemplazar el manifiesto raíz. Una falla conserva el release activo anterior.

```powershell
cd C:\ruta\AndesGuardian
$env:ANDES_STATIC_NPZ = 'C:\ruta\al\static.npz'
uv sync --project app/backend
uv run --project app/backend andesguardian refresh --hours 24 --past-hours 2 --output app/frontend/public/data/live --cache "$env:LOCALAPPDATA\AndesGuardian\cache"
```

La interfaz `Peligro de incendios` separa explícitamente demostración simulada y pronóstico real. En modo real valida SHA-256 y que el producto de indicadores pertenece al GFS del manifiesto. Sin archivos live reales, muestra error/no disponibilidad; los fixtures solo aparecen bajo el selector de demostración.

## Ecuaciones y unidades

- Temperatura: GFS kelvin convertida a °C solo para las ecuaciones.
- Presión de vapor de saturación `e_s`: Tetens `0.6108 exp(17.27 T/(T+237.3))`, T en °C, resultado kPa; intervalo operacional implementado −80 a 60 °C.
- Presión de vapor real `e = RH/100 * e_s`; VPD `e_s - e`, kPa. RH se valida entre 0 y 100%; no se recorta.
- FMI: `10 - 0.25 (T_C - RH_percent)`. Es un índice proxy adimensional, no porcentaje de humedad de combustible.
- Sharples F: `max(1 km/h, windSpeed_kmh)/FMI`. FMI es adimensional; F es una escala empírica con numerador expresado en km/h. Se conserva sin clasificación; si FMI ≤ 0, F se exporta `null` en vez de ocultar un denominador inválido.
- Los instantes permanecen en UTC. Los resúmenes diarios se agrupan en `America/Lima`; publican horas observadas/esperadas y marcan días parciales. El conteo de días cálidos del pronóstico clasifica solo días locales completos. Los faltantes no se interpretan como días fríos.
- HDF significa *Hot-Day Frequency*, una métrica histórica independiente del formato de almacenamiento. `calculate_hot_day_frequency` la calcula desde series horarias UTC con cobertura explícita; solo fechas locales completas contribuyen. El conteo del pronóstico corto no reproduce la serie histórica de Zubieta.
- Magnitud de viento: `sqrt(U²+V²)`, m/s. Dirección meteorológica “desde”, grados en sentido horario desde norte verdadero; calma = `null`.

FMI/F se presentan como indicadores empíricos desarrollados para el contexto de bosques de eucalipto australianos, sin calibración local para la Cordillera Blanca. No son pronósticos de ignición, intensidad o propagación, no incluyen combustible, precipitación antecedente, sequía, uso de suelo, rayos ni observaciones. No hay umbrales ni semáforos locales. La escala de mapa solo compara el rango de la hora seleccionada.

La matriz de fuentes, localizadores, pruebas y limitaciones está en [SCIENTIFIC_TRACEABILITY.md](SCIENTIFIC_TRACEABILITY.md). El detalle es: FAO-56 ecuación 11 para Tetens, Seager et al. 2015 ecuaciones 1/4 para VPD, Sharples et al. 2009 ecuaciones 6/7 para FMI/F, y Zubieta et al. 2021 página 839 para la definición de HDF. VPD es déficit atmosférico, no medición directa de humedad del combustible.

## Capa de pendiente

`terrain.json` contiene 2450 polígonos oficiales WRF, filas sur→norte, con `slopeDegrees = atan(sqrt((dh/dx)^2+(dh/dy)^2))`. Los pasos este/norte se expresan en metros usando coordenadas oficiales y distancia esférica local. Se muestra solo como contexto topográfico; no pondera VPD/FMI/F ni representa combustible o exposición efectiva.

## Datos históricos HDF y biodiversidad

`ANDES_HISTORICAL_HDF` puede señalar un archivo HDF5 para inspección. Aun cuando el contenedor sea legible, la disponibilidad meteorológica permanece `unavailable` hasta verificar esquema, unidades, cobertura y procedencia; detectar claves HDF5 no demuestra que exista un histórico válido. La capa de indicadores sigue operativa si falta esa fuente.

Los contratos de exposición por especie solo permiten resúmenes sin coordenadas y conservan conteo/fuentes. Una exposición se publica cuando existen registros licenciados y su incertidumbre cabe íntegramente en una celda oficial de la resolución evaluada; sin esas asociaciones queda como no disponible. No se asignan ubicaciones sintéticas ni se infiere presencia desde un polígono.

## Límites

GFS (~27 km) no representa circulaciones de valle/pendiente. El derivado de pendiente es una propiedad del DEM, no un cálculo de ascenso orográfico. El endpoint meteorológico no proporciona un índice acumulativo de sequía ni observaciones de combustible. El producto solo ofrece indicadores horarios reproducibles y sus procedencias.
