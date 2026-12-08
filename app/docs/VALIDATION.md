# Validación de Fase 2

## Consolidación científica de Fase 5 (6 de diciembre de 2026)

El motor de indicadores de fuego se validó de forma matemática y computacional; esta validación no implica calibración regional. Las ecuaciones y limitaciones se trazan en [SCIENTIFIC_TRACEABILITY.md](SCIENTIFIC_TRACEABILITY.md). Se revisaron en solo lectura los ocho PDF de `references/fire-weather (directorio de referencias local, no incluido)`; ninguno se copió al repositorio. `32533.pdf` es un escaneo con advertencia de OCR y solo se usó para identificar el informe Rothermel, no para transcribir ecuaciones.

Pruebas ejecutadas en el worktree: `uv run pytest` → **35 passed** (incluye las tres pruebas de adquisición/exposición GBIF que se publicarán con Fase 4); `npm test -- --run` → **32 passed**; `npm run lint`, `npm run typecheck` y `npm run build` → **aprobados**. Rollup emitió únicamente avisos de comentarios `@__PURE__` de Zod y los eliminó del bundle. `npm run test:browser` contra Vite en `http://127.0.0.1:5174` → **24 comprobaciones responsive/rutas, cero desbordamientos, cero errores de consola y cero violaciones Axe**; comprobó GFS live y los controles del mapa de tiempo de fuego.

La comprobación live ejercitó el pronóstico GFS local ya adquirido (forecast `open-meteo-gfs-2026-12-06T22:00`). El QA no vuelve a descargar el histórico; las capturas generadas permanecen bajo `frontend/test-results/`, que está ignorado por Git. La configuración HDF solo declara disponibilidad de contenedor/keys y no equivale a validación de esquema o análisis histórico.

## Biodiversidad y exposición de Fase 4 (6–7 de diciembre de 2026)

La consulta live de GBIF al dominio oficial WRF recuperó 2,156 resultados para cinco taxa. La política de licencia, taxonomía, fecha, incertidumbre y geografía retuvo 58 registros publicables con asociación inequívoca; 19 elegibles quedaron como conteos sin ID por no poder asignarse sin ambigüedad, y 2,079 fueron descartados con causas registradas. Los 58 asociados abarcan 12 celdas GFS; 34 también caben en 11 celdas WRF. El producto vinculó 17 sectores especie-celda al mismo forecast real, en resolución GFS nominal de 27 km. IA/WRF meteorológico sigue no disponible por falta de checkpoint/adaptador validado.

La verificación local recomputó SHA-256 de las tres salidas GBIF, comprobó igualdad de `forecastId` entre exposición, GFS y manifiesto, y recorrió los registros para confirmar que no exportan latitud/longitud. Los outputs meteorológicos y GBIF live permanecen ignorados por Git. Se ejecutaron `uv run pytest` (**35 passed**), `npm test -- --run` (**32 passed**), lint, typecheck, build y la prueba Playwright en Edge: **24 comprobaciones responsive/rutas**, controles live de hora, variable, celda, viento, pendiente, opacidad, especie/capa y exposición; **0 errores de consola, 0 violaciones Axe**. Capturas reproducibles quedan en `frontend/test-results/` y no se versionan.

Los recuentos son instantáneas del índice GBIF en la fecha indicada, no abundancia ni censo. La exposición es una priorización meteorológica experimental sin inferir impacto biológico. No se estiman umbrales de excedencia ni se atribuye resolución local a GFS.

La validación y los resultados de Fase 2 se conservan abajo. La auditoría e infraestructura de Fase 3 están en [MODEL_INVENTORY.md](MODEL_INVENTORY.md), [MODEL_INTEGRATION.md](MODEL_INTEGRATION.md) y [INFERENCE_PARITY.md](INFERENCE_PARITY.md). La IA no se declara completa sin checkpoint y paridad real.

## Resultado de datos oficiales y geometría

Se inspeccionó `static.npz` con pickle desactivado. Matrices: DEM 70×35 float32; WRF lat 70 y lon 35; GFS lat 17 y lon 13; variables `[RH,T,U,V]`. GFS latitude vector está descendente norte-sur; WRF está ascendente sur-norte. GeoJSON construido desde centros y límites derivados: GFS 221 celdas (17×13), WRF 2450 (70×35), todos los ids/rangos/centros/índices válidos, orientaciones correctas, anillos cerrados y bordes compartidos. SHA-256 del NPZ: `0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165`.

## Adquisición live real

Open-Meteo devolvió 221/221 puntos con `gfs_global`; se completaron 5 solicitudes de 50/50/50/50/21 puntos. Configuración seleccionada: la de `app/gfs_forecast.py`, sin `cell_selection` explícito (default terrain-aware `land`) y sin elevación explícita (`auto`). Pronóstico: 26 timestamps horarios UTC, desde `2026-12-05T04:00Z` hasta `2026-12-06T05:00Z`; matriz Python `(26,17,13,4)` en canales `[RH,T,U,V]`, export UI 26×221×4 en `[T,RH,U,V]`. La descarga empezó a las `2026-12-05T06:48:36Z`; por tanto el inicio de la serie contiene horas pasadas solicitadas. El exportador fija a UTC las horas ISO sin zona que devuelve GMT y no depende de la zona horaria del host.

Estadísticas espaciales: min 0.063 km, mediana 6.028 km, P95 13.556 km, max 20.074 km; 24/221 superaron 10 km, cero centros duplicados. Ver el análisis de configuración y causa en [GFS_INTEGRATION.md](GFS_INTEGRATION.md). Descarga registrada localmente a `2026-12-05T06:48:36Z`; el manifiesto y forecast tienen hashes. La API no publicó el tiempo de inicialización del run GFS.

La descarga real ejecutó 5 solicitudes y produjo `frontend/public/data/live/gfs.json`, geometría y `manifest.json` en el equipo. Los artefactos se ignoran por Git porque el README de la competencia indica que su data no se sube, y Open-Meteo forecast expira. La caché externa registró `miss`; los tests de caché confirman segunda lectura `hit` sin solicitudes nuevas.

## Comandos de pruebas

Desde la raíz del repo:

```powershell
uv run --project app/backend pytest -q
npm test --prefix app/frontend
npm run lint --prefix app/frontend
npm run typecheck --prefix app/frontend
npm run build --prefix app/frontend
npm run test:browser --prefix app/frontend
```

En Fase 2, las 10 pruebas Python cubrieron centros/índices/orientación/continuidad, coordenadas desplazadas válidas, desplazamientos excesivos, centros duplicados, respuestas fuera de orden, cardinalidad faltante, datos/horas ausentes, 429 simulado, estructura/canales, conversión física, exportación y caché; las 30 pruebas Vitest cubrieron provider live, rechazo de fixtures simulados, IA no disponible y controles frontend. En la implementación de Fase 3 se ejecutaron 20 pruebas Python y 31 Vitest. La nueva cobertura valida manifiestos y hashes, formatos de checkpoint seguros, ventanas temporales sin relleno, orden de canales, forma/rangos, exportación WRF e integridad entre GFS/IA; el adaptador determinista vive únicamente en `tmp_path`. Las pruebas CI no llaman Open-Meteo ni exportan una IA simulada; la adquisición GFS documentada fue ejecución manual real.

## Responsive, accesibilidad y visual

`npm run test:browser` se ejecuta contra Vite local y usa Edge headless. Los anchos son 1440, 1280, 768 y 390px en seis rutas. Comprueba overflow horizontal, Axe WCAG 2 A/AA + 2.1 AA, errores de navegador, Canvas estable, cambios de variables y resoluciones, opacidad, timestamps, clic/índice de celda y restauración del encuadre. Modo demo usa teselas neutras controladas para QA. La captura live se realiza aparte, con `manifest.json` local y GFS real, sin almacenar teselas.

El navegador completó 24 verificaciones responsive/accesibilidad, cambios de capa y GFS live; reportó cero violaciones Axe y cero errores de consola. La captura GFS live se guardó fuera del repositorio. No existe captura de IA real porque no hay checkpoint disponible. Un reporte QA histórico (`docs/browser-report.json`) corresponde a Fase 1; no se confunde con la validación de esta fase.

## Limitaciones

Open-Meteo no entrega inicialización GFS en la respuesta consultada. WRF tiene geometría oficial derivada y validada, pero no hay predicciones WRF reales aún: falta un checkpoint verificable y adaptador compatible (ver [inventario](MODEL_INVENTORY.md)). La integración de inferencia y el proveedor frontend están listos para activarse con un modelo validado; esta fase sigue parcial y no se declara satisfecha hasta medir paridad y exportar IA real. Los tiempos/model values de GFS reflejan el API. Los límites de celda son reconstruidos, no entregados por organizadores. Los controles de accesibilidad son automáticos y no sustituyen evaluación asistida.
