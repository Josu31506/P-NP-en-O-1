# Guía de demostración: Puya raimondii

## Preparación

1. Instale el backend y el frontend siguiendo las secciones **Primera instalación** de [README.md](../README.md).
2. Configure `ANDES_STATIC_NPZ` con la ruta de solo lectura al `static.npz` oficial.
3. Ejecute una primera actualización con `--refresh-gbif`; en demostraciones posteriores use la actualización normal para reutilizar caché y ocurrencias verificadas.
4. Compruebe que `frontend/public/data/live/manifest.json` identifica un release activo, `availability.gfs` es `true` y sus hashes coinciden.
5. Inicie `npm run dev --prefix app/frontend` y seleccione **Datos reales**. Si no hay red, explique la fecha del último release; no presente el modo de demostración como pronóstico.

## Recorrido para un guardaparque

1. **Contexto de conservación.** Abra Biodiversidad y seleccione *Puya raimondii*. Presente la categoría de conservación y sus fuentes por separado de los indicadores meteorológicos. Los registros de ocurrencia son evidencias históricas con licencia e incertidumbre; no representan abundancia, presencia actual ni distribución completa.
2. **Procedencia del tiempo.** Abra “Ver condiciones meteorológicas de esta especie”. Confirme que la vista indica GFS real y muestre la hora válida, la fecha de descarga y el origen Open-Meteo. La grilla GFS es 17×13 (~27 km).
3. **Condiciones atmosféricas.** En Incendios explore VPD y el índice F de Sharples, además de FMI, velocidad y dirección del viento. La escala del mapa compara valores de la hora seleccionada; no equivale a clases de peligro.
4. **Evolución y máximos.** Mueva el control horario, seleccione una celda y revise máximos, marcas UTC y agrupación diaria `America/Lima`. Identifique visualmente fechas parciales; no se clasifican como días fríos ni se contabilizan como HDF histórico.
5. **Registros y sectores.** En Biodiversidad inspeccione celdas con registros cuya incertidumbre espacial cabe íntegramente dentro de una celda oficial. Los sectores ordenan exposición meteorológica experimental por F/VPD. No afirman que la especie esté hoy en todo el sector ni que el tiempo produzca daño.
6. **Motivo y límite de priorización.** Explique que el producto sirve para contextualizar vigilancia y dirigir una consulta de campo; no predice ignición, propagación, mortalidad ni impacto biológico. Sin datos históricos suficientes, HDF permanece no disponible.
7. **Fuentes.** Abra las referencias de la especie y la [trazabilidad científica](SCIENTIFIC_TRACEABILITY.md). La categoría de conservación no altera la ecuación, el color, el orden ni la interpretación meteorológica.

## Demostración F15 provisional

La aplicación permite seleccionar GFS real 17×13 y F15/WRF 70×35. El flujo F15 local ya ejecutó inferencia CUDA con un forecast real y generó indicadores sobre sus salidas. Antes de la demostración, verifique en `manifest.json` que GFS e IA estén disponibles, que el modelo aparezca como provisional, que coincidan `sourceForecastId` y tiempos UTC, y que los hashes sean válidos. La ejecución depende del bundle/runner local descrito en [F15_INFERENCE.md](F15_INFERENCE.md); si no están configurados, use GFS y explique la indisponibilidad de IA.

La vista compara campos sincronizados. El equipo identifica la submission reconstruida con score `0.49317`, mientras que el `0.49318` histórico es una submission distinta. La reproducción CUDA local aún difiere numéricamente del CSV reconstruido, por lo que F15 continúa provisional. No presente una resolución como más precisa ni describa el índice como pronóstico de incendios.

Para repetir el flujo:

1. Siga el runbook y limitaciones de [F15_INFERENCE.md](F15_INFERENCE.md). Compruebe bundle, SHA-256, manifiesto, arquitectura, estadísticas, climatología, topografía, ventana y política de gaps.
2. Contraste GFS/IA en la misma variable, celda/domain correspondiente y timestamp UTC. Seleccione celdas en cada grilla de forma independiente: 17×13 y 70×35 no comparten índices.
3. En Incendios, revise VPD, FMI, F de Sharples, viento y máximos horarios. En Biodiversidad, seleccione especie y resolución; la exposición se enlaza al ID de esa ejecución y solo asigna registros cuya incertidumbre cabe dentro de la celda.
4. Declare explícitamente que F15 es provisional por la diferencia numérica local frente al CSV reconstruido. El runtime está en `train/`; los pesos privados requieren instalación autorizada. No comunique superioridad, exactitud observacional, riesgo de ignición o daño a especies.

## Límites para comunicar

- FMI y F de Sharples son índices empíricos no calibrados localmente para la Cordillera Blanca; no hay umbrales oficiales.
- GFS tiene escala aproximada de 27 km; no representa vientos de valle ni condiciones puntuales de una población.
- La pendiente WRF es una capa de contexto topográfico, no una predicción de propagación.
- Los registros GBIF que no cumplen licencia o asignación conservadora se excluyen. La ausencia de registros no demuestra ausencia de la especie.
- La integración local de F15 existe bajo `train/`, pero su paridad numérica completa con la submission reconstruida sigue pendiente. HDF histórico permanece no disponible.
- La guía no incorpora resultados nuevos de entrenamiento, anomalías climáticas, FIRMS ni simulación de incendios.
