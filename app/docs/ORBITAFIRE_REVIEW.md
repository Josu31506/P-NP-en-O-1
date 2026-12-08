# Auditoría de OrbitaFire

Consulta: 5 de diciembre de 2026. Rama remota main. Commit exacto: cce703c0bd9cd4e3649f4bb1069ff9ab7fc19586. Referencia: https://github.com/JeanLuka17/orbitafire/tree/cce703c0bd9cd4e3649f4bb1069ff9ab7fc19586. Copia de consulta fuera del repositorio AndesGuardian. No se modificó el remoto ni se trasladaron datasets.

## Archivos revisados

- docs/app.js: initMap usa Leaflet preferCanvas, L.rectangle por celda, grupos de capas, contornos GeoJSON y selección espacial. paintCells/setStyle actualizan valores sin recrear el mapa. fetch comprueba HTTP y carga varios JSON al inicio. Convierte selección a una grilla regular por floor/res: este supuesto NO se traslada al dominio meteorológico.
- docs/index.html: controles etiquetados, panel de detalle, mapa y leyenda; estructura inicial que experience.js reorganiza.
- docs/style.css: tokens visuales, controles segmentados, panel lateral y mapa de altura fija. Tipos pequeños y composición fija requieren revisar accesibilidad móvil. Se crea identidad propia verde bosque, sin copiar estilos.
- docs/experience.js: navegación por vistas, fechas año/mes, panel contextual, diálogo de detalle, caché diaria y eventos orbita-paint/orbita-highlight. Usa escalas comunes entre lugares y meses; patrón útil para comparación. Estado global y modificación imperativa del DOM no son adecuados como arquitectura React.
- docs/observatory.js: fetchJSON verifica HTTP, caché por archivo, contador serial descarta respuestas obsoletas, periodos/selección y estados sin datos. Adaptamos el concepto mediante cancelación y guardia de solicitud, sin copiar código.
- web3d/template.html: visor MapLibre separado, fuentes GeoJSON/raster, extrusiones, heatmap suavizado y navegación temporal con mensajes entre ventanas. Excluido del alcance. Su atribución está desactivada/oculta (attributionControl:false y CSS display:none): patrón que NO se adopta.

## Patrones adoptados conceptualmente

Mapa persistente, repintado de capas, fuentes JSON/GeoJSON, leyendas compartidas, panel contextual y resiliencia a respuestas tardías. Implementación original en TypeScript con proveedores, validadores, Canvas único, sin lógica satelital ni clasificaciones de incendios. No se copian funciones ni fragmentos sustanciales.

## Limitaciones relevantes

Grilla regular basada en res y centros no demuestra geometría válida para otro modelo. Las escalas de hotspots/anomalías históricas no son escalas meteorológicas. El heatmap 3D suaviza y no conserva la lectura de celdas originales. La manipulación de DOM/globales y carga inicial de varios archivos limita separación de responsabilidades.

## Licencias y cartografía

LICENSE del commit: MIT, Copyright (c) 2026 OrbitaFire team. Reutilización directa requeriría conservar copyright y licencia; no hubo copia directa. La licencia del código no concede derechos sobre proveedores cartográficos.

Referencia usa OpenStreetMap, NASA GIBS Blue Marble, EOX Sentinel-2 cloudless, y en 3D elevation-tiles-prod. No incorporamos estos tres últimos; sus términos requieren verificación específica antes de futura adopción. AndesGuardian solo activa OSM, con atribución enlazada visible y política https://operations.osmfoundation.org/policies/tiles/ (sin bulk/offline, respetar caché y Referer). Datos OSM bajo ODbL: https://www.openstreetmap.org/copyright.

Alternativa evaluada: OpenTopoMap, https://opentopomap.org/credits (OSM/SRTM y cartografía CC-BY-SA, atribución propia). Su página de condiciones /about no estuvo accesible en esta revisión; se deja sin activar hasta confirmar condiciones del servicio y disponibilidad. No se infiere permiso de uso ilimitado de una licencia de estilo. Leaflet: BSD-2-Clause; React Leaflet: MIT.

El README oficial de OpenTopoMap (https://github.com/der-stefan/OpenTopoMap) confirma CC-BY-SA para el mapa online y anuncia la deprecación de teselas raster a favor de vectoriales. Esto refuerza la decisión de no activar su endpoint raster sin nueva revisión.
