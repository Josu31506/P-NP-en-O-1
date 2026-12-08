# Procedencia de las capas cartográficas

Revisado el 8 de diciembre de 2026. Las teselas y los límites se solicitan al proveedor en el navegador; esta aplicación no incluye un volcado local de la geometría oficial de SERNANP.

## Territorio protegido

| Capa | Proveedor y consulta | Coordenadas | Uso en AndesGuardian |
| --- | --- | --- | --- |
| Parque Nacional Huascarán (PN04) | [Servicio de descarga SERNANP, MapServer capa 1](https://geoservicios.sernanp.gob.pe/arcgis/rest/services/sernanp_visor/servicio_descarga/MapServer/1). Consulta por `anp_gid=13`, campos `anp_nomb,anp_codi`. | GeoJSON solicitado con `outSR=4326` (longitud, latitud; EPSG:4326). | Contorno, encuadre territorial y máscara únicamente visual. |
| Zona de amortiguamiento de PN04 | [Servicio de descarga SERNANP, MapServer capa 8](https://geoservicios.sernanp.gob.pe/arcgis/rest/services/sernanp_visor/servicio_descarga/MapServer/8). Consulta por `anp_codi='PN04'`. | GeoJSON solicitado con `outSR=4326` (longitud, latitud; EPSG:4326). | Capa separada, con línea discontinua; no se trata como área protegida ni como alerta. |

La geometría se verifica en tiempo de ejecución: código de área, tipo poligonal, coordenadas finitas dentro del rango EPSG:4326 y anillos cerrados. Los datos se mantienen en memoria del navegador para dibujar y recortar la visualización. No se guardan ni se redistribuyen como archivos del producto. Los términos del [visor oficial GeoANP](https://geo.sernanp.gob.pe/visorsernanp/) distinguen el uso de mapas derivados de la redistribución de los datos geográficos originales; por eso se conserva la atribución visible de SERNANP y no se publica un bundle de geometrías.

El servicio puede cambiar o no responder. En ese caso, la aplicación permite regresar a cobertura completa y comunica la indisponibilidad; no sustituye límites oficiales por polígonos aproximados. La consulta informa al usuario su fecha local de carga. La URL del servicio, los identificadores y la respuesta se pueden auditar desde las herramientas de red del navegador.

El alcance territorial implementado es el área focal PN04 y su zona de amortiguamiento. El rectángulo meteorológico GFS cubre una región más amplia; el servicio devuelve otras ANP candidatas dentro de la envolvente, pero esta fase no las carga ni las presenta como una búsqueda exhaustiva de intersecciones exactas con cada celda. Fuera de los dos límites dibujados, la ausencia de contorno no significa que no haya otra área protegida. Para operar en otra ANP hay que verificarla directamente en GeoANP/SERNANP.

## Mapas base

- **Calles y localidades:** [OpenStreetMap](https://www.openstreetmap.org/copyright), `tile.openstreetmap.org`, coordenadas de teselas Web Mercator. La atribución aparece en el mapa. Se respetan la [política de uso de teselas](https://operations.osmfoundation.org/policies/tiles/); la aplicación no precarga ni descarga lotes.
- **Topográfico:** [OpenTopoMap](https://opentopomap.org/about), con datos de OpenStreetMap y SRTM y licencia CC-BY-SA para el estilo. La atribución completa del proveedor y sus fuentes se muestra sobre el mapa. Se usa como tesela remota sin copia local.
- **Satélite:** [NASA EOSDIS GIBS](https://nasa-gibs.github.io/gibs-api-docs/access-basics/), capa `MODIS_Terra_CorrectedReflectance_TrueColor` en WMTS EPSG:3857, matriz `GoogleMapsCompatible_Level9`. La fecha disponible se obtiene del documento WMTSCapabilities; la atribución visible incluye NASA GIBS y la fecha. Es un compuesto MODIS de resolución nativa limitada, por lo que no debe interpretarse como imagen detallada de predio ni como observación simultánea al pronóstico.

La disponibilidad, latencia, cobertura, fecha y política de cada servicio dependen de terceros. Se conservan OSM como base alternativa y un control de recuperación cuando falla una fuente de teselas. No se requieren claves privadas.

## Interpretación de grillas y capas

GFS conserva sus 17 × 13 celdas y F15 sus 70 × 35 celdas, índices, coordenadas, timestamps y valores originales. El mapa no interpola ni agrega resolución. La vista territorial recorta el dibujo de las celdas a la geometría seleccionada; el indicador sigue representando el valor de la celda meteorológica completa. Una celda parcial es aquella cuyo polígono intersecta el territorio, pero no está completamente contenido en él. El sombreado exterior solo reduce su opacidad para facilitar la lectura.

Las asociaciones GBIF se representan en la grilla existente. No se dibujan puntos de ocurrencia ni polígonos de distribución y la vista de presencia incluye celdas asociadas fuera del parque. El límite del área protegida no representa riesgo ni exposición biológica.

En el mapa de indicadores de fuego, la rampa continua usa el mínimo y máximo finitos de la ventana pronosticada completa; si GFS y F15 comparten las mismas horas UTC y ambos productos están disponibles, el dominio visual común se calcula con los dos. Así el color no se renormaliza al cambiar hora o resolución. Si no se dispone del segundo producto, se muestra el rango de la resolución activa. El dominio es una escala gráfica del producto y no un umbral, clase de peligro ni fórmula científica.
