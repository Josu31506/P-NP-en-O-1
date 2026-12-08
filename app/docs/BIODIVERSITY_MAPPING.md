# Cartografía de biodiversidad

La ruta `/biodiversity` distingue modo demostración y modo real. El catálogo permite búsqueda por nombre/grupo y filtro de categoría, muestra categorías globales/nacionales separadas, fuentes, hábitat, amenazas, calidad de ocurrencias y límites de inferencia.

El mapa reutiliza `FireWeatherMap`, el pronóstico GFS real, su grilla oficial de 221 celdas y la selección temporal/por celda. La capa violeta representa únicamente celdas para las que el disco de incertidumbre del registro cabe por completo en una celda derivada de los centros oficiales. Nunca se envían al frontend las coordenadas exactas ni los IDs de los registros no asignables. Los puntos no se unen en polígonos de distribución.

`/fire-weather?species=<id>` conserva la especie seleccionada en la URL; en modo live se puede activar/desactivar la capa de celdas asociadas y consultar la tabla de sectores por F/VPD. La selección de variable, hora, opacidad y celda se mantiene en el mapa común. Los indicadores GFS conservan resolución nominal ~27 km; no se presentan como meteorología local de ~3 km.

No hay imágenes integradas: se evita publicar contenido sin licencia verificada. Sin un checkpoint validado no se muestra capa WRF/IA. El catálogo no convierte categorías de conservación en ponderaciones meteorológicas ni en una alerta institucional.
