# Fuentes de biodiversidad y licencias

Consulta reproducible realizada el 6 de diciembre de 2026 en hora local (los artefactos anotan UTC). Área consultada: envolvente de bordes derivada de las 2,450 celdas WRF del `static.npz` de solo lectura; no se consultó ni modificó el repositorio meteorológico.

## Ocurrencias

- Taxonomía: `https://api.gbif.org/v1/species/match`, `strict=true`, nombre binomial exacto; se exige rango `SPECIES`, estado `ACCEPTED` y canonicalName idéntico.
- Registros: `https://api.gbif.org/v1/occurrence/search` con `taxonKey`, `geometry=POLYGON(...)` de dominio WRF, `occurrenceStatus=PRESENT`, `hasCoordinate=true`, `limit=300`, desplazamiento paginado. La respuesta puede reportar `DETECTED`; ambos valores se conservan como presencia de un registro, no abundancia.
- Se excluyen: `acceptedTaxonKey` discordante, licencias distintas de CC0/CC-BY, datum incompatible, falta de fecha/coordenada/incertidumbre, coordenadas fuera del dominio e `establishmentMeans` cautivo/cultivado/introducido.
- `CC-BY-NC`, `ND`, desconocidas y otras licencias no se publican. La política no presupone un uso comercial permitido.
- Caché HTTP local por URL y parámetros, con TTL de 24 h y reintentos. `--refresh` fuerza renovación. Respuestas con coordenadas permanecen en caché local fuera del repositorio; solo el producto público sanitizado se exporta.
- Se conservan ID de origen, fecha, incertidumbre, dataset, licencia, base del registro, cuestiones Darwin Core y celdas compatibles. No se exporta latitud/longitud. Tampoco se exportan IDs de registros cuya incertidumbre no permite asociación inequívoca, para que no puedan recuperarse coordenadas más precisas mediante el identificador.

Documentación API: [GBIF Occurrence API](https://techdocs.gbif.org/en/openapi/v1/occurrence), [uso y atribución GBIF](https://techdocs.gbif.org/en/data-use/), [formatos de descarga](https://techdocs.gbif.org/en/data-use/download-formats). El producto live conserva atribuciones y URL de los conjuntos de datos por registro, sin descargar archivos de dataset ni imágenes.

## Taxonomía, conservación y ecología

- *Puya raimondii*: POWO/Kew identifica nombre aceptado y rango Perú–Bolivia; IUCN global EN (evaluación 2009 referenciada desde POWO) y categorización nacional EN en DS 043-2006-AG. La revisión de García-Lino et al. 2024 discute ecología y conservación: [DOI 10.3389/fcosc.2024.1349553](https://doi.org/10.3389/fcosc.2024.1349553). No se publica mapa de puntos sensibles.

### Verificación de poblaciones en Cordillera Blanca

La presencia regional no depende de inferirla desde ocurrencias del producto: el portal científico de INAIGEM informa rodales de Puya de Raimondi en seis provincias de Áncash y que algunos están dentro del Parque Nacional Huascarán ([INAIGEM, proyecto Puya de Raimondi](https://puyaraimondii.inaigem.gob.pe/)). Un estudio de campo revisado por pares describe dos poblaciones de Áncash, Carpa y Cajamarquilla, una dentro del PNH ([estudio, Plants 2026](https://www.mdpi.com/2037-0164/17/6/43)); el trabajo de genética incluye población de Pachapaqui, Áncash ([Tumi et al. 2022, SciELO](https://www.scielo.org.pe/scielo.php?pid=S1727-99332022000200003&script=sci_arttext)). Son fuentes suficientes para documentar poblaciones dentro de Cordillera Blanca/Áncash, pero no para incorporar polígonos o coordenadas al producto. No se copian coordenadas publicadas ni se vinculan a registros GBIF con identificadores sensibles.
- *Polylepis weberbaueri*: POWO/Kew taxonomía y rango Ecuador–Perú. IUCN global NT (referencia de evaluación accesible vía [DOI 10.2305/IUCN.UK.2024-1.RLTS.T32993A231529476.en](https://doi.org/10.2305/IUCN.UK.2024-1.RLTS.T32993A231529476.en)); la literatura peruana reporta categoría nacional VU, no intercambiada con la global. Estudio de bosque relicto y categoría: [DOI 10.3390/f16060957](https://doi.org/10.3390/f16060957).
- *Polylepis sericea*: taxón y bandera IUCN VU visibles en [GBIF taxon 785PG](https://www.gbif.org/taxon/785PG); no se encontró la ficha primaria/versionada IUCN en esta auditoría y se marca esa limitación. Fuentes taxonómicas: [POWO/WFO monografía](https://doi.org/10.3897/phytokeys.203.83529).
- *Anairetes alpinus*: IUCN global VU, evaluada 12-05-2025, BirdLife International; [assessment DOI](https://doi.org/10.2305/IUCN.UK.2025-2.RLTS.T22699383A268598581.en). La evaluación describe Perú/Bolivia, bosque y tendencia decreciente. Se consultó BirdLife DataZone para el contexto de Polylepis.
- *Zonotrichia capensis*: candidata de preocupación menor; IUCN global LC, evaluación 10-02-2020, distribución nativa incluye Perú, hábitats sabana/matorral/pastizal: [assessment DOI](https://doi.org/10.2305/IUCN.UK.2020-3.RLTS.T22721079A138471375.en).
- *Microspingus alticola*: taxonomía GBIF confirmada, pero la categoría de conservación diverge entre fuentes consultadas (Peru Aves LC y BirdLife DataZone NT; se encontraron listados secundarios discrepantes). No se incorpora al catálogo operativo hasta resolver categoría/versiones con su evaluación primaria. Sus conteos no se confunden con individuos ni se incluyen en exposición.

Los estados son categorías globales salvo indicación explícita; el campo de categoría nacional se almacena y muestra separado. Las evaluaciones con fecha antigua o procedencia indirecta están rotuladas en la ficha. Los hábitats y amenazas describen literatura citada; no indican sensibilidad meteorológica cuantificada. No se usaron registros de GBIF como censos.

## Comprobaciones de seguridad de datos

Los PDF científicos locales permanecen exclusivamente en `references/fire-weather (directorio de referencias local, no incluido)` (solo lectura). `references/` se excluye con `.gitignore`; se verifica `git ls-files` y el diff antes de publicar. Los productos/ocurrencias live y la caché GBIF también están excluidos de Git.
