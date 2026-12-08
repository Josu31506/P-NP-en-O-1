# Selección de especies del catálogo operativo

Selección basada en taxonomía aceptada GBIF, fuentes de conservación y registros geográficos con licencia y precisión suficientes. Corte de adquisición: artefacto GBIF de 2026-12-07 UTC. Los conteos describen respuesta filtrada de GBIF, no abundancia.

| Especie | Grupo / categoría | Evidencia local de consulta | Celdas GFS con incertidumbre compatible | Decisión |
|---|---|---:|---:|---|
| *Puya raimondii* | Bromeliaceae; global EN (IUCN 2009), Perú EN (DS 043-2006-AG) | 49 resultados GBIF en dominio | 1 | Principal del storytelling; localizaciones exactas omitidas. |
| *Polylepis weberbaueri* | Rosaceae; global NT, Perú VU (marcos separados) | 129 resultados | 10 registros asociados en producto | Incluida; la identificación taxonómica de herbario puede necesitar verificación experta. |
| *Polylepis sericea* | Rosaceae; global VU (GBIF taxon), evaluación primaria/versionado no confirmado | 89 resultados | 11 registros asociados | Incluida con nota de procedencia/categoría pendiente. |
| *Anairetes alpinus* | Tyrannidae; global VU, IUCN 2025 | 110 resultados | 0 | Catálogo incluido; 0 registros publicables/asignables por incertidumbre o licencia. No se interpreta como ausencia. |
| *Zonotrichia capensis* | Passerellidae; global LC, IUCN 2020 | 1,779 resultados | 36 registros asociados | Control de especie de menor preocupación; registros puntuales son solo evidencia de ocurrencia. |
| *Microspingus alticola* | Thraupidae; categoría no resuelta (LC vs NT) | Se verificó taxón y se observó discrepancia bibliográfica | — | Excluida operativamente hasta verificar el assessment primario vigente. |

En total, la descarga real recuperó 2,156 resultados brutos, con paginación completa. Se exportaron 58 registros de licencia compatible cuya incertidumbre espacial cupo dentro de al menos una celda oficial; 19 registros validados pero no asignables quedaron solo en conteos (sin IDs), y 2,079 resultados se descartaron por licencia, incertidumbre, fecha o discrepancia taxonómica. Las sumas pueden variar por actualizaciones del índice GBIF; cada artefacto fija su fecha, consultas y hashes.

La consulta es sobre envolvente de celdas WRF; la exposición actual usa el campo GFS de 17×13 (~27 km). No se genera un polígono de distribución, no se infiere ausencia y no se usa categoría para alterar el orden meteorológico.
