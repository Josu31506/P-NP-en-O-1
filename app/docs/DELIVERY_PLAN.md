# Plan de entrega de AndesGuardian

Revisión de referencia: `a435355fe684d023cad13b0d02e495883bcf3ac2` (`feature/biodiversity-mapping`). Este documento prepara la integración; no ejecuta merges ni modifica el repositorio meteorológico oficial.

## Estado para la entrega

- PR #2 → `develop`: abierto, mergeable, Actions exitosa (`47492795802`).
- PR #3 → `feature/official-weather-data`: abierto, mergeable, Actions exitosa (`47727825388`).
- PR #4 → `feature/model-integration`: abierto, mergeable, Actions exitosa (`47759173805`), head `fc263cc`.
- PR #5 → `feature/fire-weather-engine`: abierto, mergeable, Actions exitosa (`47760948022`), head `5a03cb1`.
- Las relaciones de ancestro verificadas son #2→#3→#4→#5. No se observó necesidad de rebase ni de reconstruir la historia.
- Se validó `a435355` en un worktree limpio: instalación con lockfiles, inspección de `static.npz`, adquisición real de GFS y GBIF, una actualización posterior desde caché, frontend live y pruebas de navegador.

## Estrategia Git segura para `develop`

No fusionar hasta recibir autorización explícita. Cuando se autorice:

1. Congelar los heads revisados y confirmar que los cuatro PR sigan abiertos, mergeables y con CI verde.
2. Fusionar #2 a `develop` con **merge commit**; no squash ni rebase. Mantener la rama fuente.
3. Retargetear #3 a `develop`. Verificar que su diff solo muestre integración de modelo, revisar el diff y esperar la nueva ejecución de Actions. Fusionar con merge commit.
4. Retargetear #4 a `develop`; repetir la revisión de diff/checks y fusionar con merge commit.
5. Retargetear #5 a `develop`; comprobar que su diff contenga solamente biodiversidad/consolidación pendiente, esperar CI y fusionar con merge commit.
6. Verificar que `develop` contenga los cuatro heads, que Actions pase sobre el resultado y que no se eliminen ramas dependientes.

La estrategia usa la ascendencia existente: las ramas posteriores contienen el head de su rama base. Si al retargetear GitHub muestra cambios duplicados, conflictos o una base que no es ancestro, detenerse y revisar la gráfica; no solucionar con force push, rebase o squash.

## Instalación y operación

Requisitos: Python ≥3.11, `uv`, Node ≥22.20, npm, red para Open-Meteo/GBIF y `static.npz` accesible en solo lectura. Usar rutas locales, no versionar `static.npz`, datos de competencia, caches ni releases.

```powershell
cd C:\ruta\AndesGuardian
$env:ANDES_STATIC_NPZ = 'C:\ruta\P-NP-en-O-1\data\static.npz'
uv sync --project app/backend --locked --all-groups
npm ci --prefix app/frontend
uv run --project app/backend andesguardian inspect --static "$env:ANDES_STATIC_NPZ"
uv run --project app/backend andesguardian refresh `
  --static "$env:ANDES_STATIC_NPZ" `
  --output app/frontend/public/data/live `
  --cache "$env:LOCALAPPDATA\AndesGuardian\cache" `
  --gbif-cache "$env:LOCALAPPDATA\AndesGuardian\gbif-cache" `
  --hours 24 --past-hours 2 --ttl 3600 --refresh-gbif
npm run dev --prefix app/frontend
```

`--refresh-gbif` se usa para la primera adquisición o una actualización de ocurrencias solicitada expresamente. Las actualizaciones meteorológicas posteriores ejecutan el mismo comando sin esa opción y conservan la caché. Si falla una fuente o validación, el puntero raíz conserva el release completo anterior; sin release previo la interfaz debe mostrar datos no disponibles. Consulte [README](../README.md) para instalación inicial, actualización y comandos de calidad.

## Recepción del bundle de Kaggle y modelo definitivo

No se debe entrenar ni fabricar pesos para preparar esta entrega. IA continúa deshabilitada hasta completar cada punto:

1. Recibir el bundle exportado dentro de `/kaggle/working/` y comprobar que Kaggle lo haya adjuntado como output recuperable. Registrar revisión del código de entrenamiento, versiones, semillas y el identificador/CSV de submission asociado.
2. Verificar la lista de archivos, SHA-256 del bundle, checkpoint y CSV de submission. Confirmar el permiso de uso/publicación de pesos y entradas; rechazar secretos, datasets completos o restringidos.
3. Revisar el manifiesto contra [MODEL_INTEGRATION.md](MODEL_INTEGRATION.md): arquitectura/config exactas, pesos, orden/unidades de canales, desnormalización, estadísticas y climatología guardadas, características topográficas, ventanas/política de huecos, resolución, orientación, estado de arquitectura y referencias de artefactos.
4. Implementar el adaptador como paquete Python revisado que declare el entry point `andesguardian.inference_adapters`. El bundle aporta datos/configuración; no se ejecuta código arbitrario sin revisión. El adaptador debe reutilizar estadísticas exportadas, sin recalcularlas con el pronóstico operativo.
5. Reproducir una muestra de validación permitida con la función original y el adaptador sobre idénticos bytes y ventanas. Comparar preprocesamiento, campos estáticos, tensor de salida normalizado, desnormalización y predicción física. Reportar errores absoluto/relativo y tolerancias por dtype/dispositivo. Contrastar la muestra de submission con el CSV original cuando los datos estén autorizados.
6. Ejecutar `andesguardian inspect-model` y `andesguardian check-model`; no tratar un manifiesto válido como checkpoint cargado ni como adaptador/paridad validados.
7. Solo tras paridad aprobada, ejecutar `andesguardian refresh --model-manifest <manifiesto>`. Revisar hashes, `sourceForecastId`, timestamps, resolución y disponibilidad antes de que la UI ofrezca IA. El pipeline publica `ai.json` y sus indicadores desde la grilla WRF nativa 70×35; no interpolar GFS para simular IA.
8. Confirmar que exposición use asociaciones `wrfCellIndex` y el mismo ID del pronóstico IA. Comparar GFS/IA en tiempos emparejados y documentar diferencias observadas; no declarar mayor precisión sin evaluación independiente.

Los contratos y pruebas controladas preparan esa ruta, pero **actualmente no hay checkpoint definitivo ni adaptador/paridad real**. Los test doubles solo prueban el contrato y no habilitan la IA.

## Incorporación futura a `P-NP-en-O-1`

La inspección local de solo lectura encontró `app/gfs_forecast.py` y `app/ejemplo_producto.py`; además existen `train/`, `feature_engineering/`, `models/`, `data/`, `research/`, `requirements.txt`, `README.md` y `.gitignore`. No hay un archivo raíz `LICENSE`/`COPYING` versionado en la revisión inspeccionada. El checkout contiene cambios locales ajenos a este trabajo. No se modificó ni se debe limpiar ese árbol.

Propuesta para evitar colisiones y preservar la organización exigida:

```text
app/                         # scripts oficiales existentes; intactos
train/                       # entrenamiento y exportación Kaggle existentes
data/                        # datos sujetos a las reglas de los organizadores; no copiar
product/andesguardian/       # integración de producto versionada como subtree
  backend/                   # CLI, inferencia, pipeline GFS, ciencia, biodiversidad y tests
  frontend/                  # interfaz y pruebas de UI/browser
  contracts/
  docs/
  LICENSES/                  # avisos/licencias con redistribución permitida
  model-provenance/          # manifiesto, hashes y vínculo a submission; nunca secretos
```

Importar la historia de AndesGuardian con una integración tipo `git subtree` bajo `product/andesguardian/` y un merge commit. Esto evita sobrescribir `app/`, el `README.md`, `.gitignore` y los directorios existentes en la raíz. Ajustar workflows y comandos para usar `uv --project product/andesguardian/backend` y npm en `product/andesguardian/frontend`; conservar entrenamiento/inferencia originales donde están y añadir únicamente el adaptador revisado en el paquete de producto. Antes de importar, acordar licencia del código y de cada dependencia; la ausencia de `LICENSE` no concede permisos. Mantener `static.npz`, train/test datasets, checkpoints y cachés fuera de Git según autorización de los organizadores. Conservar manifiesto de modelo, hashes, revisión Git y submission como trazabilidad del artefacto.

La propuesta no cambia todavía `P-NP-en-O-1` ni publica sus datos. El prefijo evita el choque de directorios; el `README.md` de producto se mantiene dentro del subtree y el README oficial se actualiza con una sección/enlace, no se reemplaza.

## Experiencia de demostración

El recorrido de campo y sus límites están en [DEMO_GUIDE.md](DEMO_GUIDE.md). La secuencia presenta la problemática y fuentes de *Puya raimondii*, lleva a GFS real, VPD/F, especie, celdas GBIF, máximos y evolución, explica la priorización exploratoria y termina con fuentes/limitaciones. La comparación GFS/IA se prepara para después de la paridad y no comunica resultados inexistentes.

## Estado actualizado de F15 (rama de integración)

La rama dependiente `feature/f15-production-integration` implementa el adaptador F15 y se validó con una adquisición real GFS → inferencia CUDA → indicadores → exposición → UI en Meteorología, Incendios y Biodiversidad. La ejecución fresca `20261208T041527Z-8f1f61ee` usó el modelo provisional `f15-a7cd748e2ac5c72a`, corrida `b4c97881-a79f-4a98-ba0c-dae7a5ef5b40`, y 48 checkpoints seguros con el bundle SHA-256 documentado en [F15_INFERENCE.md](F15_INFERENCE.md). La salida fue `(47,70,35,4)`: 23 marcas previas de contexto y 24 desde la hora actual inclusive, no 47 horas futuras. Se probó selección de variable/hora/celda, opacidad, sincronización UTC, vista responsive y accesibilidad. El release live y capturas se mantienen fuera de Git.

F15 sigue provisional. No se ha verificado qué submission oficial generaron exactamente esos checkpoints; el CSV reconstruido no sustituye a la submission histórica ni hereda su score. En esta rama de entrega el runtime `f15_inference.py` está incluido bajo `train/`; ya no depende de un worktree externo. El bundle privado de pesos sigue separado y la identidad histórica Kaggle permanece pendiente de cotejo. La comparación entre el runner original y adaptador en CUDA coincidió exactamente para la muestra registrada; CPU/CUDA no pasó la tolerancia fijada. Ver [F15_INFERENCE.md](F15_INFERENCE.md) y [INFERENCE_PARITY.md](INFERENCE_PARITY.md).

Se volvió a medir CPU/CUDA con la serie live de 47 tiempos. La tabla MAE/RMSE/máximo por variable y los hashes del CSV reconstruido están documentados en [INFERENCE_PARITY.md](INFERENCE_PARITY.md). La ventana live contiene 23 horas previas de contexto y 24 marcas desde la hora actual; la interfaz explica el corte y no presenta 47 marcas como 47 horas futuras.

La validación limpia de Fase 10.3 generó el release final `20261208T043238Z-31c761ac` desde una instalación aislada de Python/Node con lockfiles, `static.npz` leído desde P-NP y runtime F15 de la rama local aún no publicada. Open-Meteo y GBIF se consultaron de nuevo; dos actualizaciones posteriores verificaron `requests: 0` desde caché y conservaron los releases completos. El browser check con este pronóstico real pasó en seis rutas y cuatro anchuras, sin errores de consola ni violaciones Axe. Evidencia y comandos registrados en [F15_INFERENCE.md](F15_INFERENCE.md); no implica identidad de submission Kaggle ni runtime P-NP ya publicado.

## Pendientes y condiciones de entrega

- Confirmar identificador/submission y SHA-256 de CSV que correspondan a los checkpoints F15 exactos; autorización para usar/distribuir los pesos.
- Acordar distribución autorizada del runner F15 y sus dependencias, sin modificar P-NP desde este producto ni depender de archivos locales no versionados.
- Validar el paquete completo desde instalación limpia con artefactos aprobados y registrar paridad por dispositivo; resolver la discrepancia CPU/CUDA o documentar CUDA como requisito de ejecución.
- Mantener la etiqueta provisional, no atribuir score histórico y no declarar superioridad meteorológica hasta verificar identidad y evaluación independiente.
- Conseguir histórico meteorológico verificable antes de habilitar HDF histórico.
- Confirmar permisos de código, bundle, datasets y activos antes de integrar en el repositorio de organizadores.
- Publicar la rama de integración como PR dependiente de `feature/biodiversity-mapping`, sin merge automático; preservar PR #2–#5 y su historia encadenada.
