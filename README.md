# Hackathon IA PUCP 2026 — AndesView

**AndesView — Guardianes de nuestra riqueza natural.** Herramienta de apoyo a guardaparques y equipos de conservación para explorar el pronóstico meteorológico, peligro meteorológico de incendios, relieve y registros documentados de biodiversidad en la Cordillera Blanca.

## Qué entrega

- Pronóstico GFS de Open-Meteo en la grilla 17×13 y downscaling experimental F15 en grilla 70×35 cuando se configure su bundle autorizado.
- VPD, FMI e índice F de Sharples como indicadores de peligro meteorológico; no predicen igniciones ni incendios activos.
- Registros de biodiversidad GBIF con agregación espacial conservadora y exposición enlazada al pronóstico.
- Interfaz cartográfica AndesView con timestamps UTC, evolución por hora y fuentes/limitaciones visibles.

La referencia pública de score F15 `0.49317` y el hash de CSV `9dba3177…963fc` provienen de los metadatos entregados por el equipo. La documentación local de origen contiene una asociación/score distinto (`0.49318`) y no incluye el CSV histórico para comparación. Por ello el manifiesto mantiene la referencia indicada, pero el vínculo entre esos 48 checkpoints y la submission no está verificado de forma independiente. No se declara paridad con el CSV histórico ni se presenta el score como reproducción comprobada.

## Usuario y problema

Está dirigido a guardaparques y personal de conservación que necesitan revisar condiciones meteorológicas próximas, localizar biodiversidad documentada y priorizar observación preventiva en la Cordillera Blanca. Los indicadores describen condiciones meteorológicas asociadas al peligro de fuego; no estiman probabilidades de ocurrencia, ignición, propagación o superficie quemada.

## Requisitos

- Windows PowerShell 5.1+, Python 3.12, `uv`, Node 22.20+ y npm.
- `static.npz` oficial en una ruta local de solo lectura.
- Acceso a Open-Meteo; la actualización GBIF se solicita explícitamente.
- CUDA NVIDIA para la ruta de inferencia F15 validada. CPU es una ruta diagnóstica y no tiene paridad aceptada.
- Datos de competencia y pesos se obtienen/aprueban por separado; no se publican en Git.

## Primera instalación

Desde la raíz del repositorio:

```powershell
$env:ANDES_STATIC_NPZ = 'C:\ruta\autorizada\P-NP-en-O-1\data\static.npz'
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

Abra <http://127.0.0.1:5173>. `refresh --refresh-gbif` hace la primera consulta GBIF y descarga/valida meteorología real. Si se solicita inferencia IA, siga el runbook [`app/docs/F15_INFERENCE.md`](app/docs/F15_INFERENCE.md) y proporcione el bundle local: los pesos no están en este repositorio. Sin pesos autorizados el producto debe mostrar IA no disponible.

## Actualizaciones posteriores

Reutilice `uv`, `node_modules`, el mismo archivo oficial `static.npz` y las mismas cachés. Vuelva a ejecutar `andesguardian refresh` sin `--refresh-gbif` para actualizar GFS y reutilizar el release GBIF sanitizado; agregue `--refresh-gbif` solo para renovar deliberadamente las ocurrencias. Para iniciar el frontend, use de nuevo `npm run dev --prefix app/frontend`.

Si una fuente o validación falla, el pipeline conserva el último release completo; sin uno previo, el modo real muestra indisponibilidad. Los archivos live y cachés locales no se versionan.

## Entrenamiento reproducible F15 en Kaggle

Notebook: [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb). Guía y dependencias: [`train/KAGGLE_SUBMISSION.md`](train/KAGGLE_SUBMISSION.md), [`train/requirements-f15-kaggle.txt`](train/requirements-f15-kaggle.txt). En Kaggle adjunte únicamente los archivos oficiales de competencia (`train.npz`, `test.npz`, `static.npz`, `sample_submission.csv`), habilite Internet y GPU T4, deje `TRAIN_MODE=True` y ejecute todas las celdas. La receta entrena 18 redes base + 30 especialistas con semillas 0, 1 y 2 y exporta submission/manifiesto/bundle a `/kaggle/working/f15_submission_artifacts/`. El entrenamiento completo no se ha ejecutado en esta consolidación; el notebook aún no contiene salidas de una ejecución Kaggle real.

Para correr el notebook en un clon local con entrenamiento se requiere CUDA y data oficial, pero no es necesario ni se debe usar como validación de esta entrega. Para inferencia del producto, el procedimiento y el ZIP local están descritos en [`models/README.md`](models/README.md). El enlace Google Drive sigue pendiente de carga manual; no se publican pesos automáticamente.

## Informe del producto y equipo

El reporte con las seis respuestas de la competencia, arquitectura, propuesta de valor y limitaciones está en [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md). Completar los datos reales de integrantes y video pitch antes de la entrega; están marcados como pendientes y no se inventan.

## Pruebas y calidad

```powershell
uv run --project app/backend --locked pytest -q
npm test --prefix app/frontend
npm run lint --prefix app/frontend
npm run typecheck --prefix app/frontend
npm run build --prefix app/frontend
# Con Vite levantado en otra terminal:
npm run test:browser --prefix app/frontend
```

El starter oficial del template permanece en `train/starter_notebook.ipynb`; el notebook final F15 es `train/submission_notebook.ipynb`. El código anterior de ejemplo del template está conservado en `app/ejemplo_producto.py` y `app/gfs_forecast.py`.

## Integrantes y video pitch

- Integrantes: **[PENDIENTE: nombres oficiales del equipo]**.
- Video pitch: **[PENDIENTE: URL pública autorizada]**.

## Seguridad y distribución

El repositorio no contiene `train.npz`, `test.npz`, `static.npz`, CSV de submission, pesos `.pt`/`.safe.pt`, secretos ni salidas live. El ZIP `F15_final_weights.zip` se prepara solo en el equipo local para carga manual a Google Drive y requiere confirmar permisos de redistribución antes de compartirlo.
