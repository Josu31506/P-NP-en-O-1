# Hackathon IA PUCP 2026 — AndesView

**AndesView — Guardianes de nuestra riqueza natural.** Herramienta de apoyo a guardaparques y equipos de conservación para explorar el pronóstico meteorológico, peligro meteorológico de incendios, relieve y registros documentados de biodiversidad en la Cordillera Blanca.

**Demo desplegada:** [Abrir AndesView en Vercel](https://frontend-seven-iota-82.vercel.app/). También puedes ejecutar el proyecto en local; consulta [Primera instalación](#primera-instalación).

## Qué entrega

- Pronóstico GFS de Open-Meteo en la grilla 17×13 y downscaling experimental F15 en grilla 70×35 cuando se configure su bundle autorizado.
- VPD, FMI e índice F de Sharples como indicadores de peligro meteorológico; no predicen igniciones ni incendios activos.
- Registros de biodiversidad GBIF con agregación espacial conservadora y exposición enlazada al pronóstico.
- Interfaz cartográfica AndesView con timestamps UTC, evolución por hora y fuentes/limitaciones visibles.

## Modelo F15 y procedencia

F15 es un ensemble congelado de 18 modelos base (seis familias por tres semillas) y 30 especialistas (diez combinaciones de variable/ventana por tres semillas), que transforma cuatro canales GFS `[RH,T,U,V]` de 17×13 a la grilla WRF de 70×35. F15 original de Fabricio obtuvo el score histórico `0.49318`; F15 reconstruido obtuvo el score público confirmado `0.49317`. Son submissions distintas. El CSV reconstruido tiene SHA-256 `9dba31770f0458b6f644cdec5f08ddca9792a81bda5db87478628823439963fc`; el SHA del ZIP privado coincide con el publicado en [models/manifest.json](models/manifest.json) y los 48 checkpoints corresponden a los hashes fuente del bundle. La comparación CUDA local, sin embargo, presentó diferencias numéricas frente al CSV reconstruido. Por eso F15 permanece provisional hasta cerrar esa paridad; no se exige ni se usa el CSV histórico de `0.49318` para acreditar `0.49317`.

Pesos: [`F15_final_weights.zip` en Google Drive](https://drive.google.com/file/d/1vx2GEGkZ6RLg_-MF-AtqOBtLjzyWye9M/view?usp=sharing). SHA-256: `219216d192b0a86a2cbd16416d4c94ee3de9f992be72f10a25e7f66b83c23f9e`. El archivo incluye 48 checkpoints (18 base + 30 especialistas), manifiestos y configuración de pesos; descarga, extracción y ejecución están en [`models/README.md`](models/README.md). La relación entre el ZIP y la ejecución de Kaggle no está confirmada: la versión pública entrenó los 48 modelos, pero falló al preparar el bundle antes de inferencia y submission.

## AndesView en funcionamiento

![Captura real de AndesView con meteorología e inferencia F15](app/docs/assets/andesview-f15-live.png)

La captura corresponde a una ejecución local con pronóstico Open-Meteo real e inferencia CUDA F15; el modelo aparece provisional mientras se resuelve la diferencia numérica descrita en la sección anterior.

## Usuario y problema

Está dirigido a guardaparques y personal de conservación que necesitan revisar condiciones meteorológicas próximas, localizar biodiversidad documentada y priorizar observación preventiva en la Cordillera Blanca. Los indicadores describen condiciones meteorológicas asociadas al peligro de fuego; no estiman probabilidades de ocurrencia, ignición, propagación o superficie quemada.

## Requisitos

- Windows PowerShell 5.1+, Python 3.12, `uv`, Node 22.20+ y npm.
- `static.npz` oficial en una ruta local de solo lectura.
- Acceso a Open-Meteo; la actualización GBIF se solicita explícitamente.
- CUDA NVIDIA para la ruta de inferencia F15; la paridad con la submission reconstruida sigue pendiente. CPU es una ruta diagnóstica y no tiene paridad aceptada.
- Los datos oficiales de competencia no se incluyen en Git. Los pesos se descargan desde el enlace de Google Drive indicado arriba y se verifican con SHA-256 antes de extraerlos.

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

La demo pública de Vercel sirve el frontend estático. En este tipo de despliegue, la adquisición GFS y la inferencia F15 deben correr en un worker/backend controlado con acceso a los datos y, para F15, CUDA; luego se publican releases completos de forma atómica al hosting. El navegador no ejecuta PyTorch ni CUDA.

## Actualizaciones posteriores

Reutilice `uv`, `node_modules`, el mismo archivo oficial `static.npz` y las mismas cachés. Vuelva a ejecutar `andesguardian refresh` sin `--refresh-gbif` para actualizar GFS y reutilizar el release GBIF sanitizado; agregue `--refresh-gbif` solo para renovar deliberadamente las ocurrencias. Para iniciar el frontend, use de nuevo `npm run dev --prefix app/frontend`.

Si una fuente o validación falla, el pipeline conserva el último release completo; sin uno previo, el modo real muestra indisponibilidad. Los archivos live y cachés locales no se versionan.

## Entrenamiento reproducible F15 en Kaggle

Notebook F15 — ejecución en Kaggle: [F15-Modelo oficial, versión 1](https://www.kaggle.com/code/josurenzo/f15-modelo-oficial). La página pública confirma el notebook y la versión; su ejecución entrenó los 48 modelos, pero terminó con error durante la conversión del bundle seguro (`CNNRTAnomaly.__init__()` recibió el argumento inesperado `use_terrain`). No produjo inferencia ni submission, por lo que no se declara completada correctamente. El notebook versionado en este repositorio es [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb); actualmente se conserva sin salidas de ejecución. Guía y dependencias: [`train/KAGGLE_SUBMISSION.md`](train/KAGGLE_SUBMISSION.md), [`train/requirements-f15-kaggle.txt`](train/requirements-f15-kaggle.txt). Para reproducirlo, adjunte los archivos oficiales de competencia (`train.npz`, `test.npz`, `static.npz`, `sample_submission.csv`), habilite Internet y GPU T4, deje `TRAIN_MODE=True` y ejecute todas las celdas. La receta exporta submission/manifiesto/bundle a `/kaggle/working/f15_submission_artifacts/` si todas las celdas concluyen correctamente.

No vuelva a entrenar para probar la aplicación. Para inferencia del producto, la descarga y el procedimiento de ejecución están descritos en [`models/README.md`](models/README.md). Los pesos y sus manifiestos no están versionados en Git.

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
- Aplicativo desplegado: [Demo pública de AndesView en Vercel](https://frontend-seven-iota-82.vercel.app/).

## Seguridad y distribución

El repositorio no contiene `train.npz`, `test.npz`, CSV de submission, pesos `.pt`/`.safe.pt`, secretos ni salidas live. El bundle se distribuye mediante el enlace de Google Drive y su integridad se verifica con el SHA-256 documentado en [`models/README.md`](models/README.md). La página de Drive fue accesible sin iniciar sesión y mostró el botón de descarga.
