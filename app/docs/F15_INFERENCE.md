# F15 — instalación del bundle local

## Alcance y estado

El runtime de F15 y sus módulos están versionados en `train/` dentro de este repositorio. El archivo `F15_final_weights.zip` se distribuye por separado tras confirmar autorización; no está en Git. El bundle esperado contiene 48 checkpoints safe (18 base + 30 especialistas; semillas 0, 1, 2), `bundle_safe.json`, `model.json` y la configuración de pesos base. El ZIP se preparó en el equipo local y su integridad se comprobó contra los hashes de los 48 archivos.

El manifiesto declara el modelo **provisional**. F15 reconstruido se asocia, según confirmación del equipo, al score público `0.49317` y al CSV `f15_reconstructed.csv` (SHA-256 `9dba31770f0458b6f644cdec5f08ddca9792a81bda5db87478628823439963fc`). F15 original de Fabricio obtuvo `0.49318` en una submission distinta; no se exige su CSV histórico. Los 48 hashes fuente de checkpoints coinciden con la procedencia del bundle. Aun así, la regeneración CUDA local difiere del CSV reconstruido en 2,563,576/2,587,200 valores redondeados a tres decimales, con máximo absoluto 0.0010151367. Por ello no se declara paridad exacta y el modelo permanece provisional.

La ruta validada requiere CUDA. CPU se permite para diagnóstico, pero la comparación CPU/CUDA excedió la tolerancia acordada. Los indicadores científicos no dependen del modelo.

## Instalar datos y pesos

1. Descargue el dataset oficial de competencia por el medio autorizado y mantenga `static.npz` fuera de Git.
2. Verifique el SHA-256 de `F15_final_weights.zip` con el valor compartido en el canal privado de entrega.
3. Extraiga el ZIP en la raíz del repositorio. Debe aparecer `train/outputs/phase_10/safe_bundle/model.json` y `train/outputs/phase_10/safe_bundle/bundle_safe.json`.
4. Instale Python 3.12, `uv` y el entorno F15 con CUDA:

```powershell
uv sync --project app/backend --python 3.12 --locked --all-groups --extra f15
uv run --project app/backend python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

La última expresión debe reportar CUDA disponible. No use `device=auto` en CPU.

## Comprobar y ejecutar

Desde la raíz del repositorio:

```powershell
$env:ANDES_STATIC_NPZ = 'C:\ruta\al\dataset-oficial\static.npz'
$manifest = 'train\outputs\phase_10\safe_bundle\model.json'
uv run --project app/backend andesguardian inspect --static "$env:ANDES_STATIC_NPZ"
uv run --project app/backend andesguardian inspect-model --manifest $manifest
uv run --project app/backend andesguardian check-model --manifest $manifest
uv run --project app/backend andesguardian refresh `
  --static "$env:ANDES_STATIC_NPZ" `
  --output app\frontend\public\data\live `
  --cache "$env:LOCALAPPDATA\AndesGuardian\cache" `
  --gbif-cache "$env:LOCALAPPDATA\AndesGuardian\gbif-cache" `
  --hours 24 --past-hours 23 --ttl 3600 --model-manifest $manifest --device cuda --batch-size 8
npm ci --prefix app\frontend
npm run dev --prefix app\frontend
```

El adaptador resuelve el runtime desde el repositorio (variable opcional `ANDES_MODEL_ROOT`). Debe instalar los pesos bajo la ruta relativa incluida en el manifiesto; no necesita worktree o checkout externo. `check-model` ejecuta una comprobación de carga por CPU; la actualización operativa indicada debajo corre inferencia por CUDA. Por sí solo no prueba identidad con Kaggle ni paridad del CSV.

Los archivos live y cachés permanecen locales y están ignorados por Git. Si faltan pesos autorizados, si CUDA no está disponible o falla una comprobación, el release conserva IA como no disponible; nunca se sustituye por salidas simuladas.
