# Backend AndesView

Desde la raíz del repositorio, use el `static.npz` oficial en una ruta local de solo lectura:

```powershell
$env:ANDES_STATIC_NPZ = 'C:\ruta\autorizada\data\static.npz'
uv sync --project app/backend --locked --all-groups
uv run --project app/backend andesguardian inspect --static "$env:ANDES_STATIC_NPZ"
uv run --project app/backend andesguardian refresh `
  --static "$env:ANDES_STATIC_NPZ" `
  --output app/frontend/public/data/live `
  --cache "$env:LOCALAPPDATA\AndesGuardian\cache" `
  --gbif-cache "$env:LOCALAPPDATA\AndesGuardian\gbif-cache" `
  --hours 24 --past-hours 2 --ttl 3600
```

El extra opcional F15 requiere Python 3.12 y CUDA. Véase [`../docs/F15_INFERENCE.md`](../docs/F15_INFERENCE.md). La UI es estática con Vite; el backend publica archivos JSON, no un servidor FastAPI.
