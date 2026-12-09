# Checkpoints F15

## Descarga e integridad

Descargue [`F15_final_weights.zip` desde Google Drive](https://drive.google.com/file/d/1vx2GEGkZ6RLg_-MF-AtqOBtLjzyWye9M/view?usp=sharing). El SHA-256 esperado del ZIP es `219216d192b0a86a2cbd16416d4c94ee3de9f992be72f10a25e7f66b83c23f9e` (≈136 MiB; tamaño comprimido: 142,854,194 bytes). La página de Drive muestra el archivo y un botón de descarga sin solicitar iniciar sesión. Verifique el archivo antes de extraerlo:

```powershell
Get-FileHash .\F15_final_weights.zip -Algorithm SHA256
Expand-Archive .\F15_final_weights.zip -DestinationPath .\P-NP-en-O-1 -Force
```

El ZIP incluye 48 checkpoints `.safe.pt` —18 modelos base y 30 especialistas, con semillas 0, 1 y 2—, los manifiestos `bundle_safe.json` y `model.json`, y `base_weights_holdout.json`. No incluye datasets ni CSV de submission. El SHA-256 publicado en el [`manifest.json` del repositorio](manifest.json) corresponde al ZIP. Ese manifiesto y `bundle_safe.json` listan los mismos 48 archivos y SHA-256 bajo `train/outputs/phase_10/safe_bundle/models/`; los 48 hashes del ZIP se verificaron y coinciden.

Al extraer en la raíz del checkout, debe quedar `train/outputs/phase_10/safe_bundle/` junto con `train/experiments/final_ensemble/base_weights_holdout.json`. Compruebe que `bundle_safe.json` enumera 48 checkpoints y que sus hashes coinciden antes de usar el bundle.

## Procedencia y relación con la submission

El bundle declara el ID `f15-f9afd887ecb0b5a8` y runtime `f15-aee9a78e068744e3`. `models/manifest.json` registra la submission reconstruida `f15_reconstructed.csv`, SHA-256 `9dba31770f0458b6f644cdec5f08ddca9792a81bda5db87478628823439963fc`, score reportado `0.49317` y la verificación del equipo. El F15 original de Fabricio obtuvo `0.49318` en una submission distinta.

La página [Notebook F15 — ejecución en Kaggle](https://www.kaggle.com/code/josurenzo/f15-modelo-oficial) es pública y muestra la versión 1. Esa ejecución entrenó las 48 redes, pero falló al convertir los checkpoints a bundle seguro (`CNNRTAnomaly.__init__()` recibió el argumento inesperado `use_terrain`); no llegó a inferencia ni generó la submission. Por tanto, no se puede afirmar que ese run de Kaggle produjera este ZIP ni la submission reportada. La procedencia y la comparación CUDA local están documentadas en [`INFERENCE_PARITY.md`](../app/docs/INFERENCE_PARITY.md); la paridad exacta sigue provisional.

## Ejecutar el modelo

En Windows PowerShell, desde la raíz del repositorio, configure el bundle local y ejecute el backend con las dependencias del proyecto:

```powershell
$env:ANDES_MODEL_ROOT = (Resolve-Path .).Path
uv sync --project app/backend --locked --all-groups
uv run --project app/backend andesguardian inspect --static "$env:ANDES_STATIC_NPZ"
uv run --project app/backend andesguardian refresh --static "$env:ANDES_STATIC_NPZ" --output app/frontend/public/data/live --cache "$env:LOCALAPPDATA\AndesGuardian\cache" --gbif-cache "$env:LOCALAPPDATA\AndesGuardian\gbif-cache" --hours 24 --past-hours 2 --ttl 3600
```

Proporcione además `ANDES_STATIC_NPZ` con la ruta local de solo lectura a `static.npz`. La inferencia F15 requiere PyTorch compatible y CUDA NVIDIA. Sin el bundle verificado, el producto debe indicar que IA no está disponible. Un bundle válido no prueba paridad con la submission; consulte [INFERENCE_PARITY.md](../app/docs/INFERENCE_PARITY.md).
