# Checkpoints F15: entrega privada

`F15_final_weights.zip` se generó para carga manual a Google Drive, no forma parte del repositorio público. Ruta local preparada: carpeta Descargas del equipo (`F15_final_weights.zip`) (≈143 MB). SHA-256 del ZIP: `219216d192b0a86a2cbd16416d4c94ee3de9f992be72f10a25e7f66b83c23f9e`.

El archivo contiene 48 checkpoints `.safe.pt` (18 redes base y 30 especialistas, semillas 0, 1 y 2), sus manifiestos de bundle, y `base_weights_holdout.json`. No incluye datasets ni CSV. La integridad individual se verificó contra los hashes del manifiesto del bundle seguro. Los checkpoints se originan de `f15-f9afd887ecb0b5a8` y los 48 SHA fuente se cotejaron con el manifiesto privado. El equipo confirma el score `0.49317` de la submission reconstruida; F15 original de Fabricio obtuvo `0.49318` en otra submission. El CSV reconstruido local tiene el SHA indicado en `manifest.json`. La regeneración completa local conserva IDs/orden, pero no reproduce exactamente sus valores redondeados; véase [paridad](../app/docs/INFERENCE_PARITY.md). Por ello, el adaptador conserva estado provisional sin exigir el CSV histórico de `0.49318`.

## Subida manual a Drive

1. Suba el ZIP desde la ruta local indicada a una carpeta de Drive autorizada.
2. Revise los permisos con el equipo. No habilite acceso público hasta confirmar la licencia y autorización de distribución de pesos.
3. Copie el enlace aprobado en el campo `download_url` de `manifest.json` o en la ficha privada de entrega. El placeholder no se reemplaza automáticamente.
4. Conserve el SHA-256 y compártalo junto con el enlace. Tras descargar, verifique en PowerShell:

```powershell
Get-FileHash .\F15_final_weights.zip -Algorithm SHA256
Expand-Archive .\F15_final_weights.zip -DestinationPath .\P-NP-en-O-1 -Force
```

Extraiga en la raíz del checkout `P-NP-en-O-1`; deben quedar `train/outputs/phase_10/safe_bundle/` y `train/experiments/final_ensemble/base_weights_holdout.json`. El directorio `models/` del ZIP aporta los metadatos. Verifique que `bundle_safe.json` enumere 48 hashes antes de apuntar AndesGuardian a `safe_bundle/model.json`.

## Estado de adaptación

Hay una implementación de adaptador F15 en `app/backend` y un manifiesto de compatibilidad en el bundle. El adaptador carga el runtime y los checkpoints locales desde la raíz del producto (variable opcional `ANDES_MODEL_ROOT`); requiere PyTorch compatible y CUDA para la ruta validada. El runtime local del modelo se incluyó en este release bajo `train/`. Sin el ZIP externo configurado, `inspect-model`/`refresh` no deben declarar IA disponible. Un manifiesto válido y checkpoints presentes no sustituyen una validación de paridad con la submission reconstruida; la diferencia observada está registrada en [INFERENCE_PARITY.md](../app/docs/INFERENCE_PARITY.md).

## Referencia externa

URL autorizada de Google Drive: **[PENDIENTE: subir y validar permisos]**.
