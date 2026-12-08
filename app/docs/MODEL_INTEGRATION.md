# Integración de modelos

AndesView mantiene el motor meteorológico y sus indicadores independientes de F15. El adaptador `f15` usa el runtime versionado en `train/` y un bundle local, externo a Git. F15 recibe `[RH,T,U,V]` en GFS 17×13, timestamps horarios UTC y geometría oficial; produce WRF 70×35. La política nativa de rezagos es `repeat_current`, y la normalización/climatología se lee de cada checkpoint.

El contrato de `model.json` valida estructura, procedencia declarada, checksums y adaptador. El `bundle_safe.json` lista 48 hashes de checkpoints. `inspect-model` verifica el manifiesto; `check-model` intenta cargar el runtime. Ninguno acredita por sí mismo la identidad Kaggle ni la paridad de la submission.

Extraiga el ZIP autorizado en la raíz del repositorio y use `train/outputs/phase_10/safe_bundle/model.json`. El adaptador determina la raíz del producto a partir de su ubicación; opcionalmente se puede fijar `ANDES_MODEL_ROOT`. La inferencia aceptada operativamente requiere CUDA. Véase el [runbook](F15_INFERENCE.md).

## Estado de la submission

La hoja de entrega aportada por el equipo asocia F15 al score `0.49317` y a un CSV con SHA-256 `9dba31770f0458b6f644cdec5f08ddca9792a81bda5db87478628823439963fc`. La procedencia local contradice esa asociación: registra `0.49318` para otro nombre y no conserva el CSV histórico. Ambos metadatos están documentados y no se declara el score como reproducido hasta cotejo en Kaggle.
