# Inventario del modelo

- Modelo asociado en los metadatos de entrega: F15, ensemble de 18 redes base y 30 especialistas, tres semillas por componente.
- Runtime reproducible versionado en `train/models` y `train/experiments/final_ensemble` / `train/experiments/per_var_dyn`.
- El bundle privado de 48 checkpoints se preparó como `F15_final_weights.zip`; no se versiona ni se incluye en este repositorio. `models/manifest.json` documenta hashes y el procedimiento de entrega.
- El archivo `static.npz` y datasets oficiales también son externos y no se copian.
- El manifiesto `train/outputs/phase_10/safe_bundle/model.json` solo existe después de extraer el bundle autorizado. El estado permanece provisional hasta cotejar la submission original.

No confundir manifiesto válido, presencia de checkpoints, adaptador implementado y predicción/paridad verificada: son niveles de evidencia distintos. El adaptador está integrado; para validar la inferencia se necesitan bundle autorizado, CUDA y un checkout de datos oficiales. No se atribuye el score reportado por el equipo a los pesos mientras no se verifique el CSV histórico.
