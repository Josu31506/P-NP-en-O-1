# Validación temporal y variantes físicas experimentales

Este paquete contiene herramientas de auditoría para la integración final, no un modelo promovido ni una receta de submission. F15 permanece congelado como referencia del equipo.

## Métricas y selección

`metrics.py` agrega SSE por canal sobre los timestamps oficiales y calcula el score con denominadores fijos. No promedia RMSE entre folds. También calcula el score relativo a la climatología ajustada exclusivamente con los datos anteriores a cada fold.

`validation.py` planifica folds externos cronológicos y folds internos expansivos, ajusta un único peso convexo con regularización hacia F15 y evalúa bootstrap temporal pareado. Los umbrales operativos congelados son: mejora OOF >=0.002, mejora en al menos dos tercios de los folds externos, límite inferior bootstrap positivo para bloques de dos y cuatro días, sin regresión importante por variable, estabilidad entre semillas, ausencia de fuga y reproducibilidad. Son puertas conservadoras de decisión, no garantías de generalización.

Todos los bloques históricos se consideran potencialmente expuestos por el desarrollo previo. Este protocolo no crea retrospectivamente un holdout independiente. Los pesos no se ajustan con F3 ni con Kaggle.

## Features físicos experimentales

`dynamics.py` conserva la implementación heredada y expone una variante independiente: anomalías respecto a climatología horaria de entrenamiento, rapidez y dirección unitaria del viento, divergencia, vorticidad, advección, geometría del terreno e interacciones viento-relieve. Las derivadas espaciales usan coordenadas geográficas y distancias aproximadas sobre una esfera; las latitudes GFS descendentes se respetan mediante las coordenadas, no por el sentido del índice.

Las unidades documentadas asumen RH en %, temperatura en K y U/V en m/s; hay que confirmar esos supuestos con el diccionario oficial antes de cualquier entrenamiento. Se asume U positivo al este y V positivo al norte. La interpolación WRF→GFS no extrapola fuera del dominio y adjunta una máscara de validez. `cnn_uv_physics.py` es una subclase experimental y no cambia la carga de checkpoints de `cnn_uv_v2.py`.

## Auditoría y comandos

Desde la raíz del repositorio, con datos oficiales disponibles localmente:

```powershell
python -m train.experiments.final_ensemble.build_from_models train/artifacts/preds/f15_reconstructed.csv --recipe f12 --base-weights train/experiments/final_ensemble/base_weights_holdout.json --predictions-dir train/artifacts/preds/f15_reconstruction
python -m train.experiments.final_hybrid.temporal_pilot --data-dir data --output train/outputs/phase_9/temporal_pilot_climatology_private.json
python -m pytest train/tests -q --tb=short
```

Los predictores reconstruidos, manifiestos, hashes, CSVs, datos y reportes de distribución son privados e ignorados por Git. El manifiesto valida identidad de las fuentes, checkpoints, NPZ de predicción y CSV final.

## Estado y limitaciones

No se encontraron predicciones OOF de F15 ni un CSV realmente enviado para comparación directa. Por ello no se atribuye al CSV reconstruido el score público histórico. Los predictores disponibles de H03/ST01 no permiten verificar cronología de entrenamiento. No se entrenó K01/K02/K03 ni se generaron notebooks de candidatos, y no se promovió ningún ensemble.

La app actual ofrece solo dos horas de contexto, mientras algunos especialistas F15 necesitan ventanas más largas; el bundle de inferencia de la app no se considera listo para reproducir F15. Tampoco se ha confirmado de forma independiente el diccionario oficial de unidades meteorológicas. Antes de entrenar una variante física, se requieren predicciones OOF cronológicamente compatibles con F15, metadatos de cutoff, verificación de unidades y una interfaz de inferencia con el historial requerido.
