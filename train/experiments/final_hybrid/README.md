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


## Fase 9.1: F15-PROXY-S0 y procedencia OOF

`oof_runner.py` ejecuta las 16 configuraciones congeladas de F15 con seed 0 en F1, F2 y F3. Carga la configuración de los checkpoints de referencia, pero inicializa y entrena pesos nuevos para cada cutoff temporal. Cada fit usa `train_idx` anterior al bloque; la climatología meteorológica se estima solo con ese subconjunto. Las ventanas de entrada usan únicamente X de GFS disponible hasta la hora objetivo; ninguna etiqueta WRF de validación entra en el ajuste.

El runner requiere CUDA, persiste checkpoint y predicción al completar cada configuración, registra hashes, commit, timestamps de train y validación, orden RH/T/U/V, métricas, tiempo, VRAM y dispositivo, y reanuda solo cuando la identidad y los hashes coinciden. No sobrescribe un directorio parcial o incompatible. El manifiesto completo de un fold requiere las seis bases y los diez expertos.

```powershell
$env:DATA_DIR = 'C:\ruta\privada\data'
python -m train.experiments.final_hybrid.oof_runner --folds F1,F2,F3 --budget-minutes 60
python -m train.experiments.final_hybrid.assemble_proxy
python -m train.experiments.final_hybrid.legacy_artifacts
python -m train.experiments.final_hybrid.compare_h03
```

`assemble_proxy.py` aplica las reglas históricas F15 congeladas: `base_weights_holdout.json` (normalizado por variable) y mezcla F12 de los expertos. Esas ponderaciones son retrospectivas y sus bloques históricos pudieron influir en su selección. F15-PROXY-S0 no es F15 completo: utiliza una semilla recién entrenada y no hereda los 48 pesos de la submission.

`audit.py` verifica los artefactos OOF contra los archivos fuente, la partición F1/F2/F3, el cutoff de train, truth/timestamps, variables y hashes. Compara solo predicciones con la misma verdad y horas, agrega SSE, calcula RMSE por variable, correlación de residuos y bootstrap pareado. `promotion_gates` deriva causalidad, estabilidad y reproducibilidad de manifests, tres seeds y pares de rerun; ya no acepta flags booleanos del llamador. F1/F2 sirven para el piloto; F3 queda como diagnóstico y no se usa para ajustar coeficientes. Todas las ventanas históricas siguen potencialmente expuestas.

`legacy_artifacts.py` clasifica los artefactos anteriores. H03 cuenta con predicción, verdad, timestamps y config guardada, y su media de semillas se puede comprobar aritméticamente; los ficheros antiguos no contienen un manifest de ejecución con hashes/cutoff. ST01 conserva predicción, verdad y timestamps, pero faltan config/cutoff en varios outputs. S06/E09/E10 no tienen aquí predicciones crudas suficientes. Estos niveles se reflejan en los informes privados y no se presentan como procedencia completa.

El diccionario oficial de unidades de la competencia no estuvo accesible en la inspección local/web. Por ese motivo no se entrenan las variantes K03-B/C que dependen de unidades físicas. Los supuestos RH %, T K y U/V m/s permanecen pendientes de confirmación oficial. Los reportes, modelos, predicciones, hashes y datos de `train/outputs/phase_9_1/` se excluyen de Git.

## Fase 9.2: confirmación causal multisemilla H03/F15

`h03_oof_runner.py` ejecuta la implementación original `CNNTerrain` desde un checkout aislado fijado en el commit de Fabricio `2b18508af7b2be66af3e738651b134638cf4cdaa`. No copia ni modifica `train/utils` o `train/models` entre ramas. Antes del primer fit contrasta los parámetros congelados de H03 con las configuraciones guardadas en los NPZ históricos; seed0 F3 se marca como configuración histórica ausente.

Cada fit recibe un `Split` construido únicamente con X, Y y timestamps anteriores al inicio del fold. La verdad de validación no es accesible al método `fit`; la predicción usa luego las entradas GFS hasta la hora objetivo. `val_frac=0` evita selección de época. El runner registra hashes de los módulos topográficos y sus dependencias, los dos datasets, commit, configuración, semillas, cutoff, tiempos, target, checkpoint, predicción, climatología de train, VRAM y duración. Se reanuda únicamente con artefactos completos y hashes e identidad coincidentes.

```powershell
$env:DATA_DIR = 'C:\ruta\privada\data'
$source = 'C:\ruta\al\worktree\fabricio'
$legacy = 'C:\ruta\privada\train\outputs'
python train/experiments/final_hybrid/h03_oof_runner.py `
  --source-root $source --data-dir $env:DATA_DIR --legacy-root $legacy `
  --folds F1,F2,F3 --seeds 0,1,2 --budget-minutes 90
python -m train.experiments.final_hybrid.oof_runner `
  --folds F1,F2,F3 --seeds 1,2 --budget-minutes <minutos_restantes> `
  --out train/outputs/phase_9_2/oof/f15
python -m train.experiments.final_hybrid.build_multiseed
python -m train.experiments.final_hybrid.compare_phase92 --legacy-root $legacy
```

Los 48 artefactos F15 seed0 de Fase 9.1 son reutilizados tal como están. El auditor acepta su runner solo si el hash coincide con un blob Git inmutable preservado (en esos runs tempranos el HEAD anotado precedía al archivo runner). Los seeds F15 1 y 2 toman la configuración de los checkpoints base guardados como plantilla, pero entrenan pesos nuevos desde la semilla indicada; los checkpoints plantilla no se usan para inicializar pesos.

`build_multiseed.py` aplica sin reoptimizar las ponderaciones históricas para F15-S0/S1/S2 y promedia sus predicciones finales en float64, convirtiendo el promedio a float32. `compare_phase92.py` congela alpha=0.10 y evalúa J01-A (mezcla final), J01-B (solo base) y una comprobación complementaria con pesos iguales por variable entre arquitecturas base elegibles, excluyendo `rt` para U/V porque no predice esos canales. Los coeficientes expertos F12 de esa comprobación siguen siendo históricos.

F1/F2 son los únicos bloques de selección; F3 es diagnóstico de transferencia. Ninguno es un periodo virgen. Aunque los fits sean causales, las ponderaciones F15 históricas vieron targets de junio, por lo que la comparación retrospectiva del procedimiento de mezcla no es completamente causal. Los intervalos bootstrap no corrigen la exposición histórica. Los NPZ, checkpoints, manifiestos, hashes, métricas y el informe privado se quedan en `train/outputs/phase_9_2/`, ignorado por Git. Solo se prepara notebook Kaggle si el candidato satisface todas las puertas; el pipeline no envía una submission.

## Fase 9.3: diagnóstico residual y transferencia regularizada

`residual_diagnostics.py` resume errores OOF de F15 y H03 por variable, terreno, hora UTC, contexto meteorológico relativo, anomalías, mes y extremos. El muestreo del GFS a las coordenadas WRF respeta el padding cero del sampler original. Los cortes meteorológicos se ajustan con X pre-fold; unidades y convención de signo no verificadas se etiquetan como relativas o provisionales. F3 se conserva como diagnóstico.

`chronological_blend.py` congela un ajuste ridge convexo por variable, con penalización `lambda = 4 * mean((H03 - F15)^2)`, y solo aprende con timestamps oficiales anteriores al fold objetivo. Evalúa F1→F2 y F1/F2→F3. La segunda evaluación es diagnóstica y no participa en selección. El script compara además contra F15 histórico, una referencia de pesos iguales sobre componentes elegibles (excluye `rt` en U/V) y J01-A fijo. No explora alphas ni modifica umbrales de promoción.

`compare_phase92.py` informa por separado las correlaciones de residuos H03/F15 y J01-A/F15, además del error, sesgo y ganancia marginal por variable. Los artefactos y tablas con métricas reales se mantienen bajo `train/outputs/phase_9_3/` y se ignoran por Git.

`inference_context.py` valida hasta 24 muestras GFS horarias en orden RH/T/U/V y produce ventanas con la misma convención de relleno del entrenamiento. Es un adaptador de entradas, no un runner de inferencia completo: la disponibilidad de checkpoints F15, la identidad del bundle de submission y la paridad con el despliegue se deben verificar antes de usarlo operativamente.

La validación final de esta fase aprobó 48 pruebas de `train/tests`. La suite `feature_engineering/tests`, ejecutada desde su checkout aislado, aprobó 64 pruebas y omitió explícitamente 2 que requieren artefactos oficiales privados.

```powershell
$env:DATA_DIR = 'C:\ruta\privada\data'
python -m train.experiments.final_hybrid.residual_diagnostics --terrain-root C:\ruta\al\worktree\feature-engineering
python -m train.experiments.final_hybrid.chronological_blend
python -m train.experiments.final_hybrid.compare_phase92 --legacy-root C:\ruta\privada\train\outputs
python -m pytest train/tests -q --tb=short
```

Los pesos de F15 son históricos y estuvieron expuestos a etiquetas de junio. La transferencia retrospectiva, sus intervalos bootstrap y las correlaciones no garantizan generalización. La regeneración aislada de F15-MULTISEED-012 reproduce exactamente los tensores al reusar los mismos componentes; un ajuste duplicado de GPU con la misma semilla produjo diferencias pequeñas pero no bitwise, por lo que no se declara reproducibilidad exacta del entrenamiento. No se justifica un piloto topográfico adicional ni se promueve un cambio de modelo en esta fase. El acceso al CSV original de la submission y a los checkpoints/bundle desplegados queda pendiente para una verificación de identidad externa.
