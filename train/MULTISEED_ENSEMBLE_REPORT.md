# Ensamble multisemilla

## Diseño

El flujo agrupa predicciones por arquitectura: primero promedia las semillas de cada miembro y luego combina los cuatro miembros en orden M1–M4. Los pesos admiten una distribución compartida o una matriz por variable en el orden RH, T, U, V; cada fila debe ser finita, no negativa y sumar uno. Los mapas de semillas son explícitos para S00, S05, S06 y S07.

Las predicciones guardadas incluyen identidad de modelo, configuración, datos, timestamps, orden de variables y suma de comprobación. Al reanudar, el runtime reutiliza solamente archivos compatibles y puede continuar desde seeds incompletas. Con el guardado desactivado, el flujo no intenta cargar cachés.

El notebook standalone se genera con python train/notebooks/generate_multiseed_ensemble_kaggle.py. Los coeficientes experimentales privados se deben introducir localmente en la copia de Kaggle; no se distribuyen en el repositorio.

## Estado de validación

La suite completa terminó con 56 pruebas aprobadas y una advertencia experimental de Optuna. Las pruebas unitarias cubren pesos compartidos y por variable, el orden de RH/T/U/V, los mapas de semillas, la forma de predicciones y la configuración congelada del miembro M2. La suite también ejecuta las importaciones de los módulos empaquetados en un directorio temporal aislado.

Los resultados numéricos, configuraciones privadas de ponderación, predicciones, manifiestos de ejecución y mediciones operativas se mantienen exclusivamente en 	rain/outputs/, ignorado por Git. No se afirma que el promedio multisemilla mejore el desempeño meteorológico ni que los pliegues usados sean una evaluación independiente.

## Limitaciones

Los pesos por variable requieren validación separada antes de cualquier uso. Las predicciones dependen del conjunto de datos y de la configuración identificados por los manifiestos. Las métricas de pliegues reutilizados para selección no sustituyen una evaluación independiente.
