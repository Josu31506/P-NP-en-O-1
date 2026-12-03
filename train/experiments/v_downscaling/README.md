# Análisis de datos para V

Esta carpeta contiene **solo análisis descriptivos** de la componente
sur-norte del viento (`V`). El script no entrena modelos, no calcula scores de
predicción, no selecciona hiperparámetros y no guarda predicciones. Si luego se
decide probar una arquitectura o regresor nuevo, su implementación deberá ir
en `train/models/` y ejecutarse con el pipeline apropiado.

## Qué calcula

- `data_audit.csv`: rangos, percentiles, media, dispersión y valores no finitos
  en `train.X`, `test.X`, `train.Y` y DEM; también detecta timestamps
  duplicados y discontinuidades horarias. `test.X` se usa solo para describir
  su distribución y sus timestamps; nunca hay ajuste con test.
- `feature_correlations_v.csv`: correlación de Pearson de features GFS y
  derivadas con V cruda y con la anomalía respecto a la climatología horaria
  calculada solo en el train del fold. Reporta train y validación temporal.
- `variable_correlations.csv`: correlaciones crudas y de anomalías entre RH,
  T, U y V de WRF, por fold y partición.
- `feature_distributions.csv`: media, desviación y percentiles de cada feature
  por fold y partición.

Las features descriptivas incluyen GFS bilineal y sus cuatro nodos cercanos en
`t-2`, `t-1`, `t`; tendencias y aceleración; rapidez y componentes unitarias
del viento; proyecciones a lo largo y a través de la pendiente; gradientes de
U/V, divergencia y vorticidad; latitud, longitud, DEM, pendiente, orientación,
curvatura, diferencia de relieve fino/grueso, relieve local, hora y día del
año. Las derivadas de gradiente usan distancias geográficas aproximadas en
metros.

Los muestreos de correlación son uniformes sobre filas hora-celda, con semilla
fija. Se limitan a 40 000 filas por partición por defecto. Las correlaciones
son descriptivas: por dependencia espacial y temporal, no se interpretan sus
magnitudes como pruebas de significancia ni como causalidad. En
`feature_correlations_v.csv` las features GFS permanecen en sus valores
originales y solo se residualiza el objetivo WRF en la columna de anomalía; no
es una correlación entre anomalías X/Y.

## Comandos

Desde la raíz del repo, con el entorno virtual activado:

```bash
# Análisis en folds temporales principales
python3 -m train.experiments.v_downscaling.analyze_v

# Añadir F4, que es diagnóstico y se solapa con F3
python3 -m train.experiments.v_downscaling.analyze_v --folds F1,F2,F3,F4

# Reducir la cantidad de filas muestreadas
python3 -m train.experiments.v_downscaling.analyze_v --folds F3 --samples 10000
```

Cada ejecución crea un directorio nuevo bajo `results/` y escribe un
`manifest.json`. `RESULTADOS.md` registra la ejecución revisada actualmente.
