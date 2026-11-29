# Terrain Feature Engineering · fase 1

Módulo CPU independiente que utiliza **sólo `data/static.npz`**. No entrena,
no accede a train/test/submission, no descarga información y no modifica el starter.
Las categorías son aproximaciones del DEM, no etiquetas geográficas verificadas.

## Windows / PowerShell

Desde la raíz del proyecto, con el entorno existente:

```powershell
.\.venv\Scripts\python.exe -m pytest feature_engineering/tests -q
.\.venv\Scripts\python.exe -m feature_engineering.build_features --plots
.\.venv\Scripts\python.exe -m feature_engineering.build_features --help
```

No hace falta instalar nada si NumPy, Pandas, Matplotlib, SciPy y pytest ya están
disponibles. Sólo en un entorno que carezca de las dos nuevas dependencias:

```powershell
uv pip install --python .venv\Scripts\python.exe "scipy>=1.11,<2" "pytest>=8,<10"
```

No reinstalar PyTorch ni cambiar CUDA. La ubicación esperada es
`data/static.npz`, con dem (70,35), wrf_lats (70,), wrf_lons (35,),
gfs_lats (17,), gfs_lons (13,), vars [RH,T,U,V]. Se validan claves, dimensiones,
finitud, rango y monotonicidad: WRF lat/lon crecientes, GFS lat decreciente,
lon creciente. Un archivo ausente genera un error, nunca un DEM inventado.

Ejemplo configurable:

```powershell
.\.venv\Scripts\python.exe -m feature_engineering.build_features --static data/static.npz --output-dir feature_engineering/outputs/variant --plots --windows 3 5 9 15 --local-window 5 --regional-window 15 --tpi-threshold 1.2 --slope-flat-degrees 2 --tri-flat-m 50
```

Los resultados y mapas deben permanecer en `outputs/` (ignorado). Si se elige
otra ruta, protegerla igualmente antes de versionar. El notebook se distribuye
sin salidas; usar una copia dentro de outputs para conservar una sesión ejecutada.

## API y contrato

```python
from feature_engineering import load_static, calculate_features, load_features, TerrainConfig
st = load_static('data/static.npz')
payload, metadata = calculate_features(st['dem'], st['wrf_lats'], st['wrf_lons'], TerrainConfig())
# O cargar el resultado persistido:
payload = load_features('feature_engineering/outputs/terrain_features.npz')
```

`calculate_features` acepta grillas sintéticas >=3×3; `load_static` exige las
dimensiones oficiales. `build_features` y `save_features` están disponibles en
`feature_engineering.build_features`. Todo es determinista, sin semillas ni GPU.

Salidas: `terrain_features.npz`, `terrain_features_metadata.json`,
`terrain_summary.csv`, `landform_distribution.csv`, y con `--plots`, `maps/*.png`.
El JSON documenta fórmulas, unidades, reglas, configuración, normalización,
versiones y hash SHA256 del archivo fuente. No es necesario permitir pickle.

El NPZ contiene raw y normalized (70,35,33) float32; nombres Unicode (33,);
clases uint8 (70,35); onehot uint8 (70,35,9); coordenadas float64;
medias y escalas float64 (33,); métodos Unicode (33,).

## Tabla completa de canales por defecto

Todos los mapas individuales tienen dimensión **(70,35)**. El orden es:

| Índice | Canal | Unidad | Definición |
|---:|---|---|---|
|0|elevation|m|Elevación original h|
|1|dh_dx|m/m|Derivada hacia este|
|2|dh_dy|m/m|Derivada hacia norte|
|3|gradient_magnitude|m/m|sqrt(hx²+hy²)|
|4|slope_degrees|grados|atan(magnitud)·180/π|
|5|aspect_degrees|grados|atan2(-hx,-hy) mod 360|
|6|aspect_sin|1|Seno del aspecto; plano=0|
|7|aspect_cos|1|Coseno del aspecto; plano=0|
|8|aspect_flat_mask|booleano en float32|magnitud <= 1e-8|
|9|d2h_dx2|m⁻¹|Dx(Dx(h))|
|10|d2h_dy2|m⁻¹|Dy(Dy(h))|
|11|d2h_dxdy|m⁻¹|(Dy(Dx(h))+Dx(Dy(h)))/2|
|12|laplacian|m⁻¹|d2h_dx2+d2h_dy2|
|13|tpi_3|m|h−media de vecinos, sin centro, ventana 3|
|14|tri_3|m|RMS de diferencias con vecinos, ventana 3|
|15|std_3|m|Desviación poblacional, ventana 3|
|16|range_3|m|Máximo−mínimo, ventana 3|
|17|mean_3|m|Media local incluyendo centro|
|18|min_3|m|Mínimo local|
|19|max_3|m|Máximo local|
|20|tpi_5|m|TPI ventana 5|
|21|tri_5|m|TRI RMS ventana 5|
|22|std_5|m|Desviación ventana 5|
|23|range_5|m|Rango ventana 5|
|24|tpi_9|m|TPI ventana 9|
|25|tri_9|m|TRI RMS ventana 9|
|26|std_9|m|Desviación ventana 9|
|27|range_9|m|Rango ventana 9|
|28|tpi_15|m|TPI ventana 15|
|29|tri_15|m|TRI RMS ventana 15|
|30|std_15|m|Desviación ventana 15|
|31|range_15|m|Rango ventana 15|
|32|mean_15|m|Media regional incluyendo centro|

La configuración por defecto genera 33 canales. Las medias y
extremos sólo se añaden en escalas local/regional para evitar duplicaciones.
Cambiar ventanas modifica nombres y C: consultar siempre `feature_names`.
TPI local/regional representa la elevación relativa. No se añade otro canal
idéntico con otro nombre. La media del entorno incluye el centro y TPI lo excluye:
con n vecinos, h−media_con_centro = n/(n+1)·TPI.

Elevación normalizada y TPI estandarizado están en los mismos índices de
`features_normalized`: (raw−media espacial)/std espacial. Canales constantes
usan escala 1 y quedan a cero. Las estadísticas se calculan sólo sobre el DEM,
sin datos meteorológicos. Ángulo, seno, coseno y máscara conservan su codificación
natural (identidad); el ángulo es diagnóstico y debe excluirse de ML.

## Geometría y bordes

Esfera de radio 6 371 008.8 m, phi=latitud y lambda=longitud en radianes:
`Dy=(1/R) d/dphi`, `Dx=(1/(R cos(phi))) d/dlambda`. Se usan coordenadas reales,
incluyendo pequeños errores de espaciado debidos a float32. No se asume que un
grado de longitud sea un grado de latitud en metros. WRF se aproxima mediante
una grilla rectilínea; no se reconstruye la proyección nativa.

Derivadas centradas interiores y diferencias unilaterales de segundo orden en
bordes, sin padding de elevaciones. Segundas derivadas aplican otra vez estos
operadores. La mixta es simétrica por definición; los operadores métricos
locales no conmutan exactamente. El laplaciano es una aproximación cartesiana
local, **no Laplace-Beltrami ni curvatura de perfil/planta**. Signo positivo indica
concavidad y negativo convexidad, sin garantizar una forma geomorfológica.

Las ventanas se recortan al dominio, sin ceros, reflejos ni celdas replicadas.
TPI=h−sum(vecinos)/n; TRI=sqrt(sum((vecino−h)²)/n), variante RMS, no la suma
cuadrática sin normalizar. Media/std/min/max incluyen centro. Ventanas 3,5,9,15
abarcan nominalmente 9,15,27,45 km de ancho. En bordes disminuye n y se vuelve
asimétrico el entorno: puede aparecer TPI no nulo incluso en una ladera plana.
Esto es una limitación de cobertura explícita, no un salto por padding.

Aspecto de descenso: norte=0, este=90, sur=180, oeste=270. Plano no tiene aspecto;
se guarda cero finito y se marca con máscara; en mapas se oculta ese ángulo.
Todos los arrays conservan fila 0 sur y columna 0 oeste. Mapas regulares usan
`origin='lower'`, límites a medio paso y escala longitudinal corregida por cos(phi).
Para grillas irregulares se usan bordes explícitos con pcolormesh.

## Clasificación determinista

Sean L y R los TPI local (3) y regional (15) estandarizados sobre todo el dominio.
Con t=1, bajo es <−t, alto >t y neutro incluye ambos límites.
Suave S = pendiente<=2° y TRI local<=50 m. K = laplaciano<0 m⁻¹.

| ID | Clase | Regla excluyente |
|---:|---|---|
|0|Terreno plano|R neutro, L neutro, S|
|1|Fondo de valle|R bajo, L no alto|
|2|Depresión local|R no bajo, L bajo|
|3|Ladera inferior|R bajo, L alto|
|4|Ladera intermedia|R neutro, L neutro, no S|
|5|Ladera superior|R alto, L neutro, no S|
|6|Cresta|R no bajo, L alto, no (R alto y K)|
|7|Cima|R alto, L alto, K|
|8|Meseta|R alto, L neutro, S|

Todas las combinaciones válidas quedan cubiertas exactamente una vez. Una
depresión local puede quedar dentro de terreno regional alto; una prominencia
dentro de una posición baja se interpreta como ladera inferior. No son
definiciones universales. t=1 separa anomalías de una desviación estándar;
2° y 50 m buscan superficies de poca inclinación y relieve, y K distingue
convexidad. Son elecciones iniciales para inspección, **sin calibración local**.
No se fuerzan porcentajes ni presencia de las nueve clases. El relieve agregado
puede dejar clases vacías. Todos los umbrales están en config.py y el CLI permite
variarlos. Usar sensibilidad de parámetros antes de confiar en las etiquetas.

## EDA, pruebas y límites

`terrain_eda.ipynb` importa el módulo y presenta mapas, escalas TPI, categorías,
correlaciones y pares de elevación similar con distinta forma. No contiene
resultados privados guardados. La matriz Pearson excluye constantes, ángulo
y máscara. Correlación alta no equivale a inutilidad: comprobar con ablaciones
y validación temporal futura, evitando sobreponderar escalas redundantes.

Tests sintéticos cubren plano, montaña, depresión, valle, laderas cardinales,
segundas derivadas, ventanas, bordes, errores de entrada, normalización,
persistencia, determinismo, reglas y gráficos. La integración oficial se omite
si no existe static.npz; sus salidas se guardan únicamente en outputs/.

A 3 km se pierden laderas finas, cauces y cumbres puntuales. Las derivadas son
sensibles al agregado del DEM y al borde. La clasificación depende de las escalas,
estadísticas del dominio y umbrales. No identifica geología ni drenaje observado.
No se ha medido mejora meteorológica, ni se promete una mejora de score.

## Integración futura (no implementada en el starter)

```python
import numpy as np
import torch
from feature_engineering import load_features
p = load_features()
keep = [i for i, name in enumerate(p['feature_names']) if name != 'aspect_degrees']
terrain = torch.from_numpy(np.ascontiguousarray(p['features_normalized'][..., keep].transpose(2, 0, 1)))
# terrain: (32,70,35); añadir dimensión batch sólo cuando se use:
# static_batch = terrain[None].expand(B, -1, -1, -1)
# One-hot opcional: p['landform_onehot'].astype(np.float32).transpose(2,0,1)
```

En la CNN futura, registrar el tensor como buffer y concatenarlo después de
`grid_sample`, conservando la orientación WRF. Reemplazar el DEM existente o
excluir elevation para no duplicarlo. Ajustar canales sólo en esa fase futura.
Para árboles: reshape a (2450,C), unir por fila/columna, conservar temporalidad
en la validación. No materializar 2935 copias del DEM. Evaluar ablaciones de
continuas y one-hot y conservar la normalización junto con futuros pesos.
