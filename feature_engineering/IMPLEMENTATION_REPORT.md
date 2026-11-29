# Implementation report: Terrain Feature Engineering

## Scope and architecture

This phase adds an independent, deterministic CPU module for static terrain
features on the WRF grid. It reads only the official `data/static.npz`.
It does not train a meteorological model, change the starter architecture,
modify the application, or access temporal training/test datasets.

- `config.py`: immutable configuration and validation; windows and heuristic thresholds.
- `terrain_features.py`: static input validation, metric derivatives and vectorized neighborhood statistics.
- `landform_classifier.py`: exhaustive, mutually exclusive rules, class descriptions and one-hot encoding.
- `build_features.py`: reusable in-memory API, CLI, normalization, validated persistence, summaries and metadata.
- `visualization.py`: coordinate-aware maps, multiscale panel, histograms and continuous-channel correlations.
- `terrain_eda.ipynb`: exploration through module imports, distributed without execution results.
- `tests/test_terrain.py`: synthetic cases and optional integration with the locally available official static file.

Only `.gitignore` and `requirements.txt` change outside the new module.
SciPy and pytest are declared; the existing environment and CUDA PyTorch remain intact.

## Numerical conventions

Arrays retain row 0 south and column 0 west. Distances use a sphere with
R=6,371,008.8 m: Dy=(1/R)d/dlatitude and Dx=(1/(R cos(latitude)))d/dlongitude,
with angles in radians. Coordinates describe an approximate rectilinear WRF grid.
Centered differences are used internally and second-order one-sided differences
at boundaries. The mixed derivative is symmetrized. The Laplacian is the sum
of local second derivatives, not profile/plan curvature or Laplace-Beltrami.

Neighborhoods are clipped to available cells. TPI excludes the center, and
TRI is the root mean square of neighbor-center elevation differences. Mean,
population standard deviation, minimum, maximum and range include the center.
There is no artificial elevation padding. Aspect is downhill, clockwise from
north; flat cells carry a mask and finite sentinel. The float32 conversion
preserves the angular interval [0,360).

## Feature inventory and output contract

Default raw and normalized tensors have shape (70,35,33), float32. Class IDs
are uint8 (70,35); one-hot is uint8 (70,35,9). The archive also contains ordered
feature names, coordinates and per-channel normalization parameters. JSON
metadata records formulas, units, configuration and spatial conventions.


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

## Deterministic classification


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

## Validation executed before publication

```powershell
.\.venv\Scripts\python.exe -m pytest feature_engineering/tests -q
```

Result: **36 passed in 6.53s**, with no skips in the publication validation run.

- 35 synthetic cases cover constant terrain, mountains, depressions, valleys,
  cardinal slopes, metric gradients, nonzero mixed derivatives, boundary handling,
  configurable windows, normalization, invalid inputs, all class rules, one-hot,
  round-trip persistence, corrupted archives, repeatability and plotting.
- 1 integration case used the locally available official static file. It executes
  the pipeline twice, checks shape, finiteness, repeatability and successful reload.
  Without the private file this case is skipped; synthetic tests remain runnable.
- During implementation, the real CLI with `--plots` and all notebook cells were
  executed successfully. Generated artifacts and the executed notebook stay local
  under ignored `outputs/`. The public notebook has no outputs or execution counts.
- `train/` and `app/` have no changes relative to the base commit.

No DEM values, geographical samples, real class distributions, derived maps,
feature tensors, source-file fingerprints or private computed statistics are
included in this report. Testing results describe software validation only.

## Limitations and technical decisions

- A nominal 3 km DEM cannot resolve subcell slopes, narrow drainage or individual summits.
- The metric grid is an approximation; the native WRF projection is not reconstructed.
- Clipped neighborhoods become asymmetric near boundaries, so TPI can be nonzero
  on a uniform slope there. Second derivatives are sensitive to aggregation and edges.
- Classification depends on domain-wide TPI standardization, window scales and
  initial thresholds. These have not been scientifically calibrated for Cordillera Blanca.
  Classes may be empty; no target distribution or forced class presence is imposed.
- Related scales and ruggedness descriptors can be redundant. Later ablations should
  assess usefulness rather than treating all 33 channels as independent information.
- The angle is diagnostic: use sine/cosine and the flat mask for machine learning.
- No meteorological accuracy improvement or competition score has been measured.

## Future integration and reproducibility

Use `load_features()` or `calculate_features()` from Python. Excluding the
angle, transpose the normalized tensor to (32,70,35); optionally concatenate
nine one-hot channels. A future CNN can register it once as a buffer and expand
per batch after georeferenced interpolation. Avoid duplicating the starter DEM.
Tree models can flatten spatial cells and join by row/column. Preserve fitted
normalization and use temporal validation for any subsequent model comparison.
No such integration is performed in this phase.

Run from the repository root with the existing environment:

```powershell
.\.venv\Scripts\python.exe -m feature_engineering.build_features --plots
```

The expected input is `data/static.npz`. Default outputs are ignored in
`feature_engineering/outputs/`. Installation and configurable CLI examples are
in [README.md](README.md). The dataset must be obtained through the official
competition distribution and must not be committed or redistributed.
