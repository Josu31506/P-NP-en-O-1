# models/

Pesos del pipeline completo que generó la submission **0.49246** (Kaggle ref
`59374006`). Todo está versionado aquí (ningún archivo supera los 100 MB).

## Contenido

| Ruta | Qué es |
|---|---|
| `base/<componente>/seed{0,1,2}.pt` | base del ensamble F3: 6 arquitecturas × 3 seeds |
| `experts/<var>/l{6,12,24}_w*_e*/seed{0,1,2}.pt` | 30 expertos por variable (6/12/24 h × 3 seeds) |
| `experts/.../seed*.onnx` | red exportada a ONNX (autocontenida) |
| `experts/.../seed*.stats.npz` | normalización y climatología para el ONNX |
| `manifest.json` | receta exacta: composición, mezcla, validación y cómo reproducir |
| `submission_f12_reconstruida.csv` | predicción del ensamble **generada solo desde estos pesos** (público 0.49224) |

Cada `.pt` guarda pesos, config y estadísticas de normalización/climatología.
Se carga con `MODELS[clase].load(ruta)`.

## Reconstruir la submission desde los pesos

```bash
python train/experiments/final_ensemble/build_from_models.py salida.csv --recipe f12
```

No necesita ningún CSV intermedio. Validación: comparado con el CSV original del
F12, la diferencia es RMSE ≤ 0.34 (RH) y correlación ≥ 0.999.

## Reproducir el entrenamiento

```bash
# base (18 redes)
python train/experiments/final_ensemble/train_base_multiseed.py

# expertos (ejemplo: T a 12 h)
MODEL_OUT=models/experts python train/experiments/per_var_dyn/train_dyn_var.py T 12 20 128

# ONNX
python train/experiments/per_var_dyn/export_onnx.py 'l12_*'
```

## Uso en una aplicación

- **Python/PyTorch**: cargar los `.pt` (necesita este repo).
- **Web/JS u otro lenguaje**: usar los `.onnx` con `onnxruntime-web`/`onnxruntime`.
  El ONNX recibe `x_norm` (features normalizadas) + `time_feat` y devuelve la
  anomalía; la normalización y la suma de climatología están en el `.npz`.
- El preprocesamiento (lags, divergencia, vorticidad, advección) vive en
  `train/models/cnn_uv_v2.py` y debe replicarse en la app o ejecutarse en un
  backend Python.
- `train/experiments/per_var_dyn/inference.py` muestra la carga y predicción.

## Nota sobre fidelidad

Los pesos se regeneraron con las mismas recetas y seeds. PyTorch en CPU no es
100 % determinista, así que no son los bits originales, pero la reconstrucción
reproduce el F12 con correlación ≥ 0.999 en las cuatro variables.

## Mejoras medidas (F15 y F16)

- **F15 — base ponderada por variable** (`base_weights_holdout.json`): pesos
  ajustados sobre un holdout cronológico (80/20, junio) con validación por
  bloques. Público **0.49318** (mejor). La ganancia sobre F12 es modesta porque
  los expertos ya absorbían parte de la mejora.
- **F16 — base v3** (`base_weights_holdout_v3.json`, añade `convlstm3o`): público
  **0.49307**, sin mejora dentro del ruido. El ConvLSTM con pérdida oficial
  ayuda en T/U/V pero no en RH.
- Descartados por no transferir a julio: corrección de sesgo por celda/hora y
  escalado global de anomalías (el salto estacional junio→julio los invalida).

## Alternativa ligera (ablación)

`submission_simple_uv_l12.csv`: **1 CNN base (`uv`) + 4 especialistas de 12 h**,
mezcla 0.5/0.5. Público **0.48315** (−0.0093 vs el pipeline completo). Sirve si
se prioriza simplicidad (15 redes en vez de 48) aceptando esa pérdida. La mayor
parte del costo está en reducir la base a una sola arquitectura, no en quitar
las escalas 6 h/24 h.
