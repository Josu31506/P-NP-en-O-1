"""Pipeline CPU de características estáticas y persistencia sin pickle."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import TerrainConfig
from .terrain_features import load_static, compute_terrain_features, standardize
from .landform_classifier import classify_landforms, CLASS_DEFINITIONS


def calculate_features(dem, lats, lons, config=TerrainConfig()):
    """Interfaz en memoria, también válida para grillas sintéticas pequeñas."""
    maps, specs = compute_terrain_features(dem, lats, lons, config)
    names = list(maps)
    values = np.stack(list(maps.values()), axis=-1)
    normalized, means, scales = standardize(values, config.normalization_epsilon)
    # Los canales circulares y máscara mantienen su codificación natural.
    methods = ['zscore'] * len(names)
    for name in ('aspect_degrees', 'aspect_sin', 'aspect_cos', 'aspect_flat_mask'):
        i = names.index(name)
        means[i], scales[i], normalized[..., i], methods[i] = 0, 1, values[..., i], 'identity'
    classes, onehot, distribution = classify_landforms(maps, config)
    payload = dict(features_raw=values.astype(np.float32),
                   features_normalized=normalized.astype(np.float32),
                   feature_names=np.array(names), landform_classes=classes,
                   landform_onehot=onehot, wrf_lats=np.asarray(lats, dtype=np.float64),
                   wrf_lons=np.asarray(lons, dtype=np.float64),
                   normalization_mean=means, normalization_scale=scales,
                   normalization_method=np.array(methods))
    if not np.isfinite(payload['features_raw']).all() or not np.isfinite(payload['features_normalized']).all():
        raise ValueError('Conversión a float32 produjo valores no finitos')
    metadata = {
        'schema_version': 1, 'shape': list(values.shape), 'config': asdict(config),
        'feature_names': names, 'features': specs, 'classes': CLASS_DEFINITIONS,
        'classification': {
            'warning': 'Heurística no validada para Cordillera Blanca; no son etiquetas verificadas.',
            'variables': 'L=zscore(TPI local), R=zscore(TPI regional), t=tpi_threshold; igualdad es neutral',
            'smooth': 'slope <= slope_flat_degrees AND TRI_local <= tri_flat_m',
            'rules': {'0': '|R|<=t AND |L|<=t AND smooth', '1': 'R<-t AND L<=t',
                      '2': 'R>=-t AND L<-t', '3': 'R<-t AND L>t',
                      '4': '|R|<=t AND |L|<=t AND NOT smooth',
                      '5': 'R>t AND |L|<=t AND NOT smooth',
                      '6': 'R>=-t AND L>t AND NOT(R>t AND laplacian<summit_laplacian)',
                      '7': 'R>t AND L>t AND laplacian<summit_laplacian',
                      '8': 'R>t AND |L|<=t AND smooth'}},
        'normalization': {'method': '(raw-mean)/scale por canal sobre toda la grilla estática',
                          'mean': means.tolist(), 'scale': scales.tolist(), 'per_channel': methods,
                          'constant': 'std<=epsilon: scale=1; canal centrado a cero',
                          'aspect': 'Ángulo diagnóstico; excluir de ML, usar sin/cos/máscara'},
        'spatial_conventions': {
            'orientation': 'fila 0 sur, columna 0 oeste; sin inversión ni remuestreo',
            'nominal_resolution_m': 3000,
            'metric': 'Esfera R=earth_radius_m: dy=R*dlat; dx=R*cos(lat)*dlon, ángulos en radianes',
            'approximation': 'Coordenadas WRF rectilíneas aproximadas; no proyección WRF nativa',
            'derivative_edges': 'Diferencias centradas interiores, unilaterales de segundo orden en bordes',
            'mixed_derivative': '(Dy(Dx(h))+Dx(Dy(h)))/2; operadores locales no conmutan exactamente',
            'laplacian': 'Dx(Dx(h))+Dy(Dy(h)); no Laplace-Beltrami; positivo cóncavo, negativo convexo',
            'neighborhood_edges': 'Ventana recortada al dominio; recuento variable, sin elevaciones ficticias',
            'tpi_tri': 'Excluyen centro; media/std/min/max/rango incluyen centro',
            'relative_elevation': 'TPI local/regional son elevaciones relativas, sin duplicar canales',
            'plot': 'origin=lower; límites de píxeles a medio paso de coordenadas centrales'},
        'distribution': distribution,
    }
    return payload, metadata


def save_features(payload, metadata, output_dir):
    """Guarda resultados locales; el directorio por defecto está ignorado por Git."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'terrain_features.npz', **payload)
    (out / 'terrain_features_metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    rows = []
    for i, name in enumerate(payload['feature_names']):
        a = payload['features_raw'][..., i].astype(float)
        rows.append(dict(feature=name, units=metadata['features'][name]['units'],
                         minimum=a.min(), maximum=a.max(), mean=a.mean(), std=a.std(),
                         p05=np.quantile(a, .05), median=np.median(a), p95=np.quantile(a, .95)))
    pd.DataFrame(rows).to_csv(out / 'terrain_summary.csv', index=False)
    pd.DataFrame(metadata['distribution']).to_csv(out / 'landform_distribution.csv', index=False)


def load_features(path='feature_engineering/outputs/terrain_features.npz'):
    """Carga y verifica el contrato del tensor guardado, sin pickle."""
    with np.load(Path(path), allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    required = {'features_raw', 'features_normalized', 'feature_names', 'landform_classes',
                'landform_onehot', 'wrf_lats', 'wrf_lons', 'normalization_mean',
                'normalization_scale', 'normalization_method'}
    if required - data.keys():
        raise ValueError(f'Faltan claves: {sorted(required - data.keys())}')
    raw = data['features_raw']
    if raw.ndim != 3:
        raise ValueError('features_raw debe ser H,W,C')
    h, w, c = raw.shape
    expected = {'features_normalized': raw.shape, 'feature_names': (c,),
                'landform_classes': (h, w), 'landform_onehot': (h, w, 9),
                'wrf_lats': (h,), 'wrf_lons': (w,), 'normalization_mean': (c,),
                'normalization_scale': (c,), 'normalization_method': (c,)}
    if any(data[key].shape != shape for key, shape in expected.items()):
        raise ValueError('Dimensiones inconsistentes en archivo de características')
    from .terrain_features import validate_grid
    validate_grid(raw[..., 0], data['wrf_lats'], data['wrf_lons'])
    for key in required - {'feature_names', 'normalization_method'}:
        if not np.isfinite(data[key]).all():
            raise ValueError(f'{key} contiene valores no finitos')
    classes = data['landform_classes']
    if classes.dtype.kind not in 'iu' or np.any(classes > 8) or np.any(classes < 0):
        raise ValueError('Clases inválidas')
    if not np.array_equal(data['landform_onehot'], np.eye(9, dtype=np.uint8)[classes]):
        raise ValueError('One-hot inconsistente')
    if np.any(data['normalization_scale'] <= 0):
        raise ValueError('Escalas deben ser positivas')
    return data


def build_features(static_path='data/static.npz', output_dir='feature_engineering/outputs',
                   config=TerrainConfig(), plots=False):
    """Carga sólo static.npz, calcula una vez y persiste; no usa datos temporales."""
    data = load_static(static_path)
    payload, metadata = calculate_features(data['dem'], data['wrf_lats'], data['wrf_lons'], config)
    metadata['source'] = {'filename': Path(static_path).name,
                          'sha256': hashlib.sha256(Path(static_path).read_bytes()).hexdigest()}
    import scipy
    metadata['software'] = {'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__}
    save_features(payload, metadata, output_dir)
    if plots:
        from .visualization import generate_visualizations
        generate_visualizations(payload, metadata, Path(output_dir) / 'maps')
    return payload, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--static', type=Path, default=Path('data/static.npz'))
    parser.add_argument('--output-dir', type=Path, default=Path('feature_engineering/outputs'))
    parser.add_argument('--plots', action='store_true')
    parser.add_argument('--windows', type=int, nargs='+', default=[3, 5, 9, 15])
    parser.add_argument('--local-window', type=int, default=3)
    parser.add_argument('--regional-window', type=int, default=15)
    parser.add_argument('--tpi-threshold', type=float, default=1.0)
    parser.add_argument('--slope-flat-degrees', type=float, default=2.0)
    parser.add_argument('--tri-flat-m', type=float, default=50.0)
    parser.add_argument('--summit-laplacian', type=float, default=0.0)
    parser.add_argument('--flat-gradient', type=float, default=1e-8)
    args = parser.parse_args()
    try:
        config = TerrainConfig(windows=tuple(args.windows), local_window=args.local_window,
                               regional_window=args.regional_window, tpi_threshold=args.tpi_threshold,
                               slope_flat_degrees=args.slope_flat_degrees, tri_flat_m=args.tri_flat_m,
                               summit_laplacian=args.summit_laplacian, flat_gradient=args.flat_gradient)
        payload, _ = build_features(args.static, args.output_dir, config, args.plots)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Guardado {args.output_dir}: {payload['features_raw'].shape}, CPU, float32")


if __name__ == '__main__':
    main()
