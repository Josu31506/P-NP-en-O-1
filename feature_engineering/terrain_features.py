"""Características estáticas sobre una grilla lat/lon aproximada, sin remuestreo."""
from pathlib import Path
import numpy as np
from scipy.ndimage import convolve, minimum_filter, maximum_filter
from .config import TerrainConfig


def validate_grid(dem, lats, lons):
    """Valida grillas pequeñas sintéticas o WRF; nunca invierte sus ejes."""
    h, lat, lon = (np.asarray(a, dtype=np.float64) for a in (dem, lats, lons))
    if lat.ndim != 1 or lon.ndim != 1 or h.shape != (lat.size, lon.size):
        raise ValueError('DEM debe tener dimensiones (len(lats), len(lons))')
    if min(h.shape) < 3 or not all(np.isfinite(a).all() for a in (h, lat, lon)):
        raise ValueError('Se requieren >=3 celdas por eje y valores finitos')
    if not (np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)):
        raise ValueError('WRF: latitudes y longitudes estrictamente crecientes')
    if np.any(abs(lat) >= 90) or np.any(abs(lon) > 180):
        raise ValueError('Coordenadas geográficas fuera de rango')
    return h, lat, lon


def load_static(path='data/static.npz'):
    """Carga exclusivamente el archivo estático oficial, sin permitir pickle."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'No existe el archivo estático: {path}')
    required = {'dem', 'wrf_lats', 'wrf_lons', 'gfs_lats', 'gfs_lons', 'vars'}
    with np.load(path, allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f'Faltan claves: {sorted(missing)}')
        data = {key: archive[key].copy() for key in required}
    validate_grid(data['dem'], data['wrf_lats'], data['wrf_lons'])
    for name, shape in {'dem': (70, 35), 'wrf_lats': (70,), 'wrf_lons': (35,),
                        'gfs_lats': (17,), 'gfs_lons': (13,), 'vars': (4,)}.items():
        if data[name].shape != shape:
            raise ValueError(f'{name}: dimensión esperada {shape}')
    for key, direction, limit in [('gfs_lats', -1, 90), ('gfs_lons', 1, 180)]:
        a = data[key].astype(float)
        if not np.isfinite(a).all() or np.any(abs(a) > limit) or not np.all(direction * np.diff(a) > 0):
            raise ValueError(f'{key}: coordenadas u orden inválidos')
    if data['vars'].astype(str).tolist() != ['RH', 'T', 'U', 'V']:
        raise ValueError('vars debe ser RH, T, U, V, en ese orden')
    return data


def standardize(a, epsilon=1e-12):
    """Z-score por canal en el dominio espacial; constantes -> cero, escala -> 1."""
    a = np.asarray(a, dtype=np.float64)
    mean = a.mean(axis=(0, 1))
    std = a.std(axis=(0, 1))
    scale = np.where(std > epsilon, std, 1.0)
    return (a - mean) / scale, mean, scale


def spatial_derivatives(dem, lats, lons, config=TerrainConfig()):
    """Dx=(R cos(lat))^-1 d/dlon; Dy=R^-1 d/dlat (radianes).

    Diferencias centradas interiores y unilaterales de orden 2 en bordes.
    Segundas derivadas por aplicación repetida. Mixta simetrizada porque
    estos operadores locales no conmutan exactamente en la esfera.
    No es el Laplace-Beltrami ni curvatura de perfil/planta.
    """
    h, lat, lon = validate_grid(dem, lats, lons)
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    y = config.earth_radius_m * (phi - phi[0])
    x_equator = config.earth_radius_m * (lam - lam[0])
    def dx(a):
        return np.gradient(a, x_equator, axis=1, edge_order=2) / np.cos(phi)[:, None]
    def dy(a):
        return np.gradient(a, y, axis=0, edge_order=2)
    hx, hy = dx(h), dy(h)
    hxx, hyy = dx(hx), dy(hy)
    return hx, hy, hxx, hyy, (dy(hx) + dx(hy)) / 2


def neighborhood_statistics(dem, window):
    """Ventana cuadrada recortada al dominio (sin padding de elevaciones).

    TPI y TRI excluyen el centro. TRI RMS=sqrt(mean((h_vecino-h)^2)).
    Media, std poblacional, mínimo y máximo incluyen el centro.
    """
    if not isinstance(window, int) or window < 3 or window % 2 != 1:
        raise ValueError('window debe ser impar >= 3')
    h = np.asarray(dem, dtype=np.float64)
    # Centrar reduce cancelación numérica en la varianza y el TRI.
    z = h - h.mean()
    kernel = np.ones((window, window))
    count = convolve(np.ones_like(z), kernel, mode='constant', cval=0)
    total = convolve(z, kernel, mode='constant', cval=0)
    squares = convolve(z * z, kernel, mode='constant', cval=0)
    mean = total / count
    n = count - 1
    neighbor_mean = (total - z) / n
    tri2 = (squares - z*z) / n - 2*z*neighbor_mean + z*z
    low = minimum_filter(h, size=window, mode='constant', cval=np.inf)
    high = maximum_filter(h, size=window, mode='constant', cval=-np.inf)
    return {'mean': mean + h.mean(), 'min': low, 'max': high,
            'std': np.sqrt(np.maximum(squares / count - mean*mean, 0)),
            'range': high-low, 'tpi': z-neighbor_mean,
            'tri': np.sqrt(np.maximum(tri2, 0))}


def compute_terrain_features(dem, lats, lons, config=TerrainConfig()):
    """Devuelve mapas float64 y metadatos en orden determinista.

    Elevación/TPI normalizados se obtienen en features_normalized, no se
    duplican en features_raw. Aspect plano usa 0 como centinela + máscara.
    """
    h, lat, lon = validate_grid(dem, lats, lons)
    maps, specs = {}, {}
    def add(name, a, units, formula, window=None):
        maps[name] = np.asarray(a, dtype=np.float64)
        specs[name] = dict(units=units, formula=formula, window=window)
    hx, hy, hxx, hyy, hxy = spatial_derivatives(h, lat, lon, config)
    g = np.hypot(hx, hy)
    flat = g <= config.flat_gradient
    aspect = np.mod(np.rad2deg(np.arctan2(-hx, -hy)), 360)
    # Al guardar float32, 359.999999... puede redondearse a 360; envolver otra vez.
    aspect = np.mod(aspect.astype(np.float32), np.float32(360)).astype(np.float64)
    aspect[flat] = 0
    add('elevation', h, 'm', 'h')
    add('dh_dx', hx, 'm/m', 'Dx(h), este positivo')
    add('dh_dy', hy, 'm/m', 'Dy(h), norte positivo')
    add('gradient_magnitude', g, 'm/m', 'sqrt(hx^2+hy^2)')
    add('slope_degrees', np.rad2deg(np.arctan(g)), 'degrees', 'atan(gradient_magnitude)*180/pi')
    add('aspect_degrees', aspect, 'degrees', 'atan2(-hx,-hy) mod 360; plano=0 centinela')
    add('aspect_sin', np.where(flat, 0, np.sin(np.deg2rad(aspect))), '1', 'sin(aspect); plano=0')
    add('aspect_cos', np.where(flat, 0, np.cos(np.deg2rad(aspect))), '1', 'cos(aspect); plano=0')
    add('aspect_flat_mask', flat, 'boolean', 'gradient_magnitude <= flat_gradient')
    for name, a, formula in [('d2h_dx2', hxx, 'Dx(Dx(h))'), ('d2h_dy2', hyy, 'Dy(Dy(h))'),
                             ('d2h_dxdy', hxy, '(Dy(Dx(h))+Dx(Dy(h)))/2'),
                             ('laplacian', hxx+hyy, 'd2h_dx2+d2h_dy2; positivo=cóncavo')]:
        add(name, a, '1/m', formula)
    formulas = {'tpi': 'h - mean(vecinos sin centro)',
                'tri': 'sqrt(mean((h_vecino-h)^2)), sin centro',
                'std': 'sqrt(mean((h-mean(ventana))^2)), incluye centro',
                'range': 'max(ventana)-min(ventana)', 'mean': 'mean(ventana), incluye centro',
                'min': 'min(ventana)', 'max': 'max(ventana)'}
    for w in config.windows:
        stats = neighborhood_statistics(h, w)
        kinds = ['tpi', 'tri', 'std', 'range']
        if w in (config.local_window, config.regional_window):
            kinds.append('mean')
        if w == config.local_window:
            kinds += ['min', 'max']
        for kind in kinds:
            add(f'{kind}_{w}', stats[kind], 'm', formulas[kind], w)
    if not all(np.isfinite(a).all() for a in maps.values()):
        raise ValueError('Características no finitas; revise escala y coordenadas')
    return maps, specs
