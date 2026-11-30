"""Todas las pruebas usan datos SINTÉTICOS salvo test_official_integration."""
from pathlib import Path
import numpy as np
import pytest
from feature_engineering import TerrainConfig, calculate_features, load_features, load_static
from feature_engineering.terrain_features import spatial_derivatives, neighborhood_statistics, validate_grid
from feature_engineering.landform_classifier import classify_landforms
from feature_engineering.build_features import save_features, build_features
from feature_engineering.visualization import generate_visualizations, continuous_correlation


def grid(n=17):
    return np.linspace(-10.1, -9.9, n), np.linspace(-78.1, -77.9, n)


def official_synthetic():
    return dict(dem=np.full((70, 35), 1000.), wrf_lats=np.linspace(-10, -8, 70),
                wrf_lons=np.linspace(-78, -77, 35), gfs_lats=np.linspace(-7, -11, 17),
                gfs_lons=np.linspace(-79, -76, 13), vars=np.array(['RH', 'T', 'U', 'V']))


def test_flat_constants_and_shapes():
    lat, lon = grid()
    p, m = calculate_features(np.full((17, 17), 1500.), lat, lon)
    assert p['features_raw'].shape == (17, 17, 33)
    assert p['features_normalized'].dtype == np.float32
    assert np.isfinite(p['features_normalized']).all()
    names = p['feature_names'].tolist()
    for name in ('slope_degrees', 'tpi_3', 'tri_15', 'laplacian'):
        np.testing.assert_allclose(p['features_raw'][..., names.index(name)], 0, atol=1e-10)
    assert np.all(p['features_raw'][..., names.index('aspect_flat_mask')] == 1)
    assert np.all(p['landform_classes'] == 0)
    assert np.all(p['landform_onehot'].sum(-1) == 1)
    np.testing.assert_allclose(p['features_normalized'][..., names.index('elevation')], 0)
    assert sum(d['count'] for d in m['distribution']) == 289


@pytest.mark.parametrize('axis,sign,expected', [('x', 1, 270), ('x', -1, 90), ('y', 1, 180), ('y', -1, 0)])
def test_cardinal_slopes_and_edges(axis, sign, expected):
    lat, lon = grid()
    r = TerrainConfig().earth_radius_m
    y = r * np.deg2rad(lat-lat[0])
    x = r * np.cos(np.deg2rad(lat.mean())) * np.deg2rad(lon-lon[0])
    h = sign * .1 * (np.broadcast_to(x, (17, 17)) if axis == 'x' else np.broadcast_to(y[:, None], (17, 17)))
    p, _ = calculate_features(h, lat, lon)
    maps = dict(zip(p['feature_names'], np.moveaxis(p['features_raw'], -1, 0)))
    np.testing.assert_allclose(maps['aspect_degrees'], expected, atol=1e-5)
    target = .1 if axis == 'y' else .1*np.cos(np.deg2rad(lat.mean()))/np.cos(np.deg2rad(lat))[:, None]
    np.testing.assert_allclose(maps['gradient_magnitude'], np.broadcast_to(target, h.shape), rtol=1e-6)
    np.testing.assert_allclose(maps['slope_degrees'], np.broadcast_to(np.rad2deg(np.arctan(target)), h.shape), rtol=1e-6)
    assert np.max(abs(maps['d2h_dx2'])) < 1e-12
    assert np.max(abs(maps['d2h_dy2'])) < 1e-12


@pytest.mark.parametrize('sign', [1, -1])
def test_mountain_and_depression(sign):
    lat, lon = grid()
    y, x = np.mgrid[-8:9, -8:9]
    h = 3000 + sign * 1200 * np.exp(-(x*x+y*y)/8)
    p, _ = calculate_features(h, lat, lon)
    names = p['feature_names'].tolist()
    assert sign*p['features_raw'][8, 8, names.index('tpi_3')] > 0
    assert sign*p['features_raw'][8, 8, names.index('laplacian')] < 0
    assert p['landform_classes'][8, 8] == (7 if sign == 1 else 1)
    assert p['landform_classes'].min() >= 0 and p['landform_classes'].max() <= 8


def test_valley():
    lat, lon = grid()
    x = np.arange(17)-8
    h = np.broadcast_to(1500 + 15*x*x, (17, 17))
    p, _ = calculate_features(h, lat, lon)
    assert p['features_raw'][8, 8, p['feature_names'].tolist().index('tpi_3')] < 0


def test_neighbors_exclude_center_and_clip_edges():
    h = np.arange(25, dtype=float).reshape(5, 5)
    s = neighborhood_statistics(h, 3)
    neighbors = np.array([1, 5, 6])
    assert s['tpi'][0, 0] == pytest.approx(-neighbors.mean())
    assert s['tri'][0, 0] == pytest.approx(np.sqrt(np.mean(neighbors**2)))
    assert s['mean'][0, 0] == pytest.approx(np.mean([0, 1, 5, 6]))
    np.testing.assert_allclose(s['tpi'][1:-1, 1:-1], 0, atol=1e-12)
    # Un plano conserva gradiente en bordes; TPI de ventana truncada puede sesgarse.
    assert s['tpi'][-1, -1] == pytest.approx(-s['tpi'][0, 0])


def test_quadratic_and_mixed_derivative():
    lat, lon = grid()
    r = TerrainConfig().earth_radius_m
    y = r*np.deg2rad(lat-lat.mean())
    h = np.broadcast_to((2e-5*y*y)[:, None], (17, 17))
    hx, hy, hxx, hyy, hxy = spatial_derivatives(h, lat, lon)
    np.testing.assert_allclose(hyy, 4e-5, rtol=1e-9)
    np.testing.assert_allclose(hxx, 0, atol=1e-14)
    np.testing.assert_allclose(hxy, 0, atol=1e-14)


def test_nonzero_mixed_derivative_and_metric():
    lat, lon = grid()
    r = TerrainConfig().earth_radius_m
    phi = np.deg2rad(lat)
    y = r*(phi-phi.mean())
    x0 = r*np.deg2rad(lon-lon.mean())
    coefficient = 1e-5
    h = coefficient*y[:, None]*x0[None, :]
    hx, hy, hxx, hyy, hxy = spatial_derivatives(h, lat, lon)
    # Dy(Dx(h)) includes the latitude derivative of sec(phi); Dx(Dy(h)) does not.
    expected = coefficient/np.cos(phi)*(1+y*np.tan(phi)/(2*r))
    np.testing.assert_allclose(hxy, np.broadcast_to(expected[:, None], h.shape), rtol=1e-6)
    np.testing.assert_allclose(hxx, 0, atol=1e-13)
    np.testing.assert_allclose(hyy, 0, atol=1e-13)


def test_normalization_contract_and_custom_windows():
    lat, lon = grid()
    y, x = np.mgrid[:17, :17]
    config = TerrainConfig(windows=(3, 7), local_window=3, regional_window=7)
    p, meta = calculate_features(1000 + 3*x*x - 2*y*y, lat, lon, config)
    restored = p['features_normalized']*p['normalization_scale']+p['normalization_mean']
    np.testing.assert_allclose(restored, p['features_raw'], rtol=2e-6, atol=1e-4)
    assert 'tpi_7' in p['feature_names'] and 'tpi_15' not in p['feature_names']
    assert all(0 <= a < 360 for a in p['features_raw'][..., 5].ravel())


def test_corrupt_saved_payload(tmp_path):
    lat, lon = grid(5)
    p, _ = calculate_features(np.ones((5, 5)), lat, lon)
    p['landform_onehot'][0, 0] = 0
    np.savez(tmp_path/'bad.npz', **p)
    with pytest.raises(ValueError, match='One-hot'):
        load_features(tmp_path/'bad.npz')


def test_orientation_reproducibility_roundtrip(tmp_path):
    lat, lon = grid()
    h = np.broadcast_to(np.arange(17)[:, None], (17, 17)) * 100.
    first, meta = calculate_features(h, lat, lon)
    second, _ = calculate_features(h, lat, lon)
    for k in first:
        np.testing.assert_array_equal(first[k], second[k])
    save_features(first, meta, tmp_path)
    loaded = load_features(tmp_path/'terrain_features.npz')
    for k in first:
        np.testing.assert_array_equal(first[k], loaded[k])
    np.testing.assert_array_equal(first['features_raw'][..., 0], h)
    assert first['features_raw'][0, 0, 0] < first['features_raw'][-1, 0, 0]
    np.testing.assert_array_equal(first['landform_onehot'].argmax(-1), first['landform_classes'])


def test_static_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_static(tmp_path/'absent.npz')


@pytest.mark.parametrize('key', list(official_synthetic()))
def test_missing_keys(tmp_path, key):
    data = official_synthetic()
    del data[key]
    np.savez(tmp_path/'static.npz', **data)
    with pytest.raises(ValueError, match='Faltan claves'):
        load_static(tmp_path/'static.npz')


@pytest.mark.parametrize('kind', ['nan', 'inf', 'reverse_lat', 'duplicate_lon', 'shape', 'gfs_order', 'vars'])
def test_invalid_static(tmp_path, kind):
    d = official_synthetic()
    if kind in ('nan', 'inf'):
        d['dem'][0, 0] = float(kind)
    elif kind == 'reverse_lat':
        d['wrf_lats'] = d['wrf_lats'][::-1]
    elif kind == 'duplicate_lon':
        d['wrf_lons'][1] = d['wrf_lons'][0]
    elif kind == 'shape':
        d['dem'] = d['dem'][:-1]
    elif kind == 'gfs_order':
        d['gfs_lats'] = d['gfs_lats'][::-1]
    else:
        d['vars'] = d['vars'][::-1]
    np.savez(tmp_path/'static.npz', **d)
    with pytest.raises(ValueError):
        load_static(tmp_path/'static.npz')


@pytest.mark.parametrize('kwargs', [{'windows': (2, 3)}, {'tpi_threshold': 0}, {'tri_flat_m': -1},
                                   {'flat_gradient': float('nan')}, {'local_window': 15}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        TerrainConfig(**kwargs)


def test_all_class_rules():
    # Matriz sintética equilibrada: z-score de -2,0,2 supera umbral ±1.
    l = np.tile([-2., 0., 2.], (3, 1))
    r = l.T.copy()
    maps = {'tpi_3': l, 'tpi_15': r, 'slope_degrees': np.full((3, 3), 5.),
            'tri_3': np.full((3, 3), 100.), 'laplacian': np.full((3, 3), -1.)}
    c, oh, _ = classify_landforms(maps)
    np.testing.assert_array_equal(c, [[1, 1, 3], [2, 4, 6], [2, 5, 7]])
    maps['slope_degrees'][:] = 0
    maps['tri_3'][:] = 0
    c, _, _ = classify_landforms(maps)
    assert c[1, 1] == 0 and c[2, 1] == 8
    assert np.all(oh.sum(-1) == 1)


def test_synthetic_visualizations_and_constant_correlations(tmp_path):
    lat, lon = grid(5)
    p, m = calculate_features(np.full((5, 5), 1000.), lat, lon)
    assert continuous_correlation(p)[0] == []
    paths = generate_visualizations(p, m, tmp_path)
    assert len(paths) == 13
    assert all(path.stat().st_size > 1000 for path in paths)


def test_official_integration():
    path = Path(__file__).resolve().parents[2] / 'data/static.npz'
    if not path.is_file():
        pytest.skip('DEM oficial privado no disponible')
    # Resultados reales permanecen exclusivamente en outputs/ ignorado.
    out = path.parents[1] / 'feature_engineering/outputs/integration_test'
    p, m = build_features(path, out)
    q, _ = build_features(path, out)
    assert p['features_raw'].shape == (70, 35, 33)
    assert np.isfinite(p['features_normalized']).all()
    np.testing.assert_array_equal(p['features_raw'], q['features_raw'])
    np.testing.assert_array_equal(p['landform_classes'], q['landform_classes'])
    assert sum(d['count'] for d in m['distribution']) == 2450
    load_features(out/'terrain_features.npz')
