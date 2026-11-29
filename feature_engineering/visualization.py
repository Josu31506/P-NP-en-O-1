"""Mapas locales sin servicios geográficos ni mapas base."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from .landform_classifier import CLASS_DEFINITIONS

COLORS = ['#bdbdbd', '#2166ac', '#67a9cf', '#1b9e77', '#fee08b',
          '#fdae61', '#e66101', '#b2182b', '#762a83']


def continuous_correlation(payload):
    """Pearson para canales no constantes; omite ángulo diagnóstico y máscara."""
    names = payload['feature_names'].tolist()
    x = payload['features_raw'].reshape(-1, len(names)).astype(float)
    keep = [i for i, name in enumerate(names) if name not in ('aspect_degrees', 'aspect_flat_mask')
            and x[:, i].std() > 1e-12]
    if not keep:
        return [], np.empty((0, 0))
    z = x[:, keep]
    z = (z-z.mean(0))/z.std(0)
    return [names[i] for i in keep], np.clip(z.T @ z / len(z), -1, 1)


def _edges(a):
    a = np.asarray(a)
    return np.r_[a[0]-(a[1]-a[0])/2, (a[:-1]+a[1:])/2, a[-1]+(a[-1]-a[-2])/2]


def plot_map(ax, array, lats, lons, title, units, categorical=False, divergent=False, aspect=False):
    """imshow origin lower en grilla regular; pcolormesh si no es regular."""
    x, y = _edges(lons), _edges(lats)
    kw = {}
    if categorical:
        kw.update(cmap=ListedColormap(COLORS), norm=BoundaryNorm(np.arange(-.5, 9.5), 9))
    elif aspect:
        kw.update(cmap='twilight', vmin=0, vmax=360)
    elif divergent:
        limit = max(float(np.max(np.abs(array))), 1e-12)
        kw.update(cmap='RdBu_r', vmin=-limit, vmax=limit)
    else:
        kw['cmap'] = 'terrain' if title == 'elevation' else 'viridis'
    regular = all(np.allclose(np.diff(a), np.diff(a).mean(), rtol=.001) for a in (lats, lons))
    if regular:
        im = ax.imshow(array, origin='lower', extent=[x[0], x[-1], y[0], y[-1]], **kw)
    else:
        im = ax.pcolormesh(x, y, array, shading='flat', **kw)
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lats))))
    ax.set(title=title, xlabel='Longitud (°E)', ylabel='Latitud (°N)')
    cb = ax.figure.colorbar(im, ax=ax, shrink=.8, label=units)
    if categorical:
        cb.set_ticks(range(9), labels=[CLASS_DEFINITIONS[i]['name'] for i in range(9)])
    return im


def generate_visualizations(payload, metadata, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = payload['feature_names'].tolist()
    maps = dict(zip(names, np.moveaxis(payload['features_raw'], -1, 0)))
    lat, lon = payload['wrf_lats'], payload['wrf_lons']
    config = metadata['config']
    selected = ['elevation', 'slope_degrees', 'aspect_degrees']
    selected += [f'tpi_{w}' for w in config['windows']]
    selected += [f"tri_{config['local_window']}", 'laplacian', 'landform_classes']
    def draw(ax, name):
        categorical = name == 'landform_classes'
        a = payload[name] if categorical else maps[name]
        if name == 'aspect_degrees':
            a = np.ma.masked_where(maps['aspect_flat_mask'].astype(bool), a)
        return plot_map(ax, a, lat, lon, name,
                        'Clase aproximada' if categorical else metadata['features'][name]['units'],
                        categorical, name.startswith('tpi_') or name == 'laplacian', name == 'aspect_degrees')
    for name in selected:
        fig, ax = plt.subplots(figsize=(8, 8), layout='constrained')
        draw(ax, name)
        fig.savefig(out / f'{name}.png', dpi=140)
        plt.close(fig)
    ncols = 3
    fig, axes = plt.subplots(int(np.ceil(len(selected)/ncols)), ncols,
                             figsize=(22, 25), layout='constrained')
    for ax, name in zip(axes.flat, selected):
        draw(ax, name)
    for ax in list(axes.flat)[len(selected):]:
        ax.set_visible(False)
    fig.savefig(out / 'terrain_panel.png', dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    axes[0].hist(maps['elevation'].ravel(), bins=35, color='#387a53')
    axes[0].set(title='Distribución de elevación', xlabel='Elevación (m)', ylabel='Celdas')
    dist = metadata['distribution']
    axes[1].bar(range(9), [d['percentage'] for d in dist], color=COLORS)
    axes[1].set_xticks(range(9), [CLASS_DEFINITIONS[i]['name'] for i in range(9)], rotation=55, ha='right')
    axes[1].set(title='Categorías geomorfológicas aproximadas', ylabel='Celdas (%)')
    fig.savefig(out / 'distributions.png', dpi=140)
    plt.close(fig)
    cnames, corr = continuous_correlation(payload)
    fig, ax = plt.subplots(figsize=(15, 13), layout='constrained')
    if cnames:
        im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(cnames)), cnames, rotation=90, fontsize=8)
        ax.set_yticks(range(len(cnames)), cnames, fontsize=8)
        fig.colorbar(im, ax=ax, label='Pearson r')
    else:
        ax.text(.5, .5, 'Sin canales continuos variables', ha='center')
    ax.set_title('Correlaciones espaciales (se omiten constantes, ángulo y máscara)')
    fig.savefig(out / 'correlations.png', dpi=140)
    plt.close(fig)
    return sorted(out.glob('*.png'))
