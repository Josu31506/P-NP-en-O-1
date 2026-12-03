# Cambios mensuales en los objetivos WRF

Resume las distribuciones WRF por mes en las horas usadas por el score
trihorario, compara las climatologías horarias por celda y reporta scores OOF
de `hybrid_ens` por fold. No ajusta modelos ni utiliza etiquetas de test.

Desde la raíz del repositorio:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.wrf_seasonality.analyze_monthly
```

La salida reproducible se escribe bajo `results/2026-12-02/`. Las estadísticas
mensuales son descriptivas; en particular, las climatologías calculadas dentro
de cada mes no son un baseline desplegable.

Para comprobar si la escala mensual de anomalías mejora U/V frente a una
contracción fija:

```bash
PYTHONPATH=. .venv/bin/python -m train.experiments.wrf_seasonality.probe_wind_scale
```
