# Exposición meteorológica de especies

`andesguardian update-biodiversity` consulta/reutiliza GBIF con cache TTL y genera un release nuevo contra el pronóstico activo; no sobrescribe el release vigente. `andesguardian refresh` lo integra con meteorología, sin consultar GBIF salvo `--refresh-gbif`. Ambos asocian registros a la geometría oficial, enlazan `forecastId`, unidades/shape y hashes. Cada combinación especie-celda produce máximos de temperatura/VPD/F/viento y marcas UTC, cobertura, incertidumbre máxima, procedencia y resolución.

El motor conserva GFS (~27 km) e IA/WRF separados. Los índices se calculan por centro de celda, sin interpolación a la ocurrencia. Celdas y series agregadas no son observaciones biológicas. No hay umbrales de excedencia configurados: `thresholdExceedanceHours` es `null`. La tabla de vigilancia experimental se ordena por F continuo descendente y VPD; la conservación aparece en otro campo, nunca como peso.

Cuando una incertidumbre circular es desconocida o no cabe por completo en una única celda, el registro queda fuera de la asociación espacial. Cuando no hay asociaciones, el estado de exposición es `unavailable` aunque el pronóstico y catálogo sigan disponibles. Esta regla privilegia trazabilidad sobre completar artificialmente todos los cruces.

No se calculan probabilidades de afectación, mortalidad, extinción, combustión o causalidad. No se interpreta la ausencia de registro como ausencia de especie. Datos históricos y umbrales biológicos no disponibles no bloquean VPD/F meteorológicos. Para más detalles científicos, ver [SCIENTIFIC_TRACEABILITY.md](SCIENTIFIC_TRACEABILITY.md).
