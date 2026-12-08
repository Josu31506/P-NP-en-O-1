import { useEffect, useMemo, useState } from "react";
import { MapPin, SlidersHorizontal, Info } from "lucide-react";
import { WeatherMap } from "../features/map/WeatherMap";
import { Legend } from "../features/weather/Legend";
import { scales } from "../features/weather/palette";
import { useForecast } from "../hooks/useForecast";
import { cellValue, forecastWindowSummary, isStale, peruTime } from "../utils/weather";
import type { BiodiversityOccurrenceProduct, Resolution, Species, WeatherVariable } from "../types";
import type { WeatherProvider } from "../services/providers";
import { liveBiodiversityProvider, liveWeatherProvider, weatherProvider } from "../services/providers";
export default function Monitoring({
  provider,
}: {
  provider?: WeatherProvider;
}) {
  const [resolution, setResolution] = useState<Resolution>("gfs");
  const [mode, setMode] = useState<"demo" | "live">("live");
  const [variable, setVariable] = useState<WeatherVariable>("temperature");
  const [selectedTimestamp,setSelectedTimestamp]=useState<string|null>(null);
  const [opacity, setOpacity] = useState(0.72);
  const [visible, setVisible] = useState(true);
  const [selected, setSelected] = useState<number | null>(null);
  const [retry, setRetry] = useState(0);
  const [liveAvailability, setLiveAvailability] = useState({ gfs: false, ai: false });
  const [biodiversity, setBiodiversity] = useState<{ species: Species[]; occurrences: BiodiversityOccurrenceProduct } | null>(null);
  const [selectedSpeciesId, setSelectedSpeciesId] = useState("puya-raimondii");
  const activeProvider =
    provider ?? (mode === "demo" ? weatherProvider : liveWeatherProvider);
  useEffect(() => {
    if (mode !== "live" || !activeProvider.availability) return;
    const controller = new AbortController();
    activeProvider.availability(controller.signal)
      .then(setLiveAvailability)
      .catch(() => setLiveAvailability({ gfs: false, ai: false }));
    return () => controller.abort();
  }, [activeProvider, mode, retry]);
  useEffect(() => {
    if (mode !== "live") return;
    const controller = new AbortController();
    liveBiodiversityProvider.load(controller.signal)
      .then((result) => setBiodiversity({ species: result.species, occurrences: result.occurrences }))
      .catch(() => { if (!controller.signal.aborted) setBiodiversity(null); });
    return () => controller.abort();
  }, [mode, retry]);
  const state = useForecast(resolution, activeProvider, retry);
  const forecast = state.status === "ready" ? state.data : null;
  const activeSpeciesId = biodiversity?.species.some((species) => species.id === selectedSpeciesId)
    ? selectedSpeciesId
    : biodiversity?.species[0]?.id ?? selectedSpeciesId;
  const activeTime = forecast
    ? selectedTimestamp
      ? forecast.metadata.validTimes.indexOf(selectedTimestamp)
      : 0
    : 0;
  const timeAvailable = activeTime >= 0;
  const activeTimestamp =
    forecast && timeAvailable ? forecast.metadata.validTimes[activeTime] : "";
  const renderForecast = timeAvailable ? forecast : null;
  const speciesName = biodiversity?.species.find((species) => species.id === activeSpeciesId)?.commonName;
  const presenceCells = useMemo(() => biodiversity
    ? [...new Set(biodiversity.occurrences.occurrences.filter((record) => record.speciesId === activeSpeciesId).map((record) => resolution === "gfs" ? record.gfsCellIndex : record.wrfCellIndex).filter((index): index is number => index !== null))]
    : [], [activeSpeciesId, biodiversity, resolution]);
  const speciesAtSelectedCell = selected !== null && biodiversity
    ? [...new Set(biodiversity.occurrences.occurrences.filter((record) => (resolution === "gfs" ? record.gfsCellIndex : record.wrfCellIndex) === selected).map((record) => record.speciesId))]
        .map((id) => biodiversity.species.find((species) => species.id === id))
        .filter((species): species is Species => Boolean(species))
    : [];
  const cell = selected === null ? null : renderForecast?.grid.cells[selected];
  const value =
    renderForecast && selected !== null
      ? cellValue(renderForecast, activeTime, selected, variable)
      : null;
  return (
    <div className="explorer">
      <header className="explorer-heading">
        <div>
          <p className="eyebrow">OBSERVATORIO ANDINO</p>
          <h1>Explorador meteorológico</h1>
        </div>
        <label className="tag">
          Fuente
          <select
            aria-label="Modo de datos"
            value={mode}
            onChange={(event) => {
              const next = event.target.value as "demo" | "live";
              if (next !== "live") setBiodiversity(null);
              setMode(next);
              setSelected(null);
              setSelectedTimestamp(null);
              if (next === "live") setResolution("gfs");
              setRetry((value) => value + 1);
            }}
          >
            <option value="demo">Demostración</option>
            <option value="live">GFS en vivo</option>
          </select>
        </label>
      </header>
      <div className="demo-banner" role="status">
        <span>
          {mode === "demo"
            ? "Modo demostración — datos meteorológicos simulados."
            : resolution === "ai" && forecast
              ? `Modo real — IA ${forecast.metadata.modelStatus === "provisional" ? "provisional" : "validada"} · ${forecast.metadata.modelVersion}.`
              : `Modo real — pronóstico GFS gfs_global de Open-Meteo${liveAvailability.ai ? "; F15 preliminar disponible" : "; modelo de alta resolución no disponible"}.`}
        </span>
      </div>
      <div className="explorer-grid">
        <aside className="controls">
          <h2>
            <SlidersHorizontal size={18} /> Explorar condiciones
          </h2>
          <label>
            Variable meteorológica
            <select
              value={variable}
              onChange={(e) => setVariable(e.target.value as WeatherVariable)}
            >
              {Object.entries(scales).map(([key, s]) => (
                <option key={key} value={key}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          <fieldset>
            <legend>{mode==="demo"?"Resolución demostrativa":"Disponibilidad real"}</legend>
            <div className="segmented">
              {(["gfs", "ai"] as const).map((r) => (
                <button
                  key={r}
                  disabled={mode === "live" && r === "ai" && !liveAvailability.ai}
                  aria-pressed={resolution === r}
                  onClick={() => {
                    setResolution(r as Resolution);
                    setSelected(null);
                  }}
                >
                  {r === "gfs"
                    ? mode === "live"
                      ? "GFS real · 27 km"
                      : "GFS demo · 27 km"
                    : mode === "live"
                      ? liveAvailability.ai ? "IA real · 3 km" : "IA no disponible"
                      : "IA demo · 3 km"}
                </button>
              ))}
            </div>
            <p className="help">
              {mode==="demo"?"Datos sintéticos deterministas. No comparar con pronósticos reales.":resolution === "ai" && forecast ? `Modelo ${forecast.metadata.modelVersion}; estado ${forecast.metadata.modelStatus}; entrada GFS ${forecast.metadata.sourceForecastId}.` : liveAvailability.ai ? "F15 preliminar disponible; comparte timestamps de validez con GFS. Su estado se identifica al seleccionarlo." : "Fuente Open-Meteo, modelo GFS global. No hay un modelo de alta resolución verificable configurado."}
            </p>
          </fieldset>
          <label>
            Fecha y hora · Perú (UTC−5)
            <select
              disabled={!forecast}
              value={timeAvailable ? activeTimestamp : selectedTimestamp ?? ""}
              onChange={(e) => setSelectedTimestamp(e.target.value)}
            >
              {!timeAvailable && selectedTimestamp && (
                <option value={selectedTimestamp}>
                  Hora no disponible en esta resolución
                </option>
              )}
              {forecast ? (
                forecast.metadata.validTimes.map((t) => (
                  <option key={t} value={t}>
                    {peruTime(t)}
                  </option>
                ))
              ) : (
                <option value={0}>Esperando datos</option>
              )}
            </select>
          </label>
          <label>
            Opacidad · {Math.round(opacity * 100)}%
            <input
              type="range"
              min="0"
              max="1"
              step=".01"
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
            />
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={visible}
              onChange={(e) => setVisible(e.target.checked)}
            />{" "}
            Mostrar capa meteorológica
          </label>
          <Legend variable={variable} />
          <div className="data-state" aria-live="polite">
            {state.status === "loading" && "Cargando datos meteorológicos…"}
            {state.status === "empty" && "Sin datos para esta resolución."}
            {state.status === "error" && (
              <>
                <p role="alert">Error de datos: {state.message}</p>
                <button onClick={() => setRetry((n) => n + 1)}>
                  Reintentar
                </button>
              </>
            )}
            {forecast && (
              <>
                <strong>
                  Datos disponibles ·{" "}
                  {forecast.grid.cells.length.toLocaleString("es-PE")} celdas
                </strong>
                <span>
                  {forecast.metadata.dimensions.rows} ×{" "}
                  {forecast.metadata.dimensions.columns} ·{" "}
                  {forecast.metadata.validTimes.length} marcas horarias
                </span>
                {mode === "live" && <span role="status">{forecastWindowSummary(forecast.metadata.validTimes, forecast.metadata.downloadedAt)}</span>}
                {forecast.metadata.downloadedAt && (
                  <span>
                    Descargado: {peruTime(forecast.metadata.downloadedAt)}
                  </span>
                )}
                {forecast.metadata.inferenceAt && (
                  <span>Inferencia: {peruTime(forecast.metadata.inferenceAt)}</span>
                )}
                <span>
                  Validez: {peruTime(forecast.metadata.validTimes[0])} –{" "}
                  {peruTime(forecast.metadata.validTimes.at(-1)!)}
                </span>
                {isStale(forecast) && (
                  <span className="stale">
                    Datos desactualizados: el periodo de validez terminó.
                  </span>
                )}
                <small>
                  {forecast.metadata.geometry === "illustrative"
                    ? "Dominio ilustrativo, pendiente de coordenadas oficiales."
                    : "Geometría oficial; límites de celda derivados de los centros."}
                </small>
              </>
            )}
          </div>
        </aside>
        <section className="map-column" aria-label="Exploración geoespacial">
          {!timeAvailable && selectedTimestamp && (
            <p role="status" className="geo-warning">
              No hay datos para la hora UTC seleccionada en esta resolución.
            </p>
          )}
          <WeatherMap
            forecast={renderForecast}
            variable={variable}
            time={activeTime}
            opacity={opacity}
            visible={visible}
            selected={selected}
            onSelect={setSelected}
            presenceCells={presenceCells}
            presenceName={speciesName}
            speciesOptions={mode === "live" ? biodiversity?.species : undefined}
            selectedSpeciesId={activeSpeciesId}
            onSelectedSpecies={setSelectedSpeciesId}
          />
          <div className="timeline">
            <span>SECUENCIA HORARIA</span>
            <input
              aria-label="Hora de pronóstico"
              type="range"
              min="0"
              max={forecast ? forecast.metadata.validTimes.length - 1 : 23}
              disabled={!forecast || !timeAvailable}
              value={activeTime}
              onChange={(event) =>
                setSelectedTimestamp(
                  forecast?.metadata.validTimes[Number(event.target.value)] ??
                    null,
                )
              }
            />
            <output>
              {forecast && timeAvailable
                ? peruTime(forecast.metadata.validTimes[activeTime])
                : selectedTimestamp ? "Hora sin datos" : "Cargando…"}
            </output>
          </div>
          <section className="cell-panel">
            <div>
              <h2>
                <MapPin size={18} /> Consulta de celda
              </h2>
              <p className="help">
                Selecciona en el mapa o usa el índice accesible.
              </p>
              <label className="cell-selector">
                Índice de celda
                <input
                  type="number"
                  min="1"
                  max={forecast?.grid.cells.length ?? 1}
                  placeholder="Sin selección"
                  value={selected === null ? "" : selected + 1}
                  disabled={!forecast}
                  onChange={(e) => {
                    const n = Number(e.target.value);
                    setSelected(
                      e.target.value &&
                        Number.isInteger(n) &&
                        n >= 1 &&
                        n <= (forecast?.grid.cells.length ?? 0)
                        ? n - 1
                        : null,
                    );
                  }}
                />
              </label>
            </div>
            <div aria-live="polite">
              {cell ? (
                <>
                  <strong className="reading">
                    {value === null
                      ? "Sin dato"
                      : value.toFixed(1) + " " + scales[variable].unit}
                  </strong>
                  <p>
                    {scales[variable].label} · {cell.id}
                  </p>
                  <small>
                    Centro: {cell.center[1].toFixed(4)}°,{" "}
                    {cell.center[0].toFixed(4)}°
                  </small>
                  <small>
                    {forecast &&
                      peruTime(forecast.metadata.validTimes[activeTime])}{" "}
                    · Perú
                  </small>
                  {speciesAtSelectedCell.length > 0 && <small className="cell-species">Presencia asociada a esta celda: {speciesAtSelectedCell.map((species) => `${species.commonName} (${species.scientificName})`).join(", ")}. Ubicaciones de observación no publicadas.</small>}
                </>
              ) : (
                <p className="help">
                  <Info size={18} /> Cada celda conserva sus límites y valores
                  originales.
                </p>
              )}
            </div>
          </section>
        </section>
      </div>
    </div>
  );
}
