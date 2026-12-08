import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { WeatherMap } from "../map/WeatherMap";
import { useForecast } from "../../hooks/useForecast";
import { liveBiodiversityProvider, liveWeatherProvider, weatherProvider } from "../../services/providers";
import { celsius, direction, peruTime, speed } from "../../utils/weather";
import { scales } from "../weather/palette";
import { fireWeatherDisplayRange } from "../fire-weather/palette";
import { deriveDemoFireWeather } from "../fire-weather/deriveDemo";
import { getPolygonGroups, cellIntersectsTerritory } from "../../services/territory";
import { useTerritory } from "../map/TerritorialContext";
import { rankAttentionSectors } from "./rankSectors";
import { utcIndex } from "./utcIndex";
import type { BiodiversityOccurrenceProduct, FireWeatherForecast, FireWeatherIndicator, Resolution, Species, TerrainSlopeGrid, WeatherForecast, WeatherVariable } from "../../types";

type Activity = "weather" | "fire" | "biodiversity";
const activities: Array<[Activity, string]> = [["weather", "Meteorología"], ["fire", "Incendios"], ["biodiversity", "Biodiversidad"]];
const indicatorLabels: Record<FireWeatherIndicator, { label: string; unit: string }> = {
  vpdKpa: { label: "VPD", unit: "kPa" }, fmi: { label: "FMI", unit: "adimensional" },
  sharplesF: { label: "Índice F de Sharples", unit: "escala empírica" },
  windSpeedMs: { label: "Velocidad del viento", unit: "m/s" }, windDirectionFromDeg: { label: "Dirección del viento (desde)", unit: "°" },
};
const variableOptions: Array<[WeatherVariable, string]> = [["temperature", "Temperatura"], ["humidity", "Humedad relativa"], ["windSpeed", "Velocidad del viento"], ["windDirection", "Dirección del viento"]];
const indicatorOptions = Object.entries(indicatorLabels) as Array<[FireWeatherIndicator, { label: string; unit: string }]>;
const asActivity = (value: string | null): Activity => value === "fire" || value === "biodiversity" ? value : "weather";

export default function Explorer() {
  const [params, setParams] = useSearchParams();
  const activity = asActivity(params.get("layer"));
  const [mode, setMode] = useState<"live" | "demo">("live");
  const [resolution, setResolution] = useState<Resolution>("gfs");
  const [variable, setVariable] = useState<WeatherVariable>("temperature");
  const [indicator, setIndicator] = useState<FireWeatherIndicator>("sharplesF");
  const [selectedTimestamp, setSelectedTimestamp] = useState<string | null>(null);
  const [selectedCell, setSelectedCell] = useState<number | null>(null);
  const [selectedCenter, setSelectedCenter] = useState<[number, number] | null>(null);
  const [searchText, setSearchText] = useState("");
  const [searchCatalogEnabled, setSearchCatalogEnabled] = useState(false);
  const [selectedSpeciesId, setSelectedSpeciesId] = useState(() => params.get("species") ?? "puya-raimondii");
  const [species, setSpecies] = useState<Species[]>([]);
  const [occurrences, setOccurrences] = useState<BiodiversityOccurrenceProduct | null>(null);
  const [loadedFire, setLoadedFire] = useState<{ sourceForecastId: string; product: FireWeatherForecast } | null>(null);
  const [terrain, setTerrain] = useState<TerrainSlopeGrid | null>(null);
  const [showSlope, setShowSlope] = useState(false);
  const [showWind, setShowWind] = useState(false);
  const [availability, setAvailability] = useState({ gfs: false, ai: false });
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const provider = mode === "live" ? liveWeatherProvider : weatherProvider;
  const forecastState = useForecast(resolution, provider, retry);
  const forecast = forecastState.status === "ready" ? forecastState.data : null;
  const mapForecast: WeatherForecast | null = forecast ?? (forecastState.status === "loading" ? forecastState.previous ?? null : null);
  const { data: territory } = useTerritory();

  useEffect(() => {
    if (mode !== "live" || (activity !== "biodiversity" && !searchCatalogEnabled)) return;
    const controller = new AbortController();
    liveWeatherProvider.availability(controller.signal).then(setAvailability).catch(() => setAvailability({ gfs: false, ai: false }));
    return () => controller.abort();
  }, [activity, mode, retry, searchCatalogEnabled]);
  useEffect(() => {
    if (mode !== "live") return;
    const controller = new AbortController();
    liveBiodiversityProvider.load(controller.signal).then((data) => {
      if (!controller.signal.aborted) { setSpecies(data.species); setOccurrences(data.occurrences); }
    }).catch(() => { if (!controller.signal.aborted) { setSpecies([]); setOccurrences(null); } });
    return () => controller.abort();
  }, [mode, retry]);
  useEffect(() => {
    if (!forecast || mode !== "live") return;
    const controller = new AbortController();
    liveWeatherProvider.loadFireWeather(controller.signal, resolution).then((product) => {
      if (!controller.signal.aborted && product.metadata.sourceForecastId === forecast.metadata.forecastId) setLoadedFire({ sourceForecastId: forecast.metadata.forecastId, product });
      else if (!controller.signal.aborted) setError("Los indicadores corresponden a otra ejecución meteorológica.");
    }).catch((cause: unknown) => { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "Indicadores no disponibles."); });
    return () => controller.abort();
  }, [forecast, mode, resolution, retry]);

  useEffect(() => {
    if (mode !== "live" || resolution !== "ai") return;
    const controller = new AbortController();
    liveWeatherProvider.loadTerrain(controller.signal).then((data) => {
      if (!controller.signal.aborted) setTerrain(data);
    }).catch(() => { if (!controller.signal.aborted) setTerrain(null); });
    return () => controller.abort();
  }, [mode, resolution, retry]);

  const fireProduct = mode === "demo" && forecast ? deriveDemoFireWeather(forecast) : loadedFire?.sourceForecastId === forecast?.metadata.forecastId ? loadedFire?.product ?? null : null;
  const visibleSpecies = mode === "live" ? species : [];
  const visibleOccurrences = mode === "live" ? occurrences : null;

  const activeSpeciesId = visibleSpecies.some((item) => item.id === selectedSpeciesId) ? selectedSpeciesId : visibleSpecies[0]?.id ?? selectedSpeciesId;
  const activeSpecies = visibleSpecies.find((item) => item.id === activeSpeciesId);
  const selectedTimeIndex = forecast ? selectedTimestamp ? utcIndex(forecast.metadata.validTimes, selectedTimestamp) : 0 : 0;
  const timestamp = forecast && selectedTimeIndex >= 0 ? forecast.metadata.validTimes[selectedTimeIndex] : null;
  const fireTimeIndex = timestamp && fireProduct ? utcIndex(fireProduct.metadata.validTimes, timestamp) : -1;
  const fireValues = fireTimeIndex >= 0 ? fireProduct?.values[fireTimeIndex] : undefined;
  const presenceCells = mode === "live" && occurrences ? [...new Set(occurrences.occurrences.filter((item) => item.speciesId === activeSpeciesId).map((item) => resolution === "gfs" ? item.gfsCellIndex : item.wrfCellIndex).filter((index): index is number => index !== null))] : [];
  const groups = useMemo(() => getPolygonGroups([territory?.protectedArea ?? null, territory?.bufferZone ?? null]), [territory]);
  const validTerritoryCells = useMemo(() => new Set(forecast?.grid.cells.flatMap((cell, index) => cellIntersectsTerritory(cell, groups) ? [index] : []) ?? []), [forecast?.grid.cells, groups]);
  const ranked = useMemo(() => rankAttentionSectors(fireValues ?? [], validTerritoryCells, 5), [fireValues, validTerritoryCells]);
  const selectionCellIndex = forecast && selectedCenter ? forecast.grid.cells.reduce((best, cell, index) => {
    const current = forecast.grid.cells[best]!;
    const distance = (cell.center[0] - selectedCenter[0]) ** 2 + (cell.center[1] - selectedCenter[1]) ** 2;
    const bestDistance = (current.center[0] - selectedCenter[0]) ** 2 + (current.center[1] - selectedCenter[1]) ** 2;
    return distance < bestDistance ? index : best;
  }, 0) : selectedCell;
  const selectedForecastCell = selectionCellIndex === null ? undefined : forecast?.grid.cells[selectionCellIndex];
  const selectedWeather = forecast && selectionCellIndex !== null && selectedTimeIndex >= 0 ? forecast.values[selectedTimeIndex]?.[selectionCellIndex] : undefined;
  const selectedFire = fireValues?.[selectionCellIndex ?? -1];
  const selectedMaximumSharples = selectionCellIndex !== null && fireProduct ? fireProduct.values.map((frame, index) => ({ value: frame[selectionCellIndex]?.sharplesF ?? null, time: fireProduct.metadata.validTimes[index] })).filter((entry): entry is { value: number; time: string } => entry.value !== null && Number.isFinite(entry.value)).reduce<{ value: number; time: string } | null>((best, entry) => !best || entry.value > best.value ? entry : best, null) : null;
  const temperatureRange = forecast && selectionCellIndex !== null ? forecast.values.flatMap((frame) => {
    const raw = frame[selectionCellIndex]?.[0]; return raw === null || raw === undefined ? [] : [celsius(raw, forecast.metadata.units.temperature)];
  }) : [];
  const matchingSpecies = selectionCellIndex !== null && visibleOccurrences ? [...new Set(visibleOccurrences.occurrences.filter((item) => (resolution === "gfs" ? item.gfsCellIndex : item.wrfCellIndex) === selectionCellIndex).map((item) => item.speciesId))].map((id) => visibleSpecies.find((item) => item.id === id)).filter((item): item is Species => Boolean(item)) : [];
  const query = searchText.trim().toLocaleLowerCase("es-PE");
  const matchingSpeciesSearch = visibleSpecies.filter((item) => `${item.commonName} ${item.scientificName}`.toLocaleLowerCase("es-PE").includes(query)).slice(0, 5);
  const matchingArea = "parque nacional huascarán".includes(query) || "huascarán".includes(query);
  const range = (fireProduct ? fireWeatherDisplayRange([fireProduct], indicator) : null) ?? [0, 1] as [number, number];
  const changeActivity = (next: Activity) => setParams((current) => { current.set("layer", next); return current; }, { replace: true });
  const changeSpecies = (id: string) => { setSelectedSpeciesId(id); setParams((current) => { current.set("species", id); return current; }, { replace: true }); };
  const chooseSearchSpecies = (id: string, name: string) => {
    setSelectedSpeciesId(id); setSearchText(name);
    setParams((current) => { current.set("species", id); current.set("layer", "biodiversity"); return current; }, { replace: true });
  };
  const selectCell = (index: number | null) => {
    setSelectedCell(index);
    const selectedCenter = index === null ? null : (mapForecast?.grid.cells[index]?.center ?? null);
    setSelectedCenter(selectedCenter);
  };

  return <section className="territory-explorer" aria-label="Explorador territorial AndesView">
    <h1 className="explorer-title">Explorador territorial</h1>
    <div className="territory-toolbar">
      <label className="territory-search">Buscar área o especie
        <input value={searchText} onChange={(event) => { setSearchText(event.target.value); if (event.target.value.trim()) setSearchCatalogEnabled(true); }} placeholder="Huascarán, Puya de Raimondi…" aria-label="Buscar áreas protegidas o especies" />
        {query && <div className="territory-search-results">
          {matchingArea && <button onClick={() => { setSearchText("Parque Nacional Huascarán"); }}>Parque Nacional Huascarán <small>SERNANP</small></button>}
          {matchingSpeciesSearch.map((item) => <button key={item.id} onClick={() => chooseSearchSpecies(item.id, item.commonName)}>{item.commonName} <small>{item.scientificName}</small></button>)}
          {!matchingArea && matchingSpeciesSearch.length === 0 && <span>No hay coincidencias en las fuentes disponibles.</span>}
        </div>}
      </label>
      <label>Modelo
        <select aria-label="Modelo meteorológico" value={resolution} onChange={(event) => setResolution(event.target.value as Resolution)}>
          <option value="gfs">GFS · 27 km</option>
          <option value="ai" disabled={mode === "live" && !availability.ai}>AndesView IA · 3 km{mode === "live" && !availability.ai ? " · no disponible" : ""}</option>
        </select>
      </label>
      <label>Datos
        <select aria-label="Origen de datos" value={mode} onChange={(event) => { setMode(event.target.value as "live" | "demo"); setSelectedTimestamp(null); setSelectedCell(null); setRetry((value) => value + 1); }}>
          <option value="live">Pronóstico real</option><option value="demo">Demostración</option>
        </select>
      </label>
      <label>Hora · Perú
        <select aria-label="Fecha y hora del pronóstico" value={timestamp ?? (selectedTimestamp && selectedTimeIndex < 0 ? selectedTimestamp : "")} disabled={!forecast} onChange={(event) => setSelectedTimestamp(event.target.value)}>
          {selectedTimestamp && forecast && selectedTimeIndex < 0 && <option value={selectedTimestamp} disabled>Sin datos en este modelo · {peruTime(selectedTimestamp)}</option>}
          {(forecast?.metadata.validTimes ?? []).map((time) => { const reference = Date.parse(forecast?.metadata.downloadedAt ?? forecast?.metadata.generatedAt ?? time); return <option key={time} value={time}>{peruTime(time)}{Date.parse(time) < reference - 3600000 ? " · contexto" : Date.parse(time) > reference + 3600000 ? " · pronóstico" : " · referencia"}</option>; })}
        </select>
      </label>
      <div className="activity-switch" role="group" aria-label="Capa de actividad">
        {activities.map(([key, label]) => <button key={key} type="button" aria-pressed={activity === key} className={activity === key ? "active" : ""} onClick={() => changeActivity(key)}>{label}</button>)}
      </div>
    </div>

    <div className="territory-map-stage">
      {mapForecast && <WeatherMap key="persistent-territory-map" forecast={mapForecast} variable={variable} time={forecast && selectedTimeIndex >= 0 ? selectedTimeIndex : 0} opacity={0.78} visible={activity !== "biodiversity" && !(forecast && selectedTimestamp && selectedTimeIndex < 0)} selected={selectionCellIndex} onSelect={selectCell} presenceCells={presenceCells} presenceName={activeSpecies?.commonName} speciesOptions={visibleSpecies} selectedSpeciesId={activeSpeciesId} onSelectedSpecies={changeSpecies} activity={activity} fireValues={fireValues} fireIndicator={indicator} fireRange={range} terrain={terrain} showSlope={showSlope && mode === "live" && resolution === "ai"} showWind={showWind && activity === "fire"} />}
      {forecast && selectedTimestamp && selectedTimeIndex < 0 && <p className="territory-data-warning" role="status">La hora seleccionada no está disponible en {resolution === "gfs" ? "GFS" : "F15"}; el mapa mantiene la vista mientras buscas una hora común.</p>}
      {!forecast && <div className="explorer-map-placeholder" role={forecastState.status === "error" ? "alert" : "status"}>{forecastState.status === "error" ? <>No se pudo cargar el pronóstico: {forecastState.message} <button onClick={() => setRetry((value) => value + 1)}>Reintentar</button></> : mode === "live" && !availability.gfs ? "Consultando disponibilidad del pronóstico real…" : "Cargando grilla meteorológica…"}</div>}
      <div className="territory-map-controls">
        {activity === "weather" && <label>Variable<select aria-label="Variable meteorológica" value={variable} onChange={(event) => setVariable(event.target.value as WeatherVariable)}>{variableOptions.map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>}
        {activity === "fire" && <label>Indicador<select aria-label="Indicador de incendios" value={indicator} onChange={(event) => setIndicator(event.target.value as FireWeatherIndicator)}>{indicatorOptions.map(([key, value]) => <option key={key} value={key}>{value.label}</option>)}</select></label>}
        {activity === "biodiversity" && <label>Especie<select aria-label="Especie de biodiversidad" value={activeSpeciesId} disabled={!visibleSpecies.length} onChange={(event) => changeSpecies(event.target.value)}>{visibleSpecies.length ? visibleSpecies.map((item) => <option key={item.id} value={item.id}>{item.commonName}</option>) : <option>Registros no disponibles</option>}</select></label>}
        {activity === "fire" && <label className="territory-map-toggle"><input type="checkbox" aria-label="Mostrar flechas de viento" checked={showWind} onChange={(event) => setShowWind(event.target.checked)} /> Viento</label>}
        {mode === "live" && resolution === "ai" && <label className="territory-map-toggle"><input type="checkbox" aria-label="Mostrar pendiente topográfica" checked={showSlope} disabled={!terrain} onChange={(event) => setShowSlope(event.target.checked)} /> Pendiente{!terrain ? " · no disponible" : ""}</label>}
        <span className="territory-layer-status">{mode === "demo" ? "Demostración" : "Real · Open-Meteo"} · {resolution === "gfs" ? "GFS" : `F15 ${forecast?.metadata.modelStatus === "provisional" ? "preliminar" : ""}`} · {forecast?.metadata.dimensions.rows} × {forecast?.metadata.dimensions.columns}</span>
      </div>
      <div className="territory-legend" aria-live="polite">
        {activity === "weather" ? <><b>{scales[variable].label}</b><span>{scales[variable].min} — {scales[variable].max} {scales[variable].unit}</span><small>Colores grises: sin dato · {resolution === "gfs" ? "GFS nominal 27 km" : `F15 nominal 3 km · ${forecast?.metadata.modelStatus === "provisional" ? "preliminar" : "estado no declarado"}`}</small></> : activity === "fire" ? <><b>{indicatorLabels[indicator].label}</b><span>{range[0].toFixed(2)} — {range[1].toFixed(2)} {indicatorLabels[indicator].unit}</span><small>Escala relativa de esta ventana; no es probabilidad ni alerta.</small></> : <><b>Presencia documentada</b><span>{presenceCells.length} celdas asociadas</span><small>Registros GBIF aptos para asignación; no indican abundancia ni ausencia.</small></>}
      </div>
      {error && <p className="territory-data-warning" role="status">{error}</p>}
    </div>

    <details className="territory-bottom-disclosure" open>
    <summary>Detalle del sector y evolución horaria</summary>
    <div className="territory-bottom-panel">
      <section className="attention-panel" aria-label="Sectores de atención">
        <p className="eyebrow">EVALUACIÓN RELATIVA · HUASCARÁN</p><h2>Sectores para revisar</h2>
        {activity === "fire" ? ranked.length ? <ol>{ranked.map(({ cellIndex, score }) => <li key={cellIndex}><button onClick={() => selectCell(cellIndex)}>Celda {forecast?.grid.cells[cellIndex]?.id}<b>F {score.toFixed(2)}</b></button></li>)}</ol> : <p>Sin valores válidos en el territorio para esta hora; esto no significa que no existan condiciones de interés. <Link to="/science">Criterio y límites</Link></p> : <p>Los sectores se ordenan al seleccionar Incendios, usando el índice F existente y solo celdas con datos dentro del territorio. <Link to="/science">Cómo interpretar la priorización</Link></p>}
      </section>
      <section className="selected-sector-panel" aria-live="polite">
        <p className="eyebrow">CONSULTA DEL SECTOR</p>
        {selectedForecastCell && selectedWeather ? <><h2>{selectedForecastCell.id}</h2><p>{selectedForecastCell.center[1].toFixed(3)}° N, {Math.abs(selectedForecastCell.center[0]).toFixed(3)}° O · {timestamp ? peruTime(timestamp) : "Hora no disponible"} · hora de Perú</p>
          <div className="sector-values"><span>Temperatura<strong>{selectedWeather[0] === null ? "Sin dato" : `${celsius(selectedWeather[0], forecast!.metadata.units.temperature).toFixed(1)} °C`}</strong></span><span>Humedad<strong>{selectedWeather[1] === null ? "Sin dato" : `${selectedWeather[1].toFixed(0)} %`}</strong></span><span>Viento<strong>{selectedWeather[2] === null || selectedWeather[3] === null ? "Sin dato" : `${speed(selectedWeather[2]!, selectedWeather[3]!).toFixed(1)} m/s`}</strong></span><span>Dirección<strong>{selectedWeather[2] === null || selectedWeather[3] === null || direction(selectedWeather[2]!, selectedWeather[3]!) === null ? "Sin dato" : `${direction(selectedWeather[2]!, selectedWeather[3]!)!.toFixed(0)}° desde`}</strong></span></div>
          {activity === "fire" && <p>VPD {selectedFire?.vpdKpa?.toFixed(2) ?? "Sin dato"} kPa · FMI {selectedFire?.fmi?.toFixed(2) ?? "Sin dato"} · F {selectedFire?.sharplesF?.toFixed(2) ?? "Sin dato"}. No equivale a probabilidad de incendio. {selectedMaximumSharples && <>Máximo de F en la ventana: {selectedMaximumSharples.value.toFixed(2)} · {peruTime(selectedMaximumSharples.time)}.</>}</p>}
          {activity === "biodiversity" && <p>{matchingSpecies.length ? `Especies con registros asociados: ${matchingSpecies.map((item) => item.commonName).join(", " )}. Coordenadas de observación protegidas.` : "No hay registros asignados a esta celda; no permite afirmar ausencia de la especie."}</p>}
          <small>Fuente: {forecast?.metadata.source} · resolución nominal {forecast?.metadata.nominalResolutionKm} km · actualización {forecast?.metadata.downloadedAt ? peruTime(forecast.metadata.downloadedAt) : "no declarada"}.</small>
        </> : <><h2>Selecciona un sector</h2><p>Elige una celda visible del mapa para consultar sus condiciones y registros asociados.</p></>}
        {forecast && selectionCellIndex !== null && <div className="sector-range">Temperatura durante la ventana: {temperatureRange.length ? `${Math.min(...temperatureRange).toFixed(1)}–${Math.max(...temperatureRange).toFixed(1)} °C` : "sin valores"}</div>}
      </section>
      <section className="hourly-panel"><p className="eyebrow">EVOLUCIÓN HORARIA</p><h2>Pronóstico disponible</h2>{forecast ? <><input type="range" aria-label="Desplazar hora del pronóstico" min="0" max={forecast.metadata.validTimes.length - 1} value={selectedTimeIndex < 0 ? 0 : selectedTimeIndex} onChange={(event) => setSelectedTimestamp(forecast.metadata.validTimes[Number(event.target.value)] ?? null)} /><p>{timestamp ? peruTime(timestamp) : "Esta hora no está disponible en el modelo seleccionado"}</p><small>{forecast.metadata.validTimes.length} horas · la selección se conserva al alternar capas.</small></> : <p>La evolución aparecerá cuando haya un pronóstico disponible.</p>}{activity === "biodiversity" && <p>{activeSpecies ? `${activeSpecies.commonName} · GBIF, coordenadas no publicadas.` : "Catálogo de especies no disponible."}</p>}</section>
    </div>
    </details>
  </section>;
}
