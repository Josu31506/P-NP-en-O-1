import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { deriveDemoFireWeather } from "./deriveDemo";
import { fireWeatherDisplayRange, shareValidTimes } from "./palette";
import { FireWeatherMap } from "./FireWeatherMap";
import { useForecast } from "../../hooks/useForecast";
import { liveBiodiversityProvider, liveWeatherProvider, weatherProvider } from "../../services/providers";
import { forecastWindowSummary, peruTime } from "../../utils/weather";
import type { FireWeatherForecast, FireWeatherIndicator, Resolution, TerrainSlopeGrid } from "../../types";

const indicators: Record<FireWeatherIndicator, { label: string; unit: string }> = {
  vpdKpa: { label: "Déficit de presión de vapor (VPD)", unit: "kPa" },
  fmi: { label: "Fuel Moisture Index (FMI)", unit: "adimensional" },
  sharplesF: { label: "Índice F de Sharples", unit: "km/h ÷ FMI (escala empírica)" },
  windSpeedMs: { label: "Velocidad del viento", unit: "m/s" },
  windDirectionFromDeg: { label: "Dirección del viento (desde)", unit: "°" },
};
type HistoryInfo = { status: string; reason?: string | null };

function format(value: number | null | undefined, digits = 2) {
  return value === null || value === undefined || !Number.isFinite(value) ? "Sin dato" : value.toFixed(digits);
}

export default function FireWeather() {
  const [mode, setMode] = useState<"demo" | "live">("live");
  const [resolution, setResolution] = useState<Resolution>("gfs");
  const [liveAvailability, setLiveAvailability] = useState({gfs:false,ai:false});
  const [indicator, setIndicator] = useState<FireWeatherIndicator>("sharplesF");
  const [time, setTime] = useState(0);
  const [selectedCell, setSelectedCell] = useState<number | null>(null);
  const [opacity, setOpacity] = useState(0.76);
  const [showSlope, setShowSlope] = useState(false);
  const [showWind, setShowWind] = useState(false);
  const [liveIndicators, setLiveIndicators] = useState<FireWeatherForecast | null>(null);
  const [comparisonLiveIndicators, setComparisonLiveIndicators] = useState<FireWeatherForecast | null>(null);
  const [comparisonDemoIndicators, setComparisonDemoIndicators] = useState<FireWeatherForecast | null>(null);
  const [terrain, setTerrain] = useState<TerrainSlopeGrid | null>(null);
  const [history, setHistory] = useState<HistoryInfo>({ status: "unavailable" });
  const [loadError, setLoadError] = useState<string | null>(null);
  const [biodiversity, setBiodiversity] = useState<Awaited<ReturnType<typeof liveBiodiversityProvider.load>> | null>(null);
  const [biodiversityError, setBiodiversityError] = useState<string | null>(null);
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedSpeciesId = searchParams.get("species") ?? "";
  const [showBiodiversity, setShowBiodiversity] = useState(Boolean(searchParams.get("species")));
  const provider = mode === "demo" ? weatherProvider : liveWeatherProvider;
  const state = useForecast(resolution, provider);
  const forecast = state.status === "ready" ? state.data : null;

  useEffect(() => {
    if (mode !== "live") return;
    const controller = new AbortController();
    liveWeatherProvider.availability(controller.signal).then(setLiveAvailability).catch(() => setLiveAvailability({gfs:false,ai:false}));
    return () => controller.abort();
  }, [mode]);

  useEffect(() => {
    if (mode !== "live" || !forecast || forecast.metadata.simulated) return;
    const controller = new AbortController();
    const comparisonResolution: Resolution = resolution === "gfs" ? "ai" : "gfs";
    const comparisonRequest = comparisonResolution === "gfs" || liveAvailability.ai
      ? liveWeatherProvider.loadFireWeather(controller.signal, comparisonResolution).catch(() => null)
      : Promise.resolve(null);
    Promise.all([
      liveWeatherProvider.loadFireWeather(controller.signal, resolution),
      liveWeatherProvider.loadTerrain(controller.signal),
      liveWeatherProvider.contextAvailability(controller.signal),
      comparisonRequest,
    ]).then(([fireProduct, terrainProduct, available, comparisonProduct]) => {
      if (controller.signal.aborted) return;
      if (fireProduct.metadata.sourceForecastId !== forecast.metadata.forecastId)
        throw new Error(`Los indicadores no corresponden al pronóstico ${resolution.toUpperCase()} actual.`);
      setLiveIndicators(fireProduct);
      const sameRun = resolution === "gfs"
        ? comparisonProduct?.metadata.inputForecastId === fireProduct.metadata.sourceForecastId
        : fireProduct.metadata.inputForecastId === comparisonProduct?.metadata.sourceForecastId;
      setComparisonLiveIndicators(comparisonProduct && sameRun && shareValidTimes(comparisonProduct.metadata.validTimes, fireProduct.metadata.validTimes) ? comparisonProduct : null);
      setTerrain(terrainProduct);
      setHistory(available.historical);
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setLoadError(error instanceof Error ? error.message : "No se pudieron cargar los indicadores.");
    });
    liveBiodiversityProvider.load(controller.signal).then((bio) => {
      const linkedForecast = resolution === "gfs" ? bio.exposure.metadata.sourceForecastIds.gfs : bio.exposure.metadata.sourceForecastIds.ai;
      if (linkedForecast !== forecast.metadata.forecastId) throw new Error("Biodiversidad y el pronóstico seleccionado pertenecen a actualizaciones distintas.");
      setBiodiversity(bio); setBiodiversityError(null);
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) { setBiodiversity(null); setBiodiversityError(error instanceof Error ? error.message : "La capa de biodiversidad no está disponible."); }
    });
    return () => controller.abort();
  }, [forecast, liveAvailability.ai, mode, resolution]);

  useEffect(() => {
    if (mode !== "demo" || !forecast) return;
    const controller = new AbortController();
    const comparisonResolution: Resolution = resolution === "gfs" ? "ai" : "gfs";
    weatherProvider.load(comparisonResolution, controller.signal).then((comparisonForecast) => {
      if (controller.signal.aborted) return;
      const comparison = comparisonForecast ? deriveDemoFireWeather(comparisonForecast) : null;
      setComparisonDemoIndicators(comparison && shareValidTimes(comparison.metadata.validTimes, forecast.metadata.validTimes) ? comparison : null);
    }).catch(() => { if (!controller.signal.aborted) setComparisonDemoIndicators(null); });
    return () => controller.abort();
  }, [forecast, mode, resolution]);

  const demoIndicators = useMemo(() => mode === "demo" && forecast ? deriveDemoFireWeather(forecast) : null, [forecast, mode]);
  const product = mode === "demo" ? demoIndicators : liveIndicators;
  const comparisonProduct = mode === "demo" ? comparisonDemoIndicators : comparisonLiveIndicators;
  const displayRange = fireWeatherDisplayRange([product, comparisonProduct], indicator) ?? [0, 1];
  const values = product?.values[time] ?? [];
  const selected = selectedCell === null ? null : values[selectedCell];
  const selectedDaily = selectedCell === null ? [] : (product?.dailySummaries ?? []).map((day) => ({ day, cell: day.cells[selectedCell] })).filter((entry) => entry.cell);
  const timestamp = product?.metadata.validTimes[time] ?? "";
  const metric = selected ? selected[indicator] : null;
  const historyMessage = history.status === "available" ? "Fuente histórica HDF disponible; aún requiere contrato y validación de contenido." : history.reason ?? "No se configuró una fuente histórica HDF verificada.";

  return (
    <section className="fire-page">
      <header className="fire-heading">
        <div>
          <p className="eyebrow">ÍNDICES METEOROLÓGICOS · {resolution.toUpperCase()}</p>
          <h1>Condiciones de peligro meteorológico</h1>
          <p>Indicadores horarios sobre la grilla {resolution === "gfs" ? "GFS 17 × 13 (~27 km)" : "IA 70 × 35 (~3 km)"} independiente.</p>
        </div>
        <label className="fire-select">Fuente de datos
          <select aria-label="Fuente de datos de peligro meteorológico" value={mode} onChange={(event) => {
            setMode(event.target.value as "demo" | "live");
            if (event.target.value === "live" && !liveAvailability.ai) setResolution("gfs");
            setTime(0); setSelectedCell(null); setLiveIndicators(null); setComparisonLiveIndicators(null); setComparisonDemoIndicators(null); setTerrain(null);
            setHistory({ status: "unavailable" }); setLoadError(null); setBiodiversity(null); setBiodiversityError(null);
          }}>
            <option value="demo">Demostración simulada</option>
            <option value="live">GFS real · F15 preliminar</option>
          </select>
        </label>
      </header>

      <div className={`fire-provenance ${mode === "demo" ? "simulated" : "real"}`} role="status">
        {mode === "demo" ? "DEMOSTRACIÓN: valores calculados desde un fixture simulado; no representan condiciones observadas ni un pronóstico real." : resolution === "ai" && forecast ? `Modo real: indicadores calculados sobre ${forecast.metadata.modelVersion} (${forecast.metadata.modelStatus}); procedencia GFS ${forecast.metadata.sourceForecastId}. No son una predicción de ignición o propagación.` : "Modo real: indicadores calculados desde GFS real de Open-Meteo. No son una predicción de ignición o propagación."}
      </div>

      <div className="fire-controls">
        <label>Resolución meteorológica
          <select aria-label="Resolución de indicadores meteorológicos" value={resolution} onChange={(event) => {const next = event.target.value as Resolution; setResolution(next); if (next !== "ai") setShowSlope(false); setTime(0);setSelectedCell(null);setLiveIndicators(null);setComparisonLiveIndicators(null);setComparisonDemoIndicators(null);setBiodiversity(null);setLoadError(null);}}>
            <option value="gfs">GFS · 17 × 13</option><option value="ai" disabled={mode === "live" && !liveAvailability.ai}>IA · 70 × 35 {mode === "live" && !liveAvailability.ai ? "(no disponible)" : ""}</option>
          </select>
        </label>
        <label>Indicador a visualizar
          <select value={indicator} onChange={(event) => setIndicator(event.target.value as FireWeatherIndicator)}>
            {(Object.keys(indicators) as FireWeatherIndicator[]).map((key) => <option key={key} value={key}>{indicators[key].label}</option>)}
          </select>
        </label>
        <label className="fire-range">Opacidad de la capa
          <input aria-label="Opacidad de la capa" type="range" min="0.2" max="1" step="0.05" value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} />
        </label>
        <label className="fire-check"><input type="checkbox" checked={showWind} onChange={(event) => setShowWind(event.target.checked)} /> Mostrar vectores de viento</label>
        <label className="fire-check"><input aria-label="Pendiente WRF como contexto" type="checkbox" disabled={!terrain || resolution !== "ai"} checked={showSlope} onChange={(event) => setShowSlope(event.target.checked)} /> Pendiente WRF como contexto</label>
        {mode === "live" && biodiversityError && <p className="fire-state">Capa de biodiversidad no disponible: {biodiversityError} El mapa y los indicadores meteorológicos siguen disponibles.</p>}
        {mode === "live" && biodiversity && <>
          <label>Especie
            <select aria-label="Especie para capa de biodiversidad" value={selectedSpeciesId} onChange={(event) => { const next = new URLSearchParams(searchParams); if (event.target.value) next.set("species",event.target.value); else next.delete("species"); setSearchParams(next,{replace:true}); if(event.target.value)setShowBiodiversity(true); }}>
              <option value="">Sin especie seleccionada</option>{biodiversity.species.map((species) => <option key={species.id} value={species.id}>{species.commonName} · {species.scientificName}</option>)}
            </select>
          </label>
          <label className="fire-check"><input type="checkbox" checked={showBiodiversity} disabled={!selectedSpeciesId} onChange={(event) => setShowBiodiversity(event.target.checked)} /> Celdas con presencia documentada</label>
        </>}
      </div>

      {state.status === "loading" && <p role="status" className="fire-state">Cargando pronóstico…</p>}
      {state.status === "error" && <p role="alert" className="fire-state error">{state.message}</p>}
      {loadError && mode === "live" && <p role="alert" className="fire-state error">{loadError}</p>}
      {state.status === "empty" && <p role="status" className="fire-state">No hay un pronóstico disponible.</p>}

      {forecast && product && values.length > 0 && <>
        <div className="fire-map-grid">
          <FireWeatherMap grid={forecast.grid} values={values} indicator={indicator} range={displayRange} opacity={opacity} selected={selectedCell} onSelect={setSelectedCell} terrain={resolution === "ai" ? terrain : null} showSlope={resolution === "ai" && showSlope} showWind={showWind} highlightCells={showBiodiversity && biodiversity ? biodiversity.occurrences.occurrences.filter(o=>o.speciesId===selectedSpeciesId&&(resolution === "gfs" ? o.gfsCellIndex!==null : o.wrfCellIndex!==null)).map(o=>(resolution === "gfs" ? o.gfsCellIndex : o.wrfCellIndex)!) : []} presenceName={biodiversity?.species.find((species) => species.id === selectedSpeciesId)?.commonName} />
          <aside className="fire-side-panel">
            <h2>{indicators[indicator].label}</h2>
            <p className="fire-unit">{indicators[indicator].unit}</p>
            <div className="fire-gradient" aria-hidden="true"><span /><span /><span /></div>
            <p className="fire-map-legend">Escala continua {comparisonProduct ? "común GFS/F15" : `de esta ventana ${resolution.toUpperCase()}`}: {displayRange[0].toFixed(2)}–{displayRange[1].toFixed(2)} {indicators[indicator].unit}. No representa un umbral de peligro.</p>
            <h3>Celda seleccionada</h3>
            {selected && selectedCell !== null ? <>
              <p><strong>{forecast.grid.cells[selectedCell]?.id}</strong></p>
              <p>{forecast.grid.cells[selectedCell]?.center[1].toFixed(3)}° N, {Math.abs(forecast.grid.cells[selectedCell]?.center[0] ?? 0).toFixed(3)}° O</p>
              <dl className="fire-readings">
                <dt>{indicators[indicator].label}</dt><dd>{format(metric)} {metric === null ? "" : indicators[indicator].unit}</dd>
                <dt>VPD</dt><dd>{format(selected.vpdKpa)} kPa</dd>
                <dt>FMI</dt><dd>{format(selected.fmi)}</dd>
                <dt>Índice F de Sharples</dt><dd>{format(selected.sharplesF)}</dd>
                <dt>Velocidad</dt><dd>{format(selected.windSpeedMs)} m/s · {format(selected.windSpeedMs === null ? null : selected.windSpeedMs * 3.6)} km/h</dd>
                <dt>Dirección (desde norte)</dt><dd>{format(selected.windDirectionFromDeg, 0)}°</dd>
              </dl>
              {selectedDaily.length > 0 && <div className="fire-daily-maxima" aria-label="Máximos diarios en hora peruana de la celda seleccionada">
                <h4>Máximos diarios (America/Lima)</h4>
                {selectedDaily.map(({ day, cell }) => <p key={day.dateLocal}>
                  {day.dateLocal}: VPD {format(cell!.maxVpdKpa)} kPa · F {format(cell!.maxSharplesF)} · viento {format(cell!.maxWindSpeedMs)} m/s
                  <br /><small>{cell!.hoursAvailable}/{cell!.expectedHours} horas{cell!.completeLocalDay ? " · día completo" : " · día parcial; no se clasifica HDF"} · máximo VPD UTC {cell!.maxVpdKpaAt ?? "sin datos"}</small>
                </p>)}
              </div>}
            </> : <p>Selecciona una celda del mapa para consultar sus valores.</p>}
            <p className="fire-limit">FMI y F son índices empíricos sin calibración local. El producto no asigna clases ni emite alertas.</p>
          </aside>
        </div>
        <div className="fire-timeline">
          <label htmlFor="fire-time">Evolución horaria <output>{peruTime(timestamp)} (Perú)</output></label>
          <input id="fire-time" aria-label="Hora de pronóstico" type="range" min="0" max={product.metadata.validTimes.length - 1} value={time} onChange={(event) => setTime(Number(event.target.value))} />
          <div className="fire-time-ends"><span>{peruTime(product.metadata.validTimes[0]!)}</span><span>{peruTime(product.metadata.validTimes.at(-1)!)}</span></div>
        </div>
        <p className="fire-meta">Pronóstico {forecast.metadata.forecastId} · válido {forecast.metadata.validTimes[0]} – {forecast.metadata.validTimes.at(-1)} · datos descargados {forecast.metadata.downloadedAt ?? "sin timestamp"} · indicadores {product.metadata.indicatorSet}.</p>
        {mode === "live" && <p className="fire-meta" role="status">{forecastWindowSummary(forecast.metadata.validTimes, forecast.metadata.downloadedAt)}</p>}
        {mode === "live" && showBiodiversity && biodiversity && <section className="fire-availability"><h2>Exposición experimental de {biodiversity.species.find(s=>s.id===selectedSpeciesId)?.commonName??"especie"}</h2><p>{biodiversity.exposure.metadata.status === "available" ? `Registros asociados por incertidumbre compatible: ${biodiversity.exposure.sectors.filter(x=>x.speciesId===selectedSpeciesId&&x.resolution===resolution&&x.forecastId===forecast.metadata.forecastId).reduce((sum,x)=>sum+Number(x.recordCount??0),0)}. Resolución ${resolution.toUpperCase()} nominal ~${resolution === "gfs" ? 27 : 3} km.` : biodiversity.exposure.metadata.reason}</p><p>Los colores violeta marcan celdas con asociación válida; no revelan puntos exactos ni representan impacto biológico.</p><ol>{biodiversity.exposure.sectors.filter(x=>x.speciesId===selectedSpeciesId&&x.resolution===resolution&&x.forecastId===forecast.metadata.forecastId).map((sector,index)=><li key={`${String(sector.cellIndex)}-${index}`}>Celda {String(sector.cellIndex)} — máximo F {String(sector.maxSharplesF??"—")} a {String(sector.maxSharplesFAt??"—")}; VPD máximo {String(sector.maxVpdKpa??"—")} kPa a {String(sector.maxVpdKpaAt??"—")}; {String(sector.hoursAvailable)} horas válidas.</li>)}</ol><p className="fire-limit">Priorización experimental por indicadores meteorológicos continuos; no es alerta oficial, ni probabilidad de daño, ni ausencia de especie cuando no hay registros.</p></section>}
      </>}

      <section className="fire-availability" aria-labelledby="fire-availability-heading">
        <h2 id="fire-availability-heading">Datos históricos y exposición de especies</h2>
        <p><strong>HDF histórico:</strong> {mode === "demo" ? "no consultado en la demostración" : historyMessage}</p>
        <p><strong>Exposición de biodiversidad:</strong> {mode === "demo" ? "no consultada en la demostración" : biodiversityError ? `no disponible: ${biodiversityError}` : biodiversity ? biodiversity.exposure.metadata.status === "available" ? `disponible para ${biodiversity.occurrences.metadata.retainedRecords} registros sanitizados, asociado al forecast ${biodiversity.exposure.metadata.forecastId}` : biodiversity.exposure.metadata.reason ?? "no disponible" : "cargando o no disponible"}.</p>
        <p>La ausencia de estas fuentes no afecta el cálculo de VPD, FMI, F de Sharples ni los diagnósticos meteorológicos horarios.</p>
      </section>
    </section>
  );
}
