import { useEffect, useMemo, useState } from "react";
import { Leaf } from "lucide-react";
import { Link } from "react-router-dom";
import { deriveDemoFireWeather } from "../features/fire-weather/deriveDemo";
import { fireWeatherDisplayRange, shareValidTimes } from "../features/fire-weather/palette";
import { forecastWindowSummary } from "../utils/weather";
import { FireWeatherMap } from "../features/fire-weather/FireWeatherMap";
import { biodiversityProvider, liveBiodiversityProvider, liveWeatherProvider, weatherProvider } from "../services/providers";
import type { BiodiversityExposureProduct, BiodiversityOccurrenceProduct, FireWeatherForecast, Resolution, Species, WeatherForecast } from "../types";

export default function Biodiversity() {
  const [mode,setMode]=useState<"demo"|"live">("live");
  const [resolution,setResolution]=useState<Resolution>("gfs");
  const [availability,setAvailability]=useState({gfs:false,ai:false});
  const [species,setSpecies]=useState<Species[]|null>(null);
  const [occurrences,setOccurrences]=useState<BiodiversityOccurrenceProduct|null>(null);
  const [exposure,setExposure]=useState<BiodiversityExposureProduct|null>(null);
  const [forecast,setForecast]=useState<WeatherForecast|null>(null);
  const [fire,setFire]=useState<FireWeatherForecast|null>(null);
  const [comparisonFire,setComparisonFire]=useState<FireWeatherForecast|null>(null);
  const [selectedId,setSelectedId]=useState("puya-raimondii");
  const [query,setQuery]=useState("");
  const [category,setCategory]=useState("all");
  const [time,setTime]=useState(0);
  const [selectedCell,setSelectedCell]=useState<number|null>(null);
  const [error,setError]=useState<string|null>(null);
  const [loadedMode,setLoadedMode]=useState<"demo"|"live"|null>(null);
  useEffect(()=>{
    const c=new AbortController();
    if(mode==="live") liveWeatherProvider.availability(c.signal).then(setAvailability).catch(()=>setAvailability({gfs:false,ai:false}));
    const load=async()=>{try{
      if(mode==="demo"){
        const other:Resolution=resolution==="gfs"?"ai":"gfs";
        const [catalog,f,otherForecast]=await Promise.all([biodiversityProvider.catalog(c.signal),weatherProvider.load(resolution,c.signal),weatherProvider.load(other,c.signal)]);
        setSpecies(catalog);setForecast(f);if(f)setFire(deriveDemoFireWeather(f));
        const otherFire=otherForecast?deriveDemoFireWeather(otherForecast):null;
        setComparisonFire(otherFire&&f&&shareValidTimes(otherFire.metadata.validTimes,f.metadata.validTimes)?otherFire:null);setLoadedMode("demo");
      }else{
        const [data,f]=await Promise.all([liveBiodiversityProvider.load(c.signal),liveWeatherProvider.load(resolution,c.signal)]);
        if(!f)throw new Error(`No hay un pronóstico ${resolution.toUpperCase()} real disponible.`);
        const other:Resolution=resolution==="gfs"?"ai":"gfs";
        const [indicators,otherIndicators]=await Promise.all([liveWeatherProvider.loadFireWeather(c.signal,resolution),liveWeatherProvider.loadFireWeather(c.signal,other).catch(()=>null)]);
        const linked=resolution==="gfs"?data.exposure.metadata.sourceForecastIds.gfs:data.exposure.metadata.sourceForecastIds.ai;
        if(indicators.metadata.sourceForecastId!==f.metadata.forecastId||linked!==f.metadata.forecastId)throw new Error("Los datos de biodiversidad y el pronóstico seleccionado pertenecen a actualizaciones diferentes.");
        const sameRun=resolution==="gfs"?otherIndicators?.metadata.inputForecastId===indicators.metadata.sourceForecastId:indicators.metadata.inputForecastId===otherIndicators?.metadata.sourceForecastId;
        setSpecies(data.species);setOccurrences(data.occurrences);setExposure(data.exposure);setForecast(f);setFire(indicators);setComparisonFire(otherIndicators&&sameRun&&shareValidTimes(otherIndicators.metadata.validTimes,indicators.metadata.validTimes)?otherIndicators:null);setLoadedMode("live");
      }
    }catch(e){if(!c.signal.aborted)setError(e instanceof Error?e.message:"No se pudo cargar la biodiversidad.");}};
    void load();return()=>c.abort();
  },[mode,resolution]);
  const filtered=useMemo(()=>species?.filter(s=>(`${s.commonName} ${s.scientificName} ${s.taxonomicGroup}`).toLowerCase().includes(query.toLowerCase())&&(category==="all"||s.conservationCategory===category))??[],[species,query,category]);
  const selected=species?.find(s=>s.id===selectedId)??filtered[0]??null;
  const highlighted=occurrences?.occurrences.filter(o=>o.speciesId===selected?.id&&(resolution==="gfs"?o.gfsCellIndex!==null:o.wrfCellIndex!==null)).map(o=>(resolution==="gfs"?o.gfsCellIndex:o.wrfCellIndex)!)??[];
  const values=fire?.values[time]??[];
  const displayRange=fireWeatherDisplayRange([fire,comparisonFire],"sharplesF")??[0,1];
  return <div className="section page biodiversity-page">
    <p className="eyebrow">CATÁLOGO DE ESPECIES · CORDILLERA BLANCA</p>
    <div className="biodiversity-heading"><div><h1>Biodiversidad</h1><p className="intro">Registros trazables y exposición meteorológica sin inferir abundancia ni daño biológico.</p></div><label>Fuente<select aria-label="Modo de biodiversidad" value={mode} onChange={e=>{setError(null);setComparisonFire(null);setSelectedCell(null);setTime(0);if(e.target.value==="live")setResolution("gfs");setMode(e.target.value as "demo"|"live")}}><option value="demo">Demostración</option><option value="live">Datos reales GBIF + meteorología</option></select></label></div>
    <label>Resolución meteorológica<select aria-label="Resolución de exposición" value={resolution} onChange={e=>{setComparisonFire(null);setResolution(e.target.value as Resolution);setSelectedCell(null);setTime(0);setError(null)}}><option value="gfs">GFS · 17 × 13 (~27 km)</option><option value="ai" disabled={mode==="live"&&!availability.ai}>IA · 70 × 35 (~3 km){mode==="live"&&!availability.ai?" (no disponible)":""}</option></select></label>
    <div className={`fire-provenance ${mode==="demo"?"simulated":"real"}`} role="status">{mode==="demo"?"Demostración: catálogo de ejemplo y mapa meteorológico simulado.":`Modo real: taxonomía/ocurrencias GBIF y exposición asociada a ${resolution.toUpperCase()} ${resolution==="gfs"?"17 × 13":"70 × 35"}.`}</div>
    {error&&<p role="alert">{error}</p>}{loadedMode!==mode&&!error&&<p role="status">Cargando especies, ocurrencias y pronóstico…</p>}
    {species&&loadedMode===mode&&<>
      <div className="biodiversity-filters"><label>Buscar especies<input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Nombre común o científico" /></label><label>Conservación<select value={category} onChange={e=>setCategory(e.target.value)}><option value="all">Todas las categorías</option>{[...new Set(species.map(s=>s.conservationCategory).filter((v):v is string=>Boolean(v)))].sort().map(v=><option key={v}>{v}</option>)}</select></label></div>
      <div className="biodiversity-layout"><nav aria-label="Catálogo de especies" className="species-list">{filtered.map(s=><button key={s.id} className={selected?.id===s.id?"selected":""} onClick={()=>{setSelectedId(s.id);setSelectedCell(null);}}><Leaf size={18}/><span>{s.commonName}<small><i>{s.scientificName}</i></small></span><b>{s.conservationCategory??"—"}</b></button>)}</nav>
      {selected&&<article className="species-card species-detail"><div className="species-heading"><Leaf size={36}/><div><span>{selected.taxonomicGroup}</span><h2>{selected.commonName}</h2><i>{selected.scientificName}</i></div></div><p>{selected.description}</p>
        <dl><dt>Conservación global</dt><dd>{selected.conservationCategory??"Sin categoría verificada"} · {selected.conservationScope??"alcance pendiente"}{selected.conservationSource&&<><br/><a href={selected.conservationSource} target="_blank" rel="noreferrer">Fuente y evaluación</a></>}</dd>{selected.nationalConservationCategory&&<><dt>Conservación nacional</dt><dd>{selected.nationalConservationCategory}{selected.nationalConservationSource&&<> · <a href={selected.nationalConservationSource} target="_blank" rel="noreferrer">fuente peruana</a></>}</dd></>}<dt>Hábitat</dt><dd>{selected.habitat??"No documentado en las fuentes seleccionadas."}</dd><dt>Amenazas</dt><dd>{selected.threats??"No afirmadas."}</dd><dt>Relación con fuego</dt><dd>{selected.fireRelationship??"No se ha establecido relación específica."}</dd><dt>Ocurrencias GBIF consultadas</dt><dd>{mode==="live"?occurrences?.metadata.rawCounts[selected.id]??0:"No consultadas en demostración"} resultados; {mode==="live"?occurrences?.occurrences.filter(o=>o.speciesId===selected.id).length??0:0} con incertidumbre apta para asignar celdas y licencia publicable. Los registros no representan abundancia, presencia actual ni distribución completa.</dd><dt>Historial meteorológico</dt><dd>No disponible.</dd><dt>Sensibilidad meteorológica</dt><dd>No se encontraron umbrales fisiológicos específicos validados; se muestran indicadores atmosféricos continuos.</dd></dl>
        <h3>Fuentes</h3>{selected.references.map(r=><p key={r.url}><a href={r.url} target="_blank" rel="noreferrer">{r.title}</a></p>)}<Link className="button" to={`/fire-weather?species=${encodeURIComponent(selected.id)}`}>Ver condiciones meteorológicas de esta especie</Link>
      </article>}</div>
      {loadedMode===mode&&forecast&&fire&&<section className="biodiversity-exposure"><div><h2>Ocurrencias y meteorología</h2><p>Violeta: celda con asociación espacial inequívoca. La incertidumbre debe caber dentro de la celda completa. Resolución {resolution.toUpperCase()}: {resolution==="gfs"?"17 × 13, ~27 km":"70 × 35, ~3 km"}; las grillas se mantienen separadas y no se interpola GFS a WRF. La escala F de {comparisonFire?"GFS y F15":"esta resolución"} se calcula sobre toda la ventana horaria: {displayRange[0].toFixed(2)}–{displayRange[1].toFixed(2)}; no es un umbral de peligro.</p>{mode==="live"&&resolution==="ai"&&<p role="status">Modelo {forecast.metadata.modelVersion}, estado {forecast.metadata.modelStatus}; exposición WRF enlazada a GFS {fire.metadata.inputForecastId}.</p>}</div><FireWeatherMap grid={forecast.grid} values={values} indicator="sharplesF" range={displayRange} opacity={0.65} selected={selectedCell} onSelect={setSelectedCell} terrain={null} showSlope={false} showWind={false} highlightCells={mode==="live"?highlighted:[]} presenceName={selected.commonName}/>
        <label>Validez UTC <output>{fire.metadata.validTimes[time]}</output><input aria-label="Hora de pronóstico para biodiversidad" type="range" min={0} max={fire.metadata.validTimes.length-1} value={time} onChange={e=>setTime(Number(e.target.value))}/></label>
        {mode==="live"&&<p role="status">{forecastWindowSummary(forecast.metadata.validTimes,forecast.metadata.downloadedAt)}</p>}
        {mode==="live"&&<p role="status">{exposure?.metadata.status==="available"?`Exposición enlazada a ${resolution==="ai"?`IA ${exposure.metadata.sourceForecastIds.ai}`:`GFS ${exposure.metadata.sourceForecastIds.gfs}`}; sectores priorizados por F y VPD continuos.`:exposure?.metadata.reason??"Exposición no disponible."} {highlighted.length} celdas con incertidumbre compatible para esta especie.</p>}
        {selectedCell!==null&&<p>Celda {forecast.grid.cells[selectedCell]?.id}: indicadores por hora UTC disponibles en el módulo meteorológico.</p>}
        {exposure?.sectors.filter(x=>x.speciesId===selected?.id&&x.resolution===resolution&&x.forecastId===forecast.metadata.forecastId).length? <ol>{exposure.sectors.filter(x=>x.speciesId===selected?.id&&x.resolution===resolution&&x.forecastId===forecast.metadata.forecastId).map((x,i)=><li key={`${x.speciesId}-${x.resolution}-${x.cellIndex}-${i}`}>Celda {String(x.cellIndex)} · {resolution.toUpperCase()} · F {String(x.maxSharplesF??"—")} · VPD {String(x.maxVpdKpa??"—")} kPa · {String(x.maxSharplesFAt??"")}</li>)}</ol>:<p>Sin sectores que cumplan las condiciones de exposición espacial conservadora para esta resolución y ejecución. Los registros con incertidumbre ausente o superior al tamaño de celda no se asignan.</p>}
      </section>}
      <p className="notice">La categoría de conservación se muestra separada de la priorización meteorológica experimental. No es una alerta oficial ni predice afectación, mortalidad, extinción o presencia/ausencia de la especie.</p>
    </>}
  </div>;
}
