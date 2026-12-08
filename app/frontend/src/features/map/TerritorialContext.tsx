import { useEffect, useState } from "react";
import L from "leaflet";
import { GeoJSON, TileLayer, useMap } from "react-leaflet";
import type { FeatureCollection, MultiPolygon, Polygon } from "geojson";
import { loadTerritoryLayers } from "../../services/territory";
import type { SernanpCollection, TerritoryLayers } from "../../services/territory";

export type MapViewMode = "coverage" | "territory" | "presence";
export type BasemapId = "osm" | "topographic" | "satellite" | "neutral";

const basemaps: Record<Exclude<BasemapId, "neutral">, { url: string; attribution: string; maxZoom: number; maxNativeZoom?: number }> = {
  osm: {
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>',
    maxZoom: 19,
  },
  topographic: {
    url: "https://tile.opentopomap.org/{z}/{x}/{y}.png",
    attribution: 'Map data: &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>, SRTM | Map style: &copy; <a href="https://opentopomap.org/about">OpenTopoMap (CC-BY-SA)</a>',
    maxZoom: 17,
  },
  satellite: {
    url: "",
    attribution: '&copy; <a href="https://www.earthdata.nasa.gov/data/instruments/gibs">NASA EOSDIS GIBS · MODIS Terra</a>',
    maxZoom: 18,
    maxNativeZoom: 9,
  },
};

let nasaDateRequest: Promise<string> | null = null;
function latestSatelliteDate(): Promise<string> {
  nasaDateRequest ??= fetch("https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/1.0.0/WMTSCapabilities.xml")
    .then(async (response) => {
      if (!response.ok) throw new Error(`NASA GIBS HTTP ${response.status}`);
      return new DOMParser().parseFromString(await response.text(), "application/xml");
    })
    .then((xml) => {
      const layer = [...xml.getElementsByTagNameNS("*", "Layer")].find((candidate) =>
        candidate.getElementsByTagNameNS("*", "Identifier")[0]?.textContent === "MODIS_Terra_CorrectedReflectance_TrueColor",
      );
      const date = layer?.getElementsByTagNameNS("*", "Default")[0]?.textContent;
      if (!date || !/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error("NASA GIBS no publicó una fecha disponible.");
      return date;
    })
    .catch((error: unknown) => {
      nasaDateRequest = null;
      throw error;
    });
  return nasaDateRequest;
}

export function useTerritory(): { data: TerritoryLayers | null; loading: boolean; retry: () => void } {
  const [data, setData] = useState<TerritoryLayers | null>(null);
  const [loading, setLoading] = useState(true);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    loadTerritoryLayers().then((result) => {
      if (active) setData(result);
    }).catch((error: unknown) => {
      if (active) setData({ protectedArea: null, bufferZone: null, loadedAt: new Date().toISOString(), errors: [error instanceof Error ? error.message : "El servicio SERNANP no respondió."] });
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [attempt]);
  return { data, loading, retry: () => { setData(null); setLoading(true); setAttempt((value) => value + 1); } };
}

export function MapBaseLayer({ base, onError }: { base: BasemapId; onError: () => void }) {
  const [satelliteDate, setSatelliteDate] = useState<string | null>(null);
  useEffect(() => {
    if (base !== "satellite") return;
    let active = true;
    latestSatelliteDate().then((date) => { if (active) setSatelliteDate(date); }).catch(() => { if (active) { setSatelliteDate(null); onError(); } });
    return () => { active = false; };
  }, [base, onError]);
  const source = base === "neutral" ? null : basemaps[base];
  if (!source) return null;
  const url = base === "satellite"
    ? satelliteDate
      ? `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/MODIS_Terra_CorrectedReflectance_TrueColor/default/${satelliteDate}/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpeg`
      : ""
    : source.url;
  if (!url) return null;
  return <TileLayer key={`${base}-${satelliteDate ?? ""}`} url={url} attribution={base === "satellite" && satelliteDate ? `${source.attribution} · ${satelliteDate}` : source.attribution} maxZoom={source.maxZoom} maxNativeZoom={source.maxNativeZoom} eventHandlers={{ tileerror: onError }} />;
}

export function TerritoryBoundaryLayers({
  data,
  showProtectedArea,
  showBufferZone,
}: {
  data: TerritoryLayers | null;
  showProtectedArea: boolean;
  showBufferZone: boolean;
}) {
  return <>
    {showProtectedArea && data?.protectedArea && <GeoJSON key="sernanp-huascaran" data={data.protectedArea as FeatureCollection<Polygon | MultiPolygon>} style={{ color: "#164f3a", weight: 2.6, opacity: 0.98, fillColor: "#4e8060", fillOpacity: 0.025 }} interactive={false} />}
    {showBufferZone && data?.bufferZone && <GeoJSON key="sernanp-huascaran-buffer" data={data.bufferZone as FeatureCollection<Polygon | MultiPolygon>} style={{ color: "#a85b39", weight: 1.9, opacity: 0.95, dashArray: "7 5", fillColor: "#cf8e5b", fillOpacity: 0.018 }} interactive={false} />}
  </>;
}

export function TerritoryAttribution({ visible }: { visible: boolean }) {
  const map = useMap();
  useEffect(() => {
    if (!visible) return;
    const attribution = '<a href="https://geo.sernanp.gob.pe/visorsernanp/">SERNANP · PN Huascarán y zona de amortiguamiento</a>';
    map.attributionControl.addAttribution(attribution);
    return () => { map.attributionControl.removeAttribution(attribution); };
  }, [map, visible]);
  return null;
}

export function MapLayerControl({
  view,
  setView,
  base,
  setBase,
  data,
  loading,
  showProtectedArea,
  setShowProtectedArea,
  showBufferZone,
  setShowBufferZone,
  fadeOutside,
  setFadeOutside,
  presenceCount,
  presenceName,
  speciesOptions = [],
  selectedSpeciesId,
  onSelectedSpecies,
  retryTerritory,
}: {
  view: MapViewMode;
  setView: (value: MapViewMode) => void;
  base: BasemapId;
  setBase: (value: BasemapId) => void;
  data: TerritoryLayers | null;
  loading: boolean;
  showProtectedArea: boolean;
  setShowProtectedArea: (value: boolean) => void;
  showBufferZone: boolean;
  setShowBufferZone: (value: boolean) => void;
  fadeOutside: boolean;
  setFadeOutside: (value: boolean) => void;
  presenceCount: number;
  presenceName?: string;
  speciesOptions?: { id: string; commonName: string }[];
  selectedSpeciesId?: string;
  onSelectedSpecies?: (id: string) => void;
  retryTerritory: () => void;
}) {
  const hasTerritory = Boolean(data?.protectedArea || data?.bufferZone);
  return <details className="map-layer-control">
    <summary aria-label="Capas y territorio">Capas</summary>
    <div className="map-layer-panel">
      <label>Vista
        <select aria-label="Vista cartográfica" value={view} onChange={(event) => setView(event.target.value as MapViewMode)}>
          <option value="coverage">Cobertura meteorológica</option>
          <option value="territory" disabled={!hasTerritory}>Territorio de conservación</option>
          <option value="presence" disabled={!presenceCount}>Presencias documentadas{presenceCount ? ` · ${presenceCount}` : ""}</option>
        </select>
      </label>
      <label>Mapa base
        <select aria-label="Mapa base" value={base} onChange={(event) => setBase(event.target.value as BasemapId)}>
          <option value="osm">Calles y localidades · OSM</option>
          <option value="topographic">Topográfico · OpenTopoMap</option>
          <option value="satellite">Satélite · NASA MODIS</option>
          <option value="neutral">Fondo neutro · sin teselas</option>
        </select>
      </label>
      {onSelectedSpecies && <label>Especie para las presencias
        <select aria-label="Especie para vista cartográfica" value={selectedSpeciesId ?? ""} disabled={!speciesOptions.length} onChange={(event) => onSelectedSpecies(event.target.value)}>
          {!speciesOptions.length && <option value="">Sin registros disponibles</option>}
          {speciesOptions.map((species) => <option key={species.id} value={species.id}>{species.commonName}</option>)}
        </select>
      </label>}
      <fieldset>
        <legend>Límites territoriales</legend>
        <label className="map-layer-check"><input type="checkbox" checked={showProtectedArea} disabled={!data?.protectedArea} onChange={(event) => setShowProtectedArea(event.target.checked)} /> Parque Nacional Huascarán</label>
        <label className="map-layer-check"><input type="checkbox" checked={showBufferZone} disabled={!data?.bufferZone} onChange={(event) => setShowBufferZone(event.target.checked)} /> Zona de amortiguamiento</label>
        {view === "territory" && <label className="map-layer-check"><input type="checkbox" checked={fadeOutside} onChange={(event) => setFadeOutside(event.target.checked)} /> Atenuar el exterior</label>}
      </fieldset>
      {loading && <p role="status" className="map-layer-note">Consultando límites oficiales…</p>}
      {data?.errors.map((error) => <p key={error} role="status" className="map-layer-note">Capa territorial parcial: {error}</p>)}
      {data && !loading && <p className="map-layer-note">Consulta SERNANP: {new Intl.DateTimeFormat("es-PE", { dateStyle: "medium", timeStyle: "short", timeZone: "America/Lima" }).format(new Date(data.loadedAt))} · EPSG:4326</p>}
      {Boolean(data?.errors.length) && <button type="button" className="map-layer-retry" onClick={retryTerritory}>Reintentar límites oficiales</button>}
      {view === "territory" && <p className="map-layer-note">{presenceName ? `Registros de ${presenceName} fuera del área se muestran en la vista de presencias.` : "Los valores siguen perteneciendo a cada celda original; una celda parcial se recorta solo en el dibujo."}</p>}
      {view === "presence" && <p className="map-layer-note">Celdas asociadas a {presenceName ?? "especies"}; se incluyen también las que están fuera del área protegida. No se muestran coordenadas de ocurrencias.</p>}
    </div>
  </details>;
}

export function boundsOfTerritory(data: TerritoryLayers | null, includeProtected = true, includeBuffer = true): L.LatLngBounds | null {
  const collections = [includeProtected ? data?.protectedArea ?? null : null, includeBuffer ? data?.bufferZone ?? null : null];
  const points: [number, number][] = [];
  for (const collection of collections) for (const feature of collection?.features ?? []) {
    const geometry = feature.geometry;
    const polygons = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
    for (const polygon of polygons) for (const ring of polygon) for (const [lon, lat] of ring) points.push([lat, lon]);
  }
  if (!points.length) return null;
  return L.latLngBounds(points).pad(0.1);
}

export function protectedLayersAsCollections(data: TerritoryLayers | null, includeProtected: boolean, includeBuffer: boolean): SernanpCollection[] {
  return [includeProtected ? data?.protectedArea : null, includeBuffer ? data?.bufferZone : null].filter((item): item is SernanpCollection => Boolean(item));
}
