import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import { GeoJSON, MapContainer, Marker, useMap } from "react-leaflet";
import type { Position } from "geojson";
import type { FireWeatherCellValue, FireWeatherIndicator, Species, TerrainSlopeGrid, WeatherForecast, WeatherVariable } from "../../types";
import { cellValue } from "../../utils/weather";
import { colorFor } from "../weather/palette";
import { pointInRing } from "../weather/schema";
import { cellIntersectsTerritory, cellIsFullyInsideTerritory, getPolygonGroups, pointInTerritory, type TerritoryLayers } from "../../services/territory";
import { boundsOfTerritory, MapBaseLayer, MapLayerControl, TerritoryAttribution, TerritoryBoundaryLayers, useTerritory, type BasemapId, type MapViewMode } from "./TerritorialContext";

type Props = {
  forecast: WeatherForecast | null;
  variable: WeatherVariable;
  time: number;
  opacity: number;
  visible: boolean;
  onSelect: (index: number | null) => void;
  selected: number | null;
  presenceCells?: number[];
  presenceName?: string;
  speciesOptions?: Species[];
  selectedSpeciesId?: string;
  onSelectedSpecies?: (id: string) => void;
  activity?: "weather" | "fire" | "biodiversity";
  fireValues?: FireWeatherCellValue[];
  fireIndicator?: FireWeatherIndicator;
  fireRange?: [number, number];
  terrain?: TerrainSlopeGrid | null;
  showSlope?: boolean;
  showWind?: boolean;
};
export const initialBounds: L.LatLngBoundsExpression = [[-10.2, -78.2], [-8.1, -76.9]];
export const basemaps = {
  osm: { url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png", attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>', maxZoom: 18 },
};

function boundsFor(forecast: WeatherForecast | null): L.LatLngBounds {
  if (!forecast) return L.latLngBounds([-10.2, -78.2], [-8.1, -76.9]);
  const points = forecast.grid.cells.flatMap((cell) => cell.boundary.map(([lon, lat]) => [lat, lon] as [number, number]));
  return points.length ? L.latLngBounds(points).pad(0.08) : L.latLngBounds([-10.2, -78.2], [-8.1, -76.9]);
}
function presenceBounds(forecast: WeatherForecast | null, indices: number[]) {
  const points = indices.flatMap((index) => forecast?.grid.cells[index]?.boundary.map(([lon, lat]) => [lat, lon] as [number, number]) ?? []);
  return points.length ? L.latLngBounds(points).pad(0.18) : null;
}
function viewBounds(view: MapViewMode, forecast: WeatherForecast | null, territory: TerritoryLayers | null, presenceCells: number[]) {
  if (view === "territory") return boundsOfTerritory(territory) ?? boundsFor(forecast);
  if (view === "presence") return presenceBounds(forecast, presenceCells) ?? boundsFor(forecast);
  return boundsFor(forecast);
}

function MapGrid({
  props,
  view,
  territoryRings,
  allowedCells,
  presenceCells,
  fadeOutside,
}: {
  props: Props;
  view: MapViewMode;
  territoryRings: Position[][][];
  allowedCells: Set<number>;
  presenceCells: number[];
  fadeOutside: boolean;
}) {
  const map = useMap();
  const latest = useRef({ props, view, territoryRings, allowedCells, presenceCells, fadeOutside });
  const redraw = useRef<() => void>(() => {});
  useEffect(() => {
    const canvas = L.DomUtil.create("canvas", "weather-canvas");
    canvas.style.pointerEvents = "none";
    map.getPanes().overlayPane.append(canvas);
    const draw = () => {
      const p = latest.current;
      const size = map.getSize();
      const ratio = window.devicePixelRatio || 1;
      canvas.width = size.x * ratio;
      canvas.height = size.y * ratio;
      canvas.style.width = `${size.x}px`;
      canvas.style.height = `${size.y}px`;
      L.DomUtil.setPosition(canvas, map.containerPointToLayerPoint([0, 0]));
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.scale(ratio, ratio);
      ctx.clearRect(0, 0, size.x, size.y);
      const { forecast } = p.props;
      if (!p.props.visible || !forecast) return;
      const drawCells = (alpha: number) => {
        forecast.grid.cells.forEach((cell, index) => {
          const points = cell.boundary.map(([lon, lat]) => map.latLngToContainerPoint([lat, lon]));
          if (points.every((q) => q.x < 0) || points.every((q) => q.x > size.x) || points.every((q) => q.y < 0) || points.every((q) => q.y > size.y)) return;
          const weatherValue = cellValue(forecast, p.props.time, index, p.props.variable);
          const fireValue = p.props.fireValues?.[index]?.[p.props.fireIndicator ?? "sharplesF"] ?? null;
          const val = p.props.activity === "fire" ? fireValue : weatherValue;
          if (p.props.activity === "biodiversity" && !p.presenceCells.includes(index) && index !== p.props.selected) return;
          ctx.beginPath();
          points.forEach((q, i) => i === 0 ? ctx.moveTo(q.x, q.y) : ctx.lineTo(q.x, q.y));
          ctx.closePath();
          ctx.globalAlpha = alpha;
          ctx.fillStyle = p.props.activity === "fire"
            ? fireColor(val, p.props.fireRange ?? [0, 1])
            : p.props.activity === "biodiversity" ? "#8a5ca4" : colorFor(val, p.props.variable);
          ctx.fill();
          const highlighted = p.presenceCells.includes(index);
          const selected = index === p.props.selected;
          ctx.strokeStyle = selected ? "#102d25" : highlighted ? "#783b92" : "rgba(255,255,255,.2)";
          ctx.lineWidth = selected ? 2.8 : highlighted ? 2 : 0.35;
          ctx.stroke();
          if (val === null && p.props.activity !== "biodiversity") {
            ctx.save();
            ctx.clip();
            ctx.strokeStyle = "#394747";
            ctx.lineWidth = 1;
            const xs = points.map((q) => q.x), ys = points.map((q) => q.y);
            const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
            for (let x = x0 - (y1 - y0); x < x1; x += 8) { ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x + y1 - y0, y1); ctx.stroke(); }
            ctx.restore();
          }
        });
      };
      if (p.view === "territory") {
        if (p.territoryRings.length) {
          if (p.fadeOutside) drawCells(p.props.opacity * 0.17);
          const mask = new Path2D();
          for (const polygon of p.territoryRings) for (const ring of polygon) {
            ring.forEach(([lon, lat], i) => {
              const point = map.latLngToContainerPoint([lat, lon]);
              if (i === 0) mask.moveTo(point.x, point.y); else mask.lineTo(point.x, point.y);
            });
            mask.closePath();
          }
          ctx.save();
          ctx.clip(mask, "evenodd");
          drawCells(p.props.opacity);
          ctx.restore();
        }
      } else {
        drawCells(p.props.opacity);
      }
      ctx.globalAlpha = 1;
    };
    redraw.current = draw;
    const click = (event: L.LeafletMouseEvent) => {
      const p = latest.current;
      if (!p.props.visible || !p.props.forecast) return;
      if (p.view === "territory" && !p.territoryRings.length) return;
      const position: [number, number] = [event.latlng.lng, event.latlng.lat];
      const index = p.props.forecast.grid.cells.findIndex((cell) => pointInRing(position, cell.boundary));
      const insideTerritory = pointInTerritory(position, p.territoryRings);
      if (index < 0 || (p.view === "territory" && (!p.allowedCells.has(index) || !insideTerritory))) return;
      p.props.onSelect(index);
    };
    map.on("move zoom resize", draw);
    map.on("click", click);
    draw();
    const observer = new ResizeObserver(() => map.invalidateSize());
    observer.observe(map.getContainer());
    return () => { map.off("move zoom resize", draw); map.off("click", click); observer.disconnect(); canvas.remove(); };
  }, [map]);
  useEffect(() => { latest.current = { props, view, territoryRings, allowedCells, presenceCells, fadeOutside }; redraw.current(); }, [props, view, territoryRings, allowedCells, presenceCells, fadeOutside]);
  return null;
}

function fireColor(value: number | null, range: [number, number]) {
  if (value === null || !Number.isFinite(value)) return "#8b9393";
  const ratio = range[1] <= range[0] ? 0.5 : Math.max(0, Math.min(1, (value - range[0]) / (range[1] - range[0])));
  const stops = [[38,103,117],[191,188,112],[194,96,64]];
  const segment = ratio < 0.5 ? 0 : 1;
  const t = ratio < 0.5 ? ratio * 2 : (ratio - 0.5) * 2;
  return `rgb(${stops[segment]!.map((channel, index) => Math.round(channel + (stops[segment + 1]![index]! - channel) * t)).join(",")})`;
}

function FitMap({
  forecast,
  view,
  territory,
  territoryLoading,
  presenceCells,
}: {
  forecast: WeatherForecast | null;
  view: MapViewMode;
  territory: TerritoryLayers | null;
  territoryLoading: boolean;
  presenceCells: number[];
}) {
  const map = useMap();
  const initialized = useRef(false);
  const lastView = useRef<MapViewMode>(view);
  useEffect(() => {
    if (!forecast) return;
    if (!initialized.current) {
      if (view === "territory" && territoryLoading) return;
      map.fitBounds(viewBounds(view, forecast, territory, presenceCells), { animate: false });
      initialized.current = true;
      lastView.current = view;
      return;
    }
    if (lastView.current !== view) {
      map.fitBounds(viewBounds(view, forecast, territory, presenceCells), { animate: false });
      lastView.current = view;
    }
  }, [forecast, map, presenceCells, territory, territoryLoading, view]);
  return null;
}
function Reset({ forecast, view, territory, presenceCells }: { forecast: WeatherForecast | null; view: MapViewMode; territory: TerritoryLayers | null; presenceCells: number[] }) {
  const map = useMap();
  return <button className="map-reset" onClick={(event) => { event.stopPropagation(); map.fitBounds(viewBounds(view, forecast, territory, presenceCells)); }}>Restaurar encuadre</button>;
}

export function WeatherMap(props: Props) {
  const [view, setView] = useState<MapViewMode>("territory");
  const [base, setBase] = useState<BasemapId>("osm");
  const [showProtectedArea, setShowProtectedArea] = useState(true);
  const [showBufferZone, setShowBufferZone] = useState(true);
  const [fadeOutside, setFadeOutside] = useState(false);
  const [tilesFailed, setTilesFailed] = useState(false);
  const [tileFailureBase, setTileFailureBase] = useState<BasemapId>("osm");
  const { data: territory, loading: territoryLoading, retry: retryTerritory } = useTerritory();
  const protectedArea = showProtectedArea ? territory?.protectedArea ?? null : null;
  const bufferZone = showBufferZone ? territory?.bufferZone ?? null : null;
  const territoryGroups = useMemo(() => getPolygonGroups([protectedArea, bufferZone]), [protectedArea, bufferZone]);
  const allowedCells = useMemo(() => new Set((props.forecast?.grid.cells ?? []).flatMap((cell, index) => cellIntersectsTerritory(cell, territoryGroups) ? [index] : [])), [props.forecast?.grid.cells, territoryGroups]);
  const fullyContainedCount = useMemo(() => (props.forecast?.grid.cells ?? []).filter((cell) => cellIsFullyInsideTerritory(cell, territoryGroups)).length, [props.forecast?.grid.cells, territoryGroups]);
  const presenceCells = props.presenceCells ?? [];
  const caption = props.forecast
    ? props.activity === "fire"
      ? `Indicadores científicos · ${props.forecast.metadata.resolution === "ai" ? `F15 ${props.forecast.metadata.modelStatus === "provisional" ? "provisional" : "validada"}` : "GFS"}`
      : props.activity === "biodiversity"
        ? `Celdas con presencia documentada · ${props.forecast.metadata.resolution.toUpperCase()}`
        : props.forecast.metadata.resolution === "ai"
      ? `WRF ${props.forecast.metadata.dimensions.rows} × ${props.forecast.metadata.dimensions.columns} · F15 ${props.forecast.metadata.modelStatus === "provisional" ? "provisional" : "validada"}`
      : `GFS ${props.forecast.metadata.dimensions.rows} × ${props.forecast.metadata.dimensions.columns} · grilla meteorológica`
    : "Perú · geometría ilustrativa";
  const effectiveView: MapViewMode = view === "territory" && !territoryLoading && !territoryGroups.length ? "coverage" : view;
  const territoriesVisible = Boolean(protectedArea || bufferZone);
  return <div className="map-shell">
    <MapContainer bounds={boundsFor(props.forecast)} zoomSnap={0.25} minZoom={5} maxZoom={18} zoomAnimation={false} className="weather-map" aria-label="Mapa meteorológico de la Cordillera Blanca">
      <MapBaseLayer base={base} onError={() => { setTileFailureBase(base); setTilesFailed(true); }} />
          {props.showSlope && props.terrain && props.forecast?.metadata.resolution === "ai" && <GeoJSON key="official-dem-slope-context" data={props.terrain.grid as import("geojson").FeatureCollection} filter={(feature) => !territoryGroups.length || pointInTerritory(feature?.properties?.center as [number, number], territoryGroups)} style={(feature) => { const value = Number(feature?.properties?.slopeDegrees ?? 0); const tint = value > 30 ? "#604c34" : value > 12 ? "#8b7854" : "#a79b6f"; return { color: tint, weight: 0, opacity: 0, fillColor: tint, fillOpacity: Math.min(0.26, value / 90 * 0.26) }; }} interactive={false} />}
          <MapGrid props={{ ...props, visible: props.visible || props.activity === "biodiversity" }} view={effectiveView} territoryRings={territoryGroups} allowedCells={allowedCells} presenceCells={presenceCells} fadeOutside={fadeOutside} />
      <TerritoryBoundaryLayers data={territory} showProtectedArea={showProtectedArea} showBufferZone={showBufferZone} />
      <TerritoryAttribution visible={territoriesVisible} />
          {props.showWind && props.forecast && props.forecast.grid.cells.map((cell, index) => {
            if (effectiveView === "territory" && territoryGroups.length && !pointInTerritory(cell.center, territoryGroups)) return null;
            const row = props.forecast!.values[props.time]?.[index];
            if (row?.[2] === null || row?.[2] === undefined || row[3] === null || row[3] === undefined) return null;
            const from = ((Math.atan2(-row[2], -row[3]) * 180) / Math.PI + 360) % 360;
            const icon = L.divIcon({ className: "wind-arrow-icon", html: `<span style="transform:rotate(${from + 180}deg)">↑</span>`, iconSize: [20, 20], iconAnchor: [10, 10] });
            return <Marker key={`wind-${cell.id}`} position={[cell.center[1], cell.center[0]]} icon={icon} interactive={false} />;
          })}
      <FitMap forecast={props.forecast} view={effectiveView} territory={territory} territoryLoading={territoryLoading} presenceCells={presenceCells} />
      <Reset forecast={props.forecast} view={effectiveView} territory={territory} presenceCells={presenceCells} />
    </MapContainer>
    <div className="map-caption">PARQUE NACIONAL HUASCARÁN <span>{caption}</span></div>
    <MapLayerControl view={view} setView={setView} base={base} setBase={(next) => { setBase(next); setTilesFailed(false); }} data={territory} loading={territoryLoading} showProtectedArea={showProtectedArea} setShowProtectedArea={(checked) => { setShowProtectedArea(checked); if (!checked && !showBufferZone) setShowBufferZone(true); }} showBufferZone={showBufferZone} setShowBufferZone={(checked) => { setShowBufferZone(checked); if (!checked && !showProtectedArea) setShowProtectedArea(true); }} fadeOutside={fadeOutside} setFadeOutside={setFadeOutside} presenceCount={presenceCells.length} presenceName={props.presenceName} speciesOptions={props.speciesOptions} selectedSpeciesId={props.selectedSpeciesId} onSelectedSpecies={props.onSelectedSpecies} retryTerritory={retryTerritory} />
    {view === "territory" && territoryGroups.length > 0 && <div className="map-territory-note">{allowedCells.size - fullyContainedCount} celdas intersectan parcialmente; el color solo se recorta, el dato conserva la celda original.</div>}
    {tilesFailed && <div role="status" className="tile-warning">No se pudieron cargar las teselas de {tileFailureBase === "osm" ? "OpenStreetMap" : tileFailureBase === "topographic" ? "OpenTopoMap" : "NASA GIBS"}. La grilla sigue disponible. <button onClick={() => { setBase("neutral"); setTilesFailed(false); }}>Usar fondo neutro</button></div>}
    {territory?.errors.length ? <p className="geo-warning" role="status">Algunos límites oficiales no están disponibles. La cobertura meteorológica completa sigue disponible.</p> : null}
  </div>;
}
