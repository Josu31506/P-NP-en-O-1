import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import { GeoJSON, MapContainer, Marker, useMap } from "react-leaflet";
import type { Position } from "geojson";
import type { FireWeatherCellValue, FireWeatherIndicator, TerrainSlopeGrid, WeatherGrid } from "../../types";
import "leaflet/dist/leaflet.css";
import { cellIntersectsTerritory, cellIsFullyInsideTerritory, getPolygonGroups, type TerritoryLayers } from "../../services/territory";
import { boundsOfTerritory, MapBaseLayer, MapLayerControl, TerritoryAttribution, TerritoryBoundaryLayers, useTerritory, type BasemapId, type MapViewMode } from "../map/TerritorialContext";
import { pointInRing } from "../weather/schema";

const fireValue = (value: FireWeatherCellValue, indicator: FireWeatherIndicator) => value[indicator];
const colorRamp = (value: number, min: number, max: number) => {
  const ratio = max <= min ? 0.5 : Math.max(0, Math.min(1, (value - min) / (max - min)));
  const stops = [[38, 103, 117], [191, 188, 112], [194, 96, 64]];
  const segment = ratio < 0.5 ? 0 : 1;
  const local = ratio < 0.5 ? ratio * 2 : (ratio - 0.5) * 2;
  const rgb = stops[segment]!.map((channel, index) => Math.round(channel + (stops[segment + 1]![index]! - channel) * local));
  return `rgb(${rgb.join(",")})`;
};
function gridBounds(grid: WeatherGrid) {
  const points = grid.cells.flatMap((cell) => cell.boundary.map(([lon, lat]) => [lat, lon] as [number, number]));
  return points.length ? L.latLngBounds(points).pad(0.08) : L.latLngBounds([-10.2, -78.8], [-8.3, -77.0]);
}
function focusBounds(view: MapViewMode, grid: WeatherGrid, territory: TerritoryLayers | null, highlights: number[]) {
  if (view === "territory") return boundsOfTerritory(territory) ?? gridBounds(grid);
  if (view === "presence" && highlights.length) {
    const points = highlights.flatMap((index) => grid.cells[index]?.boundary.map(([lon, lat]) => [lat, lon] as [number, number]) ?? []);
    if (points.length) return L.latLngBounds(points).pad(0.18);
  }
  return gridBounds(grid);
}

function FireGridCanvas({
  grid, values, indicator, opacity, selected, onSelect, highlightCells, view, territoryRings, allowedCells, fadeOutside,
  range,
}: {
  grid: WeatherGrid;
  values: FireWeatherCellValue[];
  indicator: FireWeatherIndicator;
  opacity: number;
  selected: number | null;
  onSelect: (index: number) => void;
  highlightCells: number[];
  view: MapViewMode;
  territoryRings: Position[][][];
  allowedCells: Set<number>;
  fadeOutside: boolean;
  range: [number, number];
}) {
  const map = useMap();
  const latest = useRef({ grid, values, indicator, opacity, selected, onSelect, highlightCells, view, territoryRings, allowedCells, fadeOutside, range });
  const redraw = useRef<() => void>(() => {});
  useEffect(() => {
    const canvas = L.DomUtil.create("canvas", "fire-weather-canvas");
    canvas.style.pointerEvents = "none";
    map.getPanes().overlayPane.append(canvas);
    const draw = () => {
      const p = latest.current;
      const size = map.getSize();
      const ratio = window.devicePixelRatio || 1;
      canvas.width = size.x * ratio; canvas.height = size.y * ratio;
      canvas.style.width = `${size.x}px`; canvas.style.height = `${size.y}px`;
      L.DomUtil.setPosition(canvas, map.containerPointToLayerPoint([0, 0]));
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.scale(ratio, ratio); ctx.clearRect(0, 0, size.x, size.y);
      const paint = (alpha: number) => p.grid.cells.forEach((cell, index) => {
        const points = cell.boundary.map(([lon, lat]) => map.latLngToContainerPoint([lat, lon]));
        if (points.every((q) => q.x < 0) || points.every((q) => q.x > size.x) || points.every((q) => q.y < 0) || points.every((q) => q.y > size.y)) return;
        const value = p.values[index] ? fireValue(p.values[index]!, p.indicator) : null;
        ctx.beginPath(); points.forEach((q, i) => i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)); ctx.closePath();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = value === null ? "#a8aba2" : colorRamp(value, p.range[0], p.range[1]);
        ctx.fill();
        const active = p.selected === index, highlighted = p.highlightCells.includes(index);
        ctx.strokeStyle = active ? "#183b33" : highlighted ? "#783b92" : "rgba(255,255,255,.18)";
        ctx.lineWidth = active ? 2.6 : highlighted ? 2.1 : 0.3;
        ctx.stroke();
        if (value === null) {
          ctx.save(); ctx.clip(); ctx.strokeStyle = "#394747"; ctx.lineWidth = 1;
          const xs = points.map((q) => q.x), ys = points.map((q) => q.y);
          const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
          for (let x = x0 - (y1 - y0); x < x1; x += 8) { ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x + y1 - y0, y1); ctx.stroke(); }
          ctx.restore();
        }
      });
      if (p.view === "territory" && p.territoryRings.length) {
        if (p.fadeOutside) paint(p.opacity * 0.16);
        const mask = new Path2D();
        for (const polygon of p.territoryRings) for (const ring of polygon) ring.forEach(([lon, lat], i) => {
          const point = map.latLngToContainerPoint([lat, lon]);
          if (!i) mask.moveTo(point.x, point.y); else mask.lineTo(point.x, point.y);
          if (i === ring.length - 1) mask.closePath();
        });
        ctx.save(); ctx.clip(mask, "evenodd"); paint(p.opacity); ctx.restore();
      } else paint(p.opacity);
      ctx.globalAlpha = 1;
    };
    redraw.current = draw;
    const click = (event: L.LeafletMouseEvent) => {
      const p = latest.current;
      const index = p.grid.cells.findIndex((cell) => pointInRing([event.latlng.lng, event.latlng.lat], cell.boundary));
      if (index >= 0 && (p.view !== "territory" || p.allowedCells.has(index))) p.onSelect(index);
    };
    map.on("move zoom resize", draw); map.on("click", click); draw();
    const observer = new ResizeObserver(() => map.invalidateSize()); observer.observe(map.getContainer());
    return () => { map.off("move zoom resize", draw); map.off("click", click); observer.disconnect(); canvas.remove(); };
  }, [map]);
  useEffect(() => { latest.current = { grid, values, indicator, opacity, selected, onSelect, highlightCells, view, territoryRings, allowedCells, fadeOutside, range }; redraw.current(); }, [grid, values, indicator, opacity, selected, onSelect, highlightCells, view, territoryRings, allowedCells, fadeOutside, range]);
  return null;
}

function FitBounds({ grid, view, territory, loading, highlights }: { grid: WeatherGrid; view: MapViewMode; territory: TerritoryLayers | null; loading: boolean; highlights: number[] }) {
  const map = useMap(); const fitted = useRef(false); const previousView = useRef(view);
  useEffect(() => {
    if (!fitted.current) {
      if (view === "territory" && loading) return;
      map.fitBounds(focusBounds(view, grid, territory, highlights), { animate: false }); fitted.current = true; previousView.current = view; return;
    }
    if (view !== previousView.current) { map.fitBounds(focusBounds(view, grid, territory, highlights), { animate: false }); previousView.current = view; }
  }, [grid, highlights, loading, map, territory, view]);
  return null;
}

function ResetView({ grid, view, territory, highlights }: { grid: WeatherGrid; view: MapViewMode; territory: TerritoryLayers | null; highlights: number[] }) {
  const map = useMap();
  return <button type="button" className="map-reset" onClick={(event) => { event.stopPropagation(); map.fitBounds(focusBounds(view, grid, territory, highlights)); }}>Restaurar encuadre</button>;
}

export function FireWeatherMap({
  grid, values, indicator, range, opacity, selected, onSelect, terrain, showSlope, showWind, highlightCells = [], presenceName,
}: {
  grid: WeatherGrid;
  values: FireWeatherCellValue[];
  indicator: FireWeatherIndicator;
  range: [number, number];
  opacity: number;
  selected: number | null;
  onSelect: (index: number) => void;
  terrain: TerrainSlopeGrid | null;
  showSlope: boolean;
  showWind: boolean;
  highlightCells?: number[];
  presenceName?: string;
}) {
  const [view, setView] = useState<MapViewMode>("territory");
  const [base, setBase] = useState<BasemapId>("osm");
  const [showProtectedArea, setShowProtectedArea] = useState(true);
  const [showBufferZone, setShowBufferZone] = useState(true);
  const [fadeOutside, setFadeOutside] = useState(true);
  const [tilesFailed, setTilesFailed] = useState(false);
  const [failedBase, setFailedBase] = useState<BasemapId>("osm");
  const { data: territory, loading: territoryLoading, retry: retryTerritory } = useTerritory();
  const activeLayers = useMemo(() => [showProtectedArea ? territory?.protectedArea ?? null : null, showBufferZone ? territory?.bufferZone ?? null : null], [showBufferZone, showProtectedArea, territory]);
  const groups = useMemo(() => getPolygonGroups(activeLayers), [activeLayers]);
  const allowedCells = useMemo(() => new Set(grid.cells.flatMap((cell, index) => cellIntersectsTerritory(cell, groups) ? [index] : [])), [grid, groups]);
  const fullCount = useMemo(() => grid.cells.filter((cell) => cellIsFullyInsideTerritory(cell, groups)).length, [grid, groups]);
  const territoriesVisible = Boolean(showProtectedArea && territory?.protectedArea || showBufferZone && territory?.bufferZone);
  const readyTerritory = Boolean(territory?.protectedArea || territory?.bufferZone);
  const actualView = view === "territory" && !territoryLoading && !readyTerritory ? "coverage" : view;
  return <div className="fire-map-shell">
    <MapContainer bounds={gridBounds(grid)} className="fire-map" zoomSnap={0.25} minZoom={5} maxZoom={18}>
      <MapBaseLayer base={base} onError={() => { setFailedBase(base); setTilesFailed(true); }} />
      {showSlope && terrain && <GeoJSON key="slope-context" data={terrain.grid as import("geojson").FeatureCollection} style={(feature) => { const value = Number(feature?.properties?.slopeDegrees ?? 0); const tint = value > 30 ? "#604c34" : value > 12 ? "#8b7854" : "#a79b6f"; return { color: tint, weight: 0, opacity: 0, fillColor: tint, fillOpacity: Math.min(0.26, value / 90 * 0.26) }; }} interactive={false} />}
      <FireGridCanvas grid={grid} values={values} indicator={indicator} opacity={opacity} selected={selected} onSelect={onSelect} highlightCells={highlightCells} view={actualView} territoryRings={groups} allowedCells={allowedCells} fadeOutside={fadeOutside} range={range} />
      <TerritoryBoundaryLayers data={territory} showProtectedArea={showProtectedArea} showBufferZone={showBufferZone} />
      <TerritoryAttribution visible={territoriesVisible} />
      <FitBounds grid={grid} view={actualView} territory={territory} loading={territoryLoading} highlights={highlightCells} />
      <ResetView grid={grid} view={actualView} territory={territory} highlights={highlightCells} />
      {showWind && grid.cells.map((cell, index) => {
        const direction = values[index]?.windDirectionFromDeg;
        if (direction === null || direction === undefined) return null;
        const icon = L.divIcon({ className: "wind-arrow-icon", html: `<span style="transform:rotate(${direction + 180}deg)">↑</span>`, iconSize: [20, 20], iconAnchor: [10, 10] });
        const [lon, lat] = cell.center;
        return <Marker key={cell.id} position={[lat, lon]} icon={icon} interactive={false} />;
      })}
    </MapContainer>
    <MapLayerControl view={view} setView={setView} base={base} setBase={(next) => { setBase(next); setTilesFailed(false); }} data={territory} loading={territoryLoading} showProtectedArea={showProtectedArea} setShowProtectedArea={(checked) => { setShowProtectedArea(checked); if (!checked && !showBufferZone) setShowBufferZone(true); }} showBufferZone={showBufferZone} setShowBufferZone={(checked) => { setShowBufferZone(checked); if (!checked && !showProtectedArea) setShowProtectedArea(true); }} fadeOutside={fadeOutside} setFadeOutside={setFadeOutside} presenceCount={highlightCells.length} presenceName={presenceName} retryTerritory={retryTerritory} />
    {actualView === "territory" && groups.length > 0 && <div className="map-territory-note">{allowedCells.size - fullCount} celdas intersectan parcialmente; el indicador conserva la celda original.</div>}
    <div className="fire-map-note">Área protegida, zona de amortiguamiento y meteorología son capas distintas; los indicadores no son una alerta de incendio.</div>
    {tilesFailed && <div role="status" className="tile-warning">No se cargaron las teselas de {failedBase}. <button onClick={() => { setBase("neutral"); setTilesFailed(false); }}>Usar fondo neutro</button></div>}
  </div>;
}
