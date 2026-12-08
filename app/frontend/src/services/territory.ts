import type { FeatureCollection, MultiPolygon, Polygon, Position } from "geojson";

export type SernanpFeature = GeoJSON.Feature<Polygon | MultiPolygon, Record<string, unknown>>;
export type SernanpCollection = FeatureCollection<Polygon | MultiPolygon, Record<string, unknown>>;
export type TerritoryLayers = {
  protectedArea: SernanpCollection | null;
  bufferZone: SernanpCollection | null;
  loadedAt: string;
  errors: string[];
};

const root = "https://geoservicios.sernanp.gob.pe/arcgis/rest/services/sernanp_visor/servicio_descarga/MapServer";
const queries = [
  { layer: 1, where: "anp_gid=13", code: "PN04", label: "Parque Nacional Huascarán" },
  { layer: 8, where: "anp_codi='PN04'", code: "PN04", label: "Zona de amortiguamiento del Parque Nacional Huascarán" },
] as const;

function validCollection(value: unknown, expectedCode: string, label: string): SernanpCollection {
  if (!value || typeof value !== "object") throw new Error(`${label}: respuesta vacía.`);
  const collection = value as Partial<SernanpCollection>;
  if (collection.type !== "FeatureCollection" || !Array.isArray(collection.features) || !collection.features.length)
    throw new Error(`${label}: no llegó una colección GeoJSON válida.`);
  for (const feature of collection.features) {
    const code = feature.properties?.anp_codi;
    if (code !== expectedCode) throw new Error(`${label}: código territorial inesperado.`);
    if (!feature.geometry || !["Polygon", "MultiPolygon"].includes(feature.geometry.type))
      throw new Error(`${label}: geometría no poligonal.`);
    const polygons = feature.geometry.type === "Polygon" ? [feature.geometry.coordinates] : feature.geometry.coordinates;
    if (!polygons.length) throw new Error(`${label}: polígono vacío.`);
    for (const polygon of polygons) {
      if (!polygon.length) throw new Error(`${label}: anillo exterior ausente.`);
      for (const ring of polygon) {
        if (ring.length < 4) throw new Error(`${label}: anillo con menos de cuatro posiciones.`);
        const first = ring[0]; const last = ring.at(-1);
        if (!first || !last || first[0] !== last[0] || first[1] !== last[1])
          throw new Error(`${label}: anillo sin cierre.`);
        for (const position of ring) {
          if (!Number.isFinite(position[0]) || !Number.isFinite(position[1]) || Math.abs(position[0]) > 180 || Math.abs(position[1]) > 90)
            throw new Error(`${label}: coordenada fuera de EPSG:4326.`);
        }
      }
    }
  }
  return collection as SernanpCollection;
}

const layerRequests = new Map<number, Promise<SernanpCollection>>();
async function requestLayer(query: (typeof queries)[number]): Promise<SernanpCollection> {
  const params = new URLSearchParams({ where: query.where, outFields: "anp_nomb,anp_codi", returnGeometry: "true", outSR: "4326", f: "geojson" });
  const response = await fetch(`${root}/${query.layer}/query?${params}`);
  if (!response.ok) throw new Error(`${query.label}: SERNANP respondió HTTP ${response.status}.`);
  return validCollection(await response.json(), query.code, query.label);
}
function cachedLayerRequest(query: (typeof queries)[number]) {
  let request = layerRequests.get(query.layer);
  if (!request) {
    request = requestLayer(query).catch((error: unknown) => {
      layerRequests.delete(query.layer);
      throw error;
    });
    layerRequests.set(query.layer, request);
  }
  return request;
}

/** Retrieves only the two public display layers into memory; no source geometry is bundled or persisted. */
export function loadTerritoryLayers(): Promise<TerritoryLayers> {
  return Promise.allSettled(queries.map(cachedLayerRequest)).then((results) => {
    const loadedAt = new Date().toISOString();
    const errors: string[] = [];
    const collections: (SernanpCollection | null)[] = results.map((result, index) => {
      if (result.status === "fulfilled") return result.value;
      errors.push(result.reason instanceof Error ? result.reason.message : `${queries[index]!.label}: no disponible.`);
      return null;
    });
    return { protectedArea: collections[0]!, bufferZone: collections[1]!, loadedAt, errors };
  });
}

export function getPolygonGroups(collections: Array<SernanpCollection | null>): Position[][][] {
  const result: Position[][][] = [];
  for (const collection of collections) {
    for (const feature of collection?.features ?? []) {
      if (feature.geometry.type === "Polygon") result.push(feature.geometry.coordinates);
      else result.push(...feature.geometry.coordinates);
    }
  }
  return result;
}

export function pointInRing(point: Position, ring: Position[]): boolean {
  const [x, y] = point;
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i]!; const [xj, yj] = ring[j]!;
    const crosses = (yi > y!) !== (yj > y!) && x! < ((xj - xi) * (y! - yi)) / (yj - yi || Number.EPSILON) + xi;
    if (crosses) inside = !inside;
  }
  return inside;
}

export function pointInTerritory(point: Position, groups: Position[][][]): boolean {
  return groups.some((rings) => rings.length > 0 && pointInRing(point, rings[0]!) && !rings.slice(1).some((hole) => pointInRing(point, hole)));
}

function orientation(a: Position, b: Position, c: Position): number {
  return (b[0]! - a[0]!) * (c[1]! - a[1]!) - (b[1]! - a[1]!) * (c[0]! - a[0]!);
}
function segmentsIntersect(a: Position, b: Position, c: Position, d: Position): boolean {
  const abC = orientation(a, b, c); const abD = orientation(a, b, d);
  const cdA = orientation(c, d, a); const cdB = orientation(c, d, b);
  const onSegment = (p: Position, q: Position, r: Position) =>
    q[0]! >= Math.min(p[0]!, r[0]!) - 1e-12 && q[0]! <= Math.max(p[0]!, r[0]!) + 1e-12 &&
    q[1]! >= Math.min(p[1]!, r[1]!) - 1e-12 && q[1]! <= Math.max(p[1]!, r[1]!) + 1e-12;
  if (((abC > 0 && abD < 0) || (abC < 0 && abD > 0)) && ((cdA > 0 && cdB < 0) || (cdA < 0 && cdB > 0))) return true;
  return (Math.abs(abC) < 1e-12 && onSegment(a, c, b)) ||
    (Math.abs(abD) < 1e-12 && onSegment(a, d, b)) ||
    (Math.abs(cdA) < 1e-12 && onSegment(c, a, d)) ||
    (Math.abs(cdB) < 1e-12 && onSegment(c, b, d));
}
function ringEdgesIntersect(a: Position[], b: Position[]): boolean {
  for (let i = 1; i < a.length; i++) for (let j = 1; j < b.length; j++)
    if (segmentsIntersect(a[i - 1]!, a[i]!, b[j - 1]!, b[j]!)) return true;
  return false;
}

/** A cell is in the territory view if its original footprint intersects an active official polygon. */
export function cellIntersectsTerritory(cell: { boundary: Position[] }, groups: Position[][][]): boolean {
  const ring = cell.boundary as Position[];
  return groups.some((rings) => {
    const outer = rings[0];
    if (!outer) return false;
    if (ring.slice(0, -1).some((point) => pointInTerritory(point, [rings]))) return true;
    if (outer.slice(0, -1).some((point) => pointInRing(point, ring))) return true;
    return rings.some((territoryRing) => ringEdgesIntersect(ring, territoryRing));
  });
}

export function cellIsFullyInsideTerritory(cell: { boundary: Position[] }, groups: Position[][][]): boolean {
  const ring = cell.boundary as Position[];
  return ring.slice(0, -1).every((point) => pointInTerritory(point, groups)) &&
    !groups.some((polygon) => polygon.some((territoryRing) => ringEdgesIntersect(ring, territoryRing)));
}
