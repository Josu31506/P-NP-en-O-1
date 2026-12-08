import type { FeatureCollection, Polygon } from "geojson";
export async function loadStudyArea(
  signal?: AbortSignal,
): Promise<FeatureCollection<Polygon>> {
  const r = await fetch(
    import.meta.env.BASE_URL + "data/geography/study-area.geojson",
    { signal },
  );
  if (!r.ok) throw new Error("Área de enfoque no disponible");
  const data: unknown = await r.json();
  if (
    !data ||
    typeof data !== "object" ||
    !("type" in data) ||
    data.type !== "FeatureCollection" ||
    !("features" in data) ||
    !Array.isArray(data.features)
  )
    throw new Error("GeoJSON inválido");
  return data as FeatureCollection<Polygon>;
}
