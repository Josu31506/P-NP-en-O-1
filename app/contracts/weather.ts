/** V1 wire contract. Coordinates: WGS84 [longitude, latitude]. */
export type WeatherVariable =
  "temperature" | "humidity" | "windSpeed" | "windDirection";
export type Resolution = "gfs" | "ai";
export type Coordinate = [number, number];
export interface ForecastMetadata {
  schemaVersion: "1";
  forecastId: string;
  source: string;
  resolution: Resolution;
  nominalResolutionKm: number;
  dimensions: { rows: number; columns: number };
  axisOrder: ["time", "cell", "variable"];
  variableOrder: ["temperature", "humidity", "u", "v"];
  units: { temperature: "K" | "degC"; humidity: "%"; u: "m/s"; v: "m/s" };
  generatedAt: string;
  /** Retrieval timestamp when the source exposes it; not the GFS run time. */
  downloadedAt?: string;
  /** Present only for real AI inference; independent of download/valid time. */
  inferenceAt?: string;
  validTimes: string[];
  simulated: boolean;
  modelVersion: string | null;
  modelStatus?: "provisional" | "final";
  modelArchitecture?: string;
  modelCheckpointSha256?: string;
  trainingRevision?: string;
  inferenceRunId?: string;
  /** GFS artifact whose input window generated this AI forecast. */
  sourceForecastId?: string;
  geometry: "illustrative" | "verified";
  crs: "EPSG:4326";
}
export interface WeatherGrid {
  cells: {
    id: string;
    center: Coordinate;
    /** Explicit closed polygon ring, NOT derived from centers. */ boundary: Coordinate[];
  }[];
}
export interface WeatherForecast {
  metadata: ForecastMetadata;
  grid: WeatherGrid;
  /** time → flattened row-major cell → [T,RH,U,V], null = missing */ values: [
    number | null,
    number | null,
    number | null,
    number | null,
  ][][];
}
