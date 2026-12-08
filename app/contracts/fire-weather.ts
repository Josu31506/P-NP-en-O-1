import type { Coordinate, WeatherGrid } from "./weather";

export type FireWeatherIndicator = "vpdKpa" | "fmi" | "sharplesF" | "windSpeedMs" | "windDirectionFromDeg";
export interface FireWeatherCellValue {
  vpdKpa: number | null;
  fmi: number | null;
  sharplesF: number | null;
  windSpeedMs: number | null;
  windDirectionFromDeg: number | null;
}
export interface FireWeatherForecast {
  metadata: {
    schemaVersion: "1";
    indicatorSet: string;
    computedAt: string;
    sourceForecastId: string;
    source: string;
    modelVersion?: string;
    modelStatus?: "provisional" | "final";
    inputForecastId?: string;
    dimensions: { rows: number; columns: number };
    validTimes: string[];
    simulated: boolean;
    modelIndependent: true;
    units: Record<FireWeatherIndicator, string>;
    methodology: Record<string, string>;
    limitations: string[];
  };
  grid: WeatherGrid;
  values: FireWeatherCellValue[][];
  dailySummaries: Array<{
    dateLocal: string;
    timezone: "America/Lima";
    hoursAvailable: number;
    expectedHours: number;
    complete: boolean;
    cells: Array<{
      cellIndex: number;
      hoursAvailable: number;
      expectedHours: number;
      completeLocalDay: boolean;
      maxTemperatureC: number | null;
      maxTemperatureCAt: string | null;
      hotDayAbove20C: boolean | null;
      maxVpdKpa: number | null;
      maxVpdKpaAt: string | null;
      maxFmi: number | null;
      maxFmiAt: string | null;
      maxSharplesF: number | null;
      maxSharplesFAt: string | null;
      maxWindSpeedMs: number | null;
      maxWindSpeedMsAt: string | null;
      windDirectionAtMaxSpeedDeg: number | null;
      windDirectionCircularMeanDeg: number | null;
    }>;
  }>;
  forecastHotDaysOver20C: Array<number | null>;
}
export interface TerrainSlopeGrid {
  metadata: {
    schemaVersion: "1";
    product: "official-dem-slope-context";
    resolution: "wrf";
    dimensions: { rows: 70; columns: 35 };
    coordinateOrder: "longitude,latitude";
    row0: "south";
    units: "degree";
    calculation: string;
    horizontalMetric: string;
    source: string;
    contextOnly: true;
  };
  grid: {
    type: "FeatureCollection";
    features: Array<{
      type: "Feature";
      id: string;
      properties: { row: number; column: number; center: Coordinate; slopeDegrees: number };
      geometry: { type: "Polygon"; coordinates: Coordinate[][] };
    }>;
  };
}
