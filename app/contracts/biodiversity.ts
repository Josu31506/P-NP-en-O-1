import type { Coordinate } from "./weather";
export interface Species {
  id: string;
  commonName: string;
  scientificName: string;
  taxonomicGroup: string;
  conservationCategory: string | null;
  conservationSource: string | null;
  conservationScope?: string | null;
  nationalConservationCategory?: string | null;
  nationalConservationSource?: string | null;
  description: string;
  documentedDistribution: string | null;
  weatherSensitivity: string | null;
  habitat?: string | null;
  threats?: string | null;
  fireRelationship?: string | null;
  recordCount?: number;
  references: { title: string; url: string }[];
  historicalProfileAvailable: boolean;
}
export interface BiodiversityRecord {
  recordId: string; speciesId: string; scientificName: string; eventDate: string;
  coordinateUncertaintyMeters: number; datasetKey: string | null; license: string;
  basisOfRecord: string | null; gfsCellIndex: number | null; wrfCellIndex: number | null; publicCoordinates: false;
}
export interface BiodiversityOccurrenceProduct {
  metadata: { schemaVersion: "1"; source: string; acquiredAt: string; coordinatesWithheld: true; rawCounts: Record<string, number>; retainedRecords: number; rejectedCounts: Record<string, number> };
  occurrences: BiodiversityRecord[];
}
export interface BiodiversityExposureProduct {
  metadata: { schemaVersion: "1"; status: "available" | "unavailable"; reason: string | null; forecastId: string; sourceForecastIds: { gfs: string; ai: string | null }; availableResolutions: Array<"gfs" | "ai">; computedAt: string; prioritization: string; thresholdsConfigured: boolean };
  sectors: Array<Record<string, unknown>>;
}
/** A record's kind must never be inferred from its geometry. Sensitive positions are withheld. */
export type SpeciesOccurrence = {
  id: string;
  speciesId: string;
  verified: boolean;
  synthetic: boolean;
  source: string;
  license: string;
  locationVisibility: "public" | "withheld";
  geometry:
    | null
    | { type: "Point"; coordinates: Coordinate }
    | { type: "Polygon"; coordinates: Coordinate[][] };
  kind: "occurrence" | "documented-population" | "distribution";
};
export interface FireWeatherData {
  status: "pending" | "available" | "unavailable";
  forecastId: string;
  methodologyVersion: string | null;
  unavailableReason?: string;
  speciesExposure: SpeciesFireExposure[] | null;
}
/** Exposure summary has no point coordinates; sensitive occurrence locations must remain withheld. */
export interface SpeciesFireExposure {
  speciesId: string;
  forecastId: string;
  period: { from: string; to: string };
  methodologyVersion: string;
  status: "available";
  summary: {
    hoursWithIndicators: number;
    meanVpdKpa: number | null;
    maxVpdKpa: number | null;
    meanSharplesF: number | null;
    maxSharplesF: number | null;
  };
  /** Count of usable public or access-authorized records; coordinates are never exposed here. */
  usableRecordCount: number;
  sourceReferences: string[];
}
export interface ClimateAnomalyData {
  status: "pending" | "available";
  forecastId: string;
  baselinePeriod: string | null;
  methodologyVersion: string | null;
  percentiles: unknown[] | null;
}
