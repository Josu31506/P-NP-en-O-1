import { z } from "zod";
import { parseForecast } from "../features/weather/schema";
import type { BiodiversityExposureProduct, BiodiversityOccurrenceProduct, FireWeatherForecast, Resolution, Species, TerrainSlopeGrid, WeatherForecast } from "../types";
export interface WeatherProvider {
  load(
    resolution: Resolution,
    signal?: AbortSignal,
  ): Promise<WeatherForecast | null>;
  availability?(signal?: AbortSignal): Promise<Record<Resolution, boolean>>;
}
export interface BiodiversityProvider {
  catalog(signal?: AbortSignal): Promise<Species[]>;
}
const fireWeatherSchema = z.object({
  metadata: z.object({
    schemaVersion: z.literal("1"), indicatorSet: z.string().min(1),
    computedAt: z.iso.datetime(), sourceForecastId: z.string().min(1),
    source: z.string().min(1), dimensions: z.object({ rows: z.union([z.literal(17), z.literal(70)]), columns: z.union([z.literal(13), z.literal(35)]) }).refine((d) => d.rows === 17 && d.columns === 13 || d.rows === 70 && d.columns === 35),
    modelVersion: z.string().optional(), modelStatus: z.enum(["provisional", "final"]).optional(), inputForecastId: z.string().optional(),
    validTimes: z.array(z.iso.datetime()).min(1), simulated: z.boolean(),
    modelIndependent: z.literal(true), units: z.record(z.string(), z.string()),
    methodology: z.record(z.string(), z.string()), limitations: z.array(z.string()),
  }),
  grid: z.object({ cells: z.array(z.object({ id: z.string(), center: z.tuple([z.number(), z.number()]), boundary: z.array(z.tuple([z.number(), z.number()])).min(4) })) }),
  values: z.array(z.array(z.object({ vpdKpa: z.number().nonnegative().nullable(), fmi: z.number().finite().nullable(), sharplesF: z.number().nonnegative().nullable(), windSpeedMs: z.number().nonnegative().nullable(), windDirectionFromDeg: z.number().min(0).lt(360).nullable() }))),
  dailySummaries: z.array(z.object({ dateLocal: z.iso.date(), timezone: z.literal("America/Lima"), hoursAvailable: z.number().int().min(1), expectedHours: z.number().int().min(23).max(25), complete: z.boolean(), cells: z.array(z.object({ cellIndex: z.number().int().nonnegative(), hoursAvailable: z.number().int().min(1), expectedHours: z.number().int().min(23).max(25), completeLocalDay: z.boolean(), maxTemperatureC: z.number().nullable(), maxTemperatureCAt: z.iso.datetime().nullable(), hotDayAbove20C: z.boolean().nullable(), maxVpdKpa: z.number().nonnegative().nullable(), maxVpdKpaAt: z.iso.datetime().nullable(), maxFmi: z.number().nullable(), maxFmiAt: z.iso.datetime().nullable(), maxSharplesF: z.number().nonnegative().nullable(), maxSharplesFAt: z.iso.datetime().nullable(), maxWindSpeedMs: z.number().nonnegative().nullable(), maxWindSpeedMsAt: z.iso.datetime().nullable(), windDirectionAtMaxSpeedDeg: z.number().min(0).lt(360).nullable(), windDirectionCircularMeanDeg: z.number().min(0).lt(360).nullable() })) })),
  forecastHotDaysOver20C: z.array(z.number().int().nonnegative().nullable()),
}).superRefine((product, ctx) => {
  const n = product.metadata.dimensions.rows * product.metadata.dimensions.columns;
  if (product.grid.cells.length !== n || product.values.length !== product.metadata.validTimes.length || product.values.some((frame) => frame.length !== n))
    ctx.addIssue({ code: "custom", message: "Dimensiones del producto de peligro meteorológico incompatibles" });
  if (product.metadata.validTimes.some((time, index) => index > 0 && Date.parse(time) - Date.parse(product.metadata.validTimes[index - 1]!) !== 3600000))
    ctx.addIssue({ code: "custom", message: "Los indicadores deben tener horas UTC consecutivas" });
  if (product.dailySummaries.some((day) => day.cells.length !== n) || product.forecastHotDaysOver20C.length !== n)
    ctx.addIssue({ code: "custom", message: "Los resúmenes diarios deben corresponder a todas las celdas del producto" });
  if (product.dailySummaries.some((day) => day.cells.some((cell, index) => cell.cellIndex !== index || cell.hoursAvailable !== day.hoursAvailable || cell.expectedHours !== day.expectedHours || cell.completeLocalDay !== day.complete)))
    ctx.addIssue({ code: "custom", message: "Los índices/horas de resumen diario no corresponden a la grilla y al horizonte" });
});
const terrainSchema = z.object({
  metadata: z.object({ schemaVersion: z.literal("1"), product: z.literal("official-dem-slope-context"), resolution: z.literal("wrf"), dimensions: z.object({ rows: z.literal(70), columns: z.literal(35) }), coordinateOrder: z.literal("longitude,latitude"), row0: z.literal("south"), units: z.literal("degree"), calculation: z.string(), horizontalMetric: z.string(), source: z.string(), contextOnly: z.literal(true) }),
  grid: z.object({ type: z.literal("FeatureCollection"), features: z.array(z.object({ type: z.literal("Feature"), id: z.string(), properties: z.object({ row: z.number().int(), column: z.number().int(), center: z.tuple([z.number(), z.number()]), slopeDegrees: z.number().min(0).max(90) }), geometry: z.object({ type: z.literal("Polygon"), coordinates: z.array(z.array(z.tuple([z.number(), z.number()]))) }) })) }),
}).superRefine((terrain, ctx) => { if (terrain.grid.features.length !== 2450) ctx.addIssue({ code: "custom", message: "La capa de pendiente debe tener 2450 celdas WRF" }); });
async function json(url: string, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch(url, { signal });
  if (!response.ok)
    throw new Error(
      "No se pudo cargar el archivo (HTTP " + response.status + ").",
    );
  return response.json();
}
async function verifiedJson(
  url: string,
  expectedSha256: string | undefined,
  signal?: AbortSignal,
): Promise<unknown> {
  if (!expectedSha256 || !/^[0-9a-f]{64}$/.test(expectedSha256))
    throw new Error("El manifiesto no contiene un SHA-256 válido para " + url);
  const response = await fetch(url, { signal });
  if (!response.ok)
    throw new Error("No se pudo cargar el archivo (HTTP " + response.status + ").");
  const bytes = await response.arrayBuffer();
  if (!globalThis.crypto?.subtle)
    throw new Error("Este navegador no permite verificar el SHA-256 del pronóstico.");
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  const actual = Array.from(new Uint8Array(digest), (value) =>
    value.toString(16).padStart(2, "0"),
  ).join("");
  if (actual !== expectedSha256)
    throw new Error("El SHA-256 del archivo live no coincide con manifest.json.");
  return JSON.parse(new TextDecoder().decode(bytes));
}
function snapshotBase(base: string, activeRelease: unknown) {
  if (activeRelease === undefined) return base;
  if (typeof activeRelease !== "string" || !/^releases\/[A-Za-z0-9._-]+$/.test(activeRelease))
    throw new Error("El manifiesto contiene una ruta de publicación inválida.");
  return `${base}/${activeRelease}`;
}
export class StaticWeatherProvider implements WeatherProvider {
  constructor(private base = import.meta.env.BASE_URL + "data/demo") {}
  async load(resolution: Resolution, signal?: AbortSignal) {
    const payload = await json(this.base + "/" + resolution + ".json", signal);
    if (payload === null) return null;
    const f = parseForecast(payload);
    if (f.metadata.resolution !== resolution)
      throw new Error(
        "La resolución del archivo no coincide con la solicitada.",
      );
    return f;
  }
  async availability() {
    return { gfs: true, ai: true };
  }
}
export class LiveWeatherProvider implements WeatherProvider {
  constructor(private base = import.meta.env.BASE_URL + "data/live") {}
  async availability(signal?: AbortSignal): Promise<Record<Resolution, boolean>> {
    const manifest = await json(this.base + "/manifest.json", signal);
    const parsed = z.object({
      availability: z.object({ gfs: z.boolean(), ai: z.boolean().optional().default(false) }),
    }).parse(manifest);
    return parsed.availability;
  }
  async load(resolution: Resolution, signal?: AbortSignal) {
    const manifest = z.object({
      datasetId: z.string().optional(),
      availability: z.object({ gfs: z.boolean(), ai: z.boolean().optional().default(false) }),
      files: z.record(z.string(), z.string()).optional(),
      ai: z.object({
        forecastId: z.string(), sourceForecastId: z.string(),
        runId: z.string(), model: z.string(), version: z.string(),
        status: z.enum(["provisional", "final"]),
      }).optional(),
      activeRelease: z.string().optional(),
    }).parse(await json(this.base + "/manifest.json", signal));
    if (!manifest.availability[resolution]) return null;
    const productBase = snapshotBase(this.base, manifest.activeRelease);
    const f = parseForecast(await verifiedJson(
      productBase + `/${resolution}.json`, manifest.files?.[`${resolution}.json`], signal,
    ));
    if (f.metadata.simulated || f.metadata.resolution !== resolution)
      throw new Error(`El archivo live no contiene un pronóstico ${resolution.toUpperCase()} real válido.`);
    if (resolution === "ai") {
      const ai = manifest.ai;
      const currentGfs = z.object({ metadata: z.object({ forecastId: z.string(), simulated: z.boolean() }) })
        .parse(await verifiedJson(productBase + "/gfs.json", manifest.files?.["gfs.json"], signal));
      if (!ai || f.metadata.forecastId !== ai.forecastId ||
        f.metadata.inferenceRunId !== ai.runId ||
        f.metadata.sourceForecastId !== ai.sourceForecastId ||
        currentGfs.metadata.simulated || currentGfs.metadata.forecastId !== ai.sourceForecastId ||
        (manifest.datasetId && ai.sourceForecastId !== manifest.datasetId) ||
        f.metadata.modelVersion !== `${ai.model}@${ai.version}` ||
        f.metadata.modelStatus !== ai.status)
        throw new Error("ai.json no coincide con la ejecución registrada en manifest.json.");
    } else if (manifest.datasetId && f.metadata.forecastId !== manifest.datasetId) {
      throw new Error("gfs.json no coincide con el datasetId registrado en manifest.json.");
    }
    return f;
  }
  async loadFireWeather(signal?: AbortSignal, resolution: Resolution = "gfs"): Promise<FireWeatherForecast> {
    const manifest = z.object({
      datasetId: z.string().min(1),
      availability: z.object({ fireWeather: z.literal(true), fireWeatherAi: z.boolean().optional().default(false) }),
      ai: z.object({ forecastId: z.string().min(1) }).passthrough().optional(),
      files: z.record(z.string(), z.string()),
      activeRelease: z.string().optional(),
    }).parse(await json(this.base + "/manifest.json", signal));
    const productBase = snapshotBase(this.base, manifest.activeRelease);
    const filename = resolution === "gfs" ? "fire-weather.json" : "fire-weather-ai.json";
    if (resolution === "ai" && (!manifest.availability.fireWeatherAi || !manifest.ai))
      throw new Error("Los indicadores IA no están disponibles.");
    const product = fireWeatherSchema.parse(await verifiedJson(productBase + "/" + filename, manifest.files[filename], signal));
    const sourceForecastId = resolution === "gfs" ? manifest.datasetId : manifest.ai!.forecastId;
    if (product.metadata.simulated || product.metadata.sourceForecastId !== sourceForecastId ||
      product.metadata.dimensions.rows !== (resolution === "gfs" ? 17 : 70) || product.metadata.dimensions.columns !== (resolution === "gfs" ? 13 : 35))
      throw new Error(`${filename} no corresponde al pronóstico ${resolution.toUpperCase()} real actual.`);
    if (resolution === "ai" && (product.metadata.inputForecastId !== manifest.ai!.sourceForecastId ||
      product.metadata.modelVersion !== `${manifest.ai!.model}@${manifest.ai!.version}` ||
      product.metadata.modelStatus !== manifest.ai!.status))
      throw new Error("fire-weather-ai.json no coincide con la versión F15 y el GFS de origen del manifiesto.");
    return product;
  }
  async loadTerrain(signal?: AbortSignal): Promise<TerrainSlopeGrid | null> {
    const manifest = z.object({ availability: z.object({ terrainContext: z.boolean().optional().default(false) }), files: z.record(z.string(), z.string()), activeRelease: z.string().optional() }).parse(await json(this.base + "/manifest.json", signal));
    if (!manifest.availability.terrainContext) return null;
    return terrainSchema.parse(await verifiedJson(snapshotBase(this.base, manifest.activeRelease) + "/terrain.json", manifest.files["terrain.json"], signal));
  }
  async contextAvailability(signal?: AbortSignal) {
    return z.object({ availability: z.object({ historical: z.object({ status: z.string(), reason: z.string().nullable().optional() }).passthrough(), biodiversityExposure: z.object({ status: z.string(), reason: z.string().nullable().optional() }).passthrough() }) })
      .parse(await json(this.base + "/manifest.json", signal)).availability;
  }
}
const speciesSchema = z.object({
  id: z.string(),
  commonName: z.string(),
  scientificName: z.string(),
  taxonomicGroup: z.string(),
  conservationCategory: z.string().nullable(),
  conservationSource: z.string().nullable(),
  conservationScope: z.string().nullable().optional(),
  nationalConservationCategory: z.string().nullable().optional(),
  nationalConservationSource: z.string().nullable().optional(),
  description: z.string(),
  documentedDistribution: z.string().nullable(),
  weatherSensitivity: z.string().nullable(),
  habitat: z.string().nullable().optional(),
  threats: z.string().nullable().optional(),
  fireRelationship: z.string().nullable().optional(),
  recordCount: z.number().int().nonnegative().optional(),
  references: z.array(z.object({ title: z.string(), url: z.url() })),
  historicalProfileAvailable: z.boolean(),
});
export class StaticBiodiversityProvider implements BiodiversityProvider {
  async catalog(signal?: AbortSignal) {
    return z
      .array(speciesSchema)
      .parse(
        await json(import.meta.env.BASE_URL + "data/demo/species.json", signal),
      );
  }
}
export class LiveBiodiversityProvider {
  constructor(private base = import.meta.env.BASE_URL + "data/live/biodiversity") {}
  async load(signal?: AbortSignal): Promise<{ species: Species[]; occurrences: BiodiversityOccurrenceProduct; exposure: BiodiversityExposureProduct }> {
    const parent = this.base.replace(/\/biodiversity$/, "");
    const rootManifest = z.object({ activeRelease: z.string().optional(), datasetId: z.string().optional(), ai: z.object({ forecastId: z.string() }).passthrough().optional() }).passthrough().parse(await json(parent + "/manifest.json", signal));
    const productBase = snapshotBase(parent, rootManifest.activeRelease) + "/biodiversity";
    const manifest = z.object({ files: z.record(z.string(), z.string()), sourceForecastIds: z.object({ gfs: z.string(), ai: z.string().nullable().optional() }).optional() }).parse(await json(productBase + "/biodiversity-manifest.json", signal));
    const [speciesFile, occurrenceFile, exposureFile] = await Promise.all([
      verifiedJson(productBase + "/species.json", manifest.files["species.json"], signal),
      verifiedJson(productBase + "/occurrences.json", manifest.files["occurrences.json"], signal),
      verifiedJson(productBase + "/exposure.json", manifest.files["exposure.json"], signal),
    ]);
    const catalog = z.object({ species: z.array(speciesSchema) }).parse(speciesFile);
    const occurrences = z.object({ metadata: z.object({ schemaVersion: z.literal("1"), source: z.string(), acquiredAt: z.iso.datetime(), coordinatesWithheld: z.literal(true), rawCounts: z.record(z.string(), z.number().int().nonnegative()), retainedRecords: z.number().int().nonnegative(), rejectedCounts: z.record(z.string(), z.number().int().nonnegative()) }), occurrences: z.array(z.object({ recordId: z.string(), speciesId: z.string(), scientificName: z.string(), eventDate: z.string(), coordinateUncertaintyMeters: z.number().nonnegative(), datasetKey: z.string().nullable(), license: z.string(), basisOfRecord: z.string().nullable(), gfsCellIndex: z.number().int().nullable(), wrfCellIndex: z.number().int().nullable(), publicCoordinates: z.literal(false) })) }).parse(occurrenceFile) as BiodiversityOccurrenceProduct;
    const exposure = z.object({ metadata: z.object({ schemaVersion: z.literal("1"), status: z.enum(["available", "unavailable"]), reason: z.string().nullable(), forecastId: z.string(), sourceForecastIds: z.object({ gfs: z.string(), ai: z.string().nullable() }), availableResolutions: z.array(z.enum(["gfs", "ai"])), computedAt: z.iso.datetime(), prioritization: z.string(), thresholdsConfigured: z.boolean() }), sectors: z.array(z.record(z.string(), z.unknown())) }).parse(exposureFile) as BiodiversityExposureProduct;
    if (exposure.metadata.sourceForecastIds.gfs !== rootManifest.datasetId || exposure.metadata.sourceForecastIds.ai !== (rootManifest.ai?.forecastId ?? null))
      throw new Error("El producto de biodiversidad no corresponde a las ejecuciones meteorológicas activas.");
    return { species: catalog.species, occurrences, exposure };
  }
}
export const weatherProvider: WeatherProvider = new StaticWeatherProvider();
export const liveWeatherProvider = new LiveWeatherProvider();
export const biodiversityProvider: BiodiversityProvider =
  new StaticBiodiversityProvider();
export const liveBiodiversityProvider = new LiveBiodiversityProvider();
