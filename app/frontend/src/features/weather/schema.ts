import { z } from "zod";
const coord = z.tuple([
  z.number().min(-180).max(180),
  z.number().min(-90).max(90),
]);
const value = z.number().finite().nullable();
export const forecastSchema = z
  .object({
    metadata: z.object({
      schemaVersion: z.literal("1"),
      forecastId: z.string().min(1),
      source: z.string().min(1),
      resolution: z.enum(["gfs", "ai"]),
      nominalResolutionKm: z.number().positive(),
      dimensions: z.object({
        rows: z.number().int().positive(),
        columns: z.number().int().positive(),
      }),
      axisOrder: z.tuple([
        z.literal("time"),
        z.literal("cell"),
        z.literal("variable"),
      ]),
      variableOrder: z.tuple([
        z.literal("temperature"),
        z.literal("humidity"),
        z.literal("u"),
        z.literal("v"),
      ]),
      units: z.object({
        temperature: z.enum(["K", "degC"]),
        humidity: z.literal("%"),
        u: z.literal("m/s"),
        v: z.literal("m/s"),
      }),
      generatedAt: z.iso.datetime(),
      downloadedAt: z.iso.datetime().optional(),
      inferenceAt: z.iso.datetime().optional(),
      validTimes: z.array(z.iso.datetime()).min(1),
      simulated: z.boolean(),
      modelVersion: z.string().nullable(),
      modelStatus: z.enum(["provisional", "final"]).optional(),
      modelArchitecture: z.string().optional(),
      modelCheckpointSha256: z.string().regex(/^[0-9a-f]{64}$/).optional(),
      trainingRevision: z.string().regex(/^[0-9a-f]{7,40}$/i).optional(),
      inferenceRunId: z.string().optional(),
      sourceForecastId: z.string().optional(),
      geometry: z.enum(["illustrative", "verified"]),
      crs: z.literal("EPSG:4326"),
    }),
    grid: z.object({
      cells: z.array(
        z.object({
          id: z.string().min(1),
          center: coord,
          boundary: z.array(coord).min(4),
        }),
      ),
    }),
    values: z.array(z.array(z.tuple([value, value, value, value]))),
  })
  .superRefine((data, ctx) => {
    const fail = (message: string) => ctx.addIssue({ code: "custom", message });
    const { metadata: m, grid, values } = data;
    const n = m.dimensions.rows * m.dimensions.columns;
    if (
      grid.cells.length !== n ||
      values.length !== m.validTimes.length ||
      values.some((frame) => frame.length !== n)
    )
      fail("Dimensiones y valores incompatibles");
    if (new Set(grid.cells.map((c) => c.id)).size !== n)
      fail("Identificadores de celda duplicados");
    if (m.resolution === "ai" && !m.modelVersion)
      fail("Versión del modelo requerida");
    if (
      m.resolution === "ai" && !m.simulated &&
      (!m.inferenceAt || !m.inferenceRunId || !m.sourceForecastId ||
        !m.modelCheckpointSha256 || !m.modelStatus)
    )
      fail("Procedencia de inferencia incompleta");
    if (
      m.validTimes.some(
        (t, i) =>
          i > 0 && Date.parse(t) - Date.parse(m.validTimes[i - 1]) !== 3600000,
      )
    )
      fail("Las horas deben ser consecutivas");
    for (const c of grid.cells) {
      const end = c.boundary.at(-1)!;
      if (c.boundary[0][0] !== end[0] || c.boundary[0][1] !== end[1])
        fail("Polígono abierto");
      let area = 0;
      for (let i = 1; i < c.boundary.length; i++)
        area +=
          c.boundary[i - 1][0] * c.boundary[i][1] -
          c.boundary[i][0] * c.boundary[i - 1][1];
      if (Math.abs(area) < 1e-10) fail("Celda degenerada");
      if (!pointInRing(c.center, c.boundary)) fail("Centro fuera de su celda");
    }
    for (const frame of values)
      for (const [raw, rh, u, v] of frame) {
        const t =
          raw === null
            ? null
            : raw - (m.units.temperature === "K" ? 273.15 : 0);
        if (
          (t !== null && (t < -100 || t > 65)) ||
          (rh !== null && (rh < 0 || rh > 100)) ||
          (u !== null && Math.abs(u) > 150) ||
          (v !== null && Math.abs(v) > 150)
        )
          fail("Valor fuera de rango físico básico");
      }
  });
export function pointInRing(
  [x, y]: [number, number],
  ring: [number, number][],
) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi)
      inside = !inside;
  }
  return inside;
}
export function parseForecast(input: unknown) {
  return forecastSchema.parse(input);
}
