import { mkdirSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
const dir = fileURLToPath(new URL("../public/data/demo/", import.meta.url));
mkdirSync(dir, { recursive: true });
const round = (n) => Math.round(n * 10000) / 10000;
// Independent illustrative extents: dimensions * nominal spacing. Not an official model domain.
for (const [resolution, rows, columns, km] of [
  ["gfs", 17, 13, 27],
  ["ai", 70, 35, 3],
]) {
  const dx = km / (111.32 * Math.cos((-9.15 * Math.PI) / 180)),
    dy = km / 111.32;
  const west = -77.55 - (columns * dx) / 2,
    south = -9.15 - (rows * dy) / 2;
  const cells = Array.from({ length: rows * columns }, (_, i) => {
    const r = Math.floor(i / columns),
      c = i % columns,
      x = west + c * dx,
      y = south + r * dy;
    return {
      id: resolution + "-" + r + "-" + c,
      center: [x + dx / 2, y + dy / 2],
      boundary: [
        [x, y],
        [x + dx, y],
        [x + dx, y + dy],
        [x, y + dy],
        [x, y],
      ],
    };
  });
  const validTimes = Array.from({ length: 24 }, (_, i) =>
    new Date(Date.UTC(2026, 11, 5, 5 + i)).toISOString(),
  );
  const values = validTimes.map((_, hour) =>
    cells.map(({ center: [lon, lat] }, i) => {
      const phase = (hour * Math.PI) / 12;
      return [
        round(
          273.15 +
            7 +
            6 * Math.sin(phase - 1) +
            4 * Math.sin(lon * 3) * Math.cos(lat * 2),
        ),
        round(60 + 18 * Math.cos(phase) + 10 * Math.sin(lat)),
        round(3 + 2 * Math.sin(lon + phase)),
        round(2 * Math.cos(lat - phase)),
      ].map((n, j) => (i === 5 && hour === 4 && j === 0 ? null : n));
    }),
  );
  const metadata = {
    schemaVersion: "1",
    forecastId: "demo-20261205-" + resolution,
    source: "Generador sintético AndesView v1",
    resolution,
    nominalResolutionKm: km,
    dimensions: { rows, columns },
    axisOrder: ["time", "cell", "variable"],
    variableOrder: ["temperature", "humidity", "u", "v"],
    units: { temperature: "K", humidity: "%", u: "m/s", v: "m/s" },
    generatedAt: "2026-12-05T00:00:00.000Z",
    validTimes,
    simulated: true,
    modelVersion: resolution === "ai" ? "synthetic-v1" : null,
    geometry: "illustrative",
    crs: "EPSG:4326",
  };
  writeFileSync(
    dir + resolution + ".json",
    JSON.stringify({ metadata, grid: { cells }, values }),
  );
}
console.log("Fixtures deterministas: 17×13 y 70×35, 24 horas, T/RH/U/V.");
