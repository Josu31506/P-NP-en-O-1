import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { parseForecast } from "../src/features/weather/schema";
import {
  celsius,
  speed,
  direction,
  kmh,
  cellValue,
  peruTime,
  isStale,
  forecastWindowSummary,
} from "../src/utils/weather";
import { colorFor } from "../src/features/weather/palette";
const fixture = (r = "gfs") =>
  JSON.parse(
    readFileSync(process.cwd() + "/public/data/demo/" + r + ".json", "utf8"),
  );
describe("Contratos meteorológicos", () => {
  it.each([
    ["gfs", 17, 13],
    ["ai", 70, 35],
  ])("valida fixture %s", (r, rows, columns) => {
    const f = parseForecast(fixture(String(r)));
    expect(f.grid.cells).toHaveLength(Number(rows) * Number(columns));
    expect(f.values).toHaveLength(24);
    expect(f.metadata.simulated).toBe(true);
    expect(f.metadata.geometry).toBe("illustrative");
  });
  it("rechaza dimensiones incorrectas", () => {
    const f = fixture();
    f.values[0].pop();
    expect(() => parseForecast(f)).toThrow();
  });
  it("rechaza humedad imposible", () => {
    const f = fixture();
    f.values[0][0][1] = 101;
    expect(() => parseForecast(f)).toThrow();
  });
  it("rechaza ejes, unidades y fechas incompatibles", () => {
    for (const change of [
      (f: ReturnType<typeof fixture>) => f.metadata.axisOrder.reverse(),
      (f: ReturnType<typeof fixture>) => (f.metadata.units.u = "km/h"),
      (f: ReturnType<typeof fixture>) =>
        (f.metadata.validTimes[2] = f.metadata.validTimes[1]),
    ]) {
      const f = fixture();
      change(f);
      expect(() => parseForecast(f)).toThrow();
    }
  });
  it("rechaza centros fuera de sus celdas y polígonos abiertos", () => {
    const f = fixture();
    f.grid.cells[0].center = [0, 0];
    expect(() => parseForecast(f)).toThrow();
    const g = fixture();
    g.grid.cells[0].boundary.pop();
    expect(() => parseForecast(g)).toThrow();
  });
  it("acepta valores ausentes sin convertirlos a cero", () => {
    const f = parseForecast(fixture());
    expect(cellValue(f, 4, 5, "temperature")).toBeNull();
    expect(cellValue(f, 99, 0, "temperature")).toBeNull();
  });
  it("rechaza NaN y valores infinitos", () => {
    const f = fixture();
    f.values[0][0][0] = NaN;
    expect(() => parseForecast(f)).toThrow();
    f.values[0][0][0] = Infinity;
    expect(() => parseForecast(f)).toThrow();
  });
});
describe("Convenciones", () => {
  it("convierte K y °C", () => {
    expect(celsius(273.15, "K")).toBe(0);
    expect(celsius(10, "degC")).toBe(10);
  });
  it("calcula magnitud y km/h", () => {
    expect(speed(3, 4)).toBe(5);
    expect(kmh(5)).toBe(18);
  });
  it.each([
    [0, -5, 0],
    [-5, 0, 90],
    [0, 5, 180],
    [5, 0, 270],
  ])("viento U=%s V=%s procede de %s°", (u, v, angle) =>
    expect(direction(u, v)).toBe(angle),
  );
  it("calma sin dirección", () => expect(direction(0, 0)).toBeNull());
  it("hora peruana", () =>
    expect(peruTime("2026-12-05T05:00:00Z")).toContain("00:00"));
  it("reconoce datos caducados", () => {
    const f = parseForecast(fixture());
    expect(isStale(f, Date.parse("2027-01-01T00:00:00Z"))).toBe(true);
    expect(isStale(f, Date.parse("2026-12-05T06:00:00Z"))).toBe(false);
  });
  it("separa las 23 horas previas del horizonte de 24 marcas, sin llamarlas 47 horas futuras", () => {
    const start = Date.parse("2026-12-07T04:00:00Z");
    const times = Array.from({ length: 47 }, (_, i) => new Date(start + i * 3_600_000).toISOString());
    expect(forecastWindowSummary(times, "2026-12-08T03:04:58Z"))
      .toBe("23 horas previas de contexto + 24 marcas desde la hora actual (47 marcas UTC en total); no son todas horas futuras.");
    expect(forecastWindowSummary(times)).toBeNull();
  });
  it("escala fija y missing distinto de cero", () => {
    expect(colorFor(null, "humidity")).not.toBe(colorFor(0, "humidity"));
    expect(colorFor(999, "temperature")).toBe(colorFor(30, "temperature"));
  });
});
