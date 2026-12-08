import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { deriveDemoFireWeather } from "../src/features/fire-weather/deriveDemo";
import type { WeatherForecast } from "../src/types";

describe("indicadores de peligro meteorológico", () => {
  it("calcula VPD, FMI, F y viento con unidades consistentes en la demostración", () => {
    const forecast = JSON.parse(readFileSync(`${process.cwd()}/public/data/demo/gfs.json`, "utf8")) as WeatherForecast;
    const result = deriveDemoFireWeather(forecast);
    const [temperature, humidity, u, v] = forecast.values[0]![0]!;
    const cell = result.values[0]![0]!;
    const celsius = temperature! - (forecast.metadata.units.temperature === "K" ? 273.15 : 0);
    const es = 0.6108 * Math.exp(17.27 * celsius / (celsius + 237.3));
    const fmi = 10 - 0.25 * (celsius - humidity!);
    expect(cell.vpdKpa).toBeCloseTo(es * (1 - humidity! / 100));
    expect(cell.fmi).toBeCloseTo(fmi);
    expect(cell.sharplesF).toBeCloseTo(Math.max(1, Math.hypot(u!, v!) * 3.6) / fmi);
    expect(cell.windSpeedMs).toBeCloseTo(Math.hypot(u!, v!));
    expect(result.metadata.simulated).toBe(true);
    expect(result.metadata.sourceForecastId).toBe(forecast.metadata.forecastId);
  });
});
