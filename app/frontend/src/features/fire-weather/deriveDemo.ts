import type { FireWeatherForecast, WeatherForecast } from "../../types";

/** Explicitly simulated demonstration only; live products are produced by the Python pipeline. */
export function deriveDemoFireWeather(forecast: WeatherForecast): FireWeatherForecast {
  const values = forecast.values.map((frame) => frame.map(([temperature, humidity, u, v]) => {
    if (temperature === null || humidity === null || u === null || v === null) return {
      vpdKpa: null, fmi: null, sharplesF: null, windSpeedMs: null, windDirectionFromDeg: null,
    };
    const celsius = temperature - (forecast.metadata.units.temperature === "K" ? 273.15 : 0);
    const es = 0.6108 * Math.exp(17.27 * celsius / (celsius + 237.3));
    const speed = Math.hypot(u, v);
    const fmi = 10 - 0.25 * (celsius - humidity);
    return {
      vpdKpa: es * (1 - humidity / 100), fmi,
      sharplesF: fmi > 0 ? Math.max(1, speed * 3.6) / fmi : null,
      windSpeedMs: speed,
      windDirectionFromDeg: speed < 1e-9 ? null : (Math.atan2(-u, -v) * 180 / Math.PI + 360) % 360,
    };
  }));
  const groups = new Map<string, number[]>();
  forecast.metadata.validTimes.forEach((time, index) => {
    const parts = new Intl.DateTimeFormat("en-CA", { timeZone: "America/Lima", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(new Date(time));
    const date = `${parts.find((p) => p.type === "year")!.value}-${parts.find((p) => p.type === "month")!.value}-${parts.find((p) => p.type === "day")!.value}`;
    groups.set(date, [...(groups.get(date) ?? []), index]);
  });
  const dailySummaries = [...groups].map(([dateLocal, indices]) => {
    const complete = indices.length === 24;
    return { dateLocal, timezone: "America/Lima" as const, hoursAvailable: indices.length, expectedHours: 24, complete,
    cells: forecast.grid.cells.map((_, cellIndex) => {
      const max = (getter: (i: number) => number | null) => {
        const candidates = indices.map((i) => ({ i, value: getter(i) })).filter((x): x is { i: number; value: number } => x.value !== null);
        return candidates.length ? candidates.reduce((a, b) => b.value > a.value ? b : a) : null;
      };
      const temp = max((i) => {
        const value = forecast.values[i]![cellIndex]![0];
        return value === null ? null : value - (forecast.metadata.units.temperature === "K" ? 273.15 : 0);
      });
      const vpd = max((i) => values[i]![cellIndex]!.vpdKpa);
      const fmi = max((i) => values[i]![cellIndex]!.fmi);
      const fire = max((i) => values[i]![cellIndex]!.sharplesF);
      const wind = max((i) => values[i]![cellIndex]!.windSpeedMs);
      const direction = (i: number | null) => i === null ? null : values[i]![cellIndex]!.windDirectionFromDeg;
      const dirs = indices.map((i) => values[i]![cellIndex]!.windDirectionFromDeg).filter((v): v is number => v !== null);
      const mean = dirs.length ? (Math.atan2(dirs.reduce((s, d) => s + Math.sin(d * Math.PI / 180), 0), dirs.reduce((s, d) => s + Math.cos(d * Math.PI / 180), 0)) * 180 / Math.PI + 360) % 360 : null;
      return {
        cellIndex, hoursAvailable: indices.length, expectedHours: 24, completeLocalDay: complete,
        maxTemperatureC: temp?.value ?? null, maxTemperatureCAt: temp ? forecast.metadata.validTimes[temp.i]! : null,
        hotDayAbove20C: complete && temp ? temp.value > 20 : null,
        maxVpdKpa: vpd?.value ?? null, maxVpdKpaAt: vpd ? forecast.metadata.validTimes[vpd.i]! : null,
        maxFmi: fmi?.value ?? null, maxFmiAt: fmi ? forecast.metadata.validTimes[fmi.i]! : null,
        maxSharplesF: fire?.value ?? null, maxSharplesFAt: fire ? forecast.metadata.validTimes[fire.i]! : null,
        maxWindSpeedMs: wind?.value ?? null, maxWindSpeedMsAt: wind ? forecast.metadata.validTimes[wind.i]! : null,
        windDirectionAtMaxSpeedDeg: direction(wind?.i ?? null), windDirectionCircularMeanDeg: mean,
      };
    }),
    };
  });
  return {
    metadata: {
      schemaVersion: "1", indicatorSet: "andesguardian-fire-weather-v1",
      computedAt: forecast.metadata.generatedAt, sourceForecastId: forecast.metadata.forecastId,
      source: "Derivado en el navegador desde fixture meteorológico simulado",
      dimensions: forecast.metadata.dimensions, validTimes: forecast.metadata.validTimes,
      simulated: true, modelIndependent: true,
      units: { vpdKpa: "kPa", fmi: "dimensionless proxy", sharplesF: "km h-1 divided by dimensionless FMI (empirical index scale)", windSpeedMs: "m/s", windDirectionFromDeg: "degree_from_true_north" },
      methodology: { vpd: "Tetens saturation vapor pressure; demonstration only", fmi: "10 - 0.25*(T_C - RH_percent)", sharplesF: "max(1, windSpeed_kmh) / FMI" },
      limitations: ["Demostración simulada; no usar como pronóstico ni advertencia."],
    }, grid: forecast.grid, values, dailySummaries,
    forecastHotDaysOver20C: forecast.grid.cells.map((_, cellIndex) => dailySummaries.some((day) => day.complete) ? dailySummaries.filter((day) => day.cells[cellIndex]!.hotDayAbove20C === true).length : null),
  };
}
