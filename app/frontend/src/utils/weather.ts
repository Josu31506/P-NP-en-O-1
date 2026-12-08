import type { WeatherForecast, WeatherVariable } from "../types";
export const celsius = (value: number, unit: "K" | "degC") =>
  unit === "K" ? value - 273.15 : value;
export const speed = (u: number, v: number) => Math.hypot(u, v);
/** Meteorological FROM direction, clockwise from true north. Calm is undefined. */
export const direction = (u: number, v: number) =>
  speed(u, v) < 1e-9
    ? null
    : ((Math.atan2(-u, -v) * 180) / Math.PI + 360) % 360;
export const kmh = (ms: number) => ms * 3.6;
export function cellValue(
  f: WeatherForecast,
  time: number,
  cell: number,
  variable: WeatherVariable,
): number | null {
  const row = f.values[time]?.[cell];
  if (!row) return null;
  const [t, h, u, v] = row;
  switch (variable) {
    case "temperature":
      return t === null ? null : celsius(t, f.metadata.units.temperature);
    case "humidity":
      return h;
    case "windSpeed":
      return u === null || v === null ? null : speed(u, v);
    case "windDirection":
      return u === null || v === null ? null : direction(u, v);
  }
}
export const peruTime = (utc: string) =>
  new Intl.DateTimeFormat("es-PE", {
    timeZone: "America/Lima",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).format(new Date(utc));
/** Split an hourly live series at the UTC hour of retrieval. The retrieval
 * timestamp is not a GFS cycle timestamp; it only separates requested context
 * hours from the requested current/future horizon for display. */
export function forecastWindowSummary(validTimes: string[], downloadedAt?: string) {
  if (!downloadedAt || !Number.isFinite(Date.parse(downloadedAt))) return null;
  const hourStart = Math.floor(Date.parse(downloadedAt) / 3_600_000) * 3_600_000;
  const previousContextHours = validTimes.filter((time) => Date.parse(time) < hourStart).length;
  const currentAndHorizonHours = validTimes.length - previousContextHours;
  return `${previousContextHours} horas previas de contexto + ${currentAndHorizonHours} marcas desde la hora actual (${validTimes.length} marcas UTC en total); no son todas horas futuras.`;
}
export const isStale = (f: WeatherForecast, now = Date.now()) =>
  Date.parse(f.metadata.validTimes.at(-1)!) < now ||
  (!!f.metadata.downloadedAt &&
    now - Date.parse(f.metadata.downloadedAt) > 6 * 60 * 60 * 1000);
