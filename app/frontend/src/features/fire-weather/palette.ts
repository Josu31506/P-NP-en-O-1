import type { FireWeatherForecast, FireWeatherIndicator } from "../../types";

export function shareValidTimes(first: string[], second: string[]): boolean {
  return first.length === second.length && first.every((timestamp, index) => {
    const left = Date.parse(timestamp);
    const right = Date.parse(second[index] ?? "");
    return Number.isFinite(left) && left === right;
  });
}

/** Shared display domain across all available resolutions and forecast hours. */
export function fireWeatherDisplayRange(
  products: Array<Pick<FireWeatherForecast, "values"> | null | undefined>,
  indicator: FireWeatherIndicator,
): [number, number] | null {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  for (const product of products) {
    for (const hour of product?.values ?? []) {
      for (const cell of hour) {
        const value = cell[indicator];
        if (typeof value !== "number" || !Number.isFinite(value)) continue;
        minimum = Math.min(minimum, value);
        maximum = Math.max(maximum, value);
      }
    }
  }
  if (!Number.isFinite(minimum) || !Number.isFinite(maximum)) return null;
  if (minimum === maximum) return [minimum - 1, maximum + 1];
  return [minimum, maximum];
}
