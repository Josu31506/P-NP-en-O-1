import { useEffect, useState } from "react";
import { weatherProvider, type WeatherProvider } from "../services/providers";
import type { Resolution, WeatherForecast } from "../types";
export type ForecastState =
  | { status: "loading"; previous?: WeatherForecast }
  | { status: "error"; message: string }
  | { status: "empty" }
  | { status: "ready"; data: WeatherForecast };
export function useForecast(
  resolution: Resolution,
  provider: WeatherProvider = weatherProvider,
  retry = 0,
) {
  const [entry, setEntry] = useState<{
    resolution: Resolution;
    provider: WeatherProvider;
    retry: number;
    state: ForecastState;
  }>({ resolution, provider, retry, state: { status: "loading" } });
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    provider
      .load(resolution, controller.signal)
      .then((data) => {
        if (active)
          setEntry({
            resolution,
            provider,
            retry,
            state: data ? { status: "ready", data } : { status: "empty" },
          });
      })
      .catch((error: unknown) => {
        if (active)
          setEntry({
            resolution,
            provider,
            retry,
            state: {
              status: "error",
              message:
                error instanceof Error ? error.message : "Error desconocido",
            },
          });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [resolution, provider, retry]);
  return entry.resolution === resolution &&
    entry.provider === provider &&
    entry.retry === retry
    ? entry.state
    : ({ status: "loading", ...(entry.state.status === "ready" && entry.provider === provider ? { previous: entry.state.data } : {}) } as ForecastState);
}
