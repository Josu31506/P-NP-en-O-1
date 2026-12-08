import type { WeatherVariable } from "../../types";
export const scales: Record<
  WeatherVariable,
  { label: string; unit: string; min: number; max: number; colors: string[] }
> = {
  temperature: {
    label: "Temperatura",
    unit: "°C",
    min: -15,
    max: 30,
    colors: ["#343e90", "#477db4", "#79b7bf", "#e8df98", "#de984e", "#ac343d"],
  },
  humidity: {
    label: "Humedad relativa",
    unit: "%",
    min: 0,
    max: 100,
    colors: ["#eee4b4", "#a9d5c5", "#65b1b6", "#377e9b", "#25466c"],
  },
  windSpeed: {
    label: "Velocidad del viento",
    unit: "m/s",
    min: 0,
    max: 25,
    colors: ["#e4eee2", "#98c9b7", "#52a5a6", "#5173a2", "#603a86"],
  },
  windDirection: {
    label: "Dirección del viento",
    unit: "°",
    min: 0,
    max: 360,
    colors: ["#ad4f46", "#ad9340", "#4e926b", "#467da5", "#7b5a9b", "#ad4f46"],
  },
};
export function colorFor(value: number | null, variable: WeatherVariable) {
  if (value === null) return "#8b9393";
  const s = scales[variable];
  return s.colors[
    Math.min(
      s.colors.length - 1,
      Math.floor(
        Math.max(0, Math.min(1, (value - s.min) / (s.max - s.min))) *
          s.colors.length,
      ),
    )
  ];
}
