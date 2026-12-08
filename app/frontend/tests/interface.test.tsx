import { it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { readFileSync } from "node:fs";
import { App } from "../src/app/App";
import Monitoring from "../src/pages/Monitoring";
import { parseForecast } from "../src/features/weather/schema";
import type { WeatherProvider } from "../src/services/providers";
vi.mock("../src/features/map/WeatherMap", () => ({
  WeatherMap: ({
    variable,
    time,
    forecast,
  }: {
    variable: string;
    time: number;
    forecast: { metadata: { resolution: string } } | null;
  }) => (
    <div data-testid="map-contract">
      {variable}|{time}|{forecast?.metadata.resolution}
    </div>
  ),
}));
vi.mock("../src/features/fire-weather/FireWeatherMap", () => ({
  FireWeatherMap: () => <div data-testid="fire-weather-map" />,
}));
const fixture = (r: string) =>
  parseForecast(
    JSON.parse(
      readFileSync(process.cwd() + "/public/data/demo/" + r + ".json", "utf8"),
    ),
  );
it("navega el mapa de producto y mantiene rutas no principales disponibles", async () => {
  const view = render(
    <MemoryRouter>
      <App />
    </MemoryRouter>,
  );
  expect(screen.getByRole("heading", { name: /Andes\s*View/ })).toBeVisible();
  expect(screen.getByText(/Guardianes de nuestra/, { selector: ".hero-tagline" })).toBeVisible();
  expect(screen.queryByText("CONSERVACIÓN ANTICIPATIVA")).not.toBeInTheDocument();
  expect(screen.queryByText("INTELIGENCIA METEOROLÓGICA PARA LA CONSERVACIÓN")).not.toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Ver territorio" })).toHaveAttribute("href", "/explore");
  expect(screen.getByRole("link", { name: "Ver guía" })).toHaveAttribute("href", "/science");
  expect(screen.getByRole("link", { name: "Explorar territorio" })).toBeVisible();
  expect(screen.getByRole("link", { name: "Guía" })).toBeVisible();
  expect(screen.queryByRole("link", { name: "Incendios" })).not.toBeInTheDocument();
  expect(screen.queryByRole("link", { name: "Biodiversidad" })).not.toBeInTheDocument();
  expect(screen.queryByRole("link", { name: "Anomalías" })).not.toBeInTheDocument();
  await userEvent.click(screen.getByRole("link", { name: "Explorar territorio" }));
  expect(await screen.findByRole("heading", { name: "Explorador territorial" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Meteorología" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Incendios" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Biodiversidad" })).toBeVisible();
  view.unmount();
  render(<MemoryRouter initialEntries={["/climate-anomalies"]}><App /></MemoryRouter>);
  expect(
    await screen.findByRole("heading", {
      name: "Anomalías meteorológicas",
      level: 1,
    }),
  ).toBeVisible();
  view.unmount();
  render(<MemoryRouter initialEntries={["/science"]}><App /></MemoryRouter>);
  expect(await screen.findByRole("heading", { name: /Leer el mapa/ })).toBeVisible();
});
it("cambia variable, resolución y tiempo sin remontar el mapa", async () => {
  const provider: WeatherProvider = { load: vi.fn(async (r) => fixture(r)) };
  render(<Monitoring provider={provider} />);
  await userEvent.selectOptions(screen.getByLabelText("Modo de datos"), "demo");
  await userEvent.click(screen.getByRole("button", { name: "IA demo · 3 km" }));
  await screen.findByText(/2.450 celdas/);
  const map = screen.getByTestId("map-contract");
  await userEvent.selectOptions(
    screen.getByLabelText("Variable meteorológica"),
    "humidity",
  );
  expect(map).toHaveTextContent("humidity");
  await userEvent.click(screen.getByRole("button", { name: "GFS demo · 27 km" }));
  await screen.findByText(/221 celdas/);
  expect(screen.getByTestId("map-contract")).toBe(map);
  fireEvent.change(screen.getByLabelText("Hora de pronóstico"), {
    target: { value: "4" },
  });
  expect(map).toHaveTextContent("humidity|4|gfs");
  await userEvent.selectOptions(
    screen.getByLabelText("Fecha y hora · Perú (UTC−5)"),
    fixture("gfs").metadata.validTimes[8],
  );
  expect(map).toHaveTextContent("humidity|8|gfs");
});
it("consulta valores de celda por teclado", async () => {
  render(<Monitoring provider={{ load: async () => fixture("ai") }} />);
  await screen.findByText(/2.450 celdas/);
  fireEvent.change(screen.getByLabelText("Índice de celda"), {
    target: { value: "1" },
  });
  expect(screen.getByText(/Centro:/)).toBeVisible();
  expect(screen.getByText(/ai-0-0/)).toBeVisible();
});
it("muestra carga, vacío y error recuperable", async () => {
  const load = vi
    .fn()
    .mockResolvedValueOnce(null)
    .mockRejectedValueOnce(new Error("Archivo corrupto"))
    .mockResolvedValueOnce(fixture("gfs"));
  render(<Monitoring provider={{ load }} />);
  expect(screen.getByText("Cargando datos meteorológicos…")).toBeVisible();
  await screen.findByText("Sin datos para esta resolución.");
  await userEvent.selectOptions(screen.getByLabelText("Modo de datos"), "demo");
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Archivo corrupto",
  );
  await userEvent.click(screen.getByRole("button", { name: "Reintentar" }));
  await screen.findByText(/221 celdas/);
});
it("ignora respuestas tardías de resoluciones anteriores", async () => {
  let resolveOld: (value: ReturnType<typeof fixture>) => void = () => {};
  const provider: WeatherProvider = {
    load: (r) =>
      r === "ai"
        ? new Promise((resolve) => {
            resolveOld = resolve;
          })
        : Promise.resolve(fixture("gfs")),
  };
  render(<Monitoring provider={provider} />);
  await userEvent.selectOptions(screen.getByLabelText("Modo de datos"), "demo");
  await userEvent.click(screen.getByRole("button", { name: "IA demo · 3 km" }));
  await userEvent.click(screen.getByRole("button", { name: "GFS demo · 27 km" }));
  await screen.findByText(/221 celdas/);
  resolveOld(fixture("ai"));
  await waitFor(() =>
    expect(screen.getByTestId("map-contract")).toHaveTextContent("gfs"),
  );
});

it("identifica visiblemente los datos desactualizados", async () => {
  vi.spyOn(Date, "now").mockReturnValue(Date.parse("2027-01-01T00:00:00Z"));
  render(<Monitoring provider={{ load: async () => fixture("ai") }} />);
  expect(await screen.findByText(/Datos desactualizados/)).toBeVisible();
});
