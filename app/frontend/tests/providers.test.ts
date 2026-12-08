import { it, expect, vi } from "vitest";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import {
  StaticWeatherProvider,
  StaticBiodiversityProvider,
  LiveWeatherProvider,
} from "../src/services/providers";
const sha256 = (value: unknown) =>
  createHash("sha256").update(JSON.stringify(value)).digest("hex");
const jsonResponse = (data: unknown) => {
  const bytes = Buffer.from(JSON.stringify(data));
  return {
    ok: true,
    json: async () => data,
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
  };
};
it("carga y valida JSON de meteorología", async () => {
  const data = JSON.parse(
    readFileSync(process.cwd() + "/public/data/demo/gfs.json", "utf8"),
  );
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue({ ok: true, json: async () => data }),
  );
  expect(
    (await new StaticWeatherProvider().load("gfs"))?.metadata.resolution,
  ).toBe("gfs");
  await expect(new StaticWeatherProvider().load("ai")).rejects.toThrow(
    "resolución",
  );
  vi.unstubAllGlobals();
});
it("propaga fallos HTTP", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 404 }));
  await expect(new StaticWeatherProvider().load("gfs")).rejects.toThrow("404");
  vi.unstubAllGlobals();
});
it("representa respuesta vacía", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue({ ok: true, json: async () => null }),
  );
  expect(await new StaticWeatherProvider().load("gfs")).toBeNull();
  vi.unstubAllGlobals();
});
it("rechaza archivo inválido", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) }),
  );
  await expect(new StaticWeatherProvider().load("gfs")).rejects.toThrow();
  vi.unstubAllGlobals();
});
it("valida catálogo multiespecie", async () => {
  const data = JSON.parse(
    readFileSync(process.cwd() + "/public/data/demo/species.json", "utf8"),
  );
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue({ ok: true, json: async () => data }),
  );
  expect(
    (await new StaticBiodiversityProvider().catalog())[0].scientificName,
  ).toBe("Puya raimondii");
  vi.unstubAllGlobals();
});
it("mantiene el modo live separado y no acepta un fixture simulado", async () => {
  const live = JSON.parse(
    readFileSync(process.cwd() + "/public/data/demo/gfs.json", "utf8"),
  );
  live.metadata.simulated = false;
  live.metadata.generatedAt = "2026-12-05T06:00:00.000Z";
  live.metadata.downloadedAt = "2026-12-05T06:00:00.000Z";
  live.metadata.validTimes = Array.from({ length: live.values.length }, (_, i) =>
    new Date(Date.parse("2026-12-05T06:00:00.000Z") + i * 3600000).toISOString(),
  );
  const unavailable = { availability: { gfs: true, ai: false }, files: { "gfs.json": sha256(live) } };
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(jsonResponse(unavailable))
    .mockResolvedValueOnce(jsonResponse(unavailable))
    .mockResolvedValueOnce(jsonResponse(live)));
  const provider = new LiveWeatherProvider();
  expect(await provider.load("ai")).toBeNull();
  expect((await provider.load("gfs"))?.metadata.simulated).toBe(false);
  const tamperedManifest = { ...unavailable, files: { "gfs.json": "0".repeat(64) } };
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(jsonResponse(tamperedManifest))
    .mockResolvedValueOnce(jsonResponse(live)));
  await expect(provider.load("gfs")).rejects.toThrow("SHA-256");
  const simulated = { ...live, metadata: { ...live.metadata, simulated: true } };
  const invalidManifest = { availability: { gfs: true }, files: { "gfs.json": sha256(simulated) } };
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(jsonResponse(invalidManifest))
    .mockResolvedValueOnce(jsonResponse(simulated)));
  await expect(provider.load("gfs")).rejects.toThrow("no contiene un pronóstico GFS real");
  vi.unstubAllGlobals();
});

it("carga solo el release activo y verifica el hash de su pronóstico", async () => {
  const live = JSON.parse(readFileSync(process.cwd() + "/public/data/demo/gfs.json", "utf8"));
  live.metadata.simulated = false;
  live.metadata.generatedAt = "2026-12-06T23:00:00.000Z";
  live.metadata.downloadedAt = live.metadata.generatedAt;
  live.metadata.validTimes = Array.from({ length: live.values.length }, (_, i) =>
    new Date(Date.parse(live.metadata.generatedAt) + i * 3600000).toISOString(),
  );
  const root = {
    datasetId: live.metadata.forecastId,
    activeRelease: "releases/release-test-1",
    availability: { gfs: true, ai: false },
    files: { "gfs.json": sha256(live) },
  };
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(jsonResponse(root))
    .mockResolvedValueOnce(jsonResponse(live));
  vi.stubGlobal("fetch", fetchMock);
  expect((await new LiveWeatherProvider().load("gfs"))?.metadata.simulated).toBe(false);
  expect(fetchMock.mock.calls[1]![0]).toContain("/releases/release-test-1/gfs.json");
  vi.unstubAllGlobals();
});

it("habilita IA live según el manifiesto y verifica su procedencia", async () => {
  const ai = JSON.parse(readFileSync(process.cwd() + "/public/data/demo/ai.json", "utf8"));
  ai.metadata.simulated = false;
  ai.metadata.modelStatus = "provisional";
  ai.metadata.inferenceAt = "2026-12-05T08:00:00.000Z";
  ai.metadata.inferenceRunId = "run-test-1";
  ai.metadata.sourceForecastId = "gfs-current";
  ai.metadata.modelCheckpointSha256 = "a".repeat(64);
  ai.metadata.trainingRevision = "debaf72";
  ai.metadata.modelArchitecture = "test-adapter";
  ai.metadata.modelVersion = "TestModel@1.0";
  const manifest = {
    datasetId: "gfs-current",
    availability: { gfs: true, ai: true },
    files: { "ai.json": sha256(ai), "gfs.json": sha256({ metadata: { forecastId: "gfs-current", simulated: false } }) },
    ai: { forecastId: ai.metadata.forecastId, sourceForecastId: "gfs-current", runId: "run-test-1", model: "TestModel", version: "1.0", status: "provisional" },
  };
  const provider = new LiveWeatherProvider();
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(jsonResponse(manifest))
    .mockResolvedValueOnce(jsonResponse(ai))
    .mockResolvedValueOnce(jsonResponse({ metadata: { forecastId: "gfs-current", simulated: false } })));
  expect(await provider.availability()).toEqual({ gfs: true, ai: true });
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(jsonResponse(manifest))
    .mockResolvedValueOnce(jsonResponse(ai))
    .mockResolvedValueOnce(jsonResponse({ metadata: { forecastId: "gfs-current", simulated: false } })));
  expect((await provider.load("ai"))?.metadata.sourceForecastId).toBe("gfs-current");
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(jsonResponse({ ...manifest, datasetId: "newer-gfs" }))
    .mockResolvedValueOnce(jsonResponse(ai))
    .mockResolvedValueOnce(jsonResponse({ metadata: { forecastId: "gfs-current", simulated: false } })));
  await expect(provider.load("ai")).rejects.toThrow("no coincide con la ejecución");
  vi.unstubAllGlobals();
});
