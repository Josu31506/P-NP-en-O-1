import { chromium } from "playwright";
import AxeBuilder from "@axe-core/playwright";
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import assert from "node:assert/strict";

const base = process.env.QA_BASE_URL || "http://127.0.0.1:5175";
const out = resolve(process.env.QA_OUTPUT_DIR || "test-results");
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  ...(process.env.QA_BROWSER_EXECUTABLE_PATH ? { executablePath: process.env.QA_BROWSER_EXECUTABLE_PATH } : { channel: process.env.QA_BROWSER_CHANNEL || "msedge" }),
  headless: true,
});
const context = await browser.newContext();
const errors = [];
const results = [];
context.on("page", (page) => {
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
});
const page = await context.newPage();
page.on("pageerror", (error) => errors.push(error.message));
page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
try {
  for (const viewport of [
    { width: 1920, height: 1080 }, { width: 1440, height: 900 }, { width: 1024, height: 768 },
    { width: 768, height: 1024 }, { width: 390, height: 844 }, { width: 360, height: 800 },
  ]) {
    await page.setViewportSize(viewport);
    for (const route of ["/", "/explore?layer=weather", "/monitoring", "/fire-weather", "/biodiversity", "/science", "/climate-anomalies"]) {
      await page.goto(base + route);
      if (route !== "/") await page.locator("h1").waitFor();
      if (["/explore?layer=weather", "/monitoring", "/fire-weather", "/biodiversity"].includes(route)) {
        await page.getByRole("heading", { name: "Explorador territorial" }).waitFor();
        await page.locator(".leaflet-container").waitFor({ timeout: 20000 });
        assert.equal(await page.locator(".leaflet-container").count(), 1, "The explorer keeps one Leaflet map");
        assert.equal(await page.getByRole("group", { name: "Capa de actividad" }).getByRole("button").count(), 3, "Exactly three activity layers are exposed");
      }
      if (route === "/") {
        assert.equal(await page.getByRole("link", { name: "Ver territorio" }).getAttribute("href"), "/explore");
        assert.equal(await page.locator('.site-header nav a[href="/explore"]').count(), 1);
      }
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `Horizontal overflow ${viewport.width}px ${route}`);
      const violations = (await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze()).violations;
      results.push({ width: viewport.width, route, overflow: false, violations: violations.map((item) => ({ id: item.id, impact: item.impact, targets: item.nodes.map((node) => node.target) })) });
      if (route === "/" && [1440, 390].includes(viewport.width)) await page.screenshot({ path: resolve(out, `andesview-portada-${viewport.width}.png`), fullPage: true });
      if (["/explore?layer=weather", "/fire-weather", "/biodiversity"].includes(route)) await page.screenshot({ path: resolve(out, `explorador-${route.includes("fire") ? "incendios" : route.includes("biodiversity") ? "biodiversidad" : "meteorologia"}-${viewport.width}.png`), fullPage: true });
    }
  }

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto(base + "/explore?layer=weather");
  await page.getByRole("heading", { name: "Explorador territorial" }).waitFor();
  await page.locator(".weather-canvas").waitFor();
  await page.locator(".map-caption span").getByText(/GFS 17 × 13/).waitFor();
  await page.waitForFunction(() => (document.querySelector('[aria-label="Fecha y hora del pronóstico"]')?.options.length ?? 0) > 5);
  const validTime = page.getByLabel("Fecha y hora del pronóstico");
  await validTime.selectOption({ index: Math.min(5, (await validTime.locator("option").count()) - 1) });
  const canvas = page.locator(".weather-canvas").first();
  await canvas.evaluate((node) => { node.dataset.qaIdentity = "persistent-map-layer"; });
  const currentTime = await page.getByLabel("Fecha y hora del pronóstico").inputValue();
  await page.getByRole("button", { name: "Incendios" }).click();
  await page.getByLabel("Indicador de incendios").selectOption("vpdKpa");
  const windToggle = page.getByLabel("Mostrar flechas de viento");
  await windToggle.check();
  assert.equal(await windToggle.isChecked(), true, "Wind arrows can be enabled on the fire weather layer");
  await page.waitForFunction(() => document.querySelectorAll(".wind-arrow-icon").length > 0);
  assert((await page.locator(".wind-arrow-icon").count()) < 221, "Territorial view limits wind arrows to cells within Huascarán");
  assert.equal(await page.locator(".leaflet-container").count(), 1);
  assert.equal(await page.locator(".weather-canvas").first().getAttribute("data-qa-identity"), "persistent-map-layer");
  assert.equal(await page.getByLabel("Fecha y hora del pronóstico").inputValue(), currentTime, "UTC valid time is retained while switching activity");
  const mapBox = await page.locator(".weather-map").boundingBox();
  await page.mouse.click(mapBox.x + mapBox.width / 2, mapBox.y + mapBox.height / 2);
  await page.waitForFunction(() => document.querySelector(".selected-sector-panel h2")?.textContent?.startsWith("gfs-") === true);
  await page.getByText(/VPD .* FMI .* F /).waitFor();
  await page.screenshot({ path: resolve(out, "explorador-incendios-operativo.png"), fullPage: true });
  await page.getByRole("button", { name: "Biodiversidad" }).click();
  await page.getByLabel("Especie de biodiversidad").waitFor();
  await page.getByLabel("Especie de biodiversidad").selectOption({ index: 0 });
  await page.getByText(/Presencia documentada/).waitFor();
  assert.equal(await page.locator(".leaflet-container").count(), 1);
  await page.screenshot({ path: resolve(out, "explorador-biodiversidad-operativo.png"), fullPage: true });
  await page.getByRole("button", { name: "Meteorología" }).click();
  await page.getByLabel("Variable meteorológica").selectOption("humidity");
  const sharedTimeBeforeModelChange = await page.getByLabel("Fecha y hora del pronóstico").inputValue();
  const ai = page.getByLabel("Modelo meteorológico");
  if (await ai.locator("option[value=ai]").isEnabled()) {
    await ai.selectOption("ai");
    await page.getByText(/WRF 70 × 35/).waitFor();
    const slopeToggle = page.getByLabel("Mostrar pendiente topográfica");
    await slopeToggle.waitFor();
    await slopeToggle.check();
    assert.equal(await slopeToggle.isChecked(), true, "Official terrain slope can be enabled on F15");
    assert.equal(Date.parse(await page.getByLabel("Fecha y hora del pronóstico").inputValue()), Date.parse(sharedTimeBeforeModelChange), "Model change keeps the selected UTC valid time");
    assert.match(await page.locator(".selected-sector-panel h2").innerText(), /^wrf-/, "Selected geographic sector maps to the corresponding WRF cell");
    assert.equal(await canvas.getAttribute("data-qa-identity"), "persistent-map-layer", "Model change does not remount the map");
    assert.equal(await page.locator(".leaflet-container").count(), 1);
    await page.screenshot({ path: resolve(out, "explorador-f15-operativo.png"), fullPage: true });
  }
  await page.setViewportSize({ width: 390, height: 844 });
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Explorer mobile horizontal overflow");
  await page.screenshot({ path: resolve(out, "explorador-movil.png"), fullPage: true });
  const finalAxe = (await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze()).violations;
  results.push({ width: 390, route: "/explore · interacción", overflow: false, violations: finalAxe.map((item) => ({ id: item.id, impact: item.impact, targets: item.nodes.map((node) => node.target) })) });
  await page.goto(base + "/monitoring");
  await page.waitForURL(/\/explore\?layer=weather/);
  assert.match(page.url(), /\/explore\?layer=weather/);
  await page.goto(base + "/fire-weather?species=puya-raimondii");
  await page.waitForURL(/\/explore\?/);
  assert.match(page.url(), /\/explore\?species=puya-raimondii&layer=fire/);
  assert.equal(errors.length, 0, JSON.stringify(errors));
  writeFileSync(resolve(out, "browser-report.json"), JSON.stringify({ results, errors, interactionChecks: "One persistent map across activity layers; legacy routes; GFS/F15 availability; UTC timestamp retention; biodiversity species selection; sector panel; optional wind vectors; F15 terrain slope; responsive screenshots.", dataTimestamp: sharedTimeBeforeModelChange }, null, 2));
  assert.equal(results.flatMap((item) => item.violations).length, 0, "Accessibility violations in test-results/browser-report.json");
  console.log(`PASS: ${results.length} responsive route checks; one persistent map; 0 Axe violations; screenshots saved to ${out}`);
} finally {
  await browser.close();
}
