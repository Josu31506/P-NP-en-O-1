import { describe, expect, it } from "vitest";
import { rankAttentionSectors } from "../src/features/explorer/rankSectors";
import { utcIndex } from "../src/features/explorer/utcIndex";
import type { FireWeatherCellValue } from "../src/types";

const row = (sharplesF: number | null): FireWeatherCellValue => ({ vpdKpa: 1, fmi: 1, sharplesF, windSpeedMs: 2, windDirectionFromDeg: 90 });

describe("priorización transparente de celdas", () => {
  it("ordena valores válidos del territorio y desempata por índice", () => {
    expect(rankAttentionSectors([row(3), row(8), row(null), row(8)], new Set([0, 1, 2, 3]))).toEqual([
      { cellIndex: 1, score: 8 }, { cellIndex: 3, score: 8 }, { cellIndex: 0, score: 3 },
    ]);
  });
  it("omite celdas fuera del territorio y valores ausentes", () => {
    expect(rankAttentionSectors([row(100), row(2), row(null)], new Set([1, 2]))).toEqual([{ cellIndex: 1, score: 2 }]);
  });
});

describe("sincronización de tiempo UTC", () => {
  it("reconoce el mismo instante aunque cambie la precisión ISO", () => {
    expect(utcIndex(["2026-12-07T05:00:00Z", "2026-12-07T10:00:00Z"], "2026-12-07T10:00:00.000Z")).toBe(1);
  });
  it("devuelve -1 cuando la hora no existe o no se puede interpretar", () => {
    expect(utcIndex(["2026-12-07T05:00:00Z"], "2026-12-07T06:00:00Z")).toBe(-1);
    expect(utcIndex(["2026-12-07T05:00:00Z"], "invalid")).toBe(-1);
  });
});
