import type { FireWeatherCellValue } from "../../types";

/** Rank valid cells by the existing Sharples F index for one selected hour.
 * This is an ordinal comparison, never a probability or danger threshold. */
export function rankAttentionSectors(values: FireWeatherCellValue[], allowed: ReadonlySet<number>, limit = 5) {
  return values.flatMap((value, cellIndex) => {
    const score = value.sharplesF;
    return allowed.has(cellIndex) && score !== null && Number.isFinite(score) ? [{ cellIndex, score }] : [];
  }).sort((a, b) => b.score - a.score || a.cellIndex - b.cellIndex).slice(0, limit);
}
