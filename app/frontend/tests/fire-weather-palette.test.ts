import { describe, expect, it } from "vitest";
import type { FireWeatherCellValue, FireWeatherForecast } from "../src/types";
import { fireWeatherDisplayRange, shareValidTimes } from "../src/features/fire-weather/palette";

function product(values: Array<number | null>) {
  const cells = values.map((vpdKpa) => ({
    vpdKpa, fmi: vpdKpa, sharplesF: vpdKpa,
    windSpeedMs: vpdKpa, windDirectionFromDeg: vpdKpa,
  }) satisfies FireWeatherCellValue);
  return { values: [cells] } as Pick<FireWeatherForecast, "values">;
}

describe("shared fire-weather display scales", () => {
  it("compares valid times as UTC instants despite equivalent ISO precision", () => {
    expect(shareValidTimes(["2026-12-07T05:00:00Z"], ["2026-12-07T05:00:00.000Z"])).toBe(true);
    expect(shareValidTimes(["2026-12-07T05:00:00Z"], ["2026-12-07T06:00:00Z"])).toBe(false);
  });

  it("uses one release-wide range across resolutions and all forecast hours", () => {
    const gfs = product([2, 4]);
    const f15 = product([1, 9]);
    expect(fireWeatherDisplayRange([gfs, f15], "vpdKpa")).toEqual([1, 9]);
    expect(fireWeatherDisplayRange([f15, gfs], "vpdKpa")).toEqual([1, 9]);
  });

  it("ignores missing values and returns no range if all inputs are missing", () => {
    expect(fireWeatherDisplayRange([product([null, 3])], "vpdKpa")).toEqual([2, 4]);
    expect(fireWeatherDisplayRange([product([null])], "vpdKpa")).toBeNull();
  });
});
