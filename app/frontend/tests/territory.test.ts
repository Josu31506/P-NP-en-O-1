import { describe, expect, it } from "vitest";
import type { Position } from "geojson";
import {
  cellIntersectsTerritory,
  cellIsFullyInsideTerritory,
  getPolygonGroups,
  pointInTerritory,
  type SernanpCollection,
} from "../src/services/territory";

function collection(coordinates: Position[][]): SernanpCollection {
  return {
    type: "FeatureCollection",
    features: [{
      type: "Feature",
      properties: { anp_codi: "PN04" },
      geometry: { type: "Polygon", coordinates },
    }],
  };
}

const square: Position[] = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]];
const cell = (boundary: Position[]) => ({ boundary });

describe("SERNANP territorial geometry", () => {
  it("detects cells wholly inside, partially intersecting, outside, and containing a protected polygon", () => {
    const groups = getPolygonGroups([collection([square])]);
    expect(cellIsFullyInsideTerritory(cell([[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]), groups)).toBe(true);
    expect(cellIntersectsTerritory(cell([[9, 9], [12, 9], [12, 12], [9, 12], [9, 9]]), groups)).toBe(true);
    expect(cellIsFullyInsideTerritory(cell([[9, 9], [12, 9], [12, 12], [9, 12], [9, 9]]), groups)).toBe(false);
    expect(cellIntersectsTerritory(cell([[12, 12], [14, 12], [14, 14], [12, 14], [12, 12]]), groups)).toBe(false);
    expect(cellIntersectsTerritory(cell([[-2, -2], [12, -2], [12, 12], [-2, 12], [-2, -2]]), groups)).toBe(true);
  });

  it("respects polygon holes when testing points and cell membership", () => {
    const hole: Position[] = [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]];
    const groups = getPolygonGroups([collection([square, hole])]);
    expect(pointInTerritory([2, 2], groups)).toBe(true);
    expect(pointInTerritory([5, 5], groups)).toBe(false);
    expect(cellIntersectsTerritory(cell([[4.2, 4.2], [5.8, 4.2], [5.8, 5.8], [4.2, 5.8], [4.2, 4.2]]), groups)).toBe(false);
    expect(cellIntersectsTerritory(cell([[3, 3], [5, 3], [5, 5], [3, 5], [3, 3]]), groups)).toBe(true);
  });
});
