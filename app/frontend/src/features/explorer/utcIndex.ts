/** Match valid times by instant, not by serialized ISO precision/format. */
export function utcIndex(times: string[], target: string): number {
  const targetInstant = Date.parse(target);
  if (!Number.isFinite(targetInstant)) return -1;
  return times.findIndex((time) => Date.parse(time) === targetInstant);
}
