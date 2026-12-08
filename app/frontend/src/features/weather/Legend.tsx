import type { WeatherVariable } from "../../types";
import { scales } from "./palette";
export function Legend({ variable }: { variable: WeatherVariable }) {
  const s = scales[variable];
  return (
    <div className="legend" aria-label="Leyenda meteorológica">
      <div className="legend-title">
        <strong>{s.label}</strong>
        <span>{s.unit}</span>
      </div>
      <div className="legend-ramp">
        {s.colors.map((c, i) => (
          <span key={i} style={{ background: c }} />
        ))}
      </div>
      <div className="legend-labels">
        <span>{s.min}</span>
        <span>{(s.min + s.max) / 2}</span>
        <span>{s.max}</span>
      </div>
      <small>Escala fija compartida GFS / IA. Extremos saturados.</small>
      <small>
        ▧ Gris rayado: sin dato
        {variable === "windDirection"
          ? " o viento en calma. Dirección de procedencia: 0° N · 90° E · 180° S · 270° O."
          : "."}
      </small>
    </div>
  );
}
