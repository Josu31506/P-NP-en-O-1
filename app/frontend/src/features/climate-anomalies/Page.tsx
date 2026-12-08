import { PendingModule } from "../../components/PendingModule";
export default function ClimateAnomalies() {
  return (
    <PendingModule
      title="Anomalías meteorológicas"
      description="Una comparación futura con la historia climática de cada especie."
      items={[
        "Percentiles respecto a una línea base documentada.",
        "Anomalías de temperatura, humedad relativa y velocidad del viento.",
        "Perfiles climáticos históricos y exposición multiespecie.",
      ]}
      note="Una anomalía meteorológica no implica por sí sola mortalidad, daño irreversible ni cambio del estado de conservación."
    />
  );
}
