import { lazy } from "react";
import { Routes, Route, Link, Navigate, useLocation } from "react-router-dom";
import { Layout } from "../layouts/Layout";
import Home from "../pages/Home";
const Explorer = lazy(() => import("../features/explorer/Explorer"));
const Science = lazy(() => import("../pages/Science"));
const Anomalies = lazy(() => import("../features/climate-anomalies/Page"));
function LegacyLayerRedirect({ layer }: { layer: "weather" | "fire" | "biodiversity" }) {
  const location = useLocation();
  const params = new URLSearchParams(location.search);
  params.set("layer", layer);
  return <Navigate replace to={`/explore?${params.toString()}`} />;
}
export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="explore" element={<Explorer />} />
        <Route path="monitoring" element={<LegacyLayerRedirect layer="weather" />} />
        <Route path="biodiversity" element={<LegacyLayerRedirect layer="biodiversity" />} />
        <Route path="science" element={<Science />} />
        <Route path="fire-weather" element={<LegacyLayerRedirect layer="fire" />} />
        <Route path="climate-anomalies" element={<Anomalies />} />
        <Route
          path="*"
          element={
            <div className="section">
              <h1>Página no encontrada</h1>
              <Link to="/">Volver al inicio</Link>
            </div>
          }
        />
      </Route>
    </Routes>
  );
}
