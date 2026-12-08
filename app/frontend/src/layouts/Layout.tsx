import { Suspense, useEffect, useRef, useState } from "react";
import { NavLink, Outlet, Link, useLocation } from "react-router-dom";
import { Menu, X } from "lucide-react";
import { AndesMark } from "../components/AndesMark";
const links = [
  ["/", "Inicio"],
  ["/explore", "Explorar territorio"],
  ["/science", "Guía"],
];
export function Layout() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const main = useRef<HTMLElement>(null);
  useEffect(() => {
    window.scrollTo(0, 0);
    main.current?.focus();
    const sectionTitles: Record<string, string> = {
      "/": "Guardianes de nuestra riqueza natural",
      "/monitoring": "Meteorología",
      "/explore": "Explorar territorio",
      "/fire-weather": "Incendios",
      "/biodiversity": "Biodiversidad",
      "/science": "Guía",
      "/climate-anomalies": "Anomalías climáticas",
    };
    document.title = `${sectionTitles[location.pathname] ?? "Territorio"} · AndesView`;
  }, [location.pathname]);
  return (
    <>
      <a href="#main" className="skip-link">
        Saltar al contenido
      </a>
      <header className={`site-header${location.pathname === "/" ? " is-home-header" : ""}`}>
        <Link to="/" className="brand" onClick={() => setOpen(false)}>
          <AndesMark className="brand-mark" />
          <span className="brand-name">Andes<span className="brand-accent">View</span></span>
        </Link>
        <button
          className="menu-toggle"
          aria-label={open ? "Cerrar menú" : "Abrir menú"}
          aria-expanded={open}
          aria-controls="main-nav"
          onClick={() => setOpen(!open)}
        >
          {open ? <X /> : <Menu />}
        </button>
        <nav
          id="main-nav"
          aria-label="Navegación principal"
          className={open ? "open" : ""}
        >
          {links.map(([to, label]) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              onClick={() => setOpen(false)}
            >
              {label}
            </NavLink>
          ))}
        </nav>
      </header>
      <main id="main" tabIndex={-1} ref={main}>
        <Suspense
          fallback={
            <p role="status" className="section">
              Cargando sección…
            </p>
          }
        >
          <Outlet />
        </Suspense>
      </main>
      <footer>
        <Link to="/" className="brand footer-brand">
          <AndesMark className="brand-mark" />
          <span className="brand-name">Andes<span className="brand-accent">View</span></span>
        </Link>
        <p>Guardianes de nuestra riqueza natural.</p>
        <span>Prototipo de desarrollo · Hackathon IA PUCP 2026</span>
        <Link to="/science">Alcance y fuentes</Link>
      </footer>
    </>
  );
}
