import { Link } from "react-router-dom";

export default function Home() {
  return (
    <section className="home-hero" aria-labelledby="home-title">
      <img
        className="hero-photograph"
        src="/assets/cordillera-blanca-provisional.webp"
        alt="Paisaje altoandino de la Cordillera Blanca, con cumbres nevadas, laderas rocosas y cielo con nubes"
        fetchPriority="high"
      />
      <div className="hero-copy">
        <h1 id="home-title">Andes<span>View</span></h1>
        <p className="hero-tagline">Guardianes de nuestra<br /><em>riqueza natural.</em></p>
        <div className="hero-actions">
            <Link className="button hero-primary" to="/explore">Ver territorio</Link>
          <Link className="button hero-secondary" to="/science">Ver guía</Link>
        </div>
      </div>
    </section>
  );
}
