import { Link } from "react-router-dom";
import { FlaskConical } from "lucide-react";
export function PendingModule({
  title,
  description,
  items,
  note,
}: {
  title: string;
  description: string;
  items: string[];
  note: string;
}) {
  return (
    <div className="section page">
      <p className="eyebrow">CIENCIA PARA LA CONSERVACIÓN</p>
      <h1>{title}</h1>
      <p className="intro">{description}</p>
      <div className="pending">
        <FlaskConical size={36} />
        <h2>Metodología pendiente de integración</h2>
        <p>Este módulo todavía no produce resultados científicos.</p>
        <ul>
          {items.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <p className="notice">{note}</p>
        <Link className="button" to="/monitoring">
          Explorar meteorología de demostración
        </Link>
      </div>
    </div>
  );
}
