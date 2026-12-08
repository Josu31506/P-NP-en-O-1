import { Link } from "react-router-dom";
import { ArrowUpRight, BookOpen, CloudSun, Flame, Leaf, Map, ShieldAlert } from "lucide-react";

const topics = [
  ["Pronóstico", "#pronostico"],
  ["Modelo", "#modelo"],
  ["Indicadores", "#indicadores"],
  ["Biodiversidad", "#biodiversidad"],
  ["Límites", "#limites"],
] as const;

export default function Science() {
  return (
    <div className="guide-page">
      <header className="guide-hero">
        <p className="eyebrow">GUÍA DE CAMPO · TRANSPARENCIA</p>
        <h1>Leer el mapa.<br /><em>Entender sus límites.</em></h1>
        <p>Una guía breve para interpretar el pronóstico y los indicadores antes de priorizar observación en terreno.</p>
        <nav aria-label="Secciones de la guía" className="guide-index">{topics.map(([label, href], i) => <a key={href} href={href}><span>0{i + 1}</span>{label}</a>)}</nav>
      </header>

      <main className="guide-content">
        <section className="guide-section" aria-labelledby="explorador-guia">
          <span className="guide-symbol"><Map aria-hidden="true" /></span><div><p className="eyebrow">EXPLORADOR TERRITORIAL</p><h2 id="explorador-guia">Una sola vista para territorio, clima y registros.</h2>
            <p>En <strong>Explorar territorio</strong>, cambia Meteorología, Incendios y Biodiversidad sin desmontar el mapa. La vista territorial recorta el dibujo meteorológico con límites oficiales de SERNANP; las celdas conservan su geometría e índices originales. Si esos límites no cargan, el mapa informa la incidencia y permite usar la cobertura completa del modelo.</p>
            <p>El panel Sectores para revisar ordena, cuando hay datos, las celdas territoriales por el índice F existente para una misma hora. Es una comparación relativa reproducible, no un umbral, una probabilidad ni una alerta. Los datos ausentes quedan excluidos y no se cuentan como condiciones favorables.</p>
            <p>Los registros GBIF se asocian a celdas solo cuando las reglas de incertidumbre y publicabilidad lo permiten. Una celda sin registros no demuestra ausencia de la especie; las coordenadas de observación se mantienen protegidas.</p>
            <Link className="inline-link" to="/explore">Abrir explorador territorial <ArrowUpRight size={15} /></Link>
          </div>
        </section>
        <section id="pronostico" className="guide-section">
          <span className="guide-symbol"><CloudSun aria-hidden="true" /></span><div><p className="eyebrow">01 · METEOROLOGÍA</p><h2>Una guía horaria para explorar condiciones.</h2>
            <p>La fuente disponible es GFS global entregado por Open-Meteo. Temperatura se expresa en °C, humedad relativa en %, componentes de viento en m/s. Los valores y tiempos pertenecen a la corrida meteorológica indicada en los metadatos.</p>
            <p>El tiempo interno se conserva en UTC; la interfaz lo presenta en hora de Perú (UTC−5). Revisa fecha de descarga y periodo de validez para confirmar qué corrida observas.</p>
            <Link className="inline-link" to="/explore?layer=weather">Abrir explorador meteorológico <ArrowUpRight size={15} /></Link>
          </div>
        </section>

        <section id="modelo" className="guide-section">
          <span className="guide-symbol"><Map aria-hidden="true" /></span><div><p className="eyebrow">02 · ESCALA Y MODELO</p><h2>Dos grillas con roles distintos.</h2>
            <div className="grid-facts"><article><small>GFS · OFICIAL</small><strong>17 × 13</strong><p>221 centros meteorológicos y celdas reconstruidas desde la geometría oficial.</p></article><article><small>WRF · SALIDA F15</small><strong>70 × 35</strong><p>2450 centros derivados del dataset de referencia. F15 se identifica como preliminar.</p></article></div>
            <p>La grilla F15 no demuestra mayor precisión por ofrecer más celdas. La versión visible depende de los artefactos publicados; consulta su manifiesto y estado antes de usarla. No hay afirmación de superioridad frente a GFS.</p>
          </div>
        </section>

        <section id="indicadores" className="guide-section">
          <span className="guide-symbol"><Flame aria-hidden="true" /></span><div><p className="eyebrow">03 · TIEMPO Y FUEGO</p><h2>Condiciones atmosféricas, no una predicción de incendio.</h2>
            <p>VPD expresa el déficit de presión de vapor en kPa. FMI y el índice F de Sharples son indicadores empíricos derivados de temperatura, humedad y viento. Sus salidas no son probabilidades de ignición, severidad, propagación o daño.</p>
            <p>Los índices no tienen umbrales calibrados localmente para los Andes. Su lectura requiere contexto, observación de campo y criterio técnico; el producto no emite niveles oficiales de peligro.</p>
            <Link className="inline-link" to="/explore?layer=fire">Abrir indicadores meteorológicos <ArrowUpRight size={15} /></Link>
          </div>
        </section>

        <section id="biodiversidad" className="guide-section">
          <span className="guide-symbol"><Leaf aria-hidden="true" /></span><div><p className="eyebrow">04 · ESPECIES</p><h2>Un registro no equivale a una población.</h2>
            <p>Los registros proceden de fuentes documentadas como GBIF y se filtran con reglas de incertidumbre y publicabilidad. Solo se asocian espacialmente cuando su incertidumbre es compatible con la celda completa. No representan abundancia, presencia actual ni distribución exhaustiva.</p>
            <p>La exposición meteorológica resume coincidencias espaciales con indicadores continuos; no estima efectos biológicos ni cambia una categoría de conservación.</p>
            <Link className="inline-link" to="/explore?layer=biodiversity">Abrir biodiversidad <ArrowUpRight size={15} /></Link>
          </div>
        </section>

        <section id="limites" className="guide-section guide-limits">
          <span className="guide-symbol"><ShieldAlert aria-hidden="true" /></span><div><p className="eyebrow">05 · LÍMITES DE USO</p><h2>Explorar señales. Confirmar en terreno.</h2>
            <ul><li>El pronóstico depende de una fuente externa y puede no estar disponible o quedar obsoleto.</li><li>El historial HDF no está disponible mientras no haya un conjunto histórico verificable.</li><li>F15 es preliminar; no sustituye GFS ni demuestra una mejora validada.</li><li>Las capas no son alertas oficiales, diagnósticos de salud ecosistémica ni predicciones de impactos.</li><li>Las anomalías climáticas aún no están implementadas.</li></ul>
            <p className="source-note"><BookOpen size={16} aria-hidden="true" />Referencias y trazabilidad científica: <a href="https://doi.org/10.1071/WF08053">Sharples et al. (2009)</a>, <a href="https://doi.org/10.1038/s41467-022-34966-3">Zubieta et al. (2022)</a> y <a href="https://www.gbif.org/">GBIF</a>. El detalle de ecuaciones, unidades, funciones y pruebas se documenta en el repositorio.</p>
          </div>
        </section>
      </main>
      <div className="guide-footer"><p>Usa esta herramienta para orientar preguntas, registrar cambios y contrastar condiciones.</p><Link className="button" to="/monitoring">Volver al mapa <ArrowUpRight size={17} /></Link></div>
    </div>
  );
}
