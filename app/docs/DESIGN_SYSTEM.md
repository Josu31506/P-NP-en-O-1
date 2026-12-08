# AndesView — identidad visual y sistema de interacción

## Dirección

**AndesView — Guardianes de nuestra riqueza natural.** Una portada editorial presenta el territorio; las herramientas de mapa continúan densas, directas y orientadas a la vigilancia operativa; y la guía explica fuentes, unidades, procedencia y límites antes de interpretar una capa. La interfaz está escrita para guardaparques y equipos de conservación que necesitan localizar una ventana horaria, consultar una celda y contrastar su información.

La identidad combina marfil mineral, verde bosque, arena altoandina y tipografía editorial. Los colores meteorológicos permanecen reservados a escalas de datos; el verde no representa peligro. La portada emplea una fotografía proporcionada por el usuario, conservada como recurso local provisional hasta verificar sus derechos. La ilustración SVG de paisaje y la puya existentes se identifican como conceptuales, no cartográficas ni fotográficas.

## Portada

- Wordmark AndesView con símbolo SVG de montañas andinas minimalistas a la izquierda (`frontend/public/andesview-mark.svg`, implementado en UI como SVG inline para adaptar su color). El encabezado de inicio es transparente sobre la fotografía; en las vistas interiores mantiene superficie clara y contraste operativo.
- Lema: **Guardianes de nuestra riqueza natural.**
- Hero a altura completa del viewport con fotografía panorámica, `object-fit: cover` y oscurecimiento progresivo desde la izquierda. El contenido se limita a marca, lema y accesos directos.
- Acción principal verde natural `#587B39` a `/monitoring`; acción secundaria transparente con borde blanco a `/science`. Ambas tienen foco visible y objetivo táctil mínimo de 44 px.
- El menú activo se indica con una línea inferior. En móvil se convierte en un menú compacto con botón accesible y rutas existentes.
- La imagen `frontend/public/assets/cordillera-blanca-provisional.webp` fue optimizada desde una referencia entregada por el usuario. Su origen y autorización se registran en `docs/ASSETS_AND_LICENSES.md`; no publicar el recurso hasta confirmar licencia y titularidad.

## Principios de UX

1. **Orientación antes que densidad:** cinco destinos principales: Inicio, Meteorología, Incendios, Biodiversidad y Guía. Anomalías conserva su ruta directa, pero no aparece en la navegación primaria mientras no esté implementada.
2. **Mapa y tiempo son la unidad operativa:** priorizar mapa, vigencia y hora seleccionada; controles con etiquetas visibles y toque de al menos 44 px.
3. **Procedencia visible:** separar GFS real, F15 preliminar y demostración. Demostración requiere selección explícita. El estado “no disponible” explica el recurso ausente y no reemplaza datos por simulaciones.
4. **Grillas distintas:** GFS 17 × 13 y WRF/F15 70 × 35 mantienen sus geometrías y procedencia; no se insinúa interpolación o equivalencia espacial.
5. **Cautela científica:** VPD, FMI y F de Sharples son indicadores atmosféricos; no alertan, predicen ignición/propagación ni acreditan impacto biológico. La incertidumbre de GBIF y la ausencia de HDF o IA validada se explicitan.
6. **Accesible por teclado y móvil:** foco visible, navegación semántica, controles con nombre, reducción de movimiento y lectura refluida sin desplazamiento horizontal.

## Tokens

| Token | Valor | Uso |
|---|---|---|
| `--canvas` | `#f4f3ed` | Fondo mineral general |
| `--surface` | `#fffefa` | Paneles y navegación |
| `--surface-muted` | `#e9eee7` | Superficies de apoyo |
| `--forest` | `#173C32` | Acción primaria y enlaces |
| `--green-natural` | `#587B39` | Acción principal del hero |
| `--sand` | `#D6BF96` | Acento editorial de marca |
| `--marfil` | `#F6F5EF` | Fondo mineral general |
| `--graphite` | `#202925` | Texto principal |
| `--forest-deep` | `#102E27` | Superficie de cierre |
| `--ink` | `#233b32` | Texto principal |
| `--muted` | `#52635a` | Texto de apoyo |
| `--line` | `#d5ddd3` | Separadores |
| `--line-strong` | `#b8c7b8` | Límites interactivos/secciones |
| `--clay` | `#8c4f31` | Acento editorial y numeración |
| `--focus` | `#975a2a` | Contorno de foco |

## Tipografía y ritmo

- UI y lectura técnica: Manrope Variable autoalojada desde Fontsource (`OFL-1.1`), con Segoe UI como respaldo.
- Titulares y lema editorial: Source Serif 4 Variable autoalojada desde Fontsource (`OFL-1.1`), con Georgia como respaldo.
- Eyebrow: 0.65–0.75 rem, mayúsculas espaciadas; limitar su uso a categoría o procedencia.
- Cuerpo de guía: 1.0–1.08 rem con interlineado aproximado 1.7.
- Ancho editorial máximo 1040 px; líneas de lectura alrededor de 65–75 caracteres.
- Espaciado de sección fluido `clamp(54px, 8vw, 120px)`; paneles operativos compactos.

## Componentes y estados

- **Encabezado:** marca, destinos de producto y menú responsive con `aria-expanded`.
- **Mapa:** geometría oficial, controles existentes de variable/resolución/tiempo/opacidad, panel de celda y vigencia. No cambiar el motor o el contrato geoespacial en esta fase.
- **Procedencia:** `GFS real`, `F15 provisional`, `Demostración`, carga, error recuperable, sin dato y caducidad son estados distintos. No codificar el estado solo por color.
- **Biodiversidad:** catálogo seleccionable, filtros, detalles con fuentes, y asociación espacial conservadora. “Sin sectores” no significa ausencia de especie.
- **Guía:** explicación por secciones con índice, cifras de grilla y límites explícitos.
- **Anomalías:** mantiene ruta compatible y estado pendiente, excluida de navegación principal y llamados principales.

## Adaptación responsive

- >1100 px: navegación extendida y vistas de mapa de dos columnas.
- ≤1100 px: navegación plegable accesible.
- ≤800 px: mapa primero en el explorador, controles después; paneles en una columna.
- ≤520 px: controles táctiles a ancho completo, mapa con altura mínima y tipografía editorial reducida.
- Se verifican los tamaños de aceptación: 1920×1080, 1440×900, 1366×768, 1280×800, 1024×768, 768×1024, 390×844 y 360×800.

La portada adapta el encuadre fotográfico, conserva visibles el símbolo, el nombre y las acciones, y apila los botones cuando el ancho baja de 380 px. El menú móvil presenta las rutas en un panel compacto y legible.

## Auditoría UX inicial

- La portada anterior tenía un hero alto y llamadas mezcladas con módulos aún pendientes; ya organiza el recorrido en pronóstico, indicadores y especies.
- La navegación primaria anterior exponía anomalías aún no implementadas y la guía decía que geometría oficial/API eran trabajo futuro. La navegación se redujo y la guía ahora refleja el estado real documentado.
- La fuente inicial de las tres herramientas era demostración aunque había un release real local. Ahora el valor inicial es live; el selector mantiene demostración explícita.
- En ancho móvil el selector de fuente meteorológica se ocultaba y los controles extensos precedían el mapa. El selector permanece visible y el mapa pasa primero.
- No se modifican fórmulas, fuentes, geometrías, resolución, filtros de calidad ni contratos.

## Limitaciones conocidas

- F15 sigue siendo provisional y no existe comparación validada que demuestre superioridad frente a GFS.
- El pronóstico, GBIF y teselas de mapa dependen de artefactos o servicios externos. La aplicación debe mostrar indisponibilidad y ofrecer reintento donde exista.
- Las anomalías climáticas y HDF histórico no están disponibles.
- El viewport automatizado se valida con navegador/tiles neutros; no acredita disponibilidad permanente de OpenStreetMap ni apariencia de todas sus teselas.
- La resolución nominal no equivale a resolución efectiva ni certeza local.

## Evidencia de esta revisión

- Capturas “antes”: `%TEMP%\AndesGuardian-phase11\before` (seis rutas × ocho tamaños).
- Capturas “después”: `%TEMP%\AndesGuardian-phase11\after` (seis rutas × ocho tamaños), más seis capturas de página completa a 1440 px y `capture-index.json`.
- Matriz automatizada: 48 combinaciones de ruta y viewport; sin overflow horizontal, sin errores de consola y sin violaciones Axe en la ejecución final.
- Flujos ejercitados: menú móvil, GFS real, demostración explícita, F15 provisional y sincronización UTC, selección de variable/hora/celda, opacidad, vectores de viento, pendiente WRF contextual, capa GBIF y fallback de fondo cartográfico.
- Recuperación externa: con el manifiesto live respondiendo HTTP 503 se mostró error con reintento; al restablecer la respuesta se cargaron las 221 celdas GFS.
- Comandos ejecutados desde `frontend/`: `npm test -- --reporter=dot`, `npm run lint`, `npm run typecheck`, `npm run build` y `npm run test:browser`.
- El navegador usó Chromium/Chrome local y teselas neutrales interceptadas durante la matriz Axe; los archivos `explorador-gfs-real.png`, `fire-weather-gfs-real.png` y `biodiversity-gbif-gfs-real.png` conservan el fondo cartográfico y los productos reales para revisión visual.
