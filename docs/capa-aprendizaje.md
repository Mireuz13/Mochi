# Capa de aprendizaje del harness

Estado: diseño (2026-12-01). Nada de esto cambia el comportamiento hasta que una política entrenada pase
`scripts/promover.sh` y la tarea retenida.

## Idea

Hoy las decisiones del harness son reglas fijas repartidas en `contexto.rs`, `trabajador.rs`,
`memoria.rs` y `experiencia.rs`, más Laya (ONNX) para el razonamiento. La capa las junta en un solo
**núcleo** con tres salidas que leen el mismo estado del paso. Lo que aprende es el harness: el LLM queda
congelado (sus pesos no se tocan).

```
estado del paso ──► núcleo ──► memoria   (qué guardar · qué recuperar)
                           ──► contexto  (qué secciones, orden, espacio, cuándo retirar)
                           ──► acciones  (tope de razonamiento, compilar por el modelo, nota, compuerta)
```

La memoria exacta (errores, comandos, archivos, habilidades) sigue en SQLite, visible y auditable. El
núcleo aprende **qué** guardar, **cuándo** traerlo y **cuánto** vale; no guarda contenido en sus pesos.

## Piezas

| Pieza | Hoy | En la capa |
|---|---|---|
| `Politica` (contexto.rs) | selector Laya + ruta + buscador | se vuelve el núcleo: `trait Nucleo` con las tres salidas |
| Razonamiento | Laya: nivel 2 / tope 512 en 568 de 571 pasos | salida `acciones.tope` por tipo de paso |
| Memoria | E5 híbrido + recuerdos por regla | `memoria.escribir` (saliencia) y `memoria.recuperar` (reordena lo que trae E5) |
| Experiencia | crédito ayudó/vista, orden fijo | entra como candidatos de `memoria.recuperar` |
| Contexto | prioridades + presupuesto de bytes, retiro por umbral | `contexto.componer` elige secciones y orden; `contexto.retirar` decide cuándo |
| Intervenciones | toggles en `mejoras.rs` | `acciones.*` (los toggles quedan como topes de seguridad) |

## Restricciones

1. **Caché KV.** El primer mensaje se compone al inicio de la tarea y en los retiros; entre medio la capa
   solo agrega al final. `huella_prompt` ya permite verificar cada cambio del prefijo.
2. **Nunca peor que las reglas.** La v0 es una copia de las reglas actuales (clonación); cada versión
   nueva pasa banco 24/24 y no puede empeorar la tarea retenida (TinyQuery).
3. **Sin datos personales.** El dataset guarda rasgos y textos de herramientas con rutas reemplazadas
   (`.` por el proyecto, sin `/home`).
4. **Barata.** Corre en CPU en milisegundos por paso, como Laya (presupuesto: < 20 ms).

## Datos

Tabla `nucleo_pasos` en el estado de cada tarea (y exportable con `harness-vivo exportar-nucleo`):

- `estado`: rasgos del paso — errores abiertos e intentos sobre cada uno, pasos desde la última
  compilación, repeticiones, rechazos de cierre, fracción de pasos y de ventana usada, última
  herramienta, lenguaje, si hay habilidad, cortes y bucles recientes.
- `decision`: lo que eligió cada salida (con su probabilidad, para corregir el sesgo al reentrenar).
- `resultado`: lo que pasó después, a nivel de paso — ¿bajaron los errores en la compilación siguiente?,
  ¿cambió la llamada o recayó?, ¿se usó el recuerdo mostrado?, ¿se releyó algo retirado?, tokens y
  segundos del paso; y al final de la tarea: completa, pasos, puntaje del juez (solo para análisis, nunca
  como entrada).

Las corridas ya guardadas (octava, novena, curvas) se convierten a este formato para el dataset inicial
(~2.000 decisiones).

## Entrenamiento

1. **v0 — clonación:** cada salida imita la regla actual (árboles o regresión logística, exportados a ONNX).
2. **v1 — reponderado por resultado:** las decisiones que precedieron a buenos resultados de paso pesan
   más (*advantage-weighted*); la probabilidad registrada corrige el sesgo de lo que ya se eligió.
3. **Destilación de un maestro:** sobre estados registrados, un modelo grande etiqueta offline "qué debió
   hacer el harness aquí" (qué recuerdo faltó, qué sobraba en el contexto, cuánto razonar). Qwen en Colab
   o Claude sobre trayectorias anonimizadas.
4. **Exploración acotada:** solo entre acciones seguras (p. ej. tope 512 vs 1024), con probabilidad baja.

## Ciclo vivo

Implementado (2026-12-01) para la cabeza del tope: el worker, al cerrar cada tarea no retenida, anota sus
decisiones en `HARNESS_VIVO_NUCLEO/datos-tope.jsonl` y cada 30 fallos o 5 tareas reentrena en Rust
(`nucleo::cerrar_tarea`) y promueve `modelo-tope.json` solo si su valor IPS no empeora. El núcleo entra al turno
OOP como decorador del selector (`SelectorNucleo`) y la experiencia como recuerdos `Ambito::Global` de la
`Memoria` OOP. Para las cabezas siguientes: exportar → reentrenar candidata → `promover.sh` (pruebas, clippy, banco 24/24 con la
candidata) → tarea retenida → promover o revertir. Reutiliza el ciclo candidata/promoción/reversa de
`aprendizaje.rs`, que hoy existe para los pesos del LLM.

## Métricas por versión

- Acciones: pasos hasta compilar, bucles y repeticiones por tarea, tokens de razonamiento por paso.
- Memoria: fracción de recuerdos mostrados que se usaron; problemas que reaparecen (recurrió).
- Contexto: tokens releídos por tarea; relecturas tras un retiro.
- Global: puntaje de las 3 tareas largas (≥3 reps) y banco 24/24.

## Tipo de capa

Bandit contextual liviano con tronco común (≈25 rasgos numéricos del paso + embedding E5 del error o la
última salida) y cabezas chicas, exportado a ONNX y cargado desde Rust como Laya:

- **Acciones** (tope de razonamiento, cambiar de estrategia, compilar por el modelo): árboles de gradiente
  (LightGBM → ONNX) que estiman P(buen resultado del paso | estado, acción); exploración solo entre
  acciones seguras.
- **Memoria · escribir:** compuerta de saliencia ANTES de guardar + reconciliación offline (SLICE-Mem);
  el texto lo cura el LLM con deltas, no reescrituras completas (ACE: evita el colapso del contexto).
- **Memoria · recuperar / contexto · componer:** se decide el conjunto completo (qué, cuántos, en qué
  orden) de una vez (MemComposer), al inicio de la tarea y en los retiros, para no romper la caché.
- **Recompensa por paso** (All-in-One Memory), no solo el puntaje final.

Con ≥20.000 pasos, las cabezas se destilan en un MLP multi-cabeza único (el núcleo).

## Referencias (octubre–noviembre 2026)

- Dual-Loop Agent Specialization (arXiv 2611.25380): LLM congelado + bucle externo que optimiza el harness.
- OMCE, Evolving Memory, Learning to Meta-Control (2611.01747): controlador bandit sobre memoria de experiencia.
- SLICE-Mem (2610.33015): compuerta de saliencia entrenada y reconciliación offline.
- MemComposer (2610.21091): composición de contexto como decisión de conjunto, con RL.
- All-in-One Memory (2610.21147): RL con recompensa de proceso para agentes de memoria.
- MEMENTO (2611.00244): manejo de contexto aprendido (entrena el modelo; contraste).
- Harness-Aware Distillation (2610.02858) y Harness Policy Distillation (2610.20261): destilación.
- Anteriores usados en rondas previas: ReHarness (2610.12668), OO-Harness (2610.28380).

## Orden

1. `trait Nucleo` con la implementación `Reglas` (mismo comportamiento) y la tabla `nucleo_pasos`.
2. Conversión de corridas viejas y dataset inicial.
3. v0 por salida, empezando por `acciones.tope` (la más simple y con más margen: hoy es constante).
4. `memoria.recuperar` y `contexto.componer`.
5. Ciclo vivo automático.


## Ajustes tras revisión externa (2026-12-01)

- Sin MLP multicabeza como meta: cabezas chicas independientes (logística regularizada / GBDT a JSON u ONNX +
  embeddings E5), cada una con promoción y reversa propias.
- Orden por señal/costo: memoria·escribir y memoria·recuperar (offline, maestro + juez), contexto·retirar
  (supervisado con la señal gratuita "¿se releyó en K pasos?"), acciones (tope + acciones de desatasco), y
  contexto·componer al final (1–2 decisiones por tarea, toca la caché).
- El contrato del núcleo (rasgos, inferencia, exploración) va a `harness-lite::oop` sin SQLite; vivo queda como
  adaptador. Laya se mantiene para nivel y recuerdo hasta que exista la cabeza de memoria.

## Mapa de conexión de la capa (estado 2026-12-01)

| Punto de decisión | Cabeza | Estado |
|---|---|---|
| Cuánto razonar por paso | acciones·tope | conectada (decorador OOP de Laya); faltan brazo 256, recompensa con costo, rasgos escalados, validación por tarea + SNIPS |
| Qué hacer ante un atasco | acciones·estrategia | no existe (reglas fijas: compilar_auto, repeticion_escalada) |
| Qué guardar al cerrar | memoria·escribir | no existe (todo lo destilado se guarda) |
| Qué recuerdo/experiencia traer | memoria·recuperar | no existe (crédito ayudó/vista + Laya sobre E5) |
| Qué retirar al llenarse la ventana | contexto·retirar | no existe (umbral fijo 36.000 tokens) |
| Qué secciones y orden | contexto·componer | no existe (prioridades fijas) |
| Estado→decisión→resultado | telemetría común | parcial (solo el tope) |
| Reentrenar 30 fallos / 5 tareas, promover/revertir | ciclo | solo tope, evaluación in-sample |
| Usuario / modelo / base | almacenamiento | experiencia sí; modelos del núcleo no |
| Misma capa en la consola | núcleo en harness-lite::oop | no (acoplado al SQLite de vivo) |
| LoRA / activaciones desde los mismos datos | velocidad lenta | no existe |

Orden: (1) contrato común de cabeza en harness-lite::oop (rasgos, decisión, probabilidad, resultado; sin SQLite);
(2) telemetría en los 6 puntos; (3) cada cabeza en su punto con la regla actual como v0 (memoria·escribir,
memoria·recuperar, contexto·retirar, acciones·estrategia, contexto·componer al final); (4) ciclo por cabeza con
validación por tarea y reversa individual; (5) la consola usando la capa compartida (con confirmación del usuario).
Ninguna cabeza cambia la conducta del MVP hasta ganar su A/B.

## Diseño alineado (consenso con revisión externa, 2026-12-01)

1. **Dos contratos en `harness-lite::oop::nucleo`** (sin SQLite; serde/serde_json/sha2 ya están):
   `PoliticaDiscreta<A>` → `Decision<A>{accion, prob, explorada, version}` para acciones·tope ({256,512,1024,2048}) y
   acciones·estrategia ({seguir, compilar, releer, reescribir_funcion}); `PuntuadorCandidato<C>` →
   `Vec<Puntaje{id, score, elegido, prob}>` para memoria·escribir, memoria·recuperar, contexto·retirar y
   contexto·componer (selección bajo presupuesto). Registro común JSONL anonimizado (tarea, paso, modelo, sello_gguf,
   cabeza, rasgos, decisión, candidatos, resultado, puntaje final del juez) que también sirve para LoRA/activaciones.
2. **contexto·retirar compatible con la caché KV** (reutilización medida: 91,6 % de 104 M tokens de prompt): solo en
   bordes de retiro; decide cuándo retirar y qué ≤2–3 eventos fijar en el prefijo (generaliza `fijar_spec`); nunca
   borra pasos del medio. Etiqueta: ¿se releyó lo retirado en los 5–10 pasos siguientes?
3. **Ciclo:** el disparador del usuario (30 fallos o 5 tareas) revisa todas las cabezas; cada una se reentrena solo si
   cumple su mínimo (tope 200 muestras/5 tareas, estrategia 100/10: K-fold por tarea + SNIPS + margen δ; memoria y
   contexto 80/10: AUC-PR / NDCG@K por tarea). `modelo-<cabeza>.json` + `.prev.json` y reversa automática por cabeza
   si su métrica cae en las tareas siguientes.
4. **Alcance:** modelo (`<datos>/modelos/<modelo>/nucleo/`): tope y estrategia, herencia en prueba; usuario
   (`<datos>/usuario/nucleo/`): memoria y contexto, con respaldo en `<repo>/base/nucleo/` entrenado solo con el banco
   sintético.
5. **Orden (una sola inversión de GPU):** CPU: Bloque 0 de arreglos (docs/mvp.md) + contratos + las 6 conexiones en
   v0 = reglas (cero cambio de conducta, verificado con banco 24/24 y prompt idéntico) con telemetría → CPU: banco
   Nivel 1 → GPU: una pasada (línea base MVP + dataset de las 6 cabezas) → entrenamiento/A-B por cabeza
   (memoria·escribir, memoria·recuperar, contexto·retirar; luego tope y estrategia; componer al final) → consola con
   confirmación del usuario cuando una cabeza gane su A/B.

Detalles de implementación (cierre del consenso):
- **Contadores por cabeza** en `ciclo.json` (`tareas_nuevas`, `muestras_nuevas` desde su último entrenamiento): el
  disparador global se reinicia en cada revisión, pero no borra lo acumulado por las cabezas que esperan más datos
  (hoy `nucleo.rs` reinicia todo al entrenar).
- **Primera pasada del banco = línea base pura:** las 6 conexiones en v0 = reglas, exploración 0 y modo
  `solo_registrar` (sin promoción). Ya da el dataset de las cabezas supervisadas. La exploración (> 0) solo en la
  pasada dedicada a los bandidos (tope y estrategia).
- **Bloque 0 completo antes del banco:** arreglos de docs/mvp.md (cierre de gracia, habilidad desacoplada,
  experiencia, documento de control) + 1A/1B en PolyStrata y `motor.rs` + contrato Python + E5 ocioso.
