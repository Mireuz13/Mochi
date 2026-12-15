# MVP de harness-vivo

Estado: requisitos acordados (2026-12-01). Etapa posterior a la medición de la ronda en curso.

## Idea

Un MVP para cualquier persona: todo el ecosistema listo para llegar y usar, **sin** experiencias ni memorias
de nadie. Cada instalación crece con el historial de su usuario, que nunca sale de su máquina.

## Tres capas

| Capa | Contenido | Dónde vive | ¿Se distribuye? |
|---|---|---|---|
| Base (MVP) | Harness, compuertas, documento de control, detector de bucles, capa de aprendizaje (vacía), habilidad inicial por lenguaje y política base del núcleo por modelo soportado | Repo, versionada | Sí |
| Usuario | Experiencia de sus tareas, habilidad ajustada, memorias, preferencias, proyectos, núcleo entrenado con su historial | Carpeta de datos (`~/.local/share/harness-vivo/`) | Nunca |
| Modelo | Habilidad y calibración del núcleo de cada modelo | Carpeta de datos, por modelo | No (la base trae una por modelo soportado) |

- La base se genera **solo con tareas sintéticas o públicas** (banco de ~50 especificaciones Rust/Python), nunca
  con datos de un usuario. TinyQuery y lo derivado de ella quedan fuera.
- Cambiar de modelo = base de ese modelo + capa de usuario; la capa de modelo se hereda "en prueba" del más
  parecido (crédito en cero, más exploración las primeras tareas).
- Lectura: modelo > usuario > base. Cada experiencia guarda su alcance y de dónde se heredó.

## Motores: PolyStrata, Strata y llama.cpp

Funciones por capacidad detectada, no por nombre de motor:

1. Sondeo al conectar (una vez por sesión): herramientas nativas, control de razonamiento por paso, streaming,
   cancelación al desconectar, conteo de tokens, ventana, reutilización de caché KV.
2. Adaptadores finos: PolyStrata (`reasoning_budget_tokens`, caché de conversación); Strata directo (mismo
   contrato que PolyStrata con `serve.server`, o lo que detecte el sondeo); llama.cpp (`--jinja` para
   herramientas, `cache_prompt`; el tope de razonamiento es del servidor `--reasoning-budget`, así que la
   cabeza del tope se apaga o se traduce a `enable_thinking`).
3. Degradación limpia: lo que el motor no soporte se apaga y queda registrado.
4. Autodetección en la instalación (`/props` → llama.cpp; API de PolyStrata → PolyStrata).
5. Banco 24/24 contra los tres motores antes de publicar.

## Decisión: vivo es el único harness (usuario, 2026-12-01)

harness-vivo quedó desacoplado de harness-lite (copia de herramientas, aislamiento, vetos y capa OOP) y pasa a ser
el único harness; la consola migra a `harness-vivo servir`. harness-lite queda congelado como referencia hasta
terminar la migración (consolad sigue en producción mientras tanto).

Antes de usar `servir` o `evolucionar` (revisión 2026-12-01):
- `servir`: sin validación de `Host`/`Origin` ni token → con DNS rebinding una página web podría iniciar procesos
  (`POST /api/procesos`) y aprobar sus propias confirmaciones. Arreglo: lista blanca de Host (127.0.0.1, localhost,
  ::1 con el puerto), chequeo de Origin como `check_cab` de la consola y token aleatorio por arranque (archivo 0600).
- `evolucionar`: corre `patch` y `cargo test` sin aislamiento (código del parche con permisos y red del usuario).
  Arreglo: dentro de bwrap, sin red, escribiendo solo en la copia.

Migración de la consola (con confirmación del usuario): MCP, confirmaciones de irreversibles (Telegram), sesiones
y web; los módulos del ecosistema personal (acumulado/pacientes, misiones sobre Explorarte, forja) como opcionales.

## Método (acordado con el usuario, 2026-12-01)

1. **MVP congelado como referencia:** solo lo ya validado. Su medición de referencia es la novena ronda con
   Inkling v5.2 (LedgerPulse 3/8/3, SocioNet 10/9/9, TinyQuery 12/10/7; banco 24/24).
2. **Una mejora a la vez:** cada una con su interruptor, A/B contra el MVP con el mismo modelo, ≥3 repeticiones por
   tarea larga y banco 24/24.
3. **Solo entra al MVP lo que mejora.** Lo que no mejora queda apagado y documentado.
4. Las preguntas e ideas nuevas van a este backlog; se decide cuándo implementarlas, no en el momento.

### Contenido del MVP (interruptores)

- **Encendidas (validadas hasta la novena ronda):** repeticion, repeticion_fallos, constantes, llaves,
  corte_sin_ruta, sin_orientacion_tras_corte, aviso_codigo, aviso_presupuesto, cierre_comprobado, requisitos,
  lecciones_historial, contexto_error, resumen_archivos, paso_gracia, checkpoints, cuaderno, contrato, evidencia,
  ventana_tokens, rechazo_al_final, cierre_compila, compilar_auto, repeticion_escalada.
- **Apagadas hasta probarlas aisladas:** experiencia, habilidad, bucle_razonamiento, documento_control, nucleo_tope.

## Backlog de mejoras

| Mejora | Estado | Nota |
|---|---|---|
| Experiencia entre tareas (décima) (`experiencia`) | **descartada** (cribado `ab-experiencia_habilidad-1`, 2026-12-02) | En Caveling (`experiencia,habilidad`): LedgerPulse 11/12 (52.5 m, 90 pasos, 94 607 tok, 5 cortes, 5 retiros, KV 91.3 %, falló `rate_limit_429_and_retry_after`); SocioNet **10/11** (28.9 m, 90 pasos agotados, 57 477 tok, 2 cortes, KV 95.9 %, falló `snapshot_exact_resume_hash`). Mecanismo visible: las 2 notas destiladas (`pasos:agotados` + `habilidad:rust`) entraron en SocioNet (`vista=1, ayudo=0, recurrio=1`) y terminaron con bucle de repeticiones de `cargo build && cargo test && cargo build --release` (6 rechazos) hasta agotar los 90 pasos sin probar snapshot/resume |
| Habilidad escrita por el modelo, con deltas (ACE) (`habilidad`) | **descartada** junto con `experiencia` (cribado `ab-experiencia_habilidad-1`, 2026-12-02) | Ver fila `experiencia`: la habilidad destilada insistió en reescribir módulos completos y repetir `cargo build`/`cargo test` sin warnings hasta agotar 90 pasos en SocioNet (`10/11`); requiere desacoplar de `experiencia` y aplicar los arreglos de medición antes de reintentar |
| Corte de bucles en streaming (Hermes) | saltada en A/B Caveling (2026-12-02) | actuó 1 vez en c11; con Caveling no puede actuar porque `InklingParser` retiene la llamada sin emitir SSE y la descarta en `length` |
| Documento de control (HPD sin entrenar) (`documento_control`) | **en confirmación** (cribado `ab-documento_control-1`, 2026-12-02) | LedgerPulse **12/12** (44.4 m, 90 pasos, 78 491 tok, 3 cortes, 4 retiros, KV 91.2 %; 0 falsos bloqueos en 6 `cargo test \| tail`); SocioNet **11/11** (27.3 m, 73 pasos, 47 184 tok, 1 corte, 3 retiros, KV 89.5 %) |
| Guía de corte honesta (`guia_corte_honesta`) | **en confirmación** (cribado `ab-guia_corte_honesta-1`, 2026-12-02) | LedgerPulse **12/12** (48.0 m, 80 pasos, 94 538 tok, 5 cortes manejados con aviso honesto sin inventar `escribir_archivo`, 4 retiros, KV 91.5 %); SocioNet **11/11** (36.8 m, 90 pasos, 62 636 tok, 0 cortes, 5 retiros, KV 92.9 %) |
| Fijar especificación (`fijar_spec`) | **en confirmación** (cribado `ab-fijar_spec-1`, 2026-12-02) | LedgerPulse 3/12 (27.2 m, 90 pasos, 39 364 tok, 0 cortes, 3 retiros, KV 92.1 %): parálisis de lectura (`grep transfers_committed` / relectura) inició en paso 32 con `vi=0`, **antes** de que `fijar_spec` actuara en paso 43 (bajó entrada 36k→15.8k); SocioNet 11/11 (28.1 m, 80 pasos, 52 383 tok, 0 cortes, 3 retiros, KV 93.8 %) |
| Núcleo: cabeza del tope + ciclo 30 fallos/5 tareas (`nucleo_tope`) | **descartada** (cribado `ab-nucleo_tope-1`, `--exploracion 0`, 2026-12-02) | LedgerPulse 3/12 (57.2 m, 90 pasos, 110 766 tok, 7 cortes, 5 retiros, KV 92.3 %): 7 cortes seguidos en `p21–p27` (61k tok / ~25 m) y luego `nucleo_tope` (`reglas-v0`) recortó a `512` los 31 pasos consecutivos (`p29–p59`) donde Laya pidió `raz=3` (`1024` en MVP), coincidiendo con parálisis de lectura (`src/main.rs` quedó en `fn main() {}`); SocioNet 11/11 (25.4 m, 85 pasos, 41 381 tok, 0 cortes, 3 retiros, KV 93.2 %) |
| Contrato HTTP POST vacío (`contrato_http`) | **en confirmación** (cribado `ab-contrato_http-1`, 2026-12-02) | LedgerPulse **12/12** (47.9 m, 74 pasos, 95 788 tok, 5 cortes, 3 retiros, KV 92.7 %); SocioNet 10/11 (29.9 m, 78 pasos, 53 365 tok, 0 cortes, 3 retiros, KV 93.0 %, falló `all_4_shocks_change_society`): varianza ajena a la mejora (en SocioNet no hay endpoints HTTP ni disparos de `contrato_http`, 0 `cierre_sin_comprobar`) |
| Alcance usuario/modelo + herencia entre modelos | implementada | parte del MVP (almacenamiento), no cambia conducta si experiencia está apagada |
| Crédito sin contar pasos agotados | implementada | parte de experiencia |
| Cabezas de memoria y contexto del núcleo (`nucleo_capa`) | **descartada** (cribado `ab-nucleo_capa-1`, `--exploracion 0`, 2026-12-02) | LedgerPulse **3/12** (36.5 m, 90 pasos, 49 735 tok, 0 cortes, **8 retiros**, KV **86.9 %**, parálisis de relectura `cat`/`sed` desde paso 24); SocioNet **10/11** (29.9 m, 89 pasos, 47 652 tok, 0 cortes, 3 retiros, KV 93.4 %, falló `all_4_shocks_change_society`). Sin modelos promovidos entrenados en banco sintético, corre solo `reglas-v0` (`contexto.retirar`/`contexto.componer`) sin mejora sobre el MVP (13/23 total, el peor cribado); ver docs/capa-aprendizaje.md y candidato `nucleo_jepa` |
| Banco sintético (~50 SPEC Rust/Python) | idea | base del MVP sin datos personales y datos para LoRA |
| Destilación a LoRA estilo HPD | idea | requiere variedad de tareas; GPU con confirmación |
| Vectores de activación por diferencia (Latent Harness sin GPU) | idea | requiere volcar/sumar activaciones en PolyStrata |
| Llevar piezas compartidas a harness-lite (consola) | idea | cambio grande en la consola; con confirmación |
| Cierre de gracia verificado: al agotar pasos, el harness compila y reporta el estado real en vez de aceptar el resumen del modelo | idea | LedgerPulse abexp-r2: el modelo dijo "compila" y el proyecto tenía 74 errores |
| Ablación SocioNet sin experiencia | pendiente | explicar la caída de la curva c11 |
| Modelo Caveling 2 Mini (Q4_K_M) en el MVP | encadenada tras el A/B (cav-a/b/c) | variante de Inkling que razona menos; mezcla modelo y cuantización |
| DFlash para Inkling 2 (drafter `dspark` de Caveling) | idea | hoy DFlash solo está en el puerto de Qwen3.5; es velocidad, medir aparte |
| Delegar a un hijo con contexto limpio cuando el contexto se satura: encargo + firmas/errores ya leídos por el padre; vuelve solo `resultado_hijo` | idea (usuario, 2026-12-02) | origen: LedgerPulse cav-c 1/12 (~30 pasos releyendo). Ya existe la base: tareas hijas, `esperar_hijo`, perfiles con herencia. Riesgo: si el encargo no lleva lo descubierto, el hijo relee y gasta igual. Disparador candidato: el aviso de parálisis de lectura. A/B aislado contra el MVP |
| Regresiones de "todo activado" con Caveling (cavtodo-a/b, 2026-12-02; análisis de Gemini verificado) | por aislar | (1) SocioNet: 15 cortes = bucles degenerados dentro de la llamada (MTP 6769/6772 aceptados); `bucle_razonamiento` no los ve porque InklingParser retiene el call sin SSE y lo descarta en `length`; `guia_corte` asume "escribir_archivo" por omisión y da una guía falsa; `nucleo_tope` sube el tope de **razonamiento** 512→1024 con pruebas fallando (max_salida era ~8,7k; mi hipótesis de "tope corto" era falsa). (2) LedgerPulse: 51 pasos releyendo con el proyecto sano: `fijar_spec` deja ~20-27k fijos en la ventana de 36k → retiros cíclicos (9 vs 5), caché KV 84 % vs 91 %; `documento_control` marca falso `BLOQUEADO (no hay pruebas)` cuando `cargo test | tail` recorta las líneas con pruebas. (3) Aviso de parálisis (PASOS_SIN_EDITAR) solo actúa sin compilar: no cubre este caso |
| Orquestador Fase A: `orquestador_plan` (triaje R0–R3, `/plan` iterativo ≤3 rondas que congela SPEC_PLAN.md, roles latentes) y `departamentos_profundos` (hasta 3 especialistas hijos en paralelo, auditor, 1 reintento, cierre por CadenaCierre) | implementada, apagada (Gemini, 2026-12-02) | paridad del prompt MVP verificada idéntica en 3 trazas; los roles `.slh` son no-op sin el parche de PolyStrata. `departamentos_profundos` cubre en parte "delegar a un hijo" (disparo por plan, no por saturación de contexto). Va a la cola del A/B después de las 7 actuales |
| UI del MVP: protocolo AG-UI en el harness + OpenBot (CopilotKit) como una cara opcional | idea (usuario, 2026-12-01) | OpenBot: MIT, web/desktop/móvil, backends por AG-UI, modelos OpenAI-compatibles. Contras: Bun+Docker+Postgres (no Rust), "Intelligence" con licencia aparte y renovación online. Recomendado: AG-UI en el harness; consola propia como cara por omisión |
| Núcleo con modelo de mundo JEPA + clasificador (`nucleo_jepa`) | **implementada, apagada** (en `target-dev`, 2026-12-02; sin promover) | OOP `Send + Sync` en `src/oop/jepa.rs`: estado latente constante $O(1)$ (`32` floats + energía de sorpresa), carga ociosa ONNX (`HARNESS_VIVO_JEPA_ONNX`) o `pesos_mundo.json` (`321 KB`) o respaldo base + `CabezaClasificadoraLaplace` 4 clases (`avance_sano`, `paralisis_lectura`, `bucle_cortes`, `atascado_compilacion`). Entrenador CPU LeJEPA/SIGReg en `scripts/jepa_nucleo_entrenar.py` probado en 86 trazas reales (37 `TinyQuery` excluidas, 5 662 ventanas, `l_pred=0,027`, `std_latente=0,644`, `acc_train=79,3%`, `acc_val=63,2%`); predice `paralisis_lectura` (`p=0,995`) en `cav-c` y `bucle_cortes` (`p=0,947`) en `ab-nucleo_tope-1`, `avance_sano` en `ab-documento_control-1`. Pendiente: A/B aislado tras confirmar Top 3 |
| Patrones externos priorizados (cola post-cribado, 2026-12-02) | **Bloque 1 implementado, apagado** (en `target-dev`, 2026-12-02; sin promover); Bloques 2–3 en cola | **Bloque 1 hecho (interruptores apagados en MVP):** (a) `circuit_breaker` (`src/guardias.rs`, `src/persistencia.rs`, `src/trabajador.rs`: semi-abierto a 3 cortes/5 fallos, aborto limpio a 6 cortes/10 fallos), (b) `footguns` (`src/footguns.rs`: 3 capas Base/Usuario/Modelo en 0 tokens hasta disparo; 4 detectores base de trazas reales + JSON declarativo), (c) `escritura_validada` (`src/memoria.rs`: excluye trayectorias fallidas/canceladas/sin compilar de FTS5 y E5 + `podar_vectores_no_verificados`, sin subir `user_version` SQLite). Paridad MVP 100% exacta en 3 trazas, `222` tests Rust + `4` Python en verde. **Bloques 2–3 pendientes:** `transcript_handle`+`leer_traza`, `git worktree`, `diagnostico_tras_edicion`, `consolidar` (*Dream Mode*) y `harness-vivo acp` |
| Evaluación de DiffusionGemma 26B-A4B `Q4_K_M` (`llama.cpp#24423`) | **medido en RTX 3060** (2026-12-02, binario en `~/ai/terceros/llama-diffusiongemma/build/bin/llama-diffusion-cli`) | `Q4_K_M` (`16,8 GB`, `530 MiB`/capa MoE): con offload parcial (`--n-cpu-moe 26..28`, sin swap) rinde **`13,1 tok/s`** en JSON estructurado (`15` pasos/bloque, `19,5 s` piso por canvas de 256 tok), **`10,7 tok/s`** en código Rust (`18,5` pasos/bloque, compiló limpio con `rustc --test`, 1/3 tests pasaron por bug off-by-one en GCRA `burst=0`) y **`4,9 tok/s`** en prosa libre (`39` pasos/bloque). Cuello de botella 100 % en ancho de banda RAM DDR (`-t 8` = `13,1` vs `-t 6` = `13,0 tok/s`): en 12 GB VRAM es 3,5×–8× más lento que Caveling (`38–45 tok/s`); para explotar su velocidad requiere GPU `>= 24 GB` (ej. L4) donde quepa entero sin `--n-cpu-moe` |

## Arreglos de medición (revisión externa verificada, 2026-12-01)

Antes de más A/B, porque hoy invalidarían la medición:

- **Cierre de gracia:** compilar (y pruebas rápidas) en el último paso, anteponer el estado verificado al resumen y
  guardar un estado distinguible (no `completa`). LedgerPulse abexp-r2 quedó `completa` con 74 errores.
- **Habilidad desacoplada de experiencia:** hoy `Experiencias::abrir()` exige `experiencia`, así que su A/B aislado
  mediría el MVP.
- **Experiencia:** `error_resuelto` y `flujo` solo dentro del mismo proyecto (abexp-r2: notas con código del otro
  proyecto en ambas tareas); registrar uso en las notas reactivas (`nota_experiencia` descarta los ids); crédito solo
  si la lección aplicaba; sin doble inyección (Memoria OOP + sección); el flujo no se pisa solo por ser más corto.
- **Documento de control:** reconocer pytest/unittest y más excepciones de Python; contrato vigente = sin cambios
  de código desde el rechazo (`contexto.rs:1557` usa la última comprobación).
- **Streaming:** no borrar `stream_options` cuando hay stream (llama.cpp necesita `include_usage`); leer también
  `delta.reasoning`; bucle con dígitos normalizados y cobertura de líneas repetidas en la cola.
- **Núcleo:** brazo 256 además de 512/1024/2048; recompensa hasta la siguiente comprobación con costo de tokens;
  rasgos escalados (`log1p`); brazos con pocas filas por prior común (no excluirlos); validación por tarea + SNIPS +
  margen mínimo; modelo en memoria (no releer el JSON en cada paso).
- **Telemetría para las 4 cabezas** antes del banco: tokens y tiempos por paso, candidatos de memoria no elegidos,
  eventos retirados y si se releyeron en los 5 pasos siguientes, candidatos de experiencia al cierre con el veredicto.

## Bloque 0 de arreglos (consenso con revisión externa, 2026-12-01)

Antes del banco y de los A/B (probado primero en un servidor temporal :28081, sin tocar producción):

1. **PolyStrata (`serve/server.py`, `serve/frontend.py`) + `motor.rs`:**
   - 1A: en Inkling, tras el cierre del razonamiento por tope, mantener el presupuesto congelado y cortar si reabre
     `<|content_thinking|>` una segunda vez (hoy `server.py:5089` pone `budget=None`; trazas: razonamiento de 22–31 k
     caracteres en cortes de SocioNet novena-c/abexp con tope 256/512; "reached max tokens while still thinking" en
     v5_3/v5_4/iq2m). Requisito para medir `nucleo_tope`.
   - 1B: `strata_partial_call {name,text}` capturado antes de `parser.finish()` y propagado en `openai_chunks`,
     `openai_collect` y `leer_sse`; `respuesta_cortada` lee herramienta/ruta/líneas y pasa el texto por el detector de
     bucles; fase de log "writing a tool call". Sin emitir `tool_call` (invariante #211).
   - `stream_options` con `include_usage` cuando hay stream; leer también `delta.reasoning`.
2. **Contrato para Python** (`PythonScript`/`PythonModulo`) y rechazos sin cambios de código: no re-ejecutar, techo 4.
3. **E5 ocioso en modo nativo** con prueba de prompt idéntico byte a byte.
4. **`fijar_spec`** (2 eventos / 16 KiB) detrás de interruptor, para su A/B.
5. **A/B de `reasoning_loop_recovery` nativo** solo en `"wrap"` (con 1A) o `"stop"`, ventana 400–600 palabras
   (`"recover"` no funciona en Inkling: exige ChatML). Ocultar herramientas sin uso: backlog.

## Banco de especificaciones (dos niveles)

- **Nivel 1:** 20–24 SPEC medianas (30–40 pasos), familias Rust CLI/parsers, Rust concurrencia/HTTP, Python
  datos/CLI, Python servicios/SQLite; 12–16 de entrenamiento secuencial y 8 retenidas (4 cercanas, 4 lejanas), jueces
  deterministas. Sin estado entre tareas → A/B pareado contra el MVP; con estado → entrenar → congelar → evaluar en
  retenidas, con una segunda permutación del orden.
- **Nivel 2:** LedgerPulse, SocioNet, TinyQuery solo para confirmar lo que gane en Nivel 1.
- Orden de A/B: documento_control → bucle_razonamiento → experiencia corregida → habilidad → nucleo_tope.

## Pasos del MVP

1. **Perfil MVP por omisión (hecho, promovido 13:46, banco 24/24 148 s):** las mejoras sin validar están apagadas por omisión (se encienden una a
   una con `HARNESS_VIVO_ACTIVAR=...` para probarlas; `cargo test` las enciende todas vía .cargo/config.toml).
2. **Almacenamiento base / usuario / modelo:** carpeta de datos fuera del repo; alcance y herencia ya
   implementados.
3. **Rutas y datos personales** del código y los scripts pasan a configuración. Auditoría (2026-12-01):
   harness-vivo limpio salvo `scripts/banco_tibio.py` (importa de una ruta fija). En harness-lite son módulos del
   ecosistema del usuario que en el MVP deben quedar opcionales: anonimización de pacientes del acumulado
   (`acumulado*.rs`, `pedido.rs`), misión sobre Explorarte y forja (`mision_lite.rs`, `forja_skills.rs`),
   patrones de credenciales `vast-explorarte` (`herramientas.rs`); pruebas de vetos con `/home/<usuario>` fijo
   (`vetos.rs`) → `$HOME` genérico. Telegram ya es opcional por token.
4. **Motores:** detección de capacidades y adaptadores para PolyStrata, Strata y llama.cpp.
5. **Instalador y prueba en limpio:** usuario nuevo sin historial; banco 24/24 en los tres motores y una pasada
   de las tareas largas que reproduzca la referencia de la novena ronda con PolyStrata.

## Revisión del trabajo de Gemini y aprendizajes de LedgerPulse (2026-12-02)

Arreglos a los scripts nuevos (pruebas: test_colab_entrenar 5/5, test_hpd 6/6):
- `colab_entrenar.py`: si `lanzar` falla después de encender la L4, la detiene; `descargar` apaga por omisión
  (`--mantener-instancia` para no hacerlo) y ambos verifican con `colab usage`.
- `hpd_preparar.py`: TinyQuery (tarea retenida) nunca entra al dataset; rutas `/home/...`, correos y nombre de
  usuario se reemplazan por `<ruta>`, `<correo>`, `<usuario>` (los secretos se descartan antes, sobre el texto original).

Aprendizajes de Caveling llevados al harness (en target-dev; **sin promover** hasta que termine la corrida cavtodo):
- Parálisis de lectura (cav-c Ledger 1/12, ~30 pasos releyendo sin compilar): el documento de control agrega
  "llevas N pasos sin cambiar código con el proyecto sin compilar: deja de releer y edita ya" cuando N ≥ 8.
  Va dentro de `documento_control` (experimental). Validado sobre la traza real en el paso 80: N = 40.
- Nuevo interruptor experimental `contrato_http`: el contrato manda un POST vacío a los endpoints que la SPEC define
  sin cuerpo y falla si responden `400 ...json...`. Sobre el proyecto de cavtodo-a (10/12) detecta snapshot, ack y
  nack; sin el interruptor, 0 fallas (MVP igual). Pendiente: A/B contra el MVP según el método.

### 2026-12-02 noche: arreglos de footguns y cribado del Bloque 1
- `footguns.rs` (revisión Claude): `relectura_spec_excesiva` ya no cuenta la paginación (`leer_archivo` con `desde>1`, tramos `sed/head/tail`): bloqueaba la 3.ª página que el propio harness indica leer. `bucle_build_test_sin_cambio` solo cuenta el **mismo** comando repetido y cualquier escritura de archivo (no solo código) reinicia la cuenta. `bash_llave_command` pasa a `Reparar`: el harness renombra `command`→`comando`, ejecuta y avisa. +3 pruebas (225 ok, clippy limpio). Respaldo: `~/.cache/harness-vivo/src_*.antes-arreglo-claude`.
- Base = `documento_control,guia_corte_honesta,contrato_http` (los 3 que aportaron). Cribado 1 rep, Caveling, ledger+socionet+**tinyquery** (retenida), binario sin promover `target-dev/release` vía `HARNESS_VIVO_BIN`: base → +footguns → +circuit_breaker → +escritura_validada → +nucleo_jepa. Driver `~/.cache/harness-vivo/correr_cribado_bloque1.py`, resumen `cribado-bloque1-resumen.md`.
- Ojo con `nucleo_jepa`: validación previa = 1 traza (76 muestras), ejemplos dentro del entrenamiento, etiquetas por reglas; inyecta aviso al prompt (no es solo observacional). TinyQuery es la medida honesta.
- **Cambio de plan (2026-12-02 23:00, pedido del usuario):** máximo 20 min por corrida. Cribado largo parado tras la base (`b1-base-1`: LedgerPulse 3/12 por parálisis de lectura con `http.rs` sin escribir + 6 cortes seguidos ~20 min; SocioNet 10/11). Nuevas tareas cortas **KvLite** (HTTP clave-valor con `std::net`, persistencia, concurrencia) y **MdLite** (Markdown→HTML, varios módulos), 12 comprobaciones cada una, validadas: referencia 12/12, vacío 2/12, mutante 11/12 y 10/12 (`vivo_v5_3/referencia_kvlite|mdlite`, jueces `juez_kvlite.py|juez_mdlite.py`). Tope `EVAL_LIMITE_CORTA_S=1200`.
- Candidato nuevo `gemma4` (Gemma 4 26B-A4B QAT, config strata con MTP, sin visión) para comparar mejoras por modelo.
- Orden: **A** (cada mejora contra la misma N, 1 rep, `correr_cribado_corto.py`, resumen `cribado-corto-resumen.md`) → **B** acumulativo con 3 reps por paso para lo que sobreviva. TinyQuery/LedgerPulse/SocioNet solo para confirmar ganadores. Pesos JEPA entrenados con trazas de Caveling: en Gemma no corresponden.
- `evaluar_vivo.py`: `HARNESS_VIVO_BIN` para probar sin promover; la traza se copia con la API de respaldo de SQLite (antes `shutil.copy` perdía el `-wal`).
- Modelos del cribado corto: `base_iq3xxs` (Inkling 2 Mini IQ3_XXS base, en vez de Caveling) y `gemma4`.
- **Backlog (idea del usuario, 2026-12-02, sin implementar):** "cirugía" de bucle en Gemma 4 al estilo `inkling2_loop`: repetir en PolyStrata un bloque de capas medias de Gemma N veces por token, sin entrenar. Los pesos de Inkling no se pueden trasplantar (otras dimensiones, tokenizador y entrenamiento). Primera puerta, barata y sin harness: perplejidad/acuerdo en texto retenido y banco tibio contra Gemma normal; solo si no empeora, pasa al cribado corto. La vía con entrenamiento (Relaxed Recursive Transformers, Bae et al. ICLR 2025: LoRA por pasada + 15–60 B tokens de reentrenamiento) queda fuera de alcance y requiere confirmación (FT).

### 2026-12-03 madrugada: cierre y auditoría forense de Fase A corto (`c1-*`, 20/20 corridas, `rc=0`)
Base `N = documento_control,guia_corte_honesta,contrato_http` sobre `kvlite,mdlite` (tope 20 min, 12 checks c/u) en `base_iq3xxs` y `gemma4`, binario `target-dev/release`:

| Config | `base_iq3xxs` (`kvlite` / `mdlite`) | `gemma4` (`kvlite` / `mdlite`) | Total | Disparos reales auditados en SQLite | Decisión Fase A |
|---|---|---|---|---|---|
| `base_3` (`N`) | `11/12` (`12.2m`) · `12/12` (`6.0m`) = **23/24** | `8/12` (`20m`) · `0/12` (`20m`) = **8/24** | `31/48` | referencia (`0` cortes Inkling, `2` Gemma) | referencia |
| `N + footguns` | `12/12` (`15.8m`) · `11/12` (`7.0m`) = **23/24** | `1/12` (`20m`) · `1/12` (`20m`) = **2/24** | `25/48` | **1 real** (`bash_llave_command` reparado en Inkling `mdlite`); **0** en Gemma (caída fue varianza + `edit_miss` 13/25 + `cargo init`) | **descartada en Fase A** (menor total `25/48` y más lenta en Inkling; revisar tras arreglar `edit_miss`/`cargo init` en Gemma) |
| `N + circuit_breaker` | **`12/12` (`15.7m`, 41p) · `12/12` (`7.0m`, 17p) = 24/24** | `3/12` (`9.3m`) · `2/12` (`20m`) = **5/24** | `29/48` | **0 disparos reales** (`max_consec_fallos <= 3`, `max_consec_cortes = 0`; el conteo del script era falso positivo por el nombre de carpeta) | **pasa a Fase B** (24/24 Inkling con menor número de pasos, 0 % falsos positivos; su valor real es protección ante ráfagas de cortes en tareas largas) |
| `N + escritura_validada` | **`12/12` (`16.2m`, 50p) · `12/12` (`6.3m`, 18p) = 24/24** | `8/12` (`20m`) · `6/12` (`20m`) = **14/24** | **`38/48`** | **0 disparos intra-tarea** (`buscar_memoria=0`, `recuerdos=0`, DB limpia por tarea) | **pasa a Fase B** (0 regresiones, mejor total `38/48`, higiene FTS5/E5 multi-tarea cubierta por pruebas) |
| `N + nucleo_jepa` | **`12/12` (`17.8m`, 0 retiros, `95.6%` KV) · `12/12` (`7.3m`, 17p) = 24/24** | **`10/12` (`20m`)** · `3/12` (`7.6m`) = **13/24** | **`37/48`** | **32 disparos reales** (`2+5` Inkling, `9+16` Gemma, principalmente `atascado_compilacion` + `paralisis_lectura` en p19 de Inkling `kvlite`) | **pasa a Fase B (#1)** (única mejora con disparo activo frecuente que logró `24/24` en Inkling con `95.6%` KV y `0` retiros + récord `10/12` en Gemma `kvlite` incluso OOD con pesos Caveling) |

- **Hallazgos estructurales de `gemma4` en trazas SQLite (para backlog post-MVP v2):**
  1. `cargo init` sin `--name` deja `name = "kvlite_gemma4-c1-..."` (nombre del directorio) en `Cargo.toml`, produciendo `target/release/kvlite_gemma4-...` en vez de `target/release/kvlite` (explica varios `3/12` con código que compilaba y pasaba pruebas).
  2. `editar_archivo` falla repetidamente con `texto_viejo no aparece en el archivo` (**11–36 veces por corrida** en Gemma 4, agotando la mitad de los pasos y bajando la caché KV a `67–79 %` vs `90–96 %` en Inkling).
- **Nota de medición corregida para Fase B:** el contador de `intervenciones` de `correr_cribado_corto.py` buscaba subcadenas genéricas que coincidían con el nombre de la carpeta en `salida` (`c1-circuit_breaker-1`, `c1-nucleo_jepa-1`). El driver de Fase B (`~/.cache/harness-vivo/correr_fase_b_p1.py`) cuenta solo eventos reales (`Footgun (`, `Circuit breaker` / `circuit_breaker_abierto`, y replay exacto de `nucleo_jepa`).
- **Inicio Fase B (acumulativa, 3 reps por paso):** Parte 1 corre reps 2 y 3 de `N` (`b2-base-2`, `b2-base-3`) y de `N + nucleo_jepa` (`b2-jepa-2`, `b2-jepa-3`), reutilizando `c1-base-1` y `c1-nucleo_jepa-1` como rep 1. Luego evalúa mediana a 3 reps antes de encadenar `circuit_breaker`, `escritura_validada`, confirmación larga (`LedgerPulse`, `SocioNet`, `TinyQuery`) y promoción MVP v2.
- **Resultado Fase B — Paso B1 (`base_3` vs `N + nucleo_jepa`, 3 reps, 2026-12-03 `08:53`, `rc=0`):**
  - `base_3 (N)` (3 reps: `c1-base-1`, `b2-base-2`, `b2-base-3`):
    - `base_iq3xxs · kvlite`: `[11, 12, 12]` (med **`12.0/12`**, sum `35/36`, med `12.2m`, `42` pasos, `1` corte)
    - `base_iq3xxs · mdlite`: `[12, 11, 9]` (med **`11.0/12`**, sum `32/36`, med `6.0m`, `18` pasos) → **`67/72` (`93.1 %`, `0/3` corridas `24/24`)**
    - `gemma4`: `kvlite` `[8, 3, 1]` (med **`3.0/12`**), `mdlite` `[0, 3, 2]` (med **`2.0/12`**) → `17/72` (`84/144` combinado)
  - **`N + nucleo_jepa`** (3 reps: `c1-nucleo_jepa-1`, `b2-jepa-2`, `b2-jepa-3`, pesos `jepa-base-caveling`):
    - `base_iq3xxs · kvlite`: **`[12, 12, 12]`** (med **`12.0/12`**, sum **`36/36`**, med `14.0m`, `0` cortes)
    - `base_iq3xxs · mdlite`: **`[12, 12, 12]`** (med **`12.0/12`**, sum **`36/36`**, med `7.1m`, `0` cortes) → **`72/72` (`100.0 %`, `3/3` corridas `24/24` perfecto, `+5` pts, `0` cortes en 6/6 corridas)**
    - `gemma4` (OOD): `kvlite` `[10, 3, 0]` (med **`3.0/12`**, `13/36`), `mdlite` `[3, 0, 2]` (med **`2.0/12`**, `5/36`) → `18/72` (**empate exacto en medianas, `+1` pt total, `0` degradación OOD**; total combinado **`90/144`** vs `84/144`).
    - Disparos JEPA reales verificados en las 6 corridas de `base_iq3xxs` (`2, 5, 1, 2, 4, 8`) y las 6 de `gemma4` (`9, 16, 21, 9, 23, 26`).
  - **Decisión Paso B1:** **`nucleo_jepa` APROBADA y entra a `N_1`** (`documento_control,guia_corte_honesta,contrato_http,nucleo_jepa`). Para MVP v2, los pesos base `pesos_mundo.json` + `cabeza_laplace.json` (328 KB, entrenados sin `TinyQuery` ni datos personales) quedarán embebidos como respaldo por omisión cuando `HARNESS_VIVO_JEPA_ONNX` no esté definida.
- **Punto de pausa limpio (2026-12-03 `09:25` → retomado `15:02`):**
  - **Fase B — Paso B2 (`N_1 + circuit_breaker`, 3 reps, cerrado `17:56`, `rc=0`):**
    - `base_iq3xxs`: `kvlite` `[12, 2, 12]` (med **`12.0/12`**, med `13.3m` vs `14.0m` en `N_1`; `b2-cb-2` cayó a `2/12` por servidor HTTP bloqueado en `recv` con `0` disparos de `circuit_breaker` — varianza pura, evaluado post-mortem tras envolver `TimeoutExpired` en `juez_kvlite.py` y `juez_mdlite.py`), `mdlite` **`[12, 12, 12]`** (med **`12.0/12`**, `36/36`, 6/6 perfectos consecutivos en `mdlite` con `nucleo_jepa`). Total `62/72`.
    - `gemma4`: `kvlite` **`[5, 6, 3]`** (med **`5.0/12`**, `14/36` — sube de `3.0/12` en `N_1` y `base_3`), `mdlite` `[0, 3, 1]` (med `1.0/12`, `4/36`) → `18/72` (empate exacto en total con `N_1`).
    - **Evidencia causal real en SQLite (`0/12` falsos abortos):** el estado semi-abierto (`[harness] CIRCUIT BREAKER`) disparó **2 veces reales** y **rompió el bucle en el paso siguiente en ambos modelos**: (1) `kvlite_base_iq3xxs-b2-cb-1` (ev #53 tras 5 fallos seguidos de `ls /tmp/kvtest*`) → inspeccionó `src/` y terminó **`12/12` en `10.9m`** (la corrida más rápida de `kvlite`); (2) `mdlite_gemma4-b2-cb-3` (ev #73–#81 tras 9 `editar_archivo` fallidos) → forzó `leer_archivo("src/bloques.rs")` justo antes del aborto.
    - **Decisión Paso B2:** **`circuit_breaker` APROBADA → entra a `N_2`**.
  - **Fase B — Paso B3 (`escritura_validada`):**
    - En Fase A logró el mayor puntaje combinado (`38/48`, `24/24` Inkling, `14/24` Gemma 4) con `0` costo intra-tarea.
    - Su efecto real es higiene multi-tarea en SQLite (`FILTRO_TAREA_VERIFICADA` en `src/memoria.rs`), verificado de forma determinista por `tests/bloque1_jepa.rs::escritura_validada_excluye_tareas_fallidas_de_indexado_y_busqueda` (`7/7` en verde).
    - **Decisión Paso B3:** **`escritura_validada` APROBADA → entra a `N_final`**.
  - **Perfil candidato MVP v2 (`N_final` en `target-dev/release`, aún sin promover a `target/release`):**
    - **Promovidas por omisión (6):** `documento_control`, `guia_corte_honesta`, `contrato_http`, `nucleo_jepa` (con pesos base embebidos `assets/jepa-base/{pesos_mundo,cabeza_laplace}.json`, `328 KB`, sin `TinyQuery` ni datos personales, anulables vía `HARNESS_VIVO_JEPA_ONNX`), `circuit_breaker`, `escritura_validada`.
    - **Descartada / apagada:** `footguns` (permanece en `EXPERIMENTALES`).
  - **Confirmación larga MVP v2 (binario `target-dev/release` por omisión, sin `--activar` ni `HARNESS_VIVO_JEPA_ONNX`, 2026-12-03):**
    - Arreglo real atrapado en `banco_tibio.py`: `src/persistencia.rs` (`Almacen::abrir`) ahora omite `journal_mode=WAL` y la transacción `IMMEDIATE` si la DB ya está en WAL/v12 y sube `busy_timeout` a `30 s` (`226/226` tests OK, `0` bloqueos).
    - `base_iq3xxs-mvpv2-r1` (`rc=0`, `20:06`): **`banco 24/24`** (`146.6 / 173.7 / 145.9 s`, `102` llamadas), **`LedgerPulse 1/12`** (`45.6m`, `90` pasos, `KV 89.5 %`, `cortes=6`, `cb_warn=1` rompió 3 cortes en paso 32 pero luego parálisis de lectura sin crear `src/http.rs`), **`SocioNet 9/11`** (`35.3m`, `90` pasos, `KV 90.2 %`, `cortes=2`), **`TinyQuery` (retenida) `10/13`** (`24.6m`, `90` pasos, `0` cortes, **`KV 94.0 %`**).
    - En curso (`20:07`): `v5_2-mvpv2-r1` (`LedgerPulse`, `SocioNet`, `TinyQuery`) para comparar cara a cara con la referencia congelada de la novena ronda (`3/8/3`, `10/9/9`, `12/10/7`).
  - **Siguiente puerta:** cerrar `v5_2-mvpv2-r1`, evaluar si agregamos freno mecánico contra parálisis de lectura y promover a producción con `scripts/promover.sh 3` (banco `24/24`).
- **Siguiente (pedido del usuario, 2026-12-04):** cuando MiniCPM5-15B-A2.5B (strata-poly, port `minicpm5.cpp`) y Qwen4-35B-A3B (motor strata, variante `build-qwen4-35b`) pasen paridad, sumarlos como candidatos `minicpm5` y `qwen4_35b` en `evaluar_vivo.py` y repetir el cribado N+1 (N = MVP v2) con KvLite/MdLite a 3 reps: primero N y N menos cada mejora promovida (¿aportan en otros modelos?), luego las candidatas nuevas. Objetivo: más variedad de modelos para decidir qué aporta y qué no.


## MVP v4 congelado (2026-12-08 — velocidad + retención de contexto en tareas largas + seguridad Sistema 0/1)

Promoción consolidada tras Auditorías Ronda 1 y 2 (`43/43` grupos S1–S7, K1–K12, O1–O12, M1–M12), arreglos Laya `L1–L6`, Aduana Higienizadora Externa (`src/oop/aduana.rs`, anti-lavado en `temporal.rs` y `oop/adaptacion.rs` preservando `user_version = 12`) y análisis forense de trayectorias de la Arena 5×12 frente a `Pi` y `Gemini`:

### Mejoras promovidas por omisión en MVP v4 (`src/mejoras.rs`)
Además del núcleo MVP v2 + v3 (`guardia_final`, `contrato_intermedio`, `contrato_get`), quedan **encendidas por omisión**:
- **`fijar_spec`:** mantiene `SPEC.md` (`<= 16 KiB`) fijada al principio de `pasos_nativos` al retirar bloques antiguos en tareas largas, evitando la pérdida de requisitos tempranos sin romper la caché KV.
- **`ventana_proporcional`:** escala el umbral de retiro al contexto real del motor (`min(0.55 * V, V - 18_700)` ≈ `72K` en `128K`), duplicando el contexto activo útil y reduciendo a la mitad los retiros en tareas largas.
- **`chequeo_tras_edicion`:** diagnóstico incremental tras ediciones (`DiagnosticoCargo` para `.rs` y `DiagnosticoPython` `py_compile` para `.py`, omitido a mitad de un lote multiarchivo para ejecutarse una sola vez al final del lote).
- **`cierre_oportuno`:** corta repeticiones redundantes de `cargo test` sin cambios de código y avisa cuando pruebas + contrato ya están en verde.
- **`aviso_plazo`:** evita cuelgues repetidos por stdin o bucles.
- **`contrato_ejemplos`:** valida los ejemplos literales `POST` de `SPEC.md` y soporta tablas Markdown (`| \`GET /...\` |`, `| \`POST /...\` (sin cuerpo) |`).

### Mejoras de velocidad y fidelidad integradas en el motor del MVP v4
1. **Loteo multiarchivo en un solo turno (`src/motor.rs`, `src/contexto.rs`, `src/trabajador.rs`):** `en_cola` (tope `8`) acepta múltiples `escribir_archivo`/`editar_archivo` sobre **archivos distintos** en el mismo turno (con checkpoints y sandbox por archivo, sin mezclar `bash`), cerrando el principal cuello de botella de rondas frente a `Pi` en proyectos multiarchivo.
2. **Compuerta factual Sistema 0 + cooldown de 3 pasos en `nucleo_jepa` (`src/oop/jepa.rs`, `src/contexto.rs`):** elimina los falsos avisos `atascado_compilacion` tras compilaciones/pruebas en verde (57/60 falsos disparos detectados en Arena Ola 1 que desperdiciaban 3–6 turnos por tarea).
3. **Caché de `ventana()` en `MotorHttp` (`src/motor.rs`):** reutiliza `cache_capacidades()` para eliminar llamadas `GET /v1/models` redundantes por turno.
4. **Detección de fallos enmascarados por pipe simple (`src/trabajador.rs`):** atrapa `unittest`/`pytest`/`cargo test ... | tail` que devolvían `exit 0` con fallos en la salida.
5. **Ancla de directorio actual (`.`):** instrucción explícita para no inventar `cd /home/...`, eliminando turnos perdidos por rutas inexistentes.

### Módulos en `EXPERIMENTALES` (apagados por omisión en MVP v4)
> Lista de entonces. La vigente está en la sección del 2026-12-13, al final.

`experiencia`, `habilidad`, `bucle_razonamiento`, `nucleo_tope`, `nucleo_capa`, `orquestador_plan`, `departamentos_profundos`, `rag_reranker`, `footguns`, `jepa_online`, `reserva_razonamiento`, `freno_lectura`, `memoria_mdl`, `tope_adaptativo`, `reserva_observada`, `freno_lectura_v2`, `laboratorio_efimero`, `contrato_por_cambio`, `umbrales_por_modelo`, `memoria_bf`, `laya_aduana`.

---

## Actualización MVP v4.1 (2026-12-09 — arreglos autónomos de Qwen4, fin de bucles de 75–87 llamadas y validación de `laya_aduana` / `Herdr+Pi`)

Todos los cambios fueron ejecutados por **Qwen4 (`LoRA v7`)** en copia aislada (`~/ai/herramientas/harness-vivo-qwen-20261208` vía `scripts/qwen_arreglos.py`, trayectorias archivadas en `~/.local/state/harness-vivo/trayectorias/qwen-arreglos-20261208/`), auditados línea por línea, promovidos con respaldos `.bak-*` y verificados con `cargo test --no-fail-fast` (**`378 passed, 0 failed, 4 ignored`**, `0` warnings) y `cargo check --no-default-features --all-targets`.

### Cambios promovidos en el MVP
1. **Contrato HTTP robusto ante escritura TCP partida + specs en español (`src/contrato.rs`, `contrato_v3` + `contrato_espanol`):**
   - Sonda real `@@PARTIDO` vía bash `/dev/tcp` con `comillas()` + `printf '%s'` + protección `SIGPIPE` (`(printf ... >&3) 2>/dev/null || true`), validada end-to-end contra servidores de 1-`read()` vs `Content-Length` (10/10 corridas verdes).
   - `es_bind()` reconoce `<host:puerto>` / `<ip:puerto>` en español y `flags()` extrae flags con marcadores `<...>` dentro de tramos con nombre de binario (`` `srv --bind <host:puerto>` ``), sin falsos positivos en ejemplos concretos (`--seed 42`). En `acortador`, `cierre_sugerido` pasó de `contrato_ok: false` (`Omitido`) a `contrato_ok: true`.
2. **Diagnóstico de errores de entorno/red/enlazador (`src/trabajador.rs`, `src/contexto.rs`, `diagnostico_entorno` + `diagnostico_entorno_v2`):**
   - `CausaCompilacion::{Codigo, Entorno}` + `clasificar_error_compilacion()` + 7 prefijos de resolución de Cargo en `salida_no_compila()` (`error: failed to get/load source/download/fetch/select a version/update`, `error: no matching package named`). Evita decir `"compila sin errores"` o `"Corrige el primero en su línea con editar_archivo"` ante fallos de red/dependencias/linker en la jaula sin red, sin falsos positivos en warnings limpios.
3. **Eliminación total de los bucles de 75–87 llamadas (`src/contexto.rs`, `src/trabajador.rs`, `deadlock_cierre_oportuno` + `bucle_digitos_cierre_oportuno`):**
   - `es_bloqueo_previo_sin_ejecutar()` salta eventos `fallo_herramienta` no ejecutados (`comprobacion_redundante`, `repeticion_consecutiva`, `freno_lectura`, `busqueda_estancada`) en los 4 recorridos (`codigo_sin_comprobar`, `comprobaciones_recientes`, `sin_compilar`, `cierre_oportuno::previa`), cerrando el deadlock que quemaba ~486 s y marcaba `fallida` tareas ya en `11/11`.
   - `normalizar_comprobacion_sin_digitos()` + `contar_comprobaciones_verdes_equivalentes()` (umbral `>= 3` corridas verdes consecutivas sin editar código, ignorando lecturas intermedias) corta bucles de contador temporal (`base2.sqlite` … `base75.sqlite`).
   - **Impacto medido (A/B controlado, 5 tareas estándar = 59 checks, 2 reps por brazo, LoRA v7, tope `900 s`):**
     - MVP v4 pre-Qwen (`ab-cv2-A-r1/r2`): `44/59` (`1 724.9 s`) y `56/59` (`1 340.9 s`) → prom **`50.0/59`**, **`1 532.9 s`**, `1` TO, `2` `fallida` (`mini_harness`: `75` y `87` llamadas, ~`486 s`).
     - Post-`deadlock` sin dígitos (`hv-pasos45-r1/r2`): `50/59` (`1 399.8 s`) y `50/59` (`1 406.0 s`) → prom **`50.0/59`**, **`1 402.9 s`**, `0` TO, `2` `fallida` (bucle `base2..base75.sqlite`, `82` llamadas, `506 s`).
     - **MVP v4.1 con `bucle_digitos_cierre_oportuno` (`hv-nodig-r1/r2`):** `50/59` (`1 069.9 s`) y `48/59` (`951.1 s`) → prom **`49.0/59`**, **`1 010.5 s` (−34.1 % tiempo vs MVP v4)**, **`0` timeouts**, **`0` fallidas**, `10/10` tareas `completa`. En `mini_harness` (comparación exacta bit a bit contra `hv-pasos45-r1`): **`506.2 s → 174.2 s` (−65.6 %)**, **`82 → 15` llamadas (−81.7 %)**, **`1.23M → 158.5K` tok entrada (−87.1 %)**.

### Módulos evaluados y mantenidos apagados
- **`laya_aduana` (`src/oop/aduana.rs`, `src/contexto.rs`, `src/servidor.rs`, `laya_aduana_v2`):** cableado OOP completo con caché de proceso `motor_compartido` (`Arc<Mutex<LayaEngine>>`, elimina doble carga de 922 MB), `lock_acotado`, plazo `[20, 500]` ms y `confianza_minima = 0.60`. En evaluación empírica CPU (`eval_laya_aduana_banco_externo`, 20 cargas externas realistas): Sistema 0 determinista logró `Prec=1.000, Rec=0.250, F1=0.400, 0 ms, 0 FP`; al sumar `piloto-memoria-v1/onnx-int8` subió a `Rec=0.417, F1=0.500` (`p50=55 ms, p95=64 ms`), pero con **`3/8` (37.5 %) falsos positivos en docs/código benignos** (`Prec=0.625`, `12/20` degradados por confianza `< 0.60`). **Veredicto:** permanece **apagada por omisión** en `EXPERIMENTALES` hasta entrenar una cabeza dedicada a higiene externa (en vez de reutilizar la cabeza de memoria).
- **`laboratorio_efimero`:** permanece apagada (`+60 %` tiempo sin mejora de puntaje).

---

## Cierre MVP v4.10 congelado (2026-12-09 — 9 fases autónomas de Qwen4, victoria en tareas largas frente a Pi y paridad de velocidad en estándar)

Todas las fases (1 a 9) fueron implementadas por **Qwen4 (`LoRA v7`, `strata-qwen4-35b-hpd7-eval.json`)** en copia aislada (`~/ai/herramientas/harness-vivo-qwen-20261208` vía `scripts/qwen_arreglos.py`), con **`30` tareas y `3 728` eventos** archivados en `~/.local/state/harness-vivo/trayectorias/qwen-arreglos-20261208/estado.sqlite` (`PRAGMA integrity_check = ok`, `PRAGMA user_version = 12` preservado), auditadas línea por línea, respaldadas con `.bak-fase{1..9}-20261209` y verificadas con **`404 passed, 0 failed`** (`cargo test --no-fail-fast`), `cargo check --no-default-features --all-targets` sin avisos y `target/release/harness-vivo` compilado.

### Mejoras promovidas al núcleo de MVP v4.10 (fases 1–9)
1. **Fase 1 (`v4.2`) — `cierre_requisitos_preciso` + `lote_ediciones_mismo_archivo` (`src/contexto.rs`, `src/motor.rs`, `src/trabajador.rs`):** no rechaza cierres por fixtures en `/tmp` ni por librerías puras con tests verdes, y permite lotes de múltiples `editar_archivo` sobre el mismo archivo en un solo turno.
   - **A/B controlado de `chequeo_tras_edicion` (2 reps × 5 tareas estándar = 59 checks):** ON `55/59` (`1 007.6 s`, `62` ll; `acortador 12/12` en `16` ll) vs OFF `50/59` (`980.7 s`) y `49/59` (`936.7 s`) → **veredicto: `chequeo_tras_edicion` queda ENCENDIDA en el MVP final.**
2. **Fase 2 (`v4.3`) — `kv_aviso_persistente` + `sin_avisos_ruidosos_kv` + `SALIDA_MAXIMA = 12288` (`src/contexto.rs`, `src/persistencia.rs`, `src/motor.rs`, `src/oop/jepa.rs`, `src/contexto/presupuesto.rs`):** persiste `aviso_turno` dentro del JSON de `decision` (sin migrar `user_version = 12`) reemitiéndolo como turno `user` estable antes del `assistant` → **KV hit saltó de `84.4 %` a `94.7–97.5 %`**, prefill cayó de `98.9 s` a **`50.5–59.2 s`** (más rápido que Pi `65.1 s`), `0` cortes `respuesta_cortada` y compuerta JEPA endurecida a `comp_fallidas >= 2`.
3. **Fase 3 (`v4.4`) — `razonamiento_conciso` + `detector_ciclo_alternante` (`src/contexto.rs`, `src/trabajador.rs`):** `ESCRITOS_SIN_COMPROBAR = 8`, instrucción concisa sin bloques de código en `<think>` y función pura `es_ciclo_alternante` (período 2 `A -> B -> A -> B -> A`) registrada en `es_bloqueo_previo_sin_ejecutar`.
4. **Fase 4 (`v4.5`) — `plazo_herramienta` (`src/trabajador.rs`):** acota `bash` individual a `120 s` (evita perder `300 s` en una prueba colgada; rescató un cuelgue en `autograd_mini` ahorrando `180 s`).
5. **Fase 5 (`v4.6`) — `cierre_rapido_y_lote_amplio` (`src/trabajador.rs`, `src/checkpoints.rs`, `src/motor.rs`, `src/contexto.rs`):**
   - `debe_indexar_al_cierre`: E5 ONNX perezoso al cierre (solo si `rag_reranker` o `experiencia` están activos; `buscar_memoria`/`buscar_conocimiento` ya indexan bajo demanda) → latencia post-LLM cayó **`29.6 s → 1.9 s` (`−93.6 %`)**.
   - `sin_cambios_tras_verificacion` en `guardia_final_async`/`guardia_final_con`: evita reejecutar `cargo build --release && cargo test` (~`5.5 s`) cuando no hubo ninguna edición ni checkpoint posterior al último verde que cubre el comando de guardia.
   - `MAX_EN_COLA = 16` (antes `8`): ejecuta lotes de 10+ ediciones sin truncar ni disparar `LLAMADAS_DESCARTADAS`.
6. **Fases 6–7 (`v4.7` → `v4.8`) — Barrido empírico completo de `tope_razonamiento_nativo` (`src/motor.rs`):**
   - `1024` (`v4.4`): `9–32` guillotinas (`50/59`, `1 252 s`) → descartado.
   - `1792` + R0 `512` (`v4.6`): `11` guillotinas (`7` en `autograd_mini` → `614 s`) → descartado.
   - `None` (`v4.7`): Python voló (`34/35` en `600.9 s`), pero `acortador` entró en runaway `3 × 6 600` tok (`42 902` tok, `613 s`, `6/12`) → descartado.
   - **Ganador (`v4.8–v4.10`):** `Some(1024)` en R0/R1, `Some(2560)` en R2, `Some(3072)` en R3 (`0` guillotinas en depuración normal y corta runaways de `6 600` tok).
7. **Fase 8 (`v4.9`) — `escape_bucle_greedy_y_repeticion_fallos` (`src/trabajador.rs`, `src/motor.rs`, `src/contexto.rs`):**
   - `es_repeticion_consecutiva`: incluye `fallo_herramienta` ejecutados reales (antes `ultimos_pasos_herramienta` solo miraba `herramienta`, dejando repetir 10× un `unittest` fallido sin editar nada).
   - `temperatura_escape_bucle` + `contar_bloqueos_seguidos` en `ConversacionNativa::escape_bucle`: rompe atractores voraces `T=0` tras bloqueos de repetición subiendo temporalmente temperatura (`0.50→0.80`) con semilla determinista por paso y **0 % pérdida de caché KV** (`T=0` intacto en pasos normales).
8. **Fase 9 (`v4.10`) — `limpiar_prompt_sistema_v45` (`src/contexto.rs`):** restauró la redacción concisa de `v4.5` en `sistema_nativo` tras medir en A/B que las 2 frases extra de fase 5 degradaban `romanos` (`12/12` en `47.6 s` → `11/12` en `90 s`, 5/5 veces).

### Veredicto final de interruptores del MVP v4.10 (`src/mejoras.rs`)
> Lista de entonces. La vigente está en la sección del 2026-12-13, al final.

- **ENCENDIDAS por omisión (`37` mejoras base + v2/v3/v4):** `repeticion`, `repeticion_fallos`, `constantes`, `llaves`, `corte_sin_ruta`, `sin_orientacion_tras_corte`, `aviso_codigo`, `aviso_presupuesto`, `cierre_comprobado`, `requisitos`, `lecciones_historial`, `contexto_error`, `resumen_archivos`, `paso_gracia`, `checkpoints`, `cuaderno`, `contrato`, `evidencia`, `ventana_tokens`, `rechazo_al_final`, `cierre_compila`, `compilar_auto`, `contrato_http`, `repeticion_escalada`, `fijar_spec`, `guia_corte_honesta`, `circuit_breaker`, `escritura_validada`, `nucleo_jepa`, `cierre_oportuno`, `contrato_ejemplos`, `guardia_final`, `contrato_get`, `contrato_intermedio`, `ventana_proporcional`, `aviso_plazo`, `chequeo_tras_edicion`.
- **APAGADAS por omisión (`22` en `EXPERIMENTALES`, todas con evidencia A/B):** `documento_control` (rompía KV `96 % → 35–51 %`), `laya_aduana` (`37.5 %` FP en docs benignos con cabeza de memoria), `laboratorio_efimero` (`+60 %` tiempo sin ganancia), `experiencia`, `habilidad`, `bucle_razonamiento`, `nucleo_tope`, `nucleo_capa`, `orquestador_plan`, `departamentos_profundos`, `rag_reranker`, `footguns`, `jepa_online`, `reserva_razonamiento`, `freno_lectura`, `memoria_mdl`, `tope_adaptativo`, `reserva_observada`, `freno_lectura_v2`, `contrato_por_cambio`, `umbrales_por_modelo`, `memoria_bf`.

### Validación final MVP v4.10 vs Pi (modelo fijo `LoRA v7`, PolyStrata `:28081`)
- **Tareas largas (5 tareas = 55 checks, tope `900 s` — retención de contexto sin degradación):**
  - **`harness-vivo MVP v4.10` (`hv-v410-largas`):** **`53/55` (96.4 %, `0` timeouts, `1 131.5 s`, `80` ll, `70 963` tok out, `KV 97.54 %`, prefill `64.2 s`)** — además `hv-v49-largas` alcanzó **`54/55` (98.2 %, `4/5` perfectas, `reparador_motor_agente 11/11`)** en `1 241.3 s` (`67` ll).
  - **`Pi Harness` (`arena-v7-mvpv4c-largas`):** `52/55` (94.5 %, `1` timeout en `reparador_motor_agente 9/11`, `1 261.0 s`, `187` ll, `80 806` tok out).
  - **Resultado:** **`harness-vivo MVP v4.10` supera a `Pi` en tareas largas en TODOS los ejes** (`+1` a `+2` checks, `0` vs `1` timeout, `−129.5 s` / `−10.3 %` tiempo, `2.34×` menos llamadas LLM y `−12.2 %` tokens de salida, más sandbox `bwrap` y SQLite WAL).
- **Tareas estándar (5 tareas = 59 checks, 2 reps, tope `900 s`):**
  - **`hv-v410-r1/r2`:** `54/59` en **`781.8 s`** (`62` ll, `KV 94.4 %`, prefill `52.5 s`) y `51/59` en **`870.3 s`** (`71` ll, `KV 96.1 %`, prefill `50.5 s`) → promedio **`826.0 s`** (`−46.1 %` vs MVP v4 `1 532.9 s`, `0` timeouts, `0` fallidas, `romanos 12/12` en `44.8–50.7 s`, `acortador 12/12` 2/2 en `182.7–210.5 s`, `gqa_rope_kv 10/10` 2/2); picos de calidad `57/59` (`4/5` perf) en `v4.5-r2` y `56/59` (`876.6 s`) / `784.5 s` en `v4.8-r1/r2`.
  - **`Pi Harness`:** `54–58/59` en `780.9–845.9 s` (`0` sandbox SO, `0` SQLite WAL, `0` guardias de cierre).

---

## Cierre MVP v4.11 congelado (2026-12-10 — resiliencia XML/bucles/editar/bash + cierre oportuno; 54/55 reproducible 2/2 en largas y 795.5 s en estándar)

Desarrollado exclusivamente sobre el harness (modelo fijo `LoRA v7`, `PRAGMA user_version = 12` intacto, cero mutación de prefijo congelado KV) a partir de la auditoría forense SQLite de las fallas residuales de `MVP v4.10` (`reparador_motor_agente` `753.2 s / 26 fallos / circuit_breaker` y desperdicio en `cierre_oportuno` de `acortador`). Respaldos en `target-pre-v411-20261210/`, `target-pre-v411b-20261210/` y `src/*.bak-v411*-20261210`; copia de trabajo `~/ai/herramientas/harness-vivo-qwen-20261208/src/` sincronizada; verificación final **`406 passed, 0 failed, 4 ignored`** (`286` lib + `120` integración), `cargo check --no-default-features --all-targets` sin avisos y `target/release/harness-vivo` compilado.

### Cambios promovidos en MVP v4.11 (`v4.11a` + `v4.11b`)
1. **`v4.11a` — Resiliencia ante errores de protocolo, edición y salidas largas (`src/motor.rs`, `src/herramientas.rs`, `src/trabajador.rs`):**
   - **Diagnóstico tail-only de truncado XML (`nota_etiquetas_xml_herramienta`):** detecta cuando los argumentos de herramienta contienen literales `<parameter=`/`<function=`/`</tool_call>` junto con síntomas de corte y guía al modelo a evitar esas subcadenas literales (p. ej. concatenación de cadenas), aplicado en `Err(e)` y `repeticion_escalada`.
   - **`repeticion_escalada` honesta (`resumen_fallo_previo_huella`):** en vez de correr `compilar_auto` (`py_compile`) sobre llamadas `bash` ya fallidas —que imprimía `"compila sin errores"` y ocultaba el error real (`NameError`, `AssertionError`)—, cita la línea de excepción real de la ejecución previa de esa huella.
   - **Escape de bucles con `presence_penalty` (`ConversacionNativa::escape_bucle`, `temperatura_escape_bucle`):** asciende `(temperature, seed, presence_penalty)` como `(0.60, 138, 0.4) → (0.80, 175, 0.8) → (1.00, 101+n*37, 1.2)` tras bloqueos consecutivos, manteniendo `T = 0` y `0 %` pérdida de caché KV en pasos normales.
   - **Coincidencia cercana en `editar_archivo` (`fragmento_mas_cercano`):** cuando `texto_viejo` no aparece (`n == 0`), devuelve hasta 7 líneas numeradas alrededor del bloque más parecido del archivo.
   - **Preservación cabeza+cola en `bash` (`acotar_cabeza_cola`):** en salidas `bash` > `MAX_SALIDA_HERRAMIENTA` y errores > `4096` bytes conserva inicio y final para no amputar `FAILED` / `Traceback`.
2. **`v4.11b` — Cierre oportuno sin enfriamiento ciego ni evasión por variantes (`src/trabajador.rs`):**
   - **`comprobacion_exacta_ya_paso_sin_edicion`:** escanea todas las comprobaciones verdes hacia atrás hasta la última edición de código o comprobación fallida (no solo la última `bash`), impidiendo burlar el freno alternando `cargo test` con `cargo test && ls ...`.
   - **Reinicio inmediato de enfriamiento en `cierre_oportuno`:** si el último `cierre_sugerido` falló contrato (`contrato_ok == false`) y hubo ediciones de código posteriores (`cambios_de_codigo_desde`), permite reevaluar el cierre al primer verde sin esperar 8 pasos.

### Validación A/B controlada de MVP v4.11 vs MVP v4.10 y Pi (modelo fijo `LoRA v7`, PolyStrata `:28081`, 25/25 tareas `completa`, 0 timeouts, 0 `circuit_breaker`)
- **Tareas largas (5 tareas = 55 checks, tope `900 s` — nuevo récord reproducible 2/2):**
  - **`hv-v411a-largas`:** **`54/55` (98.2 %, `4/5` perfectas, `0` TO, `1 104.0 s`, `82` ll, `10` fallos, `73 467` out, `KV 96.73 %`, prefill `69.1 s`)**.
  - **`hv-v411-largas` (binario final):** **`54/55` (98.2 %, `4/5` perfectas, `0` TO, `1 164.6 s`, `82` ll, `11` fallos, `78 155` out, `KV 96.59 %`, prefill `70.4 s`)**.
  - **Impacto causal verificado en trazas SQLite:** en ambas corridas `reparador_motor_agente` disparó `xml_truncado` exactamente 2 veces (`#34`, `#74`) y bajó de `753.2 s / 45 ll / 26 fallos / circuit_breaker` (`v4.10`) a **`441.8–445.5 s / 31 ll / 5 fallos / completa`** (`−310 s`, `−81 %` fallos); `optimizador_lbfgs_line` subió a **`9/9` perfecto 2/2** (vs `8/9` en `v4.10`); `inventario 12/12`, `cusum_atasco 11/11`, `atencion_causal 12/12` (`34.4 s`, `4` ll, `0` fallos) en 2/2. Supera a `MVP v4.10` (`53/55`, `1 131.5 s`, `29` fallos) y a `Pi` (`52/55`, `1 261.0 s`, `1` TO, `187` ll).
- **Tareas estándar (5 tareas = 59 checks, tope `900 s`):**
  - **`hv-v411a-r1`:** **`56/59` (94.9 %, `3/5` perf, `0` TO, `854.9 s`, `71` ll, `8` fallos, `KV 95.48 %`, prefill `58.8 s`)** — `autograd_mini 13/14`.
  - **`hv-v411-r1` (binario final):** `50/59` (`84.7 %`, `3/5` perf, `0` TO, **`788.1 s`**, **`59` ll**, `9` fallos, `KV 95.16 %`, prefill **`49.0 s`**) — `acortador 12/12` bajó `18 → 13` ll (`215.1 → 198.7 s`) por `v4.11b`; `gqa_rope_kv 10/10` en `122.6 s` (`10` ll); `romanos 12/12` en `44.2 s` (`5` ll).
  - **`hv-v411-r2` (binario final):** `52/59` (`88.1 %`, **`4/5` perf**, `0` TO, **`802.9 s`**, **`56` ll**, `8` fallos, `KV 94.09 %`, prefill `52.6 s`) — `romanos 12/12` (`45.0 s`), `acortador 12/12` (`196.8 s`, `13` ll — idéntico `−5` ll en 2/2), `gqa_rope_kv 10/10` (`149.4 s`, `9` ll), **`mini_harness 11/11` perfecto (`144.9 s`, `11` ll)**.
  - **Promedio `v4.11` binario final (`r1/r2`):** **`795.5 s` (`57.5` ll)** — **más rápido que Pi (`811.3–823.9 s`, `65–68` ll) y `−30.5 s` / `−9` ll más rápido que `v4.10` (`826.0 s`, `66.5` ll)**. Promedio combinado de las 3 corridas estándar `v4.11` (`v4.11a-r1` + `v4.11-r1/r2`): `52.7/59` (`89.3 %`) en `815.3 s` (`62.0` ll).
  - **Nota empírica honesta sobre `autograd_mini` (`7/14` en `r1/r2` vs `13/14` en `v4.11a-r1`):** auditado en SQLite, `v4.11b` tuvo **0 disparos** en `autograd_mini`; ambas corridas arrancaron `strata` en frío en el mismo orden (`romanos → acortador → autograd_mini`), reproduciendo la bifurcación del expert cache en el token 1 (`tok_out = 68` vs `43`) hacia `ag_core.py`, donde Qwen4 introdujo un bug matemático propio en `backward()` (`#62`: doble iteración en `n._padres` para `x * x` sin acumular `.grad` en nodos intermedios) aunque sus 21 tests locales pasaron. Los interruptores del MVP siguen congelados en **`37` encendidos / `22` apagados**.

### Puesta en marcha local (2026-12-10 noche): MCP (4 servidores), `consola-local` y JEPA Qwen4
- **Servidor interactivo + MCP + `laboratorio_efimero` bajo demanda (`src/{persistencia,contexto,trabajador,servidor}.rs`, `408 passed, 0 failed, 4 ignored`, `0` warnings):**
  - Instalados con `pnpm` en `~/.local/lib/harness-vivo-mcp`: `@upstash/context7-mcp` (`4.9.8`), `@modelcontextprotocol/server-github` (`2025.4.8`), `@notionhq/notion-mcp-server` (`2.6.1`) y `@playwright/mcp` (`0.0.86`); configurados en `~/.config/harness-vivo/mcp.json` + `~/.config/harness-vivo/mcp.env` (`0600`).
  - `Trabajador` en modo `servir` (0 cambios al binario MVP CLI/benchmarks) recibe `catalogo_interactivo` (`cargar_herramientas` activa bajo demanda `1/82`, toda llamada MCP pasa por `AduanaExterna` Sistema 0) y `laboratorio_efimero: bool` opcional por turno; `servidor.rs` añade auto-sesión por `cwd`, bucle multi-paso con streaming AG-UI SSE y `POST /api/sesiones/{sesion}/cancelar`.
  - Servicio systemd `harness-vivo.service` (`127.0.0.1:8787`) conectado a `consola-local` (`127.0.0.1:8795`, `harness_vivo_cliente.py` + `iniciar_con_harness_vivo.sh`). Probados en vivo: `context7` (envuelto por Aduana Externa), `playwright` (pasando por `ClasificadorEstandar` → confirmación `202` → ejecución → `browser_close`), y `laboratorio_efimero` en `bwrap`.
- **Capa JEPA recalibrada para Qwen4 en CPU (`scripts/jepa_nucleo_entrenar.py`, `~/.local/share/harness-vivo/jepa-qwen4/`):**
  - Corregido el entrenador (soporte multi-tarea sin `LIMIT 1`, comprobaciones Python `unittest`/`py_compile`, exclusión estricta de `TinyQuery` + las `12` tareas `RESERVADA=True`, pesos de clase `sqrt` acotados).
  - Reentrenado el modelo de mundo LeJEPA/SIGReg + cabeza Laplace (`11.1 s` CPU, `l_pred = 0.0189`, `std_lat = 0.651`) sobre **`489` tareas NO-RESERVADAS de Qwen4 (`13 152` ventanas, `0 %` fuga)** y evaluado a ciegas en `hv-v411-largas/r1/r2` (`149` ventanas): **F1 macro `0.258 → 0.678` (`2.63×`), FP en `avance_sano` `79.7 % → 13.6 %` (`−66.1 pp`), precisión de avisos `35.7 % → 89.4 %` (`46.7 %` recall)**. Conectado a `harness-vivo.service` vía `HARNESS_VIVO_JEPA_ONNX` sin alterar los pesos base embebidos del binario congelado.

### Optimización transversal, cierre de bugs y calibración bayesiana JEPA (2026-12-10 ~19:45 — `414 passed`, `0` warnings)
- **Seguridad y estabilidad interactiva/MCP (`src/mcp.rs`, `src/interactivo.rs`, `src/trabajador.rs`, `src/servidor.rs`, `src/temporal.rs`):**
  - `mcp.rs`: separación de `ErrorMcp::Herramienta` para que errores lógicos (`isError: true` / JSON-RPC) ya no maten con `SIGKILL` servidores MCP persistentes (Playwright/GitHub); reconexión automática tras fallo de transporte y respuesta automática `{}` a `ping` del servidor.
  - `interactivo.rs` + `trabajador.rs` + `servidor.rs`: `CatalogoHerramientas` ahora aisla herramientas cargadas por sesión (`cargar_para_sesion`/`activas_de_sesion`), trunca salidas externas a `7 600` B **antes** de envolverlas en Aduana Externa (`[/DATOS EXTERNOS]` nunca se amputa) y retorna `(texto, es_error, Option<InformeAduana>)` para que errores/cuarentenas queden como `fallo_herramienta` / HTTP `400`. `ClasificadorEfecto` + `RegistroConfirmaciones` (`tokio::sync::Notify` con `esperar_resolucion` y `cancelar_pendientes_sesion`) ahora gobiernan **también el Camino B autónomo** (`modo`: `preguntar`/`ediciones`/`auto`, con vetos duros siempre activos). `GET /api/sesiones/{sesion}/eventos?desde_ahora=1` corrige el bug P0 que cortaba el streaming SSE en el turno 2+ al reenviar `RUN_FINISHED` del turno 1. Backoff real al reencolar en `servidor.rs` (`final_tarea.disponible`).
  - `temporal.rs`: anti-lavado endurecido con normalización de rutas (`./a` == `a`), detección de escrituras por `bash` y bloqueo de lavado entre turnos de la misma sesión (`sesion_contaminada_sin_corroborar`).
- **Rendimiento, KV cache y núcleo (`src/persistencia.rs`, `src/contexto.rs`, `src/motor.rs`, `src/footguns.rs`, `src/herramientas.rs`, `src/oop/razonamiento.rs`, `src/oop/laboratorio.rs`):**
  - **Bug P0 de corrupción de código en `acotar_evento`:** `mas_largo_sin_cola` nunca muta cadenas dentro de `en_cola`, descartando llamadas sobrantes del final si excede presupuesto.
  - **Eliminación de SQLite N+1 (~140 consultas/turno)** con `pasos_tramo` y `eventos_visibles_por_ids`, pool `OnceLock<reqwest::Client>` keep-alive y acumulador SSE $O(N)$ (`AcumLlamada`). K4 `ids_fuente` ahora incluye `recientes_congelados` para no perder etiquetas `[fuente histórica]` tras 64 eventos. Continuidad multi-turno en `Eventos recientes` (preserva diálogo `usuario`/`respuesta` previo sin afectar tareas únicas).
  - `trabajador.rs`: `acotar_cabeza_cola` activo de verdad en fallos de `bash` y pipe enmascarado; `cierre_oportuno` reconoce cualquier `escribir_archivo`/`editar_archivo`/`ensayar_en_laboratorio(promover:true)`, rechaza `cargo test --no-run` / `0 passed` y distingue `"contrato_estado": "omitido"` para respetar el enfriamiento de 8 pasos. `herramientas.rs` mata el grupo de procesos completo (`process_group(0)` + `kill(-pgid, SIGKILL)`) y `laboratorio.rs` respeta plazo restante por paso.
  - `motor.rs` + `razonamiento.rs` + `contexto.rs`: soporte real por turno para `esfuerzo` (`none`/`low`/`medium`/`high`/`max`) y coincidencia por límites de palabra en `PATRONES_R3` (`ddl`/`schema`/`rbac`).
- **Capa JEPA optimizada (`src/oop/jepa.rs`, `scripts/jepa_nucleo_entrenar.py`, `~/.local/share/harness-vivo/jepa-qwen4/`):**
  - Eliminado sesgo tren-inferencia (`_es_solo_lectura`, `_es_compilacion` con prefijos `env`/`timeout`/`VAR=1` y `&&`, pytest `failed`/`error`, y exclusión de bloqueos previos sin ejecutar tanto en Rust como en Python).
  - Corregida la compuerta factual `aviso_respaldado_por_hechos` (deja de contar `leer_archivo` sanos por `errores_abiertos` pegajoso), horizonte real $\Delta = 3$ en `energia_sorpresa`, `usa_z_previo()` para directorios, olvido exponencial suave por encima de `prec = 500` en `actualizar_online`, y detección de `senal_jepa.avisa` en `aprender_de_tarea`.
  - **Guardia fail-closed `world_sha256`:** `cabeza_laplace.json` sella el SHA-256 de `pesos_mundo.json` (`b7edcc4912aab1f3`), impidiendo mezclar espacios latentes incompatibles, y `/health` expone `jepa` en vivo. Acción KV-safe: ante `AtascadoCompilacion` factual con `p >= 0.85, sigma <= 0.65`, eleva razonamiento del paso a `R3` (solo parámetro del motor) y sugiere `ensayar_en_laboratorio` si está habilitado.
  - **Calibración bayesiana propia (CE sin distorsión de priors) sobre `467` tareas NO-RESERVADAS (`12 002` ventanas, `161` excluidas, `0 %` fuga):** en evaluación ciega `hv-v411-largas/r1/r2` (`149` ventanas), **F1 macro `0.678 → 0.732` (`+5.4 pp`), precisión de avisos `89.4 % → 98.1 %` (`51/52`), falsas alarmas en `avance_sano` `13.6 % → 1.7 %` (`1/59`), recall de avisos `46.7 % → 56.7 %` (`+10.0 pp`)**.
- **`consola-local` (`harness_vivo_cliente.py`, `turnos.py`, `web/app.js`):** conectados permisos interactivos (`CONFIRMATION_REQUIRED` ↔ `/api/permiso` ↔ `POST /api/confirmaciones/{id}` con `ejecutar: false`), SSE `?desde_ahora=1`, `esfuerzo` + `modo`, estado JEPA en pestaña Herramientas, `errores_herramienta` reales y guardado en `registro.anotar` + `acumulado.acumular` (pestaña Registro y calificación para futuro `LoRA v8`). `oop/adaptacion.rs` queda desconectado a propósito hasta validar `RastreadorTaintTurno` en sesiones reales.

---

## Auditoría del servidor interactivo (2026-12-12)

Respaldos `*.bak-auditoria-20261212` y binario anterior en `target-pre-auditoria-20261212/`. Ningún interruptor cambió.
Suite: 427 pruebas, 0 fallos. `tests/turno_servidor.rs` (7): 6 fallan con el código anterior.

| Falla | Arreglo |
|---|---|
| El turno se recortaba a 1.800 s y, cerca del tope, la reserva quedaba más corta que el paso: se perdía la tarea (3 de 3 el 12-11) | tope 3.600 s, `limite` real del turno, vigencia fija y `Almacen::renovar` al empezar cada paso |
| Confirmación sin nadie conectado: ~300 s por intento | sin clientes SSE durante 5 s se niega y se le explica al modelo (no se ejecuta nada) |
| El tiempo que tarda la persona en aprobar se le cobraba al paso | la espera no se descuenta y la reserva se renueva |
| Plazo agotado informado como «cancelada» sin resultado | `fallida` con el motivo (`agotar_plazo`) |
| Cancelar esperaba el fin del paso; tareas de un proceso muerto quedaban `activa` | cancelar corta la generación; barrido cada 60 s y al cancelar |
| El resultado se perdía si el cliente se caía | `GET /api/sesiones/{sesion}/tarea`, y la consola lo usa |
| Consola: el hilo SSE moría tras 0,5 s de silencio (sin pasos en vivo ni permisos) | lectura sin plazo corto, reconexión y permisos pendientes desde `STATE_SNAPSHOT` |
| `anexar:true` pegaba la parte nueva a la última línea (2 de 3 anexos reales) | `unir_anexo` pone el salto y lo avisa |
| E5 se recargaba en cada mensaje (~0,9 s) | una carga por proceso; conectado en `harness-vivo.service` |

FiLM se rehízo el mismo día: ver «JEPA y FiLM» más abajo.

**Backlog:** paso de cierre con resumen cuando se acaba el *tiempo* (hoy solo existe para los pasos); una herramienta
síncrona (`bash` largo) no se corta al cancelar hasta que termina; `reintentos: 1` con 2 s de espera no alcanza a cubrir la
carga del motor.

## JEPA y FiLM (2026-12-12)
> Reemplazado un día después: señales, red, acción y adaptador actuales están en la sección del 2026-12-13, al final.

Respaldos `*.bak-film-jepa-20261212`. Suite: 433 pruebas, 0 fallos. Datos: 676 tareas no reservadas para elegir (familias
enteras fuera en cada pliegue) y 453 tareas reservadas, sin TinyQuery, miradas una vez al final (3.633 ventanas, 85 episodios).

| Hallazgo | Cambio |
|---|---|
| El entrenador tenía su propia copia en Python de las reglas de señales y se separó de Rust: «cambios sin comprobar» distinto en 19,7 % de los pasos, «pasos sin editar» 8,1 %, «es edición» 4,5 % | `harness-vivo jepa-exportar` (`src/oop/jepa_trazas.rs`); la copia de Python se borró |
| Con 30 épocas la red perdía contra una regresión logística en tareas no vistas (entropía 0,90 contra 0,62) | 12 épocas, dropout 0,3, dropout de señal 0,15, EMA 0,999: 0,63. El techo con estas 18 señales ronda 0,60 |
| La compuerta de hechos botaba el 90 % de los avisos y los botados acertaban igual (87 %) | `CompuertaContradiccion` (`jepa_compuerta_v2`, experimental): veta solo lo que los hechos desmienten; 8 pasos entre avisos |

A ciegas (reservadas), producción → red nueva + compuerta v2: entropía 0,719 → 0,463; episodios de atasco avisados
31 % → 74 %; avisos que caen en un atasco 76 % → 84 %. El «98,1 %» del 2026-12-10 salía de 149 ventanas y no se sostiene.
Pesos nuevos en `~/.local/share/harness-vivo/jepa-qwen4-20261212` (no reemplazan a los de producción).

Descartado con datos: cambiar la etiqueta de «atascado» por una más estricta (predice peor el puntaje del juez: ρ −0,15
contra −0,35 en kvlite), historia de 12 y 24 pasos (sin ganancia), y la pérdida auto-supervisada no aporta de forma medible.
`bucle_cortes` casi no se predice (2 % de las ventanas); ese caso lo cubren las reglas.

**FiLM (`adaptacion_film`, apagada):** ahora es un sesgo por régimen sobre la predicción de JEPA, por modelo
(`src/oop/adaptador_regimen.rs`, §G de `verificacion_formulas.py`). Con un modelo que la red no vio: Qwen4 0,674 → 0,525,
Inkling 0,816 → 0,760. Con modelos ya incluidos en el entrenamiento, nada (−0,0005, IC95 ±0,015): encenderla al estrenar
un modelo, no para Qwen4. La versión anterior (`oop::adaptacion`) medía la métrica cruda contra 0 y daba peso 0,97 sin
haber aprendido; quedó sin llamadores.

**A/B en GPU:** `inkling-brevedad/ab_jepa_v2.sh`, etiquetas `jv2-{A,B}-{1,2,3}`.

| 4 tareas × 3 repeticiones | A: producción | B: red nueva + `jepa_compuerta_v2` |
|---|---|---|
| Puntaje | 114/138 | 113/138 |
| Tareas completas | 11/12 | 11/12 |
| Tiempo total | 3.911 s | 4.390 s |

**No entra:** empate en puntaje, sin mejora medible; los tiempos de la primera ronda están contaminados por compilaciones.
Avisa mejor a ciegas, pero eso no se tradujo en mejores resultados. `jepa_compuerta_v2` y los pesos nuevos quedan apagados.
El 0/12 de B en `mdlite` no lo causaron los avisos: es el bucle de razonamiento cortado (sección siguiente), que no depende de JEPA.

### Razonamiento cortado que se copia a sí mismo (2026-12-12)

El motor corta un borrador por largo y agrega «I have thought about this long enough…». El harness lo reenviaba en
`reasoning_content`; el modelo lo copió igual letra por letra 37 pasos (frase de corte incluida) y en casi todos volvió a pedir
`listar .`. `temperatura_escape_bucle` no lo saca: con varias copias en el contexto la siguiente es casi segura.

Arreglo: `src/oop/razonamiento_historial.rs` (trait `FiltroDeRazonamiento`: `CortadoSinEscribir`, `CopiaDeOtroTurno`), interruptor
`razonamiento_cortado_fuera`, experimental. Repetición desde el punto del atasco (`inkling-brevedad/repeticion_corte.py`), primera
versión: sin arreglo las 3 siguen pidiendo `listar` (9/12, 0/12, 0/12; una se cortó por error de motor); con arreglo las 3 escriben
en el primer paso (3/12, 11/12, 10/12). La de 3/12 mostró un defecto: la nota iba dentro del razonamiento y el modelo también la
copiaba. Ahora el razonamiento se quita y la nota va en el resultado de la herramienta.

Alcance: habría actuado en 252 de 821 tareas guardadas, 237 de ellas completas; por eso necesita el A/B general
(`ab_razon_cortada.sh`, etiquetas `rc-{A,B}-{1,2,3}`) antes de encenderse.

**Resultado del A/B (4 tareas × 3 repeticiones por brazo; A = producción, B = con el interruptor):**

| | A | B |
|---|---|---|
| Puntaje | 102/138 | **118/138** |
| `mdlite` / `autograd_mini` / `optimizador_lbfgs_line` / `reparador_motor_agente` | 20/36, 32/42, 23/27, 27/33 | 31/36, 32/42, 23/27, 32/33 |
| Tareas completas | 9/12 | **12/12** |
| Fallos de herramientas | 127 | 58 |
| Tiempo | 5.488 s | 4.157 s |
| Tokens de salida | 358.138 | 280.775 |

**Entra:** encendido por omisión desde el 2026-12-13, con otra regla para las copias (sección final). Ninguna tarea baja su total. Límites: 3 repeticiones, y 10 de los 16 puntos de
ventaja salen de una sola corrida de A (`mdlite` 0/12, el bucle que se quería arreglar). Para volver atrás: `HARNESS_VIVO_DESACTIVAR=razonamiento_cortado_fuera`.

### Contenido cortado al escribir un ejemplo de llamada (2026-12-12)

Si el archivo que escribe el modelo trae una llamada de ejemplo en una línea (`<function=f><parameter=x>1</parameter></function>`),
el motor tomaba ese `</parameter>` como el cierre real y cortaba el contenido: 80 de 30.741 llamadas guardadas, en 12 tareas (11 de
`reparador_motor_agente`). Arreglo en `PolyStrata/serve/frontend.py` (`param_end`): si el valor empezó en línea nueva y ya contiene un
ejemplo así, solo lo cierra un `</parameter>` a inicio de línea. Si no hay ninguno al terminar la respuesta, vale la regla anterior,
pero nunca en una respuesta cortada por largo. Pruebas: `ToolCallInsideAValue` (fallan sin el cambio); 438 del motor en verde; 6/6
escrituras idénticas con el modelo real. Sigue abierto: un ejemplo con su cierre solo en una línea y `</function>` detrás se corta
como antes. El A/B de arriba corrió sin este arreglo, así que los puntajes de `reparador_motor_agente` no son comparables con
los que vengan.

**Base nueva de `reparador_motor_agente`** (`base_cierre_anidado.sh`, etiquetas `cn-B-{1,2,3}`, los dos arreglos puestos): 11, 11 y
10 de 11 = 32/33, igual que `rc-B`. Argumentos cortados: 7 → 0 (los 7 eran de una sola corrida, `rc-B-3`). Fallos 16 → 13, llamadas
95 → 77, tiempo 1.204 → 895 s: misma dirección, pero con 3 repeticiones que varían de 183 a 473 s no prueba una mejora de velocidad.
El punto perdido es `cortacircuito_backoff_exponencial` (`cn-B-3`), sin relación con los cortes.

## Robustez de cierre y Swift-Qwen4 (2026-12-12)

**De qué mueren las tareas** (1.096 en las trazas, sin TinyQuery): 945 completas; 49 terminan diciendo solo
«límite de pasos» (28 gastan el paso de gracia en otra herramienta; en 20 el modelo resumió, pero el proyecto no compilaba y
el resumen se descartaba sin mostrarlo); 11 por disyuntor; 2 por tiempo. En producción, además, motor sin
atender. Tres arreglos, sin interruptor porque no cambian lo que ve el modelo:

- **Cierre de rescate** (`src/rescate.rs`, trait `HechoDeCierre`): toda tarea `fallida` sin resumen del modelo termina con
  archivos tocados, última comprobación (y si hubo cambios después), guardia final, último fallo, cómo seguir y, si lo hubo,
  el resumen del modelo marcado como no verificado. 0 tokens.
- **Cancelar corta `bash`** y mata su grupo de procesos (antes, hasta 120 s). Las ediciones no se cortan a medias.
- **Motor cargando** (`PoliticaEsperaMotor`): puerto cerrado o 503 se espera cada 3 s hasta 180 s sin gastar el reintento.

**Swift-Qwen4-35B-A3B** (ukisai, Apache 2.0): comparado byte a byte con la base GSQ, solo cambian 100 tensores de atención;
expertos, PLE, MTP y perfil de expertos se reutilizan. Declara −48 % de tokens de razonamiento (medido por el autor a esfuerzo
`xhigh`; terceros ven entre 0 y −45 %). A/B local: `inkling-brevedad/ab_swift.sh`, etiquetas `sw-{P,S,V}-{1,2,3}` (P =
producción, S = Swift, V = Swift + LoRA v7). Cancelado a pedido del usuario: solo se midió velocidad.

| t/s (RTX 3060, mismo banco, 3 repeticiones) | Producción | Swift (sin LoRA) |
|---|---|---|
| Escritura, preguntas cortas | 74,7 | 73,9 |
| Escritura, sesión de agente | 72,4 | 78,0 |
| Lectura 16K / 32K | 1.994 / 1.983 | 1.998 / 1.993 |
| VRAM | 11.355 MiB | 10.927 MiB |

Velocidad prácticamente igual. No se midió si escribe menos tokens ni si resuelve igual. Las 20 proyecciones K/V vienen en BF16 y el
motor no las lee: `attn_bf16_a_q8.py` las pasa a Q8_0.

## Más rápido, con menos errores y más simple (2026-12-13)

Pedido: más rápido, eficiente y sin errores, lo más simple posible, y mejorar JEPA y la capa adaptativa. Todo salió de trazas
reales (36 tareas de producción y 485 de prueba; de las reservadas solo se miraron conteos). **Instalado el 2026-12-13** (08:43,
versión final a las 09:37). `src/` baja de 63.432 a 60.153 líneas y los interruptores de 55 a 53. Para volver atrás: binario,
unidad, consola y base anteriores están en `respaldos/optimizacion-20261213/produccion/`.

| 18 decisiones reales de producción × 2 respuestas | Antes | Ahora |
|---|---|---|
| Segundos por paso | 24,5 | 14,2 |
| Tokens de razonamiento | 991 | 444 |
| Cortados por largo o sin ninguna acción | 6 de 36 | 0 de 36 |
| Copiaron un razonamiento anterior | 18 de 36 | 0 de 36 |

Son pasos elegidos por difíciles: 12 en pleno bucle y 6 con razonamientos largos. En tareas sanas casi no cambia nada: 211 de 213
pedidos al modelo son idénticos a los de antes (99,1 %).

**Una tarea larga de verdad, repetida.** Mejorar la portada de la landing: en producción había dado 76 pasos en bucle y fallado. Se
repitió sobre una copia del código, sin red ni navegador y con 90 pasos como máximo (`inkling-brevedad/tarea_larga/`):

| Versión | Corridas | Qué pasó |
|---|---|---|
| Antes | 2 | Las dos en bucle y sin editar nada: una buscando una referencia de Instagram que no existe (565 s) y otra llamando 82 veces a `cargar_herramientas` (214 s) |
| Ahora, antes de arreglar `cargar_herramientas` | 2 | Una completa en 219 s; la otra en ese mismo bucle |
| Ahora | 3 | Ninguna en bucle. Dos corrigieron el encuadre del modelo 3D y lo comprobaron; la tercera revisó todo y no cambió nada. Las tres gastaron los 90 pasos sin cerrar (442 a 783 s) |

No sirve para comparar velocidad: cada corrida decide hacer cosas distintas.

### En qué se iba el tiempo

| Pruebas (18 corridas, 5.052 s) | | Producción (tareas reales) | |
|---|---|---|---|
| Modelo | 58 % | Modelo, sin contar lo ya corregido | ~95 % |
| Contrato esperando a un servidor que no iba a arrancar | 32 % | De lo que escribe, razonamiento | 81 % |
| Comandos colgados hasta agotar el plazo | 7 % | De ese razonamiento, copiado de pasos anteriores | 46 % |

El harness gasta unos 22 ms por paso: ahí no queda nada que ganar. Fuera del modelo, una corrida de `kvlite`, `flags` o `csvq`
pasó de 66 a 3,4 s.

### Errores corregidos (sin interruptor)

| Qué pasaba | Qué hace ahora |
|---|---|
| El contrato esperaba 90 s a un servidor lanzado sin su `--bind` | Lee el `--bind` de la especificación y deja de esperar si la invocación base falla: 90 s → 0,8 s |
| Un comando colgado quemaba el plazo entero y devolvía solo «excedió el plazo» | `src/proceso.rs`: tras 20 s sin escribir ni usar CPU se detiene, y siempre devuelve lo que alcanzó a escribir. Ninguno de 8.538 comandos reales durmió 10 s a propósito |
| Sin navegador, `cargar_herramientas` respondía «usa una consulta más general» y el modelo obedecía: 82 veces seguidas, hasta agotar la tarea | Dice que no hay ninguna, nombra las que existen y pide seguir sin ella: entre 4 y 7 llamadas |
| Con el proyecto fuera de home ningún `bash` puede correr, pero el fallo no lo decía: 19 intentos más y tarea fallida en 135 s | Dice que otro comando dará lo mismo: termina en 17 s y avisa qué quedó sin comprobar |
| `pkill -f X` mataba su propia terminal (143) y no corría lo que seguía (77 de 89 usos) | El comando viaja por el entorno y no en el `argv` (`aislamiento::lanzador`) |
| `listar`: ruta vacía (33) y patrón con `/` o `**` (11) daban error | Ruta vacía = raíz; `/` y `**` permitidos, sin entrar en `target`, `.git`, etc. |
| Pedía permiso por «kill » dentro de otra palabra (`.taste-skill`) o por cerrar su propio servidor | Límite de palabra; `kill` y `pkill` ya no piden permiso |
| Nadie contestaba un permiso: el modelo lo volvía a pedir, 5 min cada vez | El mensaje dice que nadie contestó y que siga por otro lado |
| Al editar Rust salían dos avisos de compilación (18 de 43 veces) y a veces se contradecían, porque uno no miraba las pruebas | Uno solo, y las mira (`cargo check --all-targets`) |
| Una respuesta cortada por repetir 256 veces lo mismo se explicaba como «escribe el archivo por partes» | Dice qué repitió |
| El mismo rechazo repetido | Se numera y dice cuántas pruebas pasaron la última vez |
| `leer_evento` con `desde: 0` fallaba | Es la primera línea |
| La batería fallaba a veces por un candado de campaña recién soltado | `Coordinador` lo suelta explícitamente al cerrarse |

**Permisos.** `kill` y `pkill` salen de la lista que pide confirmación: `bash` y `procesos` corren siempre en su propio espacio
de procesos y no alcanzan nada de afuera (`tests/sandbox_frontera.rs`).

**Seguridad.** Con el proyecto en `/tmp`, `procesos` lanzaba bwrap con el entorno del servidor y el modelo podía leerlo en
`/proc/1/environ`, token incluido. Ahora todo lanzamiento parte con el entorno limpio (`tests/auditoria_ronda2.rs`).

### JEPA y capa adaptativa

En producción JEPA decía «atascado compilando» en el 73 % de los pasos de tareas web, donde no se compila nada, y nunca
actuó: 0 avisos en 327 señales. No veía lo que de verdad frena al uso real, el razonamiento que se corta por largo o se copia
(28 % de los pasos).

| Medido en las 12 tareas reales, con redes que no las vieron (3 semillas, 292 ventanas) | Acierto | Entropía |
|---|---|---|
| Lo que corría | 16 % | 4,81 |
| Siempre la clase más común | 49 % | 0,97 |
| Regla simple: sigue lo de los últimos 6 pasos | 69 % | 1,07 |
| Red reentrenada con las señales nuevas | 73–76 % | 0,66–0,69 |
| Lo mismo + adaptador por modelo, en orden de fecha | 77–78 % | 0,65–0,66 |

- **Señal nueva:** un paso «gira» si se cortó tras pensar más de 1.024 tokens o si copió lo ya pensado (`secuencia_desde_eventos`).
- **Una sola acción:** con probabilidad de bucle ≥ 0,5, y desde ahí hasta el final de la tarea, cada razonamiento anterior de más
  de 1.000 caracteres vuelve al modelo solo con su final (hasta 800), donde está lo que decidió. Verlos enteros es lo que lo hace
  repetirlos. No se apaga a mitad de tarea porque cada cambio obliga a releer la conversación (17 s la típica, 25 s una de 48.000
  tokens).
- **Cuándo avisa:** en 341 pasos reales avisó en 4 tareas de 12, y ninguna terminó bien (3 fallidas, 1 cancelada); en las que se
  completaron, nunca. En las 40 corridas de prueba con esta red (310 señales), tampoco. En la tarea larga avisó en 4 de 5
  corridas, desde el paso 14 al 45, y una de ellas terminó bien: avisa que está dando vueltas, no que vaya a fallar.
- **Adaptador (`adaptacion_film`) encendido:** aprende al cerrar cada tarea y guarda su estado como evento de la tarea. Incluye
  los pasos en que JEPA actuó: si sirve, los bucles escasean y JEPA actúa menos.
- **Pesos dentro del binario** (`assets/jepa-base`, 691 tareas no reservadas). Ya no hace falta `HARNESS_VIVO_JEPA_ONNX`.

Cómo se eligió la acción, en los 13 pasos reales donde avisa (2 respuestas por paso, regla escrita antes de medir):

| Qué se hace al ver venir un bucle | Razonamiento | Cortes | Sin acción | Copias |
|---|---|---|---|---|
| Nada (producción) | 882 | 2 | 2 | 18 |
| Nada, con el filtro de copias nuevo | 481 | 2 | 3 | 4 |
| Pensar a lo más 512 tokens en ese paso | 315 | 12 | 6 | 6 |
| **Devolver solo las conclusiones** | **206** | **0** | **0** | **0** |

El tope de 512 era la acción anterior y salió: al cortarle la idea, el modelo cerraba tareas sin terminarlas. Junto con las
conclusiones era peor: en una respuesta inventó que había descargado un archivo, con un SHA-256 falso.

Se quitó (copias en `respaldos/optimizacion-20261213/`), de ~3.600 líneas a ~1.050:

| Pieza | Por qué |
|---|---|
| Avisos de JEPA al modelo y `jepa_compuerta_v2` | 0 avisos en producción; con muchos más avisos el A/B empató (113 contra 114 de 138) |
| Subir el razonamiento a R3 al ver un atasco | Nunca actuaba, y pensar más es lo contrario de lo que sirve en un bucle |
| `jepa_online` y `umbrales_por_modelo` | Hacían lo mismo que el adaptador: 78–82 % contra 77–78 % de acierto, peor entropía (0,66–0,68 contra 0,65), más un búfer y una carpeta por modelo |
| Sesión ONNX y modelo base heurístico | Solo se usaban los pesos en Rust |
| `oop::adaptacion` (859 líneas) | Sin llamadores |

### El filtro de razonamientos copiados (`razonamiento_cortado_fuera`)

Los bucles reales no copian letra por letra («Estoy repitiendo, cambio de estrategia» y el mismo párrafo de siempre), así que
ahora se mide qué parte está repetida: 60 % de los tramos de 8 palabras. Una copia suelta es sana, porque el modelo repasa su plan
justo antes de ejecutarlo, y decirle ahí «haz algo distinto» era un error. Actúa solo si no escribió nada y hubo otra copia en
los 6 turnos anteriores: quita 82 copias del uso real (antes 45) y 60 en 545 pruebas (antes 57).

### Interruptores quitados o fijados

| Interruptor | Qué pasó | Evidencia |
|---|---|---|
| `freno_lectura_v2` | Encendido por omisión; se borra `freno_lectura` (v1) | 48/48 en 14,5 min contra 46/48 en 19,7 |
| `razonamiento_cortado_fuera` | Encendido por omisión | 118 contra 102 de 138 (2026-12-12) |
| `tope_adaptativo` | Borrado, con todas sus versiones | Tabla de arriba |
| `footguns` | Borrado (~720 líneas con sus pruebas) | 65 contra 67 de 72; lo que detectaba ya lo cubren `reparar_alias`, `freno_lectura_v2` y `cierre_oportuno` |
| `reserva_razonamiento` | Borrado | Sin ventaja con ventana de 64K |
| `reserva_observada` | Borrado | 46/48 en 22,2 min contra 46/48 en 19,7 |
| `contrato_por_cambio` | Borrado | 46/48 en 24,2 min contra 46/48 en 19,7 |

Un guion viejo que nombre alguno de estos interruptores no arranca y el error dice cuál es.

**Lista vigente** (reemplaza las de las secciones v4 y v4.10). Apagados: `documento_control`, `experiencia`, `habilidad`,
`bucle_razonamiento`, `nucleo_tope`, `nucleo_capa`, `orquestador_plan` (encendido en producción), `departamentos_profundos`,
`rag_reranker`, `memoria_mdl`, `laboratorio_efimero`, `memoria_bf`, `laya_aduana`. Los otros 40 de `src/mejoras.rs` van encendidos.

### Cómo medir con este motor

PolyStrata no es determinista: el mismo pedido da respuestas distintas aunque la temperatura sea 0. Con el mismo binario dos
veces, una tarea tardó 78 y 115 s, y otra 50 y 36. Por eso comparar versiones corriendo tareas completas casi no distingue nada:
hacen falta ~120 parejas para ver un 10 % de tiempo y ~90 para ver 5 puntos. Se hizo, y salió esto:

| Ronda | Antes | Candidata (antes de sus últimos arreglos) |
|---|---|---|
| `opt`: 3 tareas × 3 | 94 de 108 en 1.719 s | 95 en 1.175 s |
| `fin`: 22 tareas × 1 | 96,6 % en 1.492 s | 98,6 % en 1.886 s |

Ninguna pasó la regla escrita antes (`opt` por perder 4 puntos en dos tareas; `fin` por tiempo), y la diferencia cabe en el ruido.
Lo que sí decide, en minutos y sin tareas nuevas (`inkling-brevedad/repeticion_pasos/`):

1. `equivalencia.py`: armar con los dos binarios el pedido de cada paso real y compararlos letra por letra. Lo idéntico no se mide.
2. `reales.py` y `accion_jepa.py`: pedirle al motor solo los pasos que cambian, varias veces, y leer las respuestas.

### En qué lee el motor (366 decisiones reales, 864 s)

| Causa | Segundos |
|---|---|
| Otra tarea usó el motor entre medio (36 pasos): relee toda la conversación | 302 |
| La ventana se llenó y se retiró una parte (11 veces) | 244 |
| Contenido nuevo y primer paso | 227 |
| Tras un razonamiento cortado, o el motor reiniciado | 93 |

Son los tokens leídos a 1.905 por segundo, la velocidad medida. El motor atiende una conversación a la vez: **conviene lanzar las tareas de a una**.

### Descartado

- **Devolver siempre solo las conclusiones**, sin esperar a JEPA: 89 contra 95 de 108 en `opt`. En tareas sanas el modelo pierde
  su plan.
- **Agregar la ayuda del compilador al aviso de cada edición.** En 30 pasos reales con 121 errores quedan 70 sin la ayuda y 71 con
  ella (`repeticion_pasos/ayuda_compilador2.py`).
- **Un `/tmp` que dure toda la tarea** (se resolvió después, en N16, con un `TMPDIR` aparte): 12 de los 56 fallos reales son archivos de `/tmp` de un comando anterior, pero las pruebas
  que crean `/tmp/algo_<pid>` chocarían con las sobras de la corrida anterior (en el aislamiento los PID se repiten).
- **Decirlo en la descripción de `bash`:** los que repiten el error bajan de 11 a 8 de 16. No alcanza para darla por buena.
- **`consulta_sin_falla` y `entorno_efimero`:** 65 de 72 contra 72. Borrados (unas 900 líneas).
- **Un aviso al repetir tres veces el mismo error de sintaxis:** 0 episodios fuera de tareas reservadas.
- **Retirar la ventana más tarde** (55 % en N4; N16 lo sube a 75 %, porque en un repo gigante sí pesa): los 11 retiros de producción cuestan 244 s de 6.471 (4 %), y después de ellos el
  modelo repite menos que antes (18 % contra 42 % de los pasos), porque también cortan bucles.
- **Otro texto en el aviso de presupuesto** («si ya está hecho, finaliza» o «todavía no has cambiado nada, hazlo ya»), en 23 pasos
  reales × 2: con la tarea terminada cierra 4 de 14 veces contra 0, pero sin cambios solo avanza 2 de 16 contra 1
  (`respaldos/optimizacion-20261213/pendiente/REGLA-AVISO.md`).

### Backlog

- Al retirar la ventana se pierde lo que ya se sabía imposible: en la tarea larga, una corrida volvió a buscar la red que no hay
  durante 17 pasos. Idea: que el resumen de lo retirado nombre los comandos que fallaron.
- Una tarea terminada que gasta sus últimos pasos en repetir la verificación queda como «fallida» por límite de pasos (en el repo gigante, 6 de 14 con N4 y 48 pasos; 1 de 14 con N16 y 90).
- `/tmp` persistente con un `TMPDIR` nuevo por comando: hecho en N16.
- El evaluador enciende Laya y producción corre sin ella. Con Laya, `t6_memoria_entre_sesiones` falla 3/3 porque no inyecta la
  nota aprobada; sin Laya, 24/24. Decidir cuál de las dos es la referencia.
- `scripts/promover.sh` no puede pasar hoy: `cargo fmt --check` y `clippy -D warnings` ya fallaban antes. Se instaló con
  `respaldos/optimizacion-20261213/pendiente/instalar.sh <binario>`, que respalda y vuelve atrás solo si el servicio no responde.
- El modelo no ve imágenes. En las tareas web, el 15 % del tiempo se va en capturas y su análisis, y en la que más iteró el diseño el
  46 % (29 % solo en descifrar píxeles a mano). Opciones: lector de imágenes de Strata en CPU, o al menos `python-pillow` en el sandbox.
- El núcleo entrenable (`nucleo_tope`, `nucleo_capa`, ~5.000 líneas) sigue apagado desde que se escribió: candidato a salir.


## Repositorios gigantes y tareas largas (2026-12-13, noche)

> Estado: versión **N16** (sha 116c3f3ee47b) **instalada el 2026-12-14 a las 00:56**, con la consola en 90 pasos en vez de 48. Para volver a N4:
> `respaldos/repo-gigante-20261213/instalar.sh --volver` (binario, unidad, cliente de la consola, base y código anteriores en `produccion/`).

Prueba: un repo de 7.862 archivos (~17 millones de tokens), 7 tareas × 2 corridas por versión (5 de editar, 2 de solo mirar), con revisión
oculta y la regla escrita antes de medir (`inkling-brevedad/repo_gigante/REGLA.md`). Nada de esto sale de las tareas reservadas.

| 14 corridas | N4 (instalada el 12-13 a las 09:37) | N5 | N8 | **N16** |
|---|---|---|---|---|
| Bien resueltas | 10 | 12 | 11 | **11** |
| Cerradas como completas | 5 | 12 | 14 | **12** |
| Segundos en total | 4.901 | 4.989 | 4.676 | **4.306** |
| Segundos en las 10 de editar | 2.962 | 4.169 | 3.811 | **2.750**, con 10 de 10 bien |
| Segundos en las 4 de solo mirar | 1.939 | 820 | 865 | **1.556** |
| Errores de herramientas | 155 | 77 | 33 | **57** |
| Recortes del historial | 3 | 0 | 0 | 3 |

N4 corre con 48 pasos como máximo y las demás con 90 (`mapa30`, 120 en todas): en las de editar cerró 3 de 10, y parte de su ventaja ahí es que se rinde
antes. Con 48 dejó como «fallidas» 5 tareas que la revisión oculta dio por bien resueltas. Con 90 cerraron bien, pasado el 48, una tarea real (paso 71)
y la larga de diseño web (63). El costo: una tarea perdida gasta unos minutos más; el plazo de una hora no cambia.

**Las 22 tareas normales, 1 vez por lado:** 94,5 puntos contra 95,0 de N4; completas 22 y 21; 1.975 y 2.292 s; 31 y 46 errores de herramienta. Quitando una
tarea en que a N4 la cortó el fusible, quedan iguales (1.534 y 1.558 s; 22 y 20 errores): en lo normal es un empate.

### Qué cambia

| Qué pasaba | Arreglo |
|---|---|
| El historial se recortaba al 55 % de la ventana o a los 64 pasos: 229 recortes en 918 tareas guardadas | Se recorta al 75 %, y sin tope de pasos cuando el motor da la medida: 40 |
| Cada comando partía con un `/tmp` vacío: en 107 de 1.049 tareas el modelo perdió sus propios archivos | `TmpTarea`: un `/tmp` por tarea que se borra al cerrar. `TMPDIR` apunta a otro que sí parte vacío en cada comando, para las pruebas que crean `algo_<pid>` |
| Una batería de pruebas detrás de `| tail` se cortaba por «quieta» a los 20 s | Cuenta lo que escribe todo el árbol de procesos, y respeta los `sleep N` del comando |
| `.env.example` y los archivos públicos del sistema daban error de permiso | Visibles. Los secretos reales siguen tapados |
| El modelo insistía con módulos no instalados o con la red | `GuardiaFaltante` lo dice una vez por nombre |
| No podía cerrar si una prueba ya fallaba en el código original | Si lo comprobó en una copia del original, puede cerrar |
| El aviso de bucle iba pegado al resultado y lo ignoraba en 174 de 186 casos | `aviso_bucle`: va como mensaje del turno a la tercera repetición |
| Armar el aislamiento recorría todo el repo en cada comando | Recorrido 10 veces más rápido |
| No usaba el entorno del proyecto | `.venv/bin` primero en el `PATH` |
| Tras un razonamiento cortado, dejaba el arreglo escrito en la respuesta y cerraba sin aplicarlo (2 de 765 tareas, las 2 de este repo) | `CompuertaSinHacer` se lo devuelve una vez, con su propuesta a la vista. Siguiendo los 2 cierres reales desde ese punto, 3 veces cada uno, aplica el cambio en 5 de 6 |
| El planificador automático dejaba `SPEC_PLAN.md` en el proyecto, incluso con «no cambies nada» (8 de 14 corridas; el modelo no lo abrió en 58) | Solo se escribe si se pide `/plan` |

### El freno de lecturas

Hasta N4, tras 10 lecturas sin cambios se **rechazaba** la siguiente y se ordenaba editar. Eso arruinaba los pedidos de solo mirar (`mapa30`: 0 de
120 puntos) pero en los de editar servía. En N5 y N8 pasó a ser una nota pegada a lo leído, y el modelo la ignoraba: antes de la primera
edición escribía el mismo plan hasta 8 veces, de 30 a 45 s cada una, **aunque lo tuviera a la vista**. Eran 159 s por corrida contra 69, casi toda
la diferencia entre N8 y N4 al editar. Medido en pasos sueltos (`repeticion_pasos/REGLA-FRENO.md`):

| En el paso en que salta | Edita (de 20) | En los de solo mirar, edita o cierra (de 12) |
|---|---|---|
| Nota pegada (N8) | 0 | 0 |
| Rechazo, con permiso para repetir la lectura | 3 | 0 |
| **Mensaje del turno (N16)** | **10** | **0** |

`aviso_lecturas` (`src/contexto.rs`) reemplaza a `GuardiaLecturas`, con 60 líneas menos. Vuelve cada 10 **pasos**, no turnos: en la primera
corrida estaba por turnos, con dos o tres lecturas cada uno, y el segundo aviso llegaba el doble de tarde.

### No entró: otra oportunidad cuando corta el fusible

Diez llamadas seguidas fallidas o repetidas terminan la tarea, con todo lo encontrado adentro: pasó en 3 de 8 corridas de `mapa30` y en 4 de 551
pruebas, y en ninguna de las 19 tareas reales. Medido desde los cortes reales (`repeticion_pasos/`, reglas en `REGLA.md`); hoy todos dan 0:

| Qué se hace al abrirse el fusible | Resultado |
|---|---|
| A. Un último turno para responder, solo con el aviso (3 cortes de `mapa30`) | responde en 1 de 3 |
| B. Lo mismo, y el pedido no ofrece herramientas | responde en 2 de 3 |
| C. Lo mismo que A, y cada llamada repetida sale del historial menos la primera | 60, 60, 36, 36, 59 y 60 de 60 puntos, pero en tareas con ediciones dejaría a la vista pruebas viejas |
| D. Queda la última copia en vez de la primera | responde en 4 de 6 |
| F. Cada llamada una vez entre cambio y cambio de archivos | 60, 36, 59, 60, 36 y 59; en 2 de los 4 cortes de `mdlite` sigue trabajando en vez de responder |
| G. La tarea sigue una vez más, con el historial de F | 59, 57, 59, 0, 57 y 0 (pedía 5 de 6); los 4 de `mdlite` siguen y escriben el primer archivo |

Lo que sirve es sacar las repeticiones: con las diez copias a la vista el modelo vuelve a escribir la misma búsqueda aunque el aviso diga que no, y en el
corte más pegado el pedido baja de 73.700 a 27.000 tokens. G es lo mejor que hay y supera a lo actual, pero no cumplió su regla y el caso es raro. El
código está en `respaldos/repo-gigante-20261213/no-entro/`. Si se retoma: en las 2 que fallan el modelo arma la respuesta en el razonamiento, anuncia que la
va a entregar y en vez de eso llama otra vez a la herramienta.

### No entró: avisar que ya comprobó bastante

Con tres comprobaciones en verde y sin cambios entre ellas, el turno decía «escribe ahora la respuesta final». Con el trabajo terminado cerró 20 de
20 veces (8 sin el aviso), pero también 3 de 4 con trabajo pendiente: en `ledger` faltaban tres archivos y el modelo, obedeciendo «sin llamar
herramientas», los escribió en la respuesta (`repeticion_pasos/REGLA-VERDES.md`). Que las pruebas pasen no dice si falta algo del pedido.

### Lo que queda

- Entre la primera prueba que pasa sin más ediciones y el cierre se va el 13 % del tiempo en 1.303 tareas, y 18–36 % en el repo gigante.
- Correr la misma batería otra vez solo para filtrar la salida de otra forma: 4–8 % del tiempo en el repo gigante.
- La tarea larga de diseño web agotó los 90 pasos en 8 de 9 corridas de las versiones anteriores. Con N16 y 128 pasos cerró en 63 (435 s, sin errores
  de herramienta). Es una sola corrida.
- Si un mismo comando corre las pruebas y además muestra un registro viejo con «FAILED», la compuerta de cierre lo toma por una falla nueva y el modelo
  gasta pasos tratando de esquivar el texto (17 en la prueba de instalación). Viene de antes de N16 y pasó 1 vez en 1.125 tareas; leer el texto acierta en
  casi todos los demás casos, porque descubre fallas tapadas por `| tail`. Idea: que el rechazo diga «si es de un registro viejo, corre la prueba sola».
- Cortar el bucle en que el modelo anuncia la respuesta final y en vez de eso repite una búsqueda (ver «No entró» arriba).

## Revisión al cerrar, pasos por tramos y endurecimiento (N33, instalada 2026-12-14)

**Instalada:** `N33` (`776401a69b39`, 481 pruebas pasan / 0 fallan / 4 ignoradas; `probar.py` 40/40 escenarios verificados; `OOMPolicy=continue` en `harness-vivo.service`; consola parchada con selector `revisión: privada / normal`). Respaldo de N16 (`116c3f3ee47b`) en `respaldos/revision-20261214/produccion/`; vuelta atrás: `respaldos/revision-20261214/instalar.sh --volver`.

### Qué entró (N17–N33)

1. **Revisión al cerrar con ojos frescos (`src/revision.rs`):** tras pasar las compuertas y haber archivos cambiados, revisa sin la conversación usando el pedido y los archivos cambiados (con marcas `+` en las líneas nuevas de esta tarea y nombrando todos los archivos que no caben en el presupuesto). Primera vuelta abierta, hasta 2 comprobaciones de lo anotado. Por defecto **privada** (nada sale del PC); en modo **normal** puede usar `meta/muse-ember-1.1:free` por OpenRouter (`zdr: true`, `data_collection: "deny"`, `max_price: 0`, salvo carpetas `siempre_privadas`).
2. **Pasos adaptativos por tramos y cierre por tiempo (`src/contexto.rs`, `src/trabajador.rs`):** al llegar al tope de pasos, si la tarea sigue avanzando y queda tiempo, abre otro tramo; al quedar menos del 5 % del plazo (máx. 3 min), el paso siguiente pasa a ser turno de cierre con resumen.
3. **Turno de cierre fiable (`src/motor.rs::cerrar`, `src/contexto.rs::toca_cerrar`):** en el último paso, o tras 3 negativas seguidas de la misma prueba ya aprobada, el pedido nombra `continuar` (`tool_choice`) y su `hito` se toma como respuesta final; un cierre rechazado reinicia la cuenta.
4. **Corte por fallos con resumen y depuración sin corte falso (`trabajador.rs::completar_fallo`, `contexto.rs::fallo_que_avanza`):** a los 10 fallos seguidos (12 cortes seguidos) baja el tope al paso siguiente (`motivo: "fallos"`) para que el modelo cierre con resumen en vez de abortar en seco. Editar código y correr pruebas en la misma llamada con pruebas aún en rojo ya no suma a la racha de fallos.
5. **Fallas no enmascaradas y compuerta HTTP (`contexto.rs`, `contrato.rs`):** `salida_fallo_comprobacion` detecta fallas de Cargo, unittest, Node, Go, TS y C/C++ incluso detrás de `| head` o `| grep`. `@@DENUEVO` evita marcar un `409` legítimo al repetir un `POST` creador como lectura partida.
6. **Sandbox, consola y robustez (`aislamiento.rs`, `aplicar_consola.py`, `instalar.sh`):** límites blandos (`ulimit -S`) dentro del sandbox para herramientas como AddressSanitizer; `OOMPolicy=continue` en systemd; reintentos del motor (3 intentos) y espera visible de 3 min si está arrancando; mensajes de hasta 64 KB; preservación de saltos de línea CRLF y aviso de Latin-1; `/deshacer` limitado al último turno de la conversación; arranque automático de `harness-vivo` desde la consola.

### Resultados medidos (reglas en `inkling-brevedad/revision_adaptativa/REGLA.md`)

| Medición | Resultado | Regla | Veredicto |
|---|---|---|---|
| Revisión con revisor local (N27-local, 42 no reservadas + 18 reservadas) | Suben 16/25, baja 1, recupera 41/87 pts (reservadas: 17/30, baja 1) | ≥ 10 suben, ≥ 30 %, ≤ 1 perfecta baja | **PASA** |
| **Tramos en tareas largas (N33, 12 corridas)** | **9/12 `completa`**, **9 suben, 0 bajan** (9.878 s; N27 había quedado en 5/12) | ≥ 7/12 `completa` y `suben > bajan` | **PASA** |
| **Las 6 que repetían (N33)** | **0 tramos abiertos** en las 6 | ≤ 1 tramo cada una | **PASA** |
| **Candidata final (`N33-piloto`, `--piloto 6 --sin-reservadas` vs `N27-local`)** | **6/6 `completa`**, recupera 9/10 pts, 1 menor que `N27-local`, 0 sin cerrar | ≤ 1 menor que `N27-local`, 0 sin cerrar | **PASA** |
| **Conversación real con consola parchada (4 turnos)** | **4/4 `completa`**, 0 anomalías; detectó en vivo fallos enmascarados por `| tail`/`| grep` | Sin tropiezos del harness | **PASA** |
| Recordatorios de fallas (`recordar_fallas`, N27) | 100 % con y sin ellos | Bajar ≥ 25 % fallas en 1.ª revisión | **NO PASA (apagado)** |

## Memoria acotada, contexto sin pérdida, detector de bugs silenciosos, JEPA + atención adaptativa y ciclo diario (N34, instalada 2026-12-15)

**Instalada:** `N34` (`8bc8b332268a`, **490 pasan, 0 fallan, 4 ignoradas**; `probar.py` ok; `N34-piloto` 6/6 `completa`, 9/10 pts recuperados, 1 menor vs `N27-local` → **PASA**; conversación 4 turnos 4/4 `completa`, 0 anomalías). Respaldo de N33 (`776401a69b39`) en `respaldos/n34-20261215/` y de N16 (`116c3f3ee47b`) en `respaldos/revision-20261214/produccion/`.

1. **Memoria y contexto independiente de la ventana (`persistencia.rs`, `memoria/e5.rs`, `contexto.rs`):** techos SQLite (`cache_size = -16000`, `wal_autocheckpoint = 1000`, `journal_size_limit = 32 MiB`), `Almacen::mantener()` (`wal_checkpoint(TRUNCATE)` + `PRAGMA optimize`), E5 ONNX a 2 hilos por defecto, retiro temprano en ventanas chicas (`quedan >= 4` si `umbral <= 16K`), y **Atlas determinista de pasos retirados** (sin tocar el prefijo KV) conservando archivos modificados, archivos leídos con rangos de líneas fusionados, búsquedas previas, errores aún abiertos y última comprobación con `#id` recuperable vía `leer_evento`/`buscar_memoria`.
2. **Detector de bugs silenciosos y diagnóstico en vivo (`diagnostico.rs`, `trabajador.rs`, `servidor.rs`, `main.rs`):** audita salidas `bash` con `exit 0` y bloquea falsos verdes (`pruebas_en_cero`, `todas_omitidas`, `excepcion_en_salida_cero`, `pipe_enmascaro_fallo`) más registro observacional de `fallback_silencioso`; persiste eventos `anomalia_silenciosa` en SQLite y en `diagnostico.jsonl` con rotación automática a 5 MiB; cierra la alternancia cosmética de comprobaciones verdes (`-q`/`-v`/`--nocapture`/`| tail`); visible en `harness-vivo diagnostico` y `GET /api/diagnostico`.
3. **JEPA + atención adaptativa + auto-mejora diaria (`oop/jepa.rs`, `contexto.rs`, `scripts/ciclo_diario.py`, `deploy/harness-vivo-diario.{service,timer}`):** conecta `ParalisisLectura` y `AtascadoCompilacion` (con adaptador FiLM) a directivas efímeras de atención en `aviso_final` (enfriamiento de 6 pasos, 0 impacto KV); timer systemd diario (`04:00`, CPU `Nice=15`) que ejecuta `ciclo-diario` (mantenimiento SQLite/WAL, poda de vectores no verificados, compactación int8, informe `diario-YYYY-MM-DD.{json,md}`) y reentrena JEPA en CPU solo con ≥ 200 ventanas nuevas y promoción estricta con respaldo + drop-in systemd automático.

## Meta-Caja OOP de Conductas, Ergonomía de Herramientas, Juez OpenRouter y Cosecha RL/LoRA (N35, instalada 2026-12-15)

**Instalada:** `N35` (`4dea6f7d6763`, **498 pasan, 0 fallan, 4 ignoradas**; `probar.py` 6/6 ok; conversación 4 turnos con Qwen local 4/4 `completa`, 0 anomalías, 0 errores de esquema en herramientas). Respaldo de N34 (`8bc8b332268a`) en `respaldos/n35-20261215/`, N33 (`776401a69b39`) en `respaldos/n34-20261215/` y N16 (`116c3f3ee47b`) en `respaldos/revision-20261214/produccion/`.

1. **Ergonomía OOP de herramientas hacia 0 errores (`oop/herramientas.rs`, `footguns.rs`, `herramientas.rs`, `trabajador.rs`):** `FiltroCoercionTipos` en `filtros_estandar()` de `CajaHerramientas`/`FabricaCajas`; alias reales (`old`/`new`/`archivo`/`carpeta`/`evento`), coerción suave texto→número/booleano, `editar_archivo` tolerante a espacios finales o bloque sin sangría externa (`ind_v == 0 && ind_n == 0`) protegiendo Python, `leer_archivo` sobre carpeta devuelve `listar`, `editar_archivo` solo con `contenido` enruta a `escribir_archivo` con checkpoint, y `leer_evento` normaliza `desde: 0` → `1` respetando `offset`.
2. **Meta-Caja OOP de Conductas + Inyección de Razonamiento agnóstica al modelo + Política RL (`oop/conductas.rs`, `contexto.rs`, `main.rs`):** hermana OOP de `FabricaCajas`: `FabricaConductas` construye `CajaConductas` con `Conducta`s cuyas `PropiedadHabilidad` editables se traducen en skills; detecta patrones sostenidos en el tiempo (`PatronTemporal`) desde trazas, errores, anomalías, hallazgos y consejos del juez; disecciona el razonamiento (`DiseccionadorRazonamiento`) e inyecta cambios en vivo vía `CadenaInyectoresRazonamiento` (`PromptEfimero` universal sin tocar caché KV, `PresupuestoRazon`, `SteeringLatente` en generación si el motor lo soporta, y `ReescrituraRL`); puntúa trayectorias con `PoliticaObjetivoRL` (`EvaluadorPoliticaEstandar`), ventajas GRPO y pares DPO (`harness-vivo conductas`).
3. **Juez OpenRouter `:free` con respaldos + Cosecha diaria automática para LoRA/RL (`revisores.rs`, `scripts/cosechar_lora.py`, `scripts/ciclo_diario.py`):** soporta hasta 2 `modelos_respaldo` `:free` con ZDR + `max_price: 0` y reintentos acotados (`[8, 16]` s) antes de caer al juez local; el ciclo diario actualiza `conductas/caja_conductas.json` y cosecha en `~/.local/share/harness-vivo/entrenamiento/` (`correcciones_revisor.jsonl`, `autocorreccion_herramientas.jsonl`, `hpd_verificadas.jsonl`, `rl_recompensas.jsonl`, `rl_pares_dpo.jsonl` y `receta_entrenamiento_auto.json`, filtrando `siempre_privadas`, reservadas y secretos/RUTs; nunca lanza GPU sin confirmación).

## Endurecimiento E2E, Latencia 1 ms, Barrido 100×10, Autonomía Qwen4 y LoRA `hpd-v8-auto` (N36–N37, instalada 2026-12-15)

**Instalada:** `N37` (`79a3d7d3994f`, **500 pasan, 0 fallan, 4 ignoradas**; `harness-vivo.service` activo en `127.0.0.1:8787`, `contexto_ms = 1.0 ms`). Respaldos: N36 (`93d5e3c99b27`) en `respaldos/n37-20261215/`, N35 (`4dea6f7d6763`) en `respaldos/n36-20261215/`, N34 en `respaldos/n35-20261215/`.

1. **N36 — 3 bugs silenciosos del pipeline de conductas + optimización de latencia (`oop/conductas.rs`, `memoria.rs`, `contexto.rs`):** lectura de `razonamiento_paso` (string) en vez de `razonamiento` (int `0..3`), `revision.fallas` booleano + error de transporte, detección minúscula de `"bug silencioso en comprobación"`/`"exit enmascarado por pipe"` desde paso 1, caché OOP `CodificadorConCache` (32 consultas E5) y caché por `(PathBuf, SystemTime)` de `caja_conductas.json` (`contexto_ms` **`46–167 ms → 1.0 ms`**).
2. **Barrido 100 tareas cortas × 10 intentos (`scripts/experimento_100x10.py`, Qwen4 local + N36):** `987/1000` (`98,7 %`) en oráculos externos (`200/200 = 100 %` construyendo 20 mini-harnesses OOP), **conductas emergentes automáticas desde `t005`** (`770` evidencias, `266` inyecciones en vivo, `14` pares DPO, RL `+0.7136`), mejora 1.ª→2.ª mitad en cierre (`96,0 % → 98,2 %`), errores de herramienta (`0,500 → 0,428`, `-14,4 %`) y duración (`12,23 s → 11,73 s`).
3. **N37 — 7 bugs silenciosos reales descubiertos por el propio Qwen4 + autonomía (`scripts/mision_qwen4_automejora.py`):** Qwen4 construyó su mini-harness OOP (`17/17` tests OK, `0` errores), auditó el código real del harness y encontró **7 bugs silenciosos verificados** que ya quedaron parchados en N37 (`cosechar_lora.py` ×5, `oop/conductas.rs::ultimo_fallo_por_herr`, `diagnostico.rs::es_ejecutor_pruebas` por segmento), y planificó su propio entrenamiento LoRA (`plan_lora_qwen4.json`).
4. **LoRA `hpd-v8-auto` entrenado en Google Colab L4 y fusionado sobre base limpia (`scripts/armar_dataset_qwen4_v8.py`, `entrenar_qwen4_l4.py`, `colab_qwen4_l4.py`, `fusionar_lora_v3.py`):** `631` ejemplos limpios (`0` privados/reservados/pipes), entrenamiento 30 pasos en L4 (`20,68 GiB` pico, `0,89 u`, `loss_acciones` **`0,3634 → 0,1489` `-59,0 %`**, `loss_razonamiento` **`0,9251 → 0,7416` `-19,8 %`**), fusionado sobre base limpia `qwen4-35b-a3b-40-gsq-iq3xxs-abl` con `v3_q8_opt_proj` (`proj=0,8566`, `rel_mse=0,005338`), empaquetado en `pack40-gsq-iq3xxs-abl-hpd8-auto` y cargado en `strata-qwen4-35b-gsq-iq3xxs-abl-hpd8-auto.json`.

## Conductas a Erradicar, Contraste entre LoRAs y Mapeo Mecanicista de Qwen4 (N38, instalada 2026-12-15)

**Instalada:** `N38` (`0d37ff8bf55c`, **501 pasan, 0 fallan, 4 ignoradas**; `harness-vivo.service` activo; respaldo de N37 en `respaldos/n38-20261215/`).

1. **Conductas a Erradicar + Contraste entre LoRAs (`oop/conductas.rs`, `main.rs`):** `PolaridadConducta::{Construir, Erradicar}` agrega 4 anti-conductas (`erradicar_sobrediagnostico_auditoria`, `erradicar_pipe_enmascarador`, `erradicar_edicion_ciega`, `erradicar_paralisis_relectura`), corrige `corregida` real por evento y añade `harness-vivo conductas --contrastar <DB_CANDIDATO>` (`--contrastar-modelos`).
2. **A/B pareado `hpd7` vs `hpd8-auto` (`eval_ab_hpd7_vs_hpd8.py`, `eval_ab_estres_duro.py`):** estándar `16/16` vs `16/16` con **`-32,8 %` tokens de razonamiento** en `hpd8-auto`; estrés duro **`7/8` vs `6/8`** con **`-50 %` menos sobrediagnóstico (`FP 4 → 2`)**, pero `+38 pp` más pipes ruidosos (`3/8 → 6/8`) — detectado automáticamente por `--contrastar`.
3. **Mapa mecanicista 40 capas × 256 expertos MoE + ablación causal (`mapear_circuitos_qwen4.py`, `ablar_circuitos_qwen4.py`, `strata-probe`):** mapeadas capas y expertos específicos de `pipe_enmascarador` (`|cos|=0,13`, `L28 E099`, `L07 E005`, `L37 E165`, `L11 E138`, `L15 E033`), `sobrediagnostico` (`L30 E197`, `L35 E174`, `L02 E167`) y `razonamiento` (compuerta de inicio `L01..L10` `-71,6 %` en `project`, regulador `L21..L30` `-67 %` a `-91 %` en `add`, corte total `0,0` tok en `L18..L35 add -0,8`).
