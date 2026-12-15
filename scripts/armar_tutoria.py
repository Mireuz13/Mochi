#!/usr/bin/env python3
"""Dataset de tutoría del Nivel 3 (2026-12-06): el trabajo de ingeniería del harness de estos días, para que el LoRA de
Qwen4 aprenda el oficio de meta-agente (diagnosticar, cambiar lo mínimo con una prueba que falle sin el cambio, y decidir
con evidencia). Solo artefactos del harness (nada clínico ni personal; rutas anonimizadas).

Fuentes:
  1. Respaldos `<archivo>.bak-<etiqueta>-<fecha>` en src/, scripts/, tests/: ordenados por fecha, cada par consecutivo
     (respaldo → siguiente respaldo o archivo actual) es un cambio; su etiqueta indexa la explicación en CAMBIOS.
  2. docs/experimentos.jsonl: una decisión por hipótesis (adoptar / descartar / pendiente) con su evidencia.
Salida: JSONL compatible con qwen4_lora.py (messages, ignore_prefix, vista, particion, peso_vista, tarea, tools).
Uso: python3 armar_tutoria.py --salida ~/.cache/harness-vivo/hpd/tutoria-72h.jsonl
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
from pathlib import Path

HV = Path.home() / "ai/herramientas/harness-vivo"
SISTEMA = ("Eres el ingeniero del harness harness-vivo (Rust; filosofía OOP: cada mecanismo es un trait polimórfico con "
           "implementaciones y una cadena componible). Reglas: cambio mínimo, una prueba que falle sin el cambio y pase "
           "con él, verificación matemática antes de implementar una fórmula, y decisiones de A/B con evidencia "
           "estadística (e-values pareados), no a ojo.")

# etiqueta del respaldo → (síntoma, diagnóstico, prueba). Fuente: docs/mapa-mejoras-mvp.md §5–§29.
CAMBIOS = {
    "cierre-rescate": ("49 de 1.096 tareas terminaban sin decir qué quedó hecho: el usuario recibía solo «límite de pasos o "
                       "plazo agotado»; cancelar no cortaba un bash en curso; un motor cargando mataba la tarea a los 2 s.",
                       "El harness arma el resumen con hechos del registro (no le pide otro al modelo); cancelar suelta el comando y "
                       "mata su grupo de procesos; puerto cerrado o 503 es «esperar», no «fallar», con tope de 180 s.",
                       "tests/turno_servidor.rs: 4 pruebas nuevas; la de cancelar falla si se quita el corte. Suite 441 en verde."),
    "film-jepa": ("JEPA avisaba en 31 % de los atascos y FiLM tenía peso 0,97 sin haber aprendido nada.",
                  "Las señales de entrenamiento salen del mismo código Rust que corre en producción; la compuerta veta solo lo que "
                  "los hechos contradicen; FiLM es un sesgo por régimen comparado contra la propia red, no contra predecir 0.",
                  "453 tareas reservadas: atascos avisados 31 % → 74 %, avisos acertados 76 % → 84 %; suite 433 en verde."),
    "auditoria": ("En el servidor, las tareas largas morían con «la reserva perdió su vigencia», los permisos no llegaban a la "
                  "consola y al acabarse el plazo se informaba «cancelada por el usuario».",
                  "La reserva de un paso cubre siempre su plazo (se renueva al empezar y mientras se espera a una persona); "
                  "sin clientes SSE la confirmación se niega en 5 s; el plazo agotado es un fallo con su motivo; cancelar corta la generación.",
                  "tests/turno_servidor.rs: 6 de las 7 pruebas fallan con el código anterior y las 7 pasan con el nuevo."),
    "alias": ("MiniCPM5 sacaba 0/12: llamaba a bash con `command` en vez de `comando` y la herramienta fallaba.",
              "Los modelos usan alias de argumentos; repararlos siempre (no como mejora opcional) y avisar al modelo.",
              "Una llamada con `command` se ejecuta como `comando` y la salida trae el aviso de reparación."),
    "cierre": ("guardia_final volvía a correr un comando del modelo que editaba archivos y guardaba snapshots que no compilaban.",
               "Usar un comando fijo (`cargo build --release && cargo test`) y guardar snapshot solo con cargo test en verde.",
               "Un snapshot solo existe tras una comprobación completamente verde; el comando de guardia es fijo."),
    "freno": ("Qwen4 perdía tareas largas leyendo en el 47-54 % de los pasos sin editar.",
              "Freno de lectura: tras muchas lecturas sin edición, rechazar una lectura y pedir que edite o compile.",
              "Con 6 lecturas en 8 pasos y ninguna edición, la siguiente lectura se rechaza una vez."),
    "jepa": ("La cabeza JEPA base daba avisos falsos en Qwen4.",
             "Cabeza Laplace propia por modelo sobre el encoder compartido, con aprendizaje online acotado.",
             "Sin trazas del modelo se usa la base; con su cabeza, el aviso usa la del modelo."),
    "gets": ("El contrato no probaba los GET sin parámetros que la SPEC promete con 200 (/healthz, /metrics).",
             "contrato_get: pedir esos GET y avisar si no responden 200.",
             "Una SPEC con `GET /healthz → 200` y un servidor que responde 404 produce el aviso."),
    "det": ("Dos corridas idénticas divergían desde el paso 6: tiempos, fechas y rutas variaban en el contexto.",
            "Modo determinista: fecha fija, sin minutos, rutas del proyecto normalizadas y salidas de test ordenadas.",
            "Con HARNESS_VIVO_DETERMINISTA=1 dos contextos del mismo estado son idénticos byte a byte."),
    "inst": ("guardia_final esperaba 600 s y dejaba la GPU ociosa.",
             "Tope de 180 s para la comprobación final.",
             "La comprobación final se corta a los 180 s."),
    "f2": ("El tope de razonamiento era fijo por nivel aunque el modelo agotara o desperdiciara su presupuesto.",
           "F2 tope_adaptativo: duplicar si el paso anterior agotó el tope, reducir a la mitad tras 3 pasos con < 25 % usado.",
           "Con historia (512, 512 agotado) el siguiente tope es 1024; tres pasos holgados lo bajan."),
    "f5": ("freno_lectura disparaba poco y contrato_intermedio solo en hitos fijos (50 %, 75 %).",
           "Reglas como funciones puras (freno 7/10 o > 60 % en 15; contrato tras editar) con la regla vieja intacta.",
           "La regla vieja da lo mismo que antes y la nueva detecta casos que la vieja no veía."),
    "ejemplos": ("El modelo implementaba --data cuando la SPEC pedía --data-dir y nadie lo detectaba antes del cierre.",
                 "contrato_ejemplos: mandar los POST de ejemplo de la SPEC y verificar el flag de directorio de datos.",
                 "Un servidor que ignora --data-dir produce la falla de contrato correspondiente."),
    "agotada": ("Una tarea que cerraba en el último paso se contaba como completa y ensuciaba las métricas.",
                "Estado `agotada`: cierre en el último paso = fallida con marca y evento propio.",
                "Finalizar en el paso max_pasos deja estado fallida y un evento agotada."),
    "acotar": ("Un worker quedó 'activa' en el paso 43 sin error: tras escribir un archivo de más de 32 KB el evento quedó "
               "con JSON roto y la lectura estricta del paso siguiente tumbó el worker.",
               "registrar() cortaba el contenido a 32 KB como texto crudo. acotar_evento recorta los textos más largos "
               "DENTRO del JSON con una marca, para que siga siendo válido.",
               "Escribir un archivo de ~45 KB y leerlo: la tarea completa y todos los eventos son JSON válido (falla con el corte viejo)."),
    "razon": ("Las trayectorias exportadas no traían el razonamiento: el LoRA aprendió a cerrar </think> de inmediato y caía en bucles.",
              "Guardar reasoning_content en el evento decision de cada paso (sin volver al prompt) y exportarlo en el turno.",
              "Un motor espía con razonamiento: se exporta en el turno correcto y nunca vuelve al motor (falla con la exportación vieja)."),
    "bf": ("La compuerta MDL v1 crecía sin techo con n: una lección vieja tardaba 30 fallos en salir.",
           "Factor de Bayes unilateral (Simpson-16) sobre conteos descontados γ = 0,95 (n_eff ≤ 20), verificado matemáticamente antes.",
           "bf_bits coincide con la versión Python verificada a 1e-9; sale tras 6 fallos y no por 1; migración desde el esquema viejo."),
    "check": ("En las tareas largas la mitad de las corridas se atascaba peleando con el compilador (7-17 compilaciones rojas).",
              "chequeo_tras_edicion: cargo check (~0,1 s incremental, medido) tras editar un .rs, con hasta 6 errores pegados a la edición.",
              "Escribir un .rs con error de tipos trae el E0308 en la salida; corregirlo trae 'compila'; un .txt no dispara (falla sin el interruptor)."),
    "venv": ("Las tareas de deep learning necesitan torch, pero el sandbox solo ve /usr y el proyecto.",
             "HARNESS_VIVO_PYTHON_VENV monta el venv en solo lectura, primero en el PATH, con hilos limitados a 2 y sin GPU visible.",
             "Con la variable, numpy carga, torch tiene 2 hilos y cuda es False; sin ella, numpy no existe."),
    "oop": ("memoria_bf y chequeo_tras_edicion se habían agregado como funciones con un bool, rompiendo la filosofía OOP del harness.",
            "Extraer traits polimórficos: CompuertaMemoria (CompuertaMdl, CompuertaBayes) y DiagnosticoTrasEdicion (DiagnosticoCargo, CadenaDiagnosticos).",
            "La batería completa pasa sin cambios: el refactor no altera el comportamiento."),
    "solo": ("hpd_preparar descartaba el turno de cierre: 8 cierres en 1.022 ejemplos.",
             "`sorted(inicio ∪ cierre ∪ controles)[:24]` cortaba por el final; inicio y cierre pasan a ser obligatorios.",
             "Con el código original reconstruido una trayectoria de 61 turnos queda con 0 cierres; con el arreglo, 1."),
    "venvpath": ("En todas las tareas con numpy/torch la primera prueba fallaba con `No module named 'numpy'` aunque el venv "
                 "se montaba: el test del aislamiento pasaba.",
                 "con_toolchains (que agrega cargo al sandbox) REEMPLAZABA el PATH del aislamiento por cargo/bin:/usr/bin:/bin "
                 "y borraba el venv. El test llamaba a aislamiento::comando sin pasar por con_toolchains. path_con_cargo "
                 "antepone cargo sin borrar lo que había.",
                 "con_toolchains sobre un argv con PATH=/venv/bin:... conserva /venv/bin (falla con el reemplazo viejo)."),
    "rutas": ("Una A/A (el mismo brazo dos veces, motor ya reproducible) divergía: kvlite en el paso 23, el resto heredaba.",
              "La nota «Compilé el proyecto por ti» la agregan las guardias DESPUÉS de normalizar la salida y traía la ruta "
              "absoluta con la etiqueta de la corrida; los errores de herramientas no se normalizaban nunca. "
              "texto_para_modelo() normaliza el texto FINAL en éxito y fallo.",
              "Una nota y un error con la ruta del proyecto quedan con `.` en modo determinista y sin tocar fuera de él."),
    "semilla": ("Con temperatura 0, la recuperación de bucles del servidor sube la temperatura a 1,0 y muestrea sin semilla.",
                "En modo determinista cada pedido lleva seed=1: el muestreo de la recuperación se vuelve reproducible.",
                "semilla_determinista(true) = Some(1); fuera del modo determinista no se manda."),
    "politica": ("Para medir si Laya aporta hacía falta una política constante de razonamiento, y el modo `max` era un if suelto.",
                 "Trait PoliticaRazonamiento (SegunSelector, EsfuerzoMaximo, Constante) guardado en Politica; "
                 "HARNESS_VIVO_ESFUERZO=fijo:2:512; el piso de la Capa 0 sigue valiendo.",
                 "preparar() con Constante{2,512} da R2/512 aunque el selector proponga R0 o R3 (falla sin el cableado)."),
    "plazo": ("Tras un bash que agotó el plazo de 300 s el modelo repitió el mismo cargo test tres veces (15 min perdidos).",
              "GuardiaPlazoAgotado en la cadena de guardias (experimental aviso_plazo): explica stdin/bucle/cuadrático y "
              "sugiere `timeout 20 … </dev/null`.",
              "Un fallo de bash con «excedió el plazo» trae la nota; un fallo común, una lectura o un éxito no."),
    "ventana": ("El umbral de retiro del historial estaba fijo en 36K tokens, calibrado para una ventana de 64K; la ventana es 128K.",
                "U(V) = mín(0,55·V, V − 18.700): reproduce 36K con 64K, da ~72K con 128K y deja margen con cualquier V "
                "(verificado antes; 0,55·V solo falla a 32K).",
                "Con 128K, 50K de entrada no retira y 80K sí; con el fijo de 36K, 50K retiraba."),
    "detnorm": ("En modo determinista `normalizar_salida` corrompía `leer_archivo` (SPEC.md/código con 500ms/30s -> Xs) y dejaba sin normalizar `/tmp/tmp.*`, `plazo de N s` y TIDs de pánico Rust.",
                "Separar `normalizar_rutas_proyecto()` (solo rutas) de `normalizar_salida()` (solo `bash`), y normalizar también `/tmp/tmp.*`, `plazo de N s` y `thread '...' (TID) panicked`.",
                "leer_archivo conserva 500ms/30s y orden de líneas; bash normaliza tiempos, /tmp/tmp.X y TIDs."),
    "buscar": ("El `--glob` del usuario en `buscar()` iba después de `RG_EXCLUIR` y podía leer `.env`/`*.key`/`secrets/**`; además `rg` no ordenaba por ruta y `bash_protegido` omitía `base64`/`tac`/redirecciones.",
               "Mover `--glob` antes de `RG_EXCLUIR`, agregar `--sort path`, post-filtrar cada salida con `ruta()`, y endurecer `bash_protegido` con lectores alternativos y tokenización con comillas/redirecciones.",
               "buscar con glob `.env`/`*.key`/`secrets/**` no devuelve secretos y ordena por ruta; bash_protegido bloquea base64/tac/cat<.env."),
    "bucleord": ("`bucle::lineas_en` desempataba máximos sobre un HashMap con orden no determinista.",
                 "Desempate determinista con `max_by_key(|(l, v)| (**v, l.len(), *l))`.",
                 "Salidas con frecuencias empatadas producen siempre la misma línea representativa."),
    "auditoria": ("`con_toolchains` ponía `--setenv` antes de `--clearenv`; `repeticion_fallos` fallaba en determinista al normalizar después de guardias; alias/footguns corrían desordenados y el plazo de contrato/compilación podía exceder el lease.",
                  "Splicing de `--setenv` tras `--clearenv`, normalización por herramienta antes y después de guardias, `reparar_alias` antes de huella/footguns, borrado de checkpoint en edición fallida y acotación de plazos al lease.",
                  "con_toolchains mantiene RUSTUP_HOME/CARGO_HOME tras --clearenv; suite completa y regresiones en verde."),
    "kvtraza": ("`TIPOS_SOLO_TRAZA` omitía `contrato_intermedio` y otros eventos internos mutando `messages[0]`; `fijados_retiro` cambiaba a mitad de ventana y `es_comprobacion` aceptaba scripts `python3 -c` que escribían archivos.",
                "Ampliar `TIPOS_SOLO_TRAZA`, congelar `fijados_retiro` mientras `ventana_inicio` no avance, sincronizar `nucleo.tope`, usar `buscar_archivo_estable` y excluir scripts en línea que escriben código de `es_comprobacion`.",
                "Un `python3 -c` que escribe código no cuenta como comprobación verde y `messages[0]` permanece estable."),
    "underflow": ("`presupuesto.rs` hacía underflow en `reserva_razonamiento` si `ventana.tokens < 256` y dejaba `nucleo.tope` desincronizado.",
                  "Acotar `min_salida` a `ventana.tokens / 2` con `saturating_sub` y sincronizar `nucleo.tope` tras ajustar.",
                  "Presupuesto con ventana < 256 no entra en pánico ni desborda."),
    "breaker": ("`CircuitBreaker` abortaba cortes puros en 10 (haciendo inalcanzable 12), repetía avisos falsos de 3 cortes en fallos normales y `GuardiaPlazoAgotado` hacía `.contains` sobre texto arbitrario.",
                "Distinguir cortes puros en `CircuitBreaker::evaluar`, pasar `cortes=0` en fallos normales y validar prefijo exacto de plazo en `GuardiaPlazoAgotado`.",
                "11 cortes puros siguen SemiAbierto, 12 abortan; código que menciona 'excedió el plazo' no dispara plazo_agotado."),
    "sandboxgf": ("`guardia_final` corría `cargo test` directo en el host sin `bwrap` y bloqueaba Tokio; `archivos_proyecto` saltaba `src/data*`, `espejar` seguía symlinks y rollback borraba checkpoints antes de comprobar `pasa()`.",
                  "Trait OOP `VerificadorProyecto` con `VerificadorCargoAislado` en `bwrap` + `guardia_final_async` (`spawn_blocking`), `data*` solo en raíz, `espejar` seguro ante symlinks, `c.fecha >= fecha_ok` y borrar checkpoints solo si `pasa()` confirma.",
                  "archivos_proyecto conserva src/data y src/database; espejar no toca destino fuera del proyecto; guardia_final conserva checkpoints si rollback falla."),
    "bwrapfix": ("`cargo test` en paralelo hacía no determinista la salida de `tail -25`; symlinks rotos a `*.key` tumbaban bash; `.git/` no enmascaraba credenciales y sin `HOME` `carpeta_valida` aceptaba todo.",
                 "Fijar `RUST_TEST_THREADS=1` y `PYTHONHASHSEED=0` en modo determinista, saltar symlinks antes de `--ro-bind /dev/null`, enmascarar secretos dentro de `.git/` y hacer `home() -> Option<String>` fail-closed.",
                 "aislamiento::comando tolera symlink roto, enmascara `.git/credentials` e inyecta variables deterministas."),
    "motorfix": ("`leer_sse` fallaba con `\\r\\n\\r\\n`, sobrescribía `finish_reason` con el chunk de `usage` y perdía `tool_calls` parciales; `respuesta_cortada` falsamente detectaba prosa española y texto nativo con `{\"name\":...}` se secuestraba como herramienta.",
                 "Framing LF/CRLF + EOF en `leer_sse`, tracking monótono de `finish_reason`, preservar `tool_calls` parciales, exigir sintaxis de llamada en `respuesta_cortada`, validar catálogo en nativo y mandar `seed=1` en `Local` no nativo.",
                 "leer_sse con CRLF+usage conserva finish_reason=length y tool_calls; prosa española y JSON citado no se secuestran."),
    "repararls": ("`reparar::corregir_nombre` validaba `NOMBRE_VALIDO` antes de `ALIAS`, volviendo inalcanzable `ls -> listar`, y no comprobaba el catálogo.",
                  "Consultar `ALIAS` antes del regex y verificar que el destino pertenezca al catálogo activo.",
                  "corregir_nombre(\"ls\") devuelve \"listar\" solo si \"listar\" está en el catálogo."),
    "contratofix": ("`contrato.rs` anteponía `./target/release/` a scripts Python, no filtraba `--help`/`>out.txt`, ignoraba `--out=FILE`, pasaba `{DIR}` a `--log-file` y usaba `$RANDOM` en modo determinista.",
                    "Añadir `Programa::comando_legible` e `informe_programa`, filtrar `--help`/redirecciones pegadas, separar flags de archivo vs directorio, soportar `--out=FILE` y fijar puerto/carpeta deterministas.",
                    "Informe Python nunca antepone `./target/release/`; `--log-file` no recibe directorio; base omite `--help` y redirecciones."),
    "persfix": ("`completar_en` fallaba con `max_pasos == 1` y metía resúmenes `[agotada]` en ejemplos/lecciones; `cortes_seguidos` usaba `LIMIT 8`, `completar_con_capturas` usaba DEFERRED y faltaba `reclamar_tarea` unificado.",
                "Exigir `max_pasos > 1 && activa(\"paso_gracia\")` para `agotada`, aprender solo con `estado == \"completa\"`, subir `LIMIT 16`, usar `TransactionBehavior::Immediate` y unificar `reclamar_tarea`.",
                "max_pasos=1 cierra como completa y `reclamar_tarea` reclama solo la tarea pedida."),
    "memfix": ("Los pasajes `conocimiento` nunca se indexaban en E5, `buscar_conocimiento` filtraba `FiltroFuente` después del `LIMIT` ahogando PDFs tras notas, y `buscar` incluía pasos de la tarea actual en `messages[0]`.",
               "Añadir `EVENTOS_INDEXABLES` con `'conocimiento'`, filtrar `FiltroFuente` en SQL antes de `LIMIT` y exponer `buscar_archivo_estable` para modo nativo.",
               "indexar indexa 'conocimiento' y FiltroFuente::Pdf encuentra un PDF antiguo tras 60 notas recientes."),
    "rerankfix": ("`RerankerOnnx::nombre()` seguía reportando `onnx_cross_encoder` cuando la inferencia fallaba o agotaba plazo y degradaba al respaldo léxico.",
                  "Registrar `ultimo_respaldo: AtomicBool` en cada llamada a `puntuar` y reflejarlo en `nombre()`.",
                  "nombre() reporta `onnx_respaldo_lexico` tras cualquier degradación."),
    "citafix": ("`RE_CITA` rechazaba documentos que empiezan por dígito (`2026_informe.pdf#p3`), `verificar_citas_cierre` rechazaba `PR#12` en tareas sin RAG y `fuentes_vistas_de_tarea` arrastraba fuentes de otras tareas de la sesión.",
                "Permitir dígito inicial con borde de palabra en `RE_CITA`, omitir validación de citas si `vistos.is_empty()` y limitar `fuentes_vistas_de_tarea` a la tarea actual.",
                "extraer_citas acepta `2026_informe.pdf#p3` y una tarea sin RAG no hereda `fuente_vista` de otra."),
    "tempfix": ("`temporal::fuentes_configuradas` comparaba `c.observaciones` sensible a mayúsculas/minúsculas.",
                "Usar `eq_ignore_ascii_case` al contrastar `c.observaciones` con `r.clave`.",
                "Observaciones con distinta capitalización siguen coincidiendo."),
    "mdlfix": ("`habilidad_pasa_mdl` bloqueaba toda habilidad tras su 1.er éxito; `MDL_EXPLORA_MAX_TOK=40` bloqueaba 4 de 5 clases destiladas; `agotada` tenía off-by-one y `contrato:*` inaplicable se autoexpulsaba.",
               "Verificado primero en `verificacion_formulas.py §E`: método OOP `CompuertaMemoria::pasa_habilidad` sin deadlock, `MDL_EXPLORA_MAX_TOK=98` + bloqueo de 2/2 fallos, `es_agotada` sin off-by-one y reversión de `vista` en `contrato:*` inaplicable.",
               "Habilidad pasa 1/1..3/3 en MDL y BF y sale al 1er fallo; las 5 clases destiladas exploran; contrato inaplicable conserva vista=0."),
    "jepafix": ("JEPA compartía `estado_latente` global entre tareas, dependía de `kv_hit_ratio` del servidor en modo determinista, extrapolaba tendencias desalineadas y descartaba falsos negativos en `aprender_de_tarea`.",
                "Método puro `evaluar_secuencia` con `usa_z_previo()` aislado por tarea, `kv_ratio=0.0` en determinista, deltas en coords (0,4,5,10), validación completa de dimensiones, guardia `y < NUM_REGIMENES` y escrituras atómicas.",
                "proyectar_ventana empuja la coordenada correcta, evaluar_secuencia aísla tareas y cargar_str rechaza matrices malformadas."),
    "razonfix": ("`decidir_razonamiento_adaptativo` reducía el presupuesto de R2 al ocurrir un error o `escalamiento==1` respecto a un turno limpio.",
                 "Calcular `tope_limpio` primero y garantizar que error/escalamiento tomen `.max(tope_limpio)`.",
                 "En R2 (n=2 y p1>96), error y escalamiento=1 nunca dan menos tokens que el turno limpio."),
    "nucoopfix": ("`ciclo.json` mezclaba contadores entre modelos, reiniciaba contadores aunque no entrenara y la reversa automática comparaba AUC-PR/NDCG@5 contra fracción cruda de etiquetas.",
                  "Clave `cabeza:modelo` en `ciclo.json`, reinicio solo si `inf.entrenado.is_some()` y cálculo online de `AUC-PR`/`NDCG@5` homogéneo sobre los candidatos de la tarea.",
                  "Dos modelos llevan contadores separados y un puntuador con NDCG@5=1.0 no revierte por baja tasa base."),
    "nucfix": ("`atribucion_fuentes` filtraba la etiqueta `verificado` en `x[5]` de `MemoriaRecuperar`, `filas_retirar_de_tarea` fallaba tras un `hito`, `decidir_retiro_con` duplicaba `SPEC.md` con modelo promovido y buscaba `fuente==\"hibrido\"`.",
               "Reemplazar `x[5]` por rasgo previo (`puntaje_recall`), segmentar retiros por `hito` con clamp seguro, deduplicar `specs_activas` en la rama promovida y comprobar `fuente == \"ambos\"`.",
               "atribucion_fuentes produce vectores idénticos para rasgos iguales, filas_retirar soporta hitos y decidir_retiro deduplica SPEC."),
    "srvfix": ("`enviar_mensaje` reclamaba tareas globales de otras sesiones, bloqueaba Tokio en Camino A, perdía `\"accion\":\"iniciar\"` en `POST /api/procesos`, omitía `sesion` en herramientas y dejaba crecer `BusEventos` sin límite.",
               "Usar `db.reclamar_tarea`, `spawn_blocking` en herramientas/confirmaciones, inyectar `sesion` en herramientas de sesión, incluir `accion`/`etiqueta` y publicar `ConfirmationRequired` en `/api/procesos`, y podar canales ociosos.",
               "reclamar_tarea solo reclama la tarea objetivo y el servidor compila y pasa la suite completa."),
    "interfix": ("`ClasificadorEstandar` clasificaba herramientas MCP destructivas como seguras por subcadena (`ver` en `server`/`revert`/`overwrite`), ignoraba `__solo_lectura:false`, vetaba ediciones de código con `shutdown` y `GestorProcesos` corría `bash -lc` sin `bwrap` dejando huérfanos.",
                 "Respetar `__solo_lectura:false`, segmentar solo el nombre de herramienta MCP rechazando verbos mutantes, limitar `GuardiaVetos` a `bash`/`procesos`, y confinar `GestorProcesos` en `bwrap` con `process_group(0)` + `kill(-pgid)` + `join` de lectores.",
                 "MCP destructivas requieren confirmación, editar código con `shutdown` es seguro y GestorProcesos queda aislado sin acceso a $HOME."),
    "mcpfix": ("`mcp.rs` fugaba el proceso hijo cuando `descubrir_servidor` fallaba y podía confundir una petición entrante del servidor (`method` presente) con una respuesta JSON-RPC.",
               "Limpiar `entrada.cliente = None` en error o `!persistente` en `descubrir_servidor` e ignorar mensajes con campo `method` en `solicitar()`.",
               "Suite completa en verde sin fugas de clientes MCP."),
    "evolfix": ("`parsear_veredicto_juez` entraba en pánico con llaves invertidas `} {`, `evaluar_candidato` ignoraba familias reservadas ausentes y `NaN` en tiempo/tokens obtenía bono máximo de velocidad.",
                "Comprobar `i <= f` antes de rebanar, rechazar familias reservadas faltantes y fallar cerrado ante valores no finitos en `calidad_combinada`, `calcular_puntaje`, `ObjetivoAsimetrico` y `evaluar_candidato`.",
                "Llaves invertidas devuelven Err, familia faltante descarta el candidato y NaN da puntaje 0."),
    "xmlcall": ("En `mdlite_qwen4_35b-aa6-2` evento 209 el modelo emitió prosa seguida de `<tool_call><function=bash><parameter=comando>...</parameter></function></tool_call>`; PolyStrata lo dejó en `content` y el harness cerró prematuramente la tarea como `finalizar` (7/12).",
                "Añadir `extraer_tool_call_xml` en `motor.rs` (solo cuando `<tool_call>` cierra la respuesta y la función existe en el catálogo activo, respetando tipos del esquema) y soporte `<parameter=ruta>` en `ruta_cortada`.",
                "Reproducir el evento 209 de mdlite devuelve `herramienta: bash`, mientras citas en medio de texto o herramientas inexistentes siguen cerrando como `finalizar`."),
    "alias2": ("En tareas largas (LedgerPulse/SocioNet) Qwen4 falló 19/19 llamadas de `editar_archivo` (60 veces en las últimas 80 corridas) escribiendo el alias spanglish `text_nuevo` en vez de `texto_nuevo`, forzando reescrituras completas hasta agotar los 90 pasos.",
               "Ampliar `footguns::reparar_alias` con `text_nuevo`/`nuevo`/`contenido`/`replacement` → `texto_nuevo`, `text_viejo`/`viejo`/`original` → `texto_viejo` y alias de `buscar` (`pattern`/`query`/`regex`).",
               "repara_text_nuevo_y_alias_spanglish_de_editar_archivo verifica la reparación de `text_nuevo` y `contenido` (falla sin la tabla ampliada)."),
    "perfpref": ("`mejoras::perfil_del_modelo` buscaba coincidencia exacta de cadena; un LoRA servido como `qwen4-35b-a3b-iq4_xs-hpd6` fuera de `evaluar_vivo.py` no heredaba el perfil del modelo base y activaba `documento_control` sin haber sido entrenado con él.",
                 "Añadir `buscar_perfil_modelo` con coincidencia exacta y respaldo por prefijo más largo seguido de `-` o `_`.",
                 "perfil_del_modelo_hereda_prefijo_para_loras confirma herencia para `-hpd6` y rechazo sin delimitador."),
    "cajaherr": ("La creación de herramientas estaba repartida entre `match` fijo en `trabajador.rs`, `RegistroHerramientas` sin esquema y `CatalogoHerramientas`, dificultando que el agente o el código fabriquen cajas nuevas.",
                 "Crear `src/oop/herramientas.rs` (FabricaCajas, CajaHerramientas, PiezaHerramienta, FiltroHerramienta, 4 plantillas seguras y meta-herramienta `fabrica_cajas` bajo demanda en `servidor.rs`) con atenuación estricta de `solo_lectura` y comandos sin shell.",
                 "9 pruebas en `oop::herramientas::pruebas` verifican alias, schema, atenuación de privilegios, bloqueo de shell/traversal/.env, corte por plazo, macros y volcado a catálogo."),
    "veredicto": ("`eval_especialista_qa.py` buscaba la palabra literal `veredicto` y marcaba `0/13` porque las tarjetas reales de `tutoria_decision` empiezan por `No se adopta:` / `Se adopta:` seguidas de `Evidencia:`.",
                  "Clasificar el encabezado canónico (`no_adopta` / `adopta` / `pendiente`), alinear las secciones esperadas con las tarjetas reales (`Evidencia:` y `diff`) y guardar `pred` completo.",
                  "Al recalificar salidas reales, los 13 ground-truth clasifican sin `None` y separan Base (6/13), v6b (8/13) y v7 (11/13)."),
    "solomonoff": ("Faltaba verificar matemáticamente la capa neuronal adaptativa longitudinal por `(usuario_id, modelo_id)` antes de implementarla en Rust.",
                   "Añadir `verificar_F()` en `scripts/verificacion_formulas.py` (dos relojes `M_rap`/`M_len`, compuerta de sorpresa, peso Solomonoff/MDL prequencial y tope anti-windup `max_bits_exceso=10`) y su trait OOP en `src/oop/adaptacion.rs`.",
                   "`verificacion_formulas.py` verifica F1..F6 y 3 pruebas unitarias en `oop::adaptacion::pruebas` confirman rechazo de ruido, reversa ante drift y aislamiento entre usuarios."),
    "r2s": ("Auditoría Ronda 2 Lote 1 (S1–S7 + O1–O3 + K12): `GuardiaContextoError` leía `.env`/`.git` en host; `escribir_archivo` podía tocar `.git/hooks`; `espejar` seguía symlinks intermedios; `PlantillaComandoAcotado` corría sin `bwrap`/`env_clear`/cota de pipes y omitía flags con `-`; `aislamiento.rs` hacía fail-open por `.git/objects`; `bash_protegido`/clasificador tenían bypasses; `ejemplos_http` permitía `$()` en rutas.",
            "Validar `herramientas::ruta` y bloquear `.git` en `contexto_de_errores` y escrituras, `padres_sin_symlink` + espejar 3 fases + tie-break de paso en `checkpoints.rs`, `bwrap`+`process_group(0)`+lista blanca RO+validación estricta de flags y DAG bomb en `oop/herramientas.rs`, omitir `.git/objects` y fallar cerrado en `aislamiento.rs`, endurecer `bash_protegido`/`ClasificadorEstandar`/`/tmp` bwrap y allowlist ASCII en `ejemplos_http`.",
            "Pruebas de regresión `s1_contexto_de_errores`, `espejar_no_borra_objetivo_externo_con_directorio_symlink_intermedio`, `s4_o1_o2_o3`, `s5_aislamiento`, `s6_bash_protegido` y `s7_ejemplos_http` en verde."),
    "r2k": ("Auditoría Ronda 2 Lote 2 (K1–K11): `experiencia` mutaba `vista` paso 0→1 rompiendo caché KV; `es_comprobacion` aceptaba `test -f`/`python3 -c`/`bash -c`; `Racha::anotar` no limpiaba notas `[harness]` rompiendo estancamiento; `db.historial(..., 64)` expulsaba eventos pre-hito en modo nativo; `ventana_inicio` se congelaba sin tokens; `comando_compilar` enmascaraba fallos con `; true`; `leer_sse` truncaba a 512 KiB; `MotorConfig::Local` ignoraba herramientas nativas al contar tokens; `en_cola` comía `paso_gracia` y `cierre.rs` mezclaba `evidencia` con `evidencia_fuentes`.",
            "Congelar texto de experiencia y lista `recientes_contexto` en `primera_dec`, endurecer `es_comprobacion`/`salida_no_compila`/`comando_compilar`, aplicar `sin_notas` en `Racha::anotar`, respetar `VENTANA_TOPE_PASOS` sin tokens, separar `MAX_RESPUESTA_SSE=8MiB`, contabilizar `sistema/herramientas/pasos` en Local, proteger `paso_gracia`/`CircuitBreaker`/`anexar`, aislar `evidencia_fuentes` con tope 2 y usar `rg --null`.",
            "Pruebas `k3_racha`, `k4_k9_k11`, `k10_citas`, `distingue_no_compila` y `un_script_que_escribe_codigo` en verde."),
    "r2o": ("Auditoría Ronda 2 Lote 3 (O4–O12): carreras de archivo temporal `.tmp.<PID>` y lost-updates en `oop/adaptacion.rs`, desbordamiento `1e200->NaN` en `delta_l`, activación espontánea por inactividad al no decaer `delta_l`, colisiones en `sanear_clave`, `ModeloLocalStrata` anulando `ventana_tokens`, `NaN` ganando `total_cmp` en `oop/nucleo.rs`, `max_pasos as u16` en `jepa.rs`, degradación a R0 por recuerdo medio en `HarnessOop` y `alpha=0/NaN` en `oop/latente.rs`.",
            "Sufijo UUID + lock exclusivo en persistencia atómica, norma L2 resistente a overflow y decaimiento proporcional de `delta_l` (verificado en §F6), sufijo SHA-256 en `sanear_clave`, respetar `ventana_tokens`, sanear NaN y bloqueo de herencia tras reversa en `oop/nucleo.rs`, corregir `max_pasos`/`lr`/`cache_modelos` en `jepa.rs`, descartar solo el recuerdo bajo umbral sin degradar razonamiento + `vigente_exacto` en `HarnessOop` y filtrar `alpha` en `oop/latente.rs`.",
            "Prueba `o4_a_o12_modulos_oop_concurrencia_nan_decaimiento_y_limites` y 56/56 pruebas de `oop::` en verde."),
    "r2m": ("Auditoría Ronda 2 Lote 4 (M1–M12): `kill(-pid)` tras reaping y `join` bajo mutex en `GestorProcesos`, mutex global de 300 s y `plazo=NaN` en `mcp.rs`, 200 OK falso en POST concurrente de `servidor.rs`, fallos de backoff/reintentos/symlink `SPEC_PLAN.md` y 2.ª delegación RO en `orquestador.rs`/`persistencia.rs`, falsos positivos en `contrato.rs`, dedup JSON-escapado/transacciones en `experiencia.rs`, XML/EOF en `motor.rs`, footguns/reparar/FTS5/cuaderno y fuga de `inotify`/`--memoria-onnx` en `main.rs`.",
            "Reserva atómica de procesos + matar solo vivos + unir hilos fuera del lock + `spawn_blocking`, locks por servidor MCP + `process_group(0)` + lectura acotada, 409 Conflict en sesión ocupada, espera de backoff + cancelación antes de reintentar + rechazo de symlink + permisos atenuados en `delegar_especialista`, mejoras de `contrato.rs`/`experiencia.rs`/`motor.rs`/`footguns.rs`/`reparar.rs`/`cuaderno.rs`, `consulta_fts` en `historial` y RAII `FdInotify` + propagación de `--memoria-onnx`.",
            "Prueba `m1_a_m11_procesos_orquestador_contrato_experiencia_footguns_reparar_fts_cuaderno` y 325/325 pruebas totales en verde."),
    "layafix": ("Auditoría de Laya / Sistema 1 (L1–L6): `TriajePeticion::clasificar` llamaba a `SelectorSistema1::decidir` síncronamente sin `recv_timeout` ni validación de confianza; `progreso::elegir` lanzaba hilos `laya-ruta` sin tope de concurrencia y `SelectorLaya` fallaba de golpe con `try_lock()`; la cabeza `presupuesto` (`128/256`) quedaba muerta bajo `piso_tope=512`; `eleccion_reutilizable` no re-verificaba anti-TOCTOU de recuerdos y arrastraba overrides de piso/núcleo; Laya no recibía el historial reciente de herramientas y descartaba recuerdos confiables si `razonamiento` dudaba.",
                "Ejecutor acotado con `MAX_TRIAJE_EN_VUELO=2`, `recv_timeout` y validación de confianza finita en `TriajePeticion`; cupo RAII `MAX_RUTA_EN_VUELO=2` en `progreso::elegir` y `lock_acotado` en `SelectorLaya`; `selector_propuesto` en `Contexto` + validación `vigente_exacto` en `eleccion_reutilizable` y alineación `256/512/1024`; `historial_reciente` de las últimas 3 herramientas sin mutar `accion_actual` y umbral desacoplado de `memoria` (>= 0.45).",
                "Pruebas `l1_triaje_respeta_plazo_y_degrada_selector_lento`, `l1_triaje_degrada_ante_confianza_nan_o_baja`, `l2_elegir_acota_hilos_en_vuelo_ante_selector_bloqueado` y `l3_l4_eleccion_reutilizable_usa_propuesta_cruda_y_verifica_antitoctou` en verde."),
}

# Investigaciones completas (2026-12-06/07): el método (hipótesis → prueba → descarte → causa) es lo que se enseña.
DEPURACIONES = {
    "de_que_mueren_las_tareas": (
        "La lista de pendientes decía «falta un cierre cuando se acaba el tiempo».",
        "1. Antes de escribirlo, contar: de 1.096 tareas solo 2 murieron por tiempo.\n"
        "2. Agrupar las fallidas: 49 agotan los pasos sin resumen visible; 28 gastan el último en otra herramienta y en 20 el "
        "resumen existía, pero se descartaba porque el proyecto no compilaba.\n"
        "3. Ese paso es el de gracia: se le pide cerrar al modelo y aun así llama a otra herramienta.\n"
        "Causa: se confiaba en que el modelo obedeciera el aviso. Lección: contar de qué mueren las tareas antes de arreglar lo "
        "que uno cree; y si un dato ya está en el registro, escribirlo uno en vez de pedirlo."),
    "reserva_que_se_achica": (
        "Tres tareas del servidor murieron el 2026-12-11 con «la reserva perdió su vigencia o cambió el estado».",
        "1. Primera explicación (equivocada): las confirmaciones sin respuesta habían agotado el presupuesto de pasos.\n"
        "2. Medir la duración en `eventos`: las tres caen a los 1.841, 1.864 y 2.001 s, con 22-33 de 90 pasos → no fue "
        "el presupuesto; algo pasa a los 1.800 s.\n"
        "3. Buscar 1800 en el código: el servidor recortaba a 1.800 s el plazo de 3.600 s que pide la consola, y cerca de "
        "ese tope reclamaba con `resto + 20` de vigencia mientras el paso conservaba sus 300 s.\n"
        "4. Comprobar con los números: quedaban 45 s → reserva de 65 s, y el paso tardó 246 s.\n"
        "Causa: dos plazos que debían moverse juntos y solo se achicaba uno. Lección: si varias fallas comparten el mismo "
        "tiempo de muerte, buscar ese número antes de aceptar una explicación por el contenido de la tarea."),
    "compuerta_que_bota_lo_bueno": (
        "JEPA acertaba al detectar atascos, pero al modelo casi no le llegaban avisos.",
        "1. Separar la red de la compuerta: recall 0,635 antes y 0,067 después → el problema está en la compuerta.\n"
        "2. Medir lo botado, no solo lo que pasa: acierta 87 %, igual que lo que pasa → no filtra errores, filtra al azar.\n"
        "3. Sospechar de la etiqueta y contrastarla con el puntaje del juez: la etiqueta vieja predice mejor que las "
        "nuevas → hipótesis descartada.\n"
        "4. De paso, comparar con una regresión logística: la red perdía. Nadie había puesto esa línea base.\n"
        "5. Comparar señal por señal Python contra Rust: 19,7 % de pasos distintos en una de ellas.\n"
        "Causa: una compuerta hecha para una red mala siguió puesta con una mejor. Lección: medir qué bota cada filtro, "
        "poner siempre una línea base simple y no tener dos copias de las mismas reglas."),
    "sse_muere_en_silencio": (
        "La consola no mostraba pasos en vivo ni pedidos de permiso de harness-vivo, sin ningún error visible.",
        "1. Leer el cliente: `settimeout(0.5)` + `readline()` + `except TimeoutError: continue`.\n"
        "2. Primer intento de reproducir con HTTP/1.0: no falla (ahí `conn.sock` es None y no se pone el plazo) → la "
        "reproducción no se parecía al servidor real.\n"
        "3. Con HTTP/1.1 y chunked: tras el primer plazo agotado, la lectura siguiente da «cannot read from timed out "
        "object» y el hilo termina callado.\n"
        "Causa: en Python un socket leído con makefile no se recupera de un timeout. Lección: reproducir con el mismo "
        "protocolo que producción, y que un hilo de lectura nunca muera sin reconectar."),
    "motor_no_determinista": (
        "Con temperatura 0 y modo determinista, dos corridas iguales de una A/B divergían en la 2.ª decisión: misma entrada "
        "(2.255 tokens) y mismo razonamiento, salida 563 vs 626 tokens.",
        "1. Reproducir fuera del harness: el mismo prompt ×3 al servidor → 3 salidas distintas desde el carácter 9.\n"
        "2. Opciones documentadas del motor (caché adaptativa fija, orden de reducción de CPU): la divergencia se corre "
        "(9 → 58 → 201) pero no desaparece → hay otra fuente, dependiente del tiempo.\n"
        "3. Localizar con --window-hashes y una continuación forzada: ya difiere la ventana 0 (fin del prefill) → el "
        "problema está en el prompt, no en la generación ni en MTP.\n"
        "4. Bisección por configuración, una variable por vez: pool de 1 hilo, caché de 64 expertos, sin PCIe, prefill fijo, "
        "cuBLAS con workspace por stream, memoria en cero por LD_PRELOAD → todas siguen distintas: descartadas.\n"
        "5. Herramientas automáticas (CUDA_LAUNCH_BLOCKING, compute-sanitizer) traban el motor (kernels que esperan "
        "señales del host); el único hallazgo de initcheck era un falso positivo (memoria mapeada que la CPU pone en cero).\n"
        "6. Leer el código del prefill: la «CPU share» (activa por omisión, modo auto) reparte expertos entre CPU y GPU "
        "según tiempos medidos, y CPU y GPU redondean distinto.\n"
        "7. Prueba: STRATA_PREFILL_CPU_SHARE=0 → ventana 0 idéntica; 160 ventanas ×3 idénticas; con la fracción fija 0,5 "
        "también es determinista y el prefill es el más rápido (965 vs 911–955 tok/s).\n"
        "Causa: una decisión de rendimiento basada en tiempos que cambia la aritmética. Arreglo: fracción fija en la "
        "config. Lección: cuando la divergencia se mueve al cambiar opciones, buscar decisiones que dependen del reloj."),
    "aa_fuga_rutas": (
        "Con el motor ya reproducible, el mismo brazo corrido dos veces (A/A) dio otra cantidad de llamadas y tokens.",
        "1. Comparar evento por evento las dos corridas: la tercera tarea difería desde su primera decisión, pero la "
        "primera tarea recién en el paso 23 → la tercera heredaba el estado del servidor; buscar la raíz en la primera.\n"
        "2. Paso 23 de kvlite: misma llamada, mismos argumentos, salida de herramienta distinta.\n"
        "3. Diferencia: la ruta absoluta del proyecto (incluye la etiqueta de la corrida) en la nota «Compilé el proyecto "
        "por ti», que las guardias agregan DESPUÉS de normalizar; y los errores nunca se normalizaban.\n"
        "4. Arreglo: normalizar el texto final en éxito y fallo; prueba unitaria; relanzar la A/A como prueba de punta a punta.\n"
        "Lección: una A/A es la prueba que valida todo el pipeline de evaluación; cualquier byte que dependa de la corrida "
        "(ruta, hora, puerto) contamina TODAS las A/B, porque cada brazo tiene el suyo."),
    "laya_aa": (
        "En la A/B de Laya contra una política constante R2/512, la constante ganaba 96 vs 89 y 94 vs 85 por ronda.",
        "1. Antes de concluir, mirar qué decidió cada brazo: Laya eligió R2/512 en 342 de 349 decisiones (98 %).\n"
        "2. En csvq los dos brazos decidieron lo mismo en todos los pasos y aun así salieron 4/12 y 12/12 → la diferencia "
        "no puede venir de la política.\n"
        "3. Conclusión doble: la decisión de razonamiento de Laya equivale a una constante (lo simple gana), y la A/B era "
        "una A/A de hecho, que midió el piso de ruido: 7–9 puntos de 96 por ronda.\n"
        "Lección: verificar que el tratamiento realmente cambia algo antes de interpretar un resultado; una A/B donde los "
        "brazos hacen lo mismo es la mejor medida del ruido."),
    "metrica_hp": (
        "La búsqueda de hiperparámetros del LoRA comparaba configuraciones por su pérdida en la reserva ponderada con su "
        "propio λ_think.",
        "1. Contraejemplo numérico antes de lanzar GPU: A mejor en acciones (0,50 vs 0,60) y peor en razonamiento "
        "(1,20 vs 0,80); con 200 tokens de acción y 800 de razonamiento, la pérdida mezclada elige B con λ distintos y "
        "también con el mismo λ.\n"
        "2. Arreglo: métrica de selección fija (pérdida de acciones), reportando razonamiento y total aparte; test con el "
        "contraejemplo.\n"
        "Lección: una métrica que depende del hiperparámetro que se está eligiendo no puede compararlos."),
    "prueba_memoria": (
        "La prueba de memoria de la H200 daba OOM ya con 8K tokens, aunque el entrenamiento real a 6K había cabido.",
        "1. Comparar la prueba con el paso real: el paso real llama m.train(); la prueba no.\n"
        "2. En transformers el gradient checkpointing solo actúa en modo entrenamiento → la prueba guardaba todas las "
        "activaciones. Además un OOM no liberaba memoria y arrastraba a las mediciones siguientes, y el OOM de Triton "
        "llega como RuntimeError.\n"
        "3. Con el arreglo: 16K con 4.096 supervisados = 130,5 GiB; con 6.748 supervisados OOM incluso a 12K → el cuello "
        "eran los logits del vocabulario, no el contexto.\n"
        "Lección: una prueba de capacidad tiene que reproducir exactamente el modo del sistema real."),
    "venv_contaminacion": (
        "Las trayectorias de lora_torch tomaban 21+ llamadas y el modelo buscaba torch con find por el disco.",
        "1. Contar por corrida cuántas pruebas fallaban con «No module named»: TODAS las tareas con numpy/torch fallaban "
        "en su primera prueba; las de biblioteca estándar no.\n"
        "2. Leer el entorno real del worker en vivo (/proc/<pid>/environ): la variable del venv estaba.\n"
        "3. Seguir el argv hasta el sandbox: con_toolchains reemplazaba el PATH. El test existente no lo cubría porque no "
        "pasaba por esa función.\n"
        "4. Arreglo con test que falla sin él; excluir las 7 trayectorias contaminadas del dataset y re-recolectar.\n"
        "Lección: un dato sospechoso en las trayectorias (el modelo explorando el sistema) es un bug del entorno hasta que "
        "se demuestre lo contrario, y contamina el entrenamiento."),
    "fuga_reservadas": (
        "El armador del dataset y la autopsia derivaban el tipo de tarea cortando la etiqueta en el primer «_».",
        "1. Con tareas como cusum_atasco, el tipo quedaba «cusum» y no coincidía con la lista de reservadas → las "
        "reservadas podían entrar al entrenamiento.\n"
        "2. Arreglo: cortar donde empieza el nombre del modelo; verificado con etiquetas reales y con la exclusión de las "
        "reservadas. El mismo bug estaba en decidir_ab.py (las tareas con «_» quedaban fuera de los pares).\n"
        "Lección: la separación entre entrenamiento y evaluación se verifica con datos reales, no se supone."),
    "aa_tests_paralelos": (
        "Cerrada la fuga de rutas, la A/A seguía divergiendo: kvlite en el evento 41 (antes en el 23); mdlite y acortador "
        "desde su primera decisión.",
        "1. Seguir la primera divergencia: en el evento 41 el mismo `cargo build … && cargo test 2>&1 | tail -25` dio "
        "otra salida.\n"
        "2. Diff de las dos salidas: los tests corren en paralelo y terminan en otro orden; `tail` corta un subconjunto "
        "distinto ANTES de que la normalización ordene los bloques de tests.\n"
        "3. Las otras tareas divergen desde su primera decisión con la misma entrada: heredan el estado de la caché "
        "adaptativa del servidor que dejó la tarea anterior; no buscar ahí la causa.\n"
        "4. Arreglo: en modo determinista el sandbox fija RUST_TEST_THREADS=1 y PYTHONHASHSEED=0 (orden fijo en el origen, "
        "no ordenar después de cortar).\n"
        "Lección: normalizar después de que el modelo filtró la salida no alcanza; hay que quitar el no determinismo en "
        "el origen. Y en una cadena de tareas, solo la PRIMERA divergencia es la causa: las demás la heredan."),
    "auditoria_externa": (
        "Un auditor externo entregó unos 50 bugs del harness, desde fugas de determinismo hasta un escape del sandbox.",
        "1. No actuar sobre la lista a ciegas: verificar en el código las afirmaciones más graves primero (4 de 4 "
        "ciertas: guardia_final en el host sin bwrap, normalizar_salida sobre leer_archivo, --setenv antes de --clearenv, "
        "TIPOS_SOLO_TRAZA incompleto).\n"
        "2. Con eso, calibrar la confianza en el resto y ordenar por impacto: seguridad, luego todo lo que invalida "
        "mediciones (determinismo), luego corrección funcional, luego subsistemas.\n"
        "3. Sacar las consecuencias sobre lo ya medido: las A/B en modo determinista vieron archivos mutilados y caché "
        "rota → tratarlas como medidas con un harness defectuoso y volver a medir lo importante; la memoria episódica "
        "estaba bloqueada por diseño → no descartarla hasta medirla sin el bloqueo.\n"
        "4. Cada bug no verificado se confirma en el código antes de arreglarlo, con una prueba que falla sin el arreglo.\n"
        "Lección: una auditoría externa vale tanto como su verificación; y un bug en el instrumento de medición obliga a "
        "revisar las conclusiones que se sacaron con él."),
    "mdl_habilidades_deadlock": (
        "Con `memoria_mdl` o `memoria_bf` activas, las habilidades y 4 de 5 clases destiladas nunca llegaban a consolidarse.",
        "1. Calcular el puntaje exacto en `scripts/verificacion_formulas.py §E`: toda habilidad (150–2000 B → 38–500 tok) "
        "paga ≥ 1,32 bits de largo; con 1/1 aciertos obtiene −0,91 bits (MDL) o −0,74 bits (BF) → tras el 1.er éxito "
        "`vista == 0 || puntaje > 0` la bloquea para siempre (deadlock).\n"
        "2. La primera propuesta con tope fijo `n < 8` FALLÓ la verificación matemática en `p0 = 0,7` con BF y 400–500 tok "
        "(`n_min = 9`). La regla sin constantes mágicas (`score > 0 || vista == 0 || sin_fallos`) pasó para todo largo y "
        "`p0 ≤ 0,8`, expulsando al primer fallo.\n"
        "3. En `seleccion_mdl`, `MDL_EXPLORA_MAX_TOK = 40` (160 B) excluía 4 de 5 clases destiladas (165–390 B). Subirlo a "
        "98 tokens (392 B) cubre las 5 clases y en (3/3) ya supera 0 bits en MDL (+0,377) y BF (+0,146), sin zona muerta.\n"
        "Lección: verificar matemáticamente en Python antes de tocar Rust atrapa zonas muertas que una prueba puntual no ve."),
    "lora_v6_razonamiento_y_curriculo": (
        "En LoRA v5 la mediana de tokens de razonamiento cayó de 50 a 14 y el puntaje quedó empatado con la base (554 vs 563 dentro de 7–9 pts de ruido).",
        "1. Auditar `hpd-v5-tutoria.jsonl`: solo 466 de 1.100 ejemplos (42,4 %) traían `reasoning_content` real; el 57,6 % "
        "venía de `largas-buenas.jsonl` y corridas previas sin razonamiento guardado, además de usar `λ_think = 0,30`.\n"
        "2. `armar_hpd6.py`: exige 100 % `reasoning_content` real en trayectorias, excluye corridas generadas por LoRA "
        "(aplicando el regex solo al sufijo tras el nombre de tarea para no descartar `lora_torch`!), excluye SQLites con "
        "`No module named` y verifica 0 tareas `RESERVADA=True` ni retenidas en la salida.\n"
        "3. `qwen4_lora.py` v6: agrega `grad_accum` (media exacta sobre micro-lotes), currículo lineal warmup + coseno, "
        "`weight_decay` configurable y desglose de reserva en `tray_acciones` vs `tutoria_acciones` además de `razonamiento`, "
        "manteniendo `acciones` como métrica fija de selección.\n"
        "Lección: entrenar LoRA con 58 % de trazas sin razonamiento + batch 1 + LR constante comprime el pensamiento y añade varianza; "
        "la limpieza del dataset y el currículo importan tanto como los pesos del adaptador."),
    "fusion_lora_q8_opt_v3": (
        "Tras entrenar `hp6-3` (`r=16, α=32`) con buena pérdida en Modal, la auditoría de fusión a Q8_0 para PolyStrata dio coseno=0,4461 y SNR=−3,26 dB.",
        "1. Medir la norma relativa del delta: `||ΔW||/||W|| = 0,357 %`, por debajo del piso de cuantización Q8_0 (`~0,45 %` por bloque de 32 pesos).\n"
        "2. Comprobar `src/core/layer.cpp:60` en PolyStrata: `sform_of` exige tensores densos cuantizados (`Q8_0` es la máxima precisión soportada; `F16`/`BF16` se rechazan), mientras los 120 tensores `_exps` quedan en índices 569..688 y los 100 densos fusionados en 809..938 (cero desplazamiento de offsets).\n"
        "3. Dos arreglos complementarios: subir el adaptador a `r=32, α=64` (mayor relación señal/ruido del delta) y construir `scripts/fusionar_lora_v3.py` (`empaquetar_q8_0_opt`), que busca la escala `d` óptima por bloque de 32 pesos en formato Q8_0 100 % estándar (−13,2 % MSE, +0,036 coseno, 0 overhead en inferencia).\n"
        "4. Resultado auditado: `hpd6b` sube a coseno=0,6877 / SNR=+0,82 dB y `hpd7` a coseno=0,6931 / SNR=+0,97 dB con 120/120 offsets de expertos idénticos a la base.\n"
        "Lección: antes de evaluar un LoRA cuantizado en GPU hay que auditar la fidelidad del delta post-cuantización (coseno, SNR y offsets); si `||ΔW||` queda bajo el piso de Q8_0, el entrenamiento se pierde al fusionar."),
    "lora_v7_curva_razonamiento": (
        "LoRA v6b (`r=32, λ_think=0,60, 960 ej`) disparó el F1 especialista (+82 %) pero infló el razonamiento en código de 71 a 148 tokens (+108 %), subiendo llamadas (+25 %) y perdiendo 3 checks frente a Base.",
        "1. Trazar la curva completa de presupuesto de razonamiento en los datos medidos: v5 (`λ=0,30`, 42 % think) colapsó a 14 tok; Base = 71 tok; v6b (`λ=0,60`, trazas largas de 76 turnos) infló a 148 tok.\n"
        "2. Hipótesis Goldilocks (v7): `λ_think=0,40`, filtrar trayectorias concisas (`--preferir-cortas`, ≤ 45 turnos, 100 % razonamiento real), subir `tutoría ×2` (33,8 % del mix) y acotar a 150×4 = 600 ejemplos con warmup 8 % + coseno.\n"
        "3. Resultado en Modal H200: mejor pérdida en reserva de toda la serie (`acciones 0,7985→0,5610`, `tutoría 2,3480→1,6766`).\n"
        "4. Resultado en vivo (RTX 3060, `target-rec8`): `global_med_tk=44 tok` (zona dulce), QA especialista salta a `11/13` veredictos (vs 6/13 Base) y F1 `0,2008` (+120 %), `ledger` marca récord `9/12` (vs 8/12 Base), las 12 reservadas corren −23 % más rápido (`2412 s` vs `3132 s`, −13,3 % tokens) y `ObjetivoAsimetrico` sube `0,7810 → 0,9178` (+17,5 %).\n"
        "Lección: `λ_think` y el largo de las trayectorias controlan directamente el presupuesto de pensamiento del modelo; calibrar esa curva vence simultáneamente en especialización y velocidad."),
    "adaptacion_solomonoff_anti_windup": (
        "Al probar la capa adaptativa longitudinal (`src/oop/adaptacion.rs`) bajo un giro brusco de preferencia (`M* → −M*`) en dimensión pequeña (`4×2`), el peso MDL `w` se quedó en `0,9975` en vez de revertir a `0`.",
        "1. Inspeccionar la dinámica de `delta_l`: con `γ_L = 0,95`, 55 pasos limpios acumulaban > 30 bits netos cuando `w = tanh(0,5·ln2·B)` ya satura en 0,998 a los 10 bits; ese exceso de bits (windup) no mejoraba el estado estacionario pero creaba inercia al cambiar el usuario de estilo.\n"
        "2. Arreglo verificado primero en `scripts/verificacion_formulas.py §F`: acotar `delta_l` al techo `K(M_t) + max_bits_exceso` (`max_bits_exceso = 10,0` bits).\n"
        "3. Verificación en Python (`8×4` y `4×2`) y Rust: bajo ruido puro `w = 0,0000`; con señal real `w = 0,998` (−91,1 % MSE); ante drift brusco `w` cae a `0,000` en 2–3 pasos y se readapta reduciendo el MSE en 93 %.\n"
        "Lección: todo acumulador de evidencia detrás de una sigmoide o tangente hiperbólica necesita tope anti-windup; si no, la historia pasada retrasa la detección de cambios de régimen."),
    "comparativa_4_arneses_2x4": (
        "Queríamos comprobar si `harness-vivo` MVP + LoRA v7 supera en velocidad, precisión y especialización a Pi Harness (1.8.0), Hermes Agent (0.23.5) y DeepSeek Harness (0.2.2-rc.5) bajo exactamente el mismo motor PolyStrata y las mismas 5 tareas reservadas (59 checks, tope 600 s).",
        "1. Primera trampa experimental detectada y corregida en el benchmark de Hermes: tras un timeout en `mini_harness`, `hermes gateway stop` volvía antes de morir el proceso y borrar `state.db` causaba `storage_unavailable` en las tareas siguientes. Se esperó la muerte real del PID de `gateway.pid` y se repitieron limpiamente todas las tareas afectadas para una comparación 100 % justa.\n"
        "2. Matriz 2×4 completa (`romanos, acortador, mini_harness, autograd_mini, gqa_rope_kv` = 59 checks):\n"
        "   - Base: `hv` 53/59 (89,8 %, 4/5 perfectas, 1505 s) | `pi` 54/59 (91,5 %, 3/5 perfectas, 1407 s) | `dsh` 45/59 (76,3 %, 2760 s) | `hermes` 43/59 (72,9 %, 2489 s).\n"
        "   - LoRA v7 (`hpd7`): `hv` 57/59 (96,6 %, 1041 s, 58,1K tok, 0 timeouts) | `pi` 57/59 (96,6 %, 824 s, 50,0K tok, 0 timeouts) | `hermes` 54/59 (91,5 %, 2134 s, 131,6K tok, 0 timeouts) | `dsh` 31/59 (52,5 %, 1927 s, 124,3K tok).\n"
        "3. Hallazgos arquitectónicos medidos: (a) `hv` tiene el prompt inicial más compacto (1425 tok vs `pi` 2294 y `dsh` 5893); (b) en `mini_harness` Base, las guardias de cierre de `hv` rescataron 2 cierres prematuros/alucinados (11/11 en 274 s), mientras `pi` se colgó 600 s en `bash` sin timeout (9/11) y `dsh` cerró roto (8/11); (c) `hv + v7` aplasta a Hermes (2,05× más rápido, +5,1 pp, 2,26× menos tokens) y a DeepSeek (+44,1 pp, 1,85× más rápido), empatando con `pi` en 57/59 pero aportando aislamiento `bwrap`, SQLite auditable y verificación de cierre; (d) LoRA v7 mejoró a 3 de 4 arneses, probando generalización real.\n"
        "Lección: nunca reportar un `rc=1` artefacto del arnés de medición como resultado de un competidor; y un LoRA bien calibrado (`λ_think=0,40`, trayectorias concisas, Q8_0-opt) beneficia incluso a arneses externos."),
}
RESPALDO = re.compile(r"^(?P<base>.+?\.(?:rs|py))\.bak-(?:\d{8}|(?P<etq>[a-z0-9]+(?:-[a-z0-9]+)*?)(?:-(?P<fecha>\d{8}))?)$")


def anonimizar(t: str) -> str:
    return t.replace(str(Path.home()), "~")


def cambios() -> list[dict]:
    out = []
    grupos: dict[Path, list[tuple[float, str, Path]]] = {}
    for d in ("src", "src/contexto", "src/memoria", "src/oop", "scripts", "tests"):
        for b in (HV / d).glob("*.bak*"):
            m = RESPALDO.match(b.name)
            if not m:
                continue
            etq = m.group("etq") or ""
            actual = b.with_name(m.group("base"))
            if actual.exists():
                grupos.setdefault(actual, []).append((b.stat().st_mtime, etq, b))
    for actual, bs in grupos.items():
        bs.sort()
        versiones = [x[2] for x in bs] + [actual]
        for i, (_, etq, _) in enumerate(bs):
            clave = max((k for k in CAMBIOS if etq.startswith(k)), key=len, default=None)   # la más específica
            if clave is None:
                continue
            antes = versiones[i].read_text(errors="replace").splitlines(keepends=True)
            despues = versiones[i + 1].read_text(errors="replace").splitlines(keepends=True)
            ruta = str(actual.relative_to(HV))
            diff = "".join(difflib.unified_diff(antes, despues, f"a/{ruta}", f"b/{ruta}", n=3))
            if not diff or len(diff) > 14_000:   # sin cambio, o mezcla demasiado grande para un ejemplo limpio
                continue
            out.append({"clave": clave, "ruta": ruta, "diff": anonimizar(diff)})
    return out


def ejemplo(id_: str, usuario: str, respuesta: str, familia: str) -> dict:
    h = int(hashlib.sha256(id_.encode()).hexdigest(), 16)
    msgs = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": usuario},
            {"role": "assistant", "content": respuesta}]
    return {"tarea": f"tutoria:{id_}", "family": familia, "vista": "nativa", "peso_vista": 1.0,
            "particion": "reserva" if h % 100 < 15 else "entrenamiento", "ignore_prefix": 2, "tools": [],
            "messages": msgs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    filas = []
    for c in cambios():
        sintoma, diag, prueba = CAMBIOS[c["clave"]]
        filas.append(ejemplo(
            f"{c['clave']}:{c['ruta']}",
            f"Problema observado en el harness: {sintoma}\nArchivo a cambiar: `{c['ruta']}`.\n"
            "Diagnostica la causa, propone el cambio mínimo como diff unificado y di qué prueba debe fallar sin él.",
            f"Diagnóstico: {diag}\n\nCambio:\n```diff\n{c['diff']}```\n\nPrueba que lo verifica (falla sin el cambio): {prueba}",
            "tutoria_cambio"))
    for k, (sintoma, investigacion) in DEPURACIONES.items():
        filas.append(ejemplo(
            f"dep:{k}",
            f"Síntoma en el harness o en la evaluación: {sintoma}\nInvestiga la causa raíz paso a paso: qué hipótesis "
            "pruebas, cómo las descartas y qué evidencia te lleva a la causa. Termina con el arreglo y la lección.",
            investigacion, "tutoria_depuracion"))
    for l in (HV / "docs/experimentos.jsonl").read_text().splitlines():
        x = json.loads(l)
        if "hipotesis" not in x:  # registros de medición o de puesta en marcha, no son hipótesis
            continue
        decision = {"confirmada": "Se adopta: la evidencia la confirma.", "refutada": "No se adopta: la evidencia la refuta.",
                    "sin_efecto": "No se adopta: empata con el MVP dentro del ruido.", "descartada": "Se descarta.",
                    "no_confirmada": "No se adopta todavía: no hay evidencia suficiente.",
                    "no_verificada": "No se implementa: no pasó la verificación matemática.",
                    "verificada_matematicamente": "Pasa la verificación matemática; falta implementarla y medirla en A/B.",
                    "implementada_pendiente_ab": "Implementada y probada; falta la A/B.",
                    "pendiente": "Pendiente: falta evidencia."}.get(x["estado"], x["estado"])
        filas.append(ejemplo(
            f"hip:{x['id']}",
            f"Hipótesis sobre el harness o el modelo: {x['hipotesis']}\n¿Se adopta? Justifica con evidencia y método.",
            f"{decision}\n\nEvidencia: {anonimizar(x['evidencia'])}", "tutoria_decision"))
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    with a.salida.open("w") as f:
        for x in filas:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    from collections import Counter
    print(json.dumps({"ejemplos": len(filas), "por_familia": dict(Counter(x["family"] for x in filas)),
                      "por_particion": dict(Counter(x["particion"] for x in filas)),
                      "cambios_por_clave": dict(Counter(x["tarea"].split(":")[1] for x in filas if x["family"] == "tutoria_cambio"))},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
