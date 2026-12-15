# Auditoría externa de harness-vivo (2026-12-07)

Hecha por otro agente a pedido del usuario. Verificadas contra el código por el agente principal (2026-12-07):
1. con_toolchains: --setenv antes de --clearenv (aislamiento.rs:241/243, trabajador.rs:2100) — CIERTO.
2. normalizar_salida sobre leer_archivo en modo determinista (trabajador.rs:1095) — CIERTO.
3. guardia_final corre `timeout 180 sh -c` en el host sin bwrap (checkpoints.rs ~276) — CIERTO.
4. TIPOS_SOLO_TRAZA solo tiene senal_jepa y aviso_jepa (contexto.rs:3659) — CIERTO.
El resto está SIN verificar: confirmar cada punto en el código antes de arreglarlo (y escribir su prueba que falla sin el
arreglo).

## Informe original

### 1. Bugs que afectan directo a la A/A determinista y a todas las A/B

- **normalizar_salida corrompe leer_archivo (SPEC.md y código) bajo HARNESS_VIVO_DETERMINISTA=1** — trabajador.rs:1095-1097,
  1288; mejoras.rs:402-415. Se aplica a toda salida (también leer_archivo, buscar y comandos registrados JSON). El regex
  `\b\d+(?:\.\d+)?(?:ms|s)\b` cambia 500ms/30s/3s por Xs en specs y código; editar_archivo que copie Xs falla. También
  reordena líneas que empiecen por `test … ...`.
- **repeticion_fallos (GuardiaRepeticionSalida) inútil en modo determinista** — trabajador.rs:1324-1341, persistencia.rs:1166-1179.
  En Err(e) las guardias corren sobre el error crudo y texto_para_modelo() después: el 2.º fallo idéntico compara crudo vs
  normalizado y nunca coincide.
- **Fugas que escapan a texto_para_modelo():** repeticion_escalada (trabajador.rs:804-826, retorna sin normalizar);
  rechazos de cierre/contrato (trabajador.rs:663-670, contrato.rs:1010-1017, 1290-1307: puerto aleatorio `$RANDOM`,
  `mktemp -d`, imprime 127.0.0.1:{puerto} y /tmp/tmp.*); buscar (rg) sin `--sort path` (herramientas.rs:861-876, orden
  no determinista + corte a 100 líneas); JEPA depende de kv_hit_ratio del servidor y comparte estado global entre tareas
  (oop/jepa.rs:849-864, 881, 974-982, 1152-1154: rasgos[11], NUCLEO_GLOBAL, cache_modelos, estado_latente).
- **Menores (reloj/chunks):** compilar_por_el_modelo (restante < 90, trabajador.rs:1452) y contrato_incumplido
  (restante < 120, :1561) dependen del reloj; errores de timeout "{} s" con espacio (:561) no coinciden con `\d+s`;
  MotorConfig::Local sin nativas omite "seed" (motor.rs:637-641); bucle.rs:99-107 desempata sobre un HashMap;
  leer_sse evalúa bucles por chunk TCP (motor.rs:864-870).

### 2. Bugs graves activos por omisión en el MVP v3

- **con_toolchains: --setenv antes de --clearenv** (trabajador.rs:2074-2101 vs aislamiento.rs:239-259): se pierden
  RUSTUP_HOME, CARGO_HOME y RUSTUP_TOOLCHAIN. El test solo revisa PATH.
- **Escape del sandbox en guardia_final** (checkpoints.rs:270-289, 408-427): `timeout 180 sh -c "cargo build --release
  && cargo test"` en el host sin bwrap (build.rs / #[test] del modelo con $HOME, red, claves y SQLite), síncrono dentro
  de async fn (bloquea Tokio hasta 360 s). espejar() restaura con fs::copy sin O_NOFOLLOW (sigue symlinks hacia afuera).
- **checkpoints.rs:** archivos_proyecto ignora toda carpeta que empiece por "data" (:371: src/database, src/data…);
  rollback() borra los checkpoints antes de comprobar pasa() (:333-346); `c.fecha > fecha_ok` pierde ediciones del mismo
  segundo (:319); falla_igual_instantanea retorna sin caer al fallback (:315); capturar_antes_de_editar graba checkpoints
  en ediciones fallidas (trabajador.rs:1722).
- **Caché KV rota en messages[0]:** TIPOS_SOLO_TRAZA no incluye contrato_intermedio (activo por omisión), error_motor,
  fallo_verificacion, resultado_hijo, cierre_sugerido, fuente_vista, guardia_final (contexto.rs:564, 1200-1213, 3659;
  trabajador.rs:1201-1206). contrato_intermedio graba su aviso antes de texto_para_modelo.
- **CircuitBreaker:** el umbral de 12 cortes es inalcanzable (cortes_seguidos con LIMIT 8; fallos_seguidos cuenta los
  cortes → aborta a los 10) y repite falsos "3 cortes seguidos" (guardias.rs:277-305, 353-360; persistencia.rs:1115-1148).
- **Respuesta final secuestrada como herramienta** si cita un JSON con "name" (motor.rs:1345-1374): valor_a_decision
  acepta cualquier objeto con "name" sin comprobar el catálogo.
- **es_comprobacion** trata `python3 -c` / `node -e` como compilación verde (contexto.rs:2968-2972): resetea
  sin_compilar y deja pasar cierre_sin_comprobar con código roto.
- **Bypass de archivos protegidos en buscar()** (herramientas.rs:870-876): el --glob del modelo va después de
  RG_EXCLUIR y prevalece (.env, *.pem, *.key, secrets/**). aislamiento.rs:94-118, 215-228: symlink roto hacia *.key
  rompe todo bash; .git/ no se recorre; sin HOME, home() = "/" y carpeta_valida acepta todo.
- **completar_en** falla con max_pasos == 1 y mete resúmenes [agotada] en ejemplos/lecciones (persistencia.rs:1585-1596,
  1661-1668: usa `if finaliza` en vez de `if estado == "completa"`).
- **compilar_por_el_modelo, contrato_incumplido y orquestar_si_aplica exceden el lease** (trabajador.rs:134, 592,
  1452-1456, 1561-1565; persistencia.rs:1269, 1609): timeout sobre t.limite sin acotar al lease → db.completar falla y
  la tarea queda pausada pidiendo --revisado.

### 3. Subsistemas del roadmap

- **Paridad Python en contrato.rs:** antepone ./target/release/ a scripts Python (:881-888, 1180);
  invocacion_base_programa no filtra --help/--version ni redirecciones pegadas (:365-393); guion_programa ignora
  --out=archivo (:933); flag_datos sensible a mayúsculas y es_ruta pasa {DIR} a --log-file/--config (:199-207, 743-785).
- **Memoria memoria_mdl / memoria_bf bloqueada por diseño:** habilidad_pasa_mdl se bloquea tras el 1.er éxito
  (experiencia.rs:693-695, 1443: puntaje −0,91 / −0,74); seleccion_mdl bloquea desde nacimiento 4 de 5 clases
  destiladas por MDL_EXPLORA_MAX_TOK = 40 (experiencia.rs:699-710, 1082-1149); off-by-one `t.paso + 1 >= t.max_pasos`
  (:412, 1120); lecciones contrato:* inaplicables suben vista hasta autoexpulsarse (:235, 373, 405-410).
- **Motor/SSE/reparar/presupuesto:** leer_sse elimina tool_calls parciales, sobrescribe finish_reason con un chunk de
  usage y falla con framing \r\n\r\n (motor.rs:815-900); respuesta_cortada busca nombres de herramienta por subcadena en
  prosa ("continuar", "buscar") (motor.rs:1255-1274); ventana() en Local borra herramientas_nativas (motor.rs:462-492);
  huella/cierre_oportuno/freno_lectura/footguns antes de reparar_alias y una regla Reparar pisa argumentos con None
  (trabajador.rs:961); modelo_fg/modelo_est leen perfil.motor en vez de db.linaje (:922, 1231); cierre_oportuno +
  compilar_auto rechaza cargo test como redundante (:834-865); GuardiaPlazoAgotado usa .contains sobre texto ya mutado
  (guardias.rs:211); reparar::corregir_nombre valida el regex antes de ALIAS ("ls" inalcanzable) y no comprueba el
  catálogo (reparar.rs:130-139); underflow en presupuesto.rs:234-235 si ventana < 256; ventana_inicio retrocede tras un
  corte de bucle_razonamiento (contexto.rs:573-599).
- **RAG / núcleo / JEPA:** 'conocimiento' nunca se indexa en E5 (memoria.rs:25, 222, 318); RE_CITA rechaza citas
  válidas y da falsos rechazos (PR#12, C#12) (cierre.rs:296, 679); fuentes_vistas_de_tarea cae a toda la sesión
  (:654-663); la reversa automática del núcleo compara contra la media de etiquetas (oop/nucleo.rs:1654-1665); ciclo.json
  mezcla modelos (:1619-1685); target leakage en MemoriaRecuperar (nucleo.rs:1224-1231); decision.nucleo.tope se
  serializa antes de los ajustes (contexto.rs:437-454); ModeloMundoJepaBase suma tendencias desalineadas
  (oop/jepa.rs:249-252); aprender_de_tarea descarta falsos negativos (:1258-1275).
- **Servidor AG-UI, MCP, concurrencia, evolucion.rs:** enviar_mensaje reclama tareas globales y publica en la sesión
  equivocada (servidor.rs:969); POST /api/procesos pierde "accion": "iniciar" (:1178); clasificación MCP por subcadena
  ("get"/"read") marca como seguras herramientas destructivas y GuardiaVetos veta texto con "shutdown"/"reboot"
  (interactivo.rs:664-669, 723-756); GestorProcesos corre `bash -lc` sin bwrap y deja huérfanos; fijar_modelo es un
  RwLock global (mejoras.rs:328); completar_con_capturas DEFERRED → SQLITE_BUSY (persistencia.rs:1477); mcp.rs fuga de
  hijo y confusión de ids (:433-447, 208-224); evolucion.rs: pánico de slice (:501-507), familias reservadas faltantes
  saltan la compuerta (:311-331), NaN → bono máximo de velocidad (:151-176).
