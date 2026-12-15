# Harness Vivo

Harness interactivo por CLI y programable en Rust. Conserva el estado de las sesiones y las tareas en SQLite. Cada petición al modelo lleva un contexto acotado, ensamblado a partir del objetivo, el último hito, las instrucciones del proyecto y los recuerdos que aplican a ese turno.

## Novedades N33–N38 (2026-12-14 / 15)

Detalle completo y mediciones en [`CHANGELOG.md`](CHANGELOG.md) y [`docs/mvp.md`](docs/mvp.md).

| Subcomando / script | Para qué sirve |
|---|---|
| `harness-vivo diagnostico [--ultimas N] [--json]` | Salud de RAM/SQLite, anomalías silenciosas («verdes» que fallan), JEPA y memoria. También `GET /api/diagnostico`. |
| `harness-vivo conductas [--ultimas N] [--json]` | Meta-Caja de Conductas: conductas a **construir** y a **erradicar**, política RL, ventajas GRPO y pares DPO. |
| `harness-vivo conductas --contrastar <DB>` / `--contrastar-modelos` | Contrasta las conductas a erradicar entre dos LoRAs/modelos (estados: erradicada, en descenso, persistente, empeoró). |
| `harness-vivo ciclo-diario` | Mantenimiento SQLite/WAL, compactación int8, informe diario y reentrenamiento JEPA condicionado (timer systemd en `deploy/`). |
| `scripts/cosechar_lora.py` | Cosecha diaria de correcciones del juez, trayectorias y pares RL/DPO para reentrenar LoRA (filtra datos privados y secretos). |
| `scripts/experimento_100x10.py`, `scripts/mision_qwen4_automejora.py` | Barrido 100 tareas × 10 intentos y misiones autónomas del modelo local. |
| `scripts/eval_ab_hpd7_vs_hpd8.py`, `scripts/eval_ab_estres_duro.py` | A/B pareado entre dos LoRAs contra un motor local. |
| `scripts/mapear_circuitos_qwen4.py`, `scripts/ablar_circuitos_qwen4.py` | Mapa de capas/expertos MoE y ablación causal con vectores de control (requiere un build de PolyStrata con sonda). |
| `scripts/fusionar_lora_v3.py` | Fusión de LoRA sobre base limpia en `Q8_0` con compensación de proyección. |

Los scripts de `scripts/` asumen un entorno concreto (PolyStrata local, Colab); las rutas se resuelven desde `$HOME` y pueden sobreescribirse editando las constantes iniciales de cada script.


## Ejecutar

El crate es autónomo (desde N33 ya no depende de `harness-lite-rs`). Necesita Rust (edición 2024), SQLite con FTS5 y, para habilitar ejecución de comandos, Bubblewrap. La compilación predeterminada incluye Laya. `--no-default-features` permite compilar con el selector adaptativo y la búsqueda por palabras.

```bash
git clone <URL-DEL-REPOSITORIO> harness-vivo && cd harness-vivo
cargo install --path . --locked

hv=harness-vivo
"$hv" iniciar taller --proyecto /ruta/al/proyecto --motor demo --crear-hijos
"$hv" recordar taller validacion "Las entregas del proyecto se verifican con los casos de regresión."
sesion=$("$hv" sesion taller | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
tarea=$("$hv" encolar "$sesion" "Resume el flujo de validación" --horas 72 | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
"$hv" worker
"$hv" estado "$tarea"
```

El motor demo devuelve un acuse determinista. Elige el motor real al ejecutar `iniciar`. La base predeterminada es `~/.local/state/harness-vivo/estado.sqlite`. `--estado` o `HARNESS_VIVO_ESTADO` permiten separar ámbitos de uso.

| Motor | Valor de `--motor` |
|---|---|
| PolyStrata local con razonamiento configurable | `'{"tipo":"polystrata","url":"http://127.0.0.1:8080/v1","modelo":"inkling-2-mini"}'` |
| API local compatible con Chat Completions | `'{"tipo":"local","url":"http://127.0.0.1:8080/v1","modelo":"mi-modelo"}'` |
| Codex CLI | `codex` o `'{"tipo":"codex","modelo":"nombre-del-modelo"}'` |
| Claude Code | `claude` o `'{"tipo":"claude","modelo":"nombre-del-modelo"}'` |

Usa el identificador que devuelve tu servidor de modelos. Los adaptadores Codex y Claude requieren sus respectivas CLIs autenticadas. Elige esos motores si autorizas que el contexto del perfil se procese en el servicio correspondiente.

## Ventana del modelo

Antes de generar, el worker consulta la ventana activa y mide la entrada con el tokenizador del servidor. PolyStrata usa el identificador del modelo en `/v1/models` y su contador `/v1/messages/count_tokens`. llama.cpp usa el tamaño por slot de `/props` y cuenta la plantilla renderizada por `/apply-template` con `/tokenize`. Codex, Claude y los motores que no ofrecen esas capacidades usan el presupuesto heredado en bytes. [API de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [Servidor PolyStrata](https://github.com/VecSzn/PolyStrata/blob/f63e308c0ea1d7e77459a01320113d560d46889b/serve/server.py)

El ensamblador reserva espacio para las referencias de archivo antes de añadir material secundario. Si la entrada deja poco espacio para responder, retira bloques y vuelve a medir el prompt. Empieza por eventos recientes secundarios. Conserva el objetivo, el último hito, el contrato de acciones y los criterios que llegaron al prompt. Si esa parte excede la ventana, la tarea registra el error con su hito persistido. En PolyStrata, la reserva de razonamiento usa la propuesta de Laya dentro del espacio disponible para generar.

En PolyStrata, las salidas de herramienta del tramo actual viajan como turnos nativos de la conversación, no como bloques del prompt. Si la conversación no cabe aunque se retire todo lo opcional, el ajuste resume esas salidas de la más antigua a la más reciente con una referencia `leer_evento {"id":…}`. La más reciente se recorta conservando el inicio y el final, y el aviso indica el tamaño original. `pasos_compactados` en el ajuste registra cuántas veces ocurrió. Antes, cada salida llegaba cortada a 3.000 bytes sin aviso. Ahora llega completa mientras quepa en la ventana. Una prueba con una ventana simulada de 2.048 tokens y tres lecturas de 6 KB terminó la tarea con la clave final visible.

La salida de cada paso admite hasta 8.192 tokens más el razonamiento (`SALIDA_MAXIMA`), dentro del espacio que deja la ventana. Antes el tope era 2.048, y una tarea grande como LedgerPulse moría en el segundo archivo: la llamada `escribir_archivo` quedaba cortada, no se podía interpretar y el worker la registraba como `error_motor` sin decirle nada al modelo. Ahora, si el servidor responde con `finish_reason: "length"`, el harness no ejecuta nada (reparar esos argumentos escribiría medio archivo). Devuelve el paso al modelo como `fallo_herramienta` con el motivo `respuesta_cortada` y la guía: escribir por partes o dividir en módulos. En la prueba contra Inkling IQ4_NL, el modelo escribió nueve módulos de LedgerPulse (1.966 líneas sin advertencias) en 15 pasos. Tras dos cortes escribió `http.rs` completo.

La guía del corte es concreta: dice qué archivo era, a cuántas líneas llegó y el tamaño de parte que conviene (la mitad, entre 40 y 200 líneas), y avisa si es el segundo corte seguido. `escribir_archivo` acepta `anexar:true`, que agrega el contenido al final de un archivo existente, para que escribir por partes no dependa de un `texto_viejo` único en `editar_archivo`. En SocioNet con Inkling v5.2, sin esa guía, el modelo reenviaba el archivo entero y se cortaba tres veces seguidas: 7 cortes y ~14 minutos perdidos en 41 minutos de motor.

Los pasos retirados tampoco entran como "Eventos recientes" del primer mensaje: el historial de 64 eventos avanza en cada paso, y en LedgerPulse eso dejaba la caché en el prompt de sistema (1.618 tokens) con 7.000–20.000 de entrada. El test `con_muchos_pasos_el_primer_mensaje_no_cambia_entre_retiros_de_bloque` comprueba que el primer mensaje queda idéntico entre retiros.

Tres avisos dependen de cómo va la ejecución y solo aparecen con su señal, así las tareas cortas no cambian (banco tibio 24/24 antes y después):

- **Código sin comprobar:** con 4 archivos de código escritos o editados desde la última compilación, prueba o ejecución, el aviso los nombra y pide compilar. En LedgerPulse el primer `cargo build` llegaba después de ~15 archivos.
- **Presupuesto:** desde el 60 % de los pasos o del tiempo (en tareas de más de 10 pasos), dice cuántos pasos y minutos quedan.
- **Cierre sin comprobar:** si la tarea escribió código y lo último no pasó por una comprobación exitosa, `Finalizar` no cierra; el paso queda como `cierre_sin_comprobar` y el aviso siguiente dice por qué. Tras dos rechazos se acepta, para no encerrar al modelo. Antes Inkling cerró LedgerPulse en el paso 6 con una frase a medias sobre un bug que nunca compiló.

Si una llamada devuelve exactamente lo mismo que la misma llamada en los últimos 12 pasos, su resultado lleva una nota: lo que hubo entre medio no cambió nada. Desde la tercera vez pide cambiar de estrategia y sugiere `editar_archivo` con el texto exacto. No bloquea: repetir `cargo test` tras editar es normal y ahí la salida cambia. En SocioNet, Inkling alternó `grep` y un `sed` que no coincidía más de cinco veces; el detector de llamadas consecutivas idénticas no lo veía. Antes de comparar se quitan las duraciones (`in 0.23s`) y los IDs de hilo de los pánicos, pero no los conteos de tests: en LedgerPulse, la v5.1 alternó dos versiones de una edición más `cargo test` durante 10 pasos, y la única diferencia entre salidas era el tiempo de compilación. Desde la tercera vez la nota también pide leer el test que falla antes de volver a editar.

La nota de repetición también cubre las llamadas que fallan igual (por ejemplo, una edición cuyo texto no aparece en el archivo, el caso "repeating actions with errors" del StuckDetector de OpenHands). Dos notas más, a partir de la traza de la v5.2 en SocioNet: una edición que repite otra reciente cambiando solo números (allí, ocho `sed` sobre `let cooperate`, de 0.5 a 0.995) recibe desde la tercera vez la indicación de leer la fórmula en vez de probar valores, y `echo "}" >>` o `sed -i '$ d'` recibe la de leer la zona que marca el compilador. Si un corte llega sin ruta ni líneas, la guía ya no pide "partes de ~40 líneas": dice que el tope se fue antes de la llamada y, si hubo mucho razonamiento, que razone menos. Tras un corte no se agrega la orientación genérica de Laya ("inspecciona una fuente del proyecto"), que contradecía esa guía.

Compuerta de requisitos: si la tarea escribió código y leyó una especificación (`SPEC.md`, `requisitos.md`, …) con una sección de requisitos, aceptación o "verificación antes de terminar", el primer intento de finalizar se rechaza una vez con esa lista y la petición de evidencia por punto. No salta si, después del último cambio de código (también los hechos con `sed -i` desde bash), ya corrió el programa o un script de comprobación. Es el "verify-on-stop guard" de Hermes descrito en el estudio de once harnesses (arXiv 2609.00006), extendido a la especificación: la v5.2 cerró SocioNet con "compila y pasa cargo test" y 4 de 11 requisitos.

Cada nota queda registrada en `intervenciones` del evento (`repeticion`, `constantes`, `llaves`, `corte`), y `scripts/intervenciones.py estado.sqlite …` resume, por intervención, si el modelo cambió de llamada, si recayó y cómo terminó la tarea, como los registros de intervención de HASP (arXiv 2605.17734). Una nota que no cambia nada es ruido.

Tres ayudas más, del estudio de once harnesses (arXiv 2609.00006): si la salida de bash trae errores de rustc, gcc/clang o un traceback de Python, el resultado lleva las ~7 líneas alrededor de cada error (hasta 3, solo archivos del proyecto), como el contexto del linter de Aider; el resumen de pasos retirados dice qué archivos cambió la tarea en esos pasos y cómo terminó su última compilación o prueba (como las listas de archivos que Pi conserva entre compactaciones; cambia solo al retirar un bloque); y en el último paso del presupuesto el modelo recibe aviso de cerrar con un resumen honesto de qué funciona y qué falta, cierre que se acepta sin compuertas (la llamada final de gracia de Hermes).

Cada mejora tiene un nombre (`src/mejoras.rs`) y `HARNESS_VIVO_DESACTIVAR=contexto_error,paso_gracia` la apaga en el worker (`todas` apaga todas; un nombre desconocido es error), para medir cada una por separado con el mismo binario: `evaluar_vivo.py --desactivar NOMBRE`. `scripts/promover.sh` compila en una carpeta aparte, corre pruebas, clippy y el banco tibio con ese binario, y solo lo instala en `target/release` si da 24/24 (la evolución resguardada de Harness Continual Learning, arXiv 2608.19013).

El aviso "Error de contrato anterior" solo aparece si el error vino después del último paso; antes se repetía en todas las llamadas siguientes.

El tope de salida también se ajusta al plazo del paso con la velocidad medida en las últimas llamadas largas de la tarea (85 % de lo que cabe, descontando 20 s). Con la GPU compartida, Inkling bajó a ~30 tok/s y una respuesta de 8.448 tokens no cabía en 300 s: el motor se cortaba por tiempo sin respuesta, el paso se perdía y el worker salía con la tarea en cola. Ahora esa respuesta termina por largo y vuelve con la guía del corte; si igual se agota el plazo, el error le dice al modelo que escriba por partes.

En modo nativo, los pasos del tramo salen de la conversación por bloques (`PASOS_NATIVOS_MAX` = 32, `PASOS_NATIVOS_BLOQUE` = 16), no de a uno. Antes la ventana corría un paso a la vez desde el paso 33 y el paso retirado volvía como hallazgo en el primer mensaje. El prefijo cambiaba en cada llamada y la caché KV quedaba en 0: con 49.000 tokens de entrada, cada paso tardaba ~2 minutos aunque el modelo escribiera 50 tokens. Ahora el prefijo cambia una vez cada 16 pasos. Los pasos retirados se resumen en una línea cada uno (herramienta, archivo o comando, líneas, si falló) con un aviso de que los archivos siguen en disco, y no vuelven como hallazgos.

`contexto TAREA --medir-ventana` muestra los tokens de entrada, el margen y el máximo de salida sin generar texto. Los eventos `decision` guardan el ajuste aplicado y, cuando el servidor los informa, los tokens reales de entrada y salida.

La prueba local con Inkling v5.1 en llama.cpp y una ventana de 2.048 tokens redujo una entrada de 2.756 a 1.096 tokens. Conservó el hito y un registro antiguo, reservó hasta 936 tokens de salida y devolvió la clave del registro en un turno. El servidor confirmó 1.096 tokens de entrada y cero truncamiento. En el servidor PolyStrata activo se verificaron la ventana de 65.536 tokens y el conteo sin inferencia.

## Tiempos por paso y arranque del worker

Cada evento `decision` guarda `tiempos` con cuatro duraciones en milisegundos. `contexto_ms` cubre el ensamblado del prompt, incluido Laya (también en `selector_ms`). `memoria_ms` suma la indexación E5 y la búsqueda. `ajuste_ms` mide la ventana del modelo, y `motor_ms`, la generación.

Con `--vigilar`, el worker se despierta con inotify cuando cambia la carpeta de la base, por ejemplo al encolar una tarea, y la toma en milisegundos. Si inotify no está disponible, sondea cada 50 ms después de actividad, con una espera que crece hasta 1 s. En reposo usa alrededor de 0,1 % de CPU.

El worker comprueba las rutas de Laya y E5 al arrancar, pero los abre solo cuando reserva una tarea. Si la cola está vacía, termina en milisegundos. Abre los dos modelos en paralelo, porque cada uno tarda alrededor de un segundo. En cada paso, la indexación E5 de los eventos nuevos corre a la vez que Laya. `HARNESS_VIVO_LAYA_HILOS` (8 por defecto) y `HARNESS_VIVO_MEMORIA_HILOS` (4 por defecto) ajustan los hilos de ONNX. En este equipo de 12 hilos, pasar Laya de 4 a 8 hilos la bajó de unos 190 ms a 166 ms por consulta. Con `worker --vigilar`, la carga ocurre una sola vez.

Si una llamada nativa trae argumentos con JSON mal formado, fichas del protocolo o un nombre con errata o alias conocido (`read_file`, `grep`), `harness_lite::reparar` la corrige antes de ejecutarla. Si el modelo pide varias lecturas en un mismo turno (`leer_archivo`, `listar`, `buscar`, `leer_evento`, `leer_skill`, `consultar_hecho`, `cronologia_hecho` o `buscar_memoria`), el harness las ejecuta en orden en los pasos siguientes sin volver a llamar al modelo. La cola viaja en el campo `en_cola` del registro de cada herramienta. Un error, un hito o un mensaje nuevo la interrumpen, y tras un corte se retoma desde la lectura pendiente. Las llamadas con efectos (`bash`, edición o comandos registrados) no se ejecutan junto con otras, porque conviene decidirlas después de ver los resultados. El evento `decision` registra en `aviso_llamada` la reparación, las lecturas en cola y las llamadas descartadas. En la siguiente llamada, el modelo recibe un aviso del harness que explica qué se ejecutó, qué falta pedir y qué formato corregir. `buscar` usa ripgrep, acepta `glob` y devuelve rutas relativas al proyecto. Si `leer_archivo` o `listar` reciben una ruta que no existe, el error trae los nombres parecidos de esa carpeta o, si no hay ninguno, su contenido, para que el modelo no gaste un paso en listar. Una salida de más de 8 KB se recorta en un fin de línea y termina con la forma de seguir: `leer_archivo desde=N`, acotar el comando o afinar el patrón.

En PolyStrata, la parte fija del perfil (protocolo, guía de fechas, herramientas con efecto, comandos registrados e hijos) viaja como mensaje de sistema, y las herramientas como esquemas nativos, sin repetirlas en texto. PolyStrata reanuda la caché solo en bordes de mensaje. Con todo en el mensaje del usuario reutilizaba 12 tokens; con un mensaje de sistema, 291 de 311. En el banco, el primer paso de cada tarea pasó de reutilizar 1.343 tokens a 1.568, y ahora solo el objetivo queda sin caché. `contexto --mostrar-prompt` y la exportación de ejemplos usan el sistema y el prompt juntos.

El banco espejo de 8 tareas (`bench_perfiles/comparar_harness_vivo_vs_lite.py`, Inkling 2 mini en la RTX 3060) lanza un worker por tarea. Antes de estos cambios, harness-vivo tardó 85,7 s y 78,5 s en dos corridas. Después, tardó 66,5 s y 68,8 s, con 8 de 8 correctas en las cuatro. Sin contar t5, cuyo número de pasos depende del modelo, el tiempo bajó de unos 64 s a 59–61 s. harness-lite, con su demonio ya cargado, tardó entre 44 y 53 s. La diferencia restante viene de abrir Laya y E5 en cada proceso (1,7 s por tarea) y de unos 250 ms de Laya por paso. Con la reutilización de Laya en pasos limpios y las lecturas en cola, tres corridas más tardaron 60,0, 63,7 y 68,5 s, entre 19 y 22 llamadas al modelo, con 24 de 24 tareas correctas. Sin t5 quedaron en 55,0, 57,9 y 55,1 s. Inkling pidió dos lecturas juntas en t4 y t7 en las tres corridas.

Con un solo `worker --vigilar` tibio, como en producción, y las tareas encoladas de a una (`scripts/banco_tibio.py`), las 8 tareas tardaron 48,1, 46,2 y 52,8 s, con 24 de 24 correctas. En esa misma jornada, harness-lite tardó entre 44 y 53 s. Fuera del modelo y de Laya, el harness suma 2,3 s por corrida; antes del despertar inmediato eran 9,9 s, porque cada tarea esperaba hasta 1 s para empezar. Del resto, unos 40 s son del modelo: genera a unos 52 tokens/s y procesa los tokens nuevos del prompt a unos 530 tokens/s. Con todo en caché, una petición tarda alrededor de 50 ms. La caché KV ya reutiliza casi todo el prompt desde el segundo paso, y el cliente HTTP y `/v1/models` suman unos 2 ms por paso.

## Laya en el turno

En un paso limpio, después de una herramienta que aportó evidencia sin errores, reintentos ni búsquedas bloqueadas, el worker no vuelve a consultar Laya. Reutiliza el nivel, el presupuesto y el recuerdo que eligió en el paso anterior del mismo tramo, y registra la fuente como `laya_reutilizada`. Ante el primer error, búsqueda vacía o hito nuevo, Laya vuelve a decidir. Solo se reutilizan elecciones hechas en un paso de inicio o de avance, que no llevan un mínimo forzado de razonamiento.

```bash
export HARNESS_VIVO_LAYA_ONNX="$HOME/.local/state/harness-lite/laya/piloto-memoria-v1/onnx-int8"
harness-vivo contexto "$tarea"
harness-vivo worker --vigilar
```

El ONNX residente recibe el objetivo, el resultado previo y hasta dos recuerdos del linaje. Propone un nivel R0–R3, un presupuesto de razonamiento y el recuerdo que conviene incorporar. El runtime de `harness-lite-rs` valida el plazo, la confianza y la vigencia. Si Laya se abstiene o vence el plazo, el selector adaptativo continúa el turno. Después de un fallo se exige un esfuerzo mínimo R2. `contexto` y el evento `decision` registran la fuente, latencia, motivo de respaldo y referencias usadas. Configura el plazo con `--laya-plazo-ms`. Codex y Claude reciben el esfuerzo nativo. PolyStrata recibe también los parámetros nativos de presupuesto.

Cuando un turno falla o una búsqueda se queda sin evidencia nueva, el harness pide a Laya una estrategia. Puede comprobar una fuente registrada o leer un evento conocido, inspeccionar el proyecto, reformular una vez o replanificar. El runtime valida las rutas disponibles y aplica la recuperación por reglas si Laya se abstiene. Dos búsquedas seguidas sin fuentes nuevas bloquean esa herramienta hasta que otro paso aporte avance o se guarde un hito. El bloqueo persiste tras reiniciar el worker y activa como mínimo R2. `progreso` y `ruta` en cada decisión registran los eventos considerados, la estrategia y su procedencia. [Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)

Alternar búsquedas vacías en memoria y en el proyecto conserva el bloqueo hasta conseguir evidencia nueva. Cuando una herramienta obtiene una observación pertinente, el contexto conserva su valor, fecha efectiva y fuente durante el tramo actual de la tarea. Si la observación cubre lo solicitado, el modelo recibe una indicación de cierre. Las decisiones guardan los eventos usados en `observaciones_contexto`.

Con Inkling y Laya locales, un ensayo indujo dos búsquedas vacías en ambas versiones y probó tres reformulaciones de una misma medición, con un valor distinto en cada ronda. La versión con recuperación eligió la fuente correcta y cerró las tres rondas en cuatro pasos cada una. El control agotó los siete pasos de cada ronda.

### Especialista de cierre

`harness-vivo especialista-cierre PERFIL` registra un perfil hijo para comprobar cierres. Una tarea del perfil base se ejecuta normalmente hasta que intenta finalizar con una operación requerida sin evidencia. El rechazo queda en SQLite y Laya puede escoger al especialista a partir de esa señal. El worker usa la misma tarea y sesión y conserva el último hito. El especialista aplica las comprobaciones del padre y comprueba la revisión vigente de las fuentes registradas. La selección queda en `especialista_cierre` en los eventos de decisión. El modelo, el proyecto y las autorizaciones siguen siendo los de la sesión activa. Los descendientes del especialista heredan su política de cierre.

`scripts/banco_cierre.py` ejecuta las dos variantes sobre el mismo Inkling, induce el mismo cierre prematuro y puntúa el resultado terminal con un oráculo fuera de la tarea. Incluye un caso que llega al cierre con evidencia y registra llamadas de Inkling, tiempo total, tiempo de Laya y recuento de operaciones. El banco se puede ejecutar contra un motor local con `--binario`, `--laya` y `--salida`. [Object-Oriented Harness, §5.1](https://arxiv.org/abs/2610.28380v1)

El ensayo ciego con Inkling v5.1 en CPU produjo cuatro aciertos y siete llamadas generativas en cada variante. Laya activó el especialista en los tres cierres prematuros y conservó el perfil base en el caso con evidencia completa. Las ocho ejecuciones registraron exactamente un acta cada una. La muestra confirma la activación selectiva y el traspaso de estado.

## Herencia y ejecución de varios días

```bash
harness-vivo skill taller ./skills/revisar/SKILL.md
harness-vivo heredar taller revision --solo-lectura
harness-vivo sesion revision --desde "$sesion"
harness-vivo historial "$sesion" --buscar "validación"
```

- Un perfil ve la última revisión aprobada de los recuerdos, skills y comandos del linaje. Una revisión local puede reemplazar u ocultar el recurso heredado. La sesión derivada conserva una instantánea del historial anterior al punto de ramificación.
- `SKILL.md` se registra por contenido. El modelo recibe un índice corto y puede pedir el cuerpo paginado. Conserva los archivos auxiliares de la skill dentro del proyecto y léelos mediante las herramientas del proyecto.
- `--bash` habilita comandos en un sandbox de proyecto sin red. `herramienta PERFIL NOMBRE COMANDO --descripcion TEXTO` registra un comando estable heredable. Con `--solo-lectura` el hijo conserva su memoria y skills y reduce los permisos de ejecución.
- Si activas `--crear-hijos`, el modelo puede derivar un harness y una sesión durante una tarea, encolar trabajo acotado para el hijo y consultar su resultado. El hijo automático hereda el plazo, actúa en lectura y usa un presupuesto menor. El registro de delegación es idempotente. La acción `esperar_hijo` guarda un hito, libera al worker y entrega el resultado del hijo al reclamar de nuevo la tarea. Puede establecer un plazo máximo de espera. SQLite confirma la entrega en la misma transacción que activa la tarea padre.
- SQLite guarda la acción elegida antes de ejecutarla. Varias instancias coordinan sus reservas sobre la misma máquina. Un paso de lectura interrumpido se puede recuperar. Un comando interrumpido con efectos posibles queda pausado para inspección y se reanuda con `reanudar ID --revisado`. Puedes enviar `pausar` o `cancelar` mientras la tarea está activa. El estado expone `control_pendiente` hasta la siguiente frontera de ejecución. Si el modelo aún está decidiendo, la orden bloquea la siguiente herramienta. Si una herramienta ya está en marcha, se guarda su salida antes de detener el trabajo. Un paso que ya cerró la tarea conserva su estado terminal.
- `--horas` acepta plazos de hasta 31 días. `--dentro-de-segundos` programa el inicio. Los hitos, el estado de la cola y los reintentos sobreviven al cierre del proceso. El historial completo de eventos guardados queda accesible por búsqueda FTS5 y el presupuesto del prompt se expresa en bytes UTF-8.

Para dejar un worker supervisado por systemd, copia `deploy/harness-vivo.service` a `~/.config/systemd/user/`. Si quieres usar Laya, agrega `HARNESS_VIVO_LAYA_ONNX=/ruta/al/paquete` en `~/.config/harness-vivo/worker.conf`. Activa el servicio con `systemctl --user enable --now harness-vivo.service` y observa la cola con `journalctl --user -u harness-vivo.service -f`. El inicio sin sesión de usuario depende de la configuración de systemd de la máquina.

## Ensayo de resistencia

El ensayo usa un servidor simulado en loopback, un proyecto sintético, una base propia y una copia del binario. Mide recuperación del worker, continuidad de los hitos, temporizadores persistidos, ejecución de herramientas, captura temporal y aprendizaje tras un cierre rechazado. Sigue los principios de historial durable y efectos comprobables. [Temporal sobre ejecución durable](https://docs.temporal.io/durable-execution) · [Referencia de systemd-run](https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html)

```bash
python3 scripts/resistencia.py \
  --binario "$HOME/.cargo/bin/harness-vivo" \
  --salida "$HOME/.cache/harness-vivo/ensayos/nuevo" \
  --rondas 4 --intervalo-segundos 4
```

El ensayo corto del 27 de noviembre de 2026 terminó en 46,59 s. Registró cuatro mediciones, una muerte durante la respuesta del modelo, tres reinicios durante esperas y una recuperación de reserva. El ensayo largo usa cinco rondas, cuatro intervalos de 12 h y 15 s y un proceso supervisado de systemd. Sus evidencias se escriben en `estado.sqlite`, `eventos.jsonl` y `resultado.json`. El archivo de resultado aparece después de verificar cada ronda y la duración real. Consulta una corrida en curso con SQLite en modo de solo lectura o con la copia del binario de esa corrida.

## Recuperación híbrida del historial

La búsqueda recupera las fuentes originales. Las respuestas de `buscar_memoria` y `leer_evento` siguen disponibles en el historial. El contexto reciente admite una respuesta de cada herramienta y el índice omite sus copias para evitar cadenas de citas duplicadas.

Cuando un fragmento de búsqueda indica `offset`, `leer_evento {id,offset}` abre el texto original en esa posición de bytes UTF-8. La herramienta entrega `siguiente_offset` cuando queda texto. Una lectura sin tamaño explícito devuelve hasta 1.024 bytes. Para conservar una página breve durante la tarea, usa `leer_evento {id,offset,fijar:true}`. Se conservan hasta cuatro tramos distintos, de hasta 480 bytes cada uno, junto con sus referencias a los eventos originales. El worker vuelve a comprobar la visibilidad de la fuente en la rama al reconstruir el contexto. Bajo presión de tokens, los tramos fijados tienen prioridad sobre los eventos recientes y los fragmentos de búsqueda. `lecturas_contexto` registra los tramos completos que llegaron al modelo. [MemGPT y las capas de memoria](https://arxiv.org/abs/2310.08560)

La prueba de reanudación recuperó dos tramos heredados después de 18 hitos y una reapertura de SQLite. Uno empezaba después de los primeros 7.800 bytes de un evento de una sola línea. En una medición con Inkling v5.1 y Laya, el contexto de 2.787 tokens se redujo a 1.478 para la ventana de 2.048. Los dos tramos fijados siguieron presentes y quedaron 554 tokens para generar.

En dos escenarios con códigos distintos, Inkling v5.1 con Laya devolvió el formato exacto `I/D` cuando tenía los tramos fijados (2 de 2, unos 705 tokens de entrada). Con solo el historial reciente, en ambos casos se agotó el límite de pasos sin respuesta (0 de 2). En un ensayo anterior sin ejemplo de formato, recuperó los mismos códigos, pero los acompañó de etiquetas (`I=…`). La instrucción actual incluye un ejemplo con el formato esperado.

El archivo de eventos se puede consultar por palabras y significado. La recuperación semántica usa ONNX Runtime en la máquina del worker con Multilingual E5. La búsqueda por palabras conserva su puntuación BM25 y ambos resultados se combinan mediante fusión recíproca de rangos. Los fragmentos llevan el ID del evento original y respetan el historial visible en la rama. [Multilingual E5](https://arxiv.org/abs/2402.05672) · [Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)

En este equipo está instalado el paquete INT8 en `~/.cache/harness-vivo/e5-small-761b726`. En otras instalaciones, descarga el tokenizador y el ONNX cuantizado desde la revisión `761b726dd34fb83930e26aab4e9ac3899aa1fa78` y guarda los archivos como `tokenizer.json` y `model.onnx`. [Paquete ONNX fijado por revisión](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78)

```bash
export HARNESS_VIVO_MEMORIA_ONNX="$HOME/.cache/harness-vivo/e5-small-761b726"
harness-vivo indexar-memoria "$sesion" --eventos 800
harness-vivo compactar-memoria "$sesion" --pasajes 10000
harness-vivo buscar-memoria "$sesion" "¿Por qué se interrumpió la construcción?"
harness-vivo contexto "$tarea" --mostrar-prompt
```

El worker indexa por turno el evento pendiente más reciente y el más antiguo. `indexar-memoria` permite procesar lotes mayores. Los eventos nuevos guardan un vector de 8 bits junto al original de 32 bits. La búsqueda recorre los pasajes visibles del índice compacto y usa una cota conservadora del coseno para descartar candidatos. Confirma los puntajes restantes con los vectores originales y mantiene hasta 32 eventos para la fusión con la búsqueda por palabras. `buscar-memoria` informa cuántos pasajes recorrió, cuántos requirieron el cálculo exacto y cuántos aún están pendientes de compactación.

Al abrir una base anterior, sus vectores son consultables de inmediato. `compactar-memoria` crea el índice para esos pasajes por lotes reanudables y reutiliza los vectores guardados. El espacio en disco y el recorrido del índice crecen con el historial visible. El contexto conserva su presupuesto en bytes y coloca el último hito después del objetivo, antes de la lista de herramientas y del archivo recuperado. El umbral semántico se configura con `HARNESS_VIVO_MEMORIA_UMBRAL`. [Lost in the Middle](https://arxiv.org/abs/2307.03172)

La prueba con E5 real compara ambas estrategias sobre 524 eventos sintéticos y 12 consultas en español. Incluye paráfrasis con palabras distintas, identificadores literales y una pregunta sin respuesta. El número de aciertos mide recuperación, mientras que la pregunta ausente permite observar falsos positivos. El diseño de casos se inspira en [LongMemEval](https://arxiv.org/abs/2410.10813).

En la ejecución local del 27 de noviembre de 2026, la búsqueda híbrida recuperó 8 de las 12 evidencias como primer resultado y 9 dentro de los primeros cinco. La búsqueda por palabras recuperó 2 en ambos niveles. Para la consulta ausente, el modo híbrido devolvió cero fragmentos. La indexación de los 524 eventos tardó 1,78 s y la medición combinada de consultas léxicas e híbridas promedió 108 ms por caso. Una prueba adicional con Laya e Inkling local recuperó y respondió con el identificador de un incidente, con 4.011 bytes de 8.192 disponibles en el prompt.

El banco de escala usa 100.000 pasajes sintéticos, con 16 distractores repetidos y seis evidencias antiguas. Usa E5 real para las consultas y los vectores de partida. Las 18 consultas por modo devolvieron los mismos resultados, puntajes y orden. Las seis evidencias quedaron entre los primeros cinco resultados. En la ejecución local, la mediana pasó de 1.501 ms con vectores pendientes a 267 ms con el índice compacto. El máximo de cálculos exactos por consulta pasó de 100.000 a 18.781 y la preparación del índice tardó 5,73 s.

```bash
cargo test --locked --test memoria mide_memoria_e5_en_espanol -- --ignored --nocapture
cargo test --locked --test memoria mide_indice_compacto_con_cien_mil_pasajes -- --ignored --nocapture
```

## Hechos con vigencia y evidencia

La memoria temporal guarda cuándo vale un dato y cuándo quedó registrado. El agente recibe el valor vigente con el ID de su evidencia. Puede consultar otra fecha con `consultar_hecho` o recorrer los cambios con `cronologia_hecho`. Los fragmentos de archivo vinculados a una versión quedan marcados como fuentes históricas. [Zep y vigencia temporal](https://arxiv.org/abs/2501.13956) · [Modelos de datos temporales](https://www2.cs.arizona.edu/~rts/pubs/ISJune96.pdf)

```bash
harness-vivo historial "$sesion"
harness-vivo hecho registrar "$sesion" capacidad --asunto 'Capacidad del contenedor' \
  --valor 94 --desde 2026-11-01T00:00:00-03:00 --evidencia ID_DEL_EVENTO
harness-vivo hecho consultar "$sesion" capacidad --vigente-en 2026-11-13T09:00:00-03:00
harness-vivo hecho cronologia "$sesion" capacidad
```

La evidencia debe existir en la rama donde se publica. El límite de la sesión heredada también congela lo que sus ancestros ya habían registrado. Una observación tardía se inserta en su fecha efectiva y conserva el momento en que se incorporó. Para consultar con el conocimiento de otro momento, añade `--conocido-en` o `--hasta-evento`. A igualdad de fecha efectiva prevalece la rama más cercana y luego la publicación más reciente. `--retirar` en `hecho registrar` representa un retiro a partir de la fecha indicada.

Un comando registrado puede enseñar valores de manera automática si devuelve JSON. El vínculo es heredable y queda fijado a una revisión del comando. En el ejemplo, un perfil con `--bash` puede ejecutar `comando.medir {}` para guardar el escalar de `/capacidad` con la fecha RFC 3339 de `/desde`. Si omites `--desde-json`, se usa la hora de observación.

```bash
harness-vivo herramienta taller medir 'cat medicion.json' --descripcion 'Leer medición JSON'
harness-vivo hecho vincular taller capacidad medir --asunto 'Capacidad del contenedor' \
  --valor-json /capacidad --desde-json /desde
```

La salida del comando y el hecho se guardan en la misma transacción. Los valores idénticos ya vigentes se conservan sin una publicación redundante, salvo para una fecha efectiva distinta que se indicó explícitamente. Si el JSON es inválido o la revisión del comando cambia, la salida sigue en el historial y `aprendizaje` cuenta la observación fallida. El registro automático alcanza los campos configurados de herramientas ejecutadas. Una afirmación en prosa puede conservarse como evidencia y vincularse mediante `hecho registrar`.

Para exigir datos nuevos, encola la tarea con `--requiere-herramienta comando.medir --requiere-observacion capacidad`. El worker comprueba que ambas evidencias pertenezcan a esa tarea. Una medición nueva con el mismo valor confirma el hecho sin duplicar su versión. Si el modelo intenta cerrar con información anterior, el cierre falla y el próximo turno recibe el motivo.

El banco temporal cubre 240 consultas sobre 48 series sintéticas. Incluye ausencia de evidencia, fechas de corte, correcciones tardías y retiro. Las pruebas de integración cubren aislamiento entre ramas, reapertura de SQLite y consulta histórica mediante una herramienta del worker.

En la prueba local con Inkling y Laya, el agente respondió correctamente dos consultas de acceso con fechas distintas. En una segunda prueba, el worker rechazó un cierre que reutilizaba la medición anterior. Tras volver a ejecutar el comando, guardó 94 como valor actual y devolvió 87 al consultar una fecha anterior. Ambas respuestas enlazaron a la salida de su respectiva ejecución.

## Aprendizaje y LoRA

```bash
harness-vivo encolar "$sesion" 'Devuelve el veredicto de esta prueba' \
  --exacta OK --aprender-de-errores
harness-vivo aprendizaje taller
harness-vivo lecciones taller
harness-vivo corregir ID_DE_TAREA 'Respuesta correcta revisada'
harness-vivo exportar taller correcciones.jsonl
harness-vivo lora --python /ruta/al/venv/bin/python -- entrenar \
  --base /modelos/base-hf --datos correcciones.jsonl --salida /modelos/adaptador
harness-vivo lora --python /ruta/al/venv/bin/python -- fusionar \
  --base /modelos/base-hf --adaptador /modelos/adaptador --salida /modelos/candidata
```

Si inscribes una tarea con `--aprender-de-errores` y `--requiere-herramienta` o `--requiere-observacion`, el runtime puede publicar una lección de procedimiento cuando un rechazo por evidencia faltante precede a un cierre verificado. La lección guarda el comando registrado que aportó la evidencia y los identificadores del rechazo, la ejecución y el cierre. Las sesiones nuevas del perfil y sus descendientes recuperan las lecciones pertinentes al criterio o al objetivo. Laya puede escoger entre hasta dos lecciones candidatas. El prompt incluye una referencia breve al procedimiento para obtener datos actuales. Una revisión u ocultación del comando o del vínculo de observación retira la lección de los próximos turnos. El evento `decision` registra `lecciones_contexto` para auditar qué se reutilizó. Cada lección lleva su historial: en cuántas tareas terminadas se mostró y en cuántas ayudó (la tarea quedó completa y su comando corrió con éxito), calculado desde esos mismos eventos. Una lección recuperada solo por parecido del objetivo que se mostró dos veces sin ayudar queda limitada a las tareas cuyo criterio exige su comando, y el texto de la lección le cuenta al modelo su historial. Es la revisión hacia atrás de [ReHarness](https://arxiv.org/abs/2610.12668), sin agente revisor, contra la colisión de recuperación descrita en [Are Self-Evolving Agents Continual Learners?](https://arxiv.org/abs/2610.25858). `harness-vivo lecciones PERFIL` muestra el historial de cada una. [Reflexion](https://arxiv.org/abs/2303.11366) · [Voyager](https://arxiv.org/abs/2305.16291)

Un ensayo local con Inkling y Laya inyectó un cierre prematuro y dejó que el agente recuperara la medición real. Luego comparó dos linajes aislados en tres reformulaciones de la misma tarea, con una lectura nueva en cada caso. El linaje con la lección acertó 3 de 3 veces y usó el canal correcto como primera herramienta en los tres casos. El control agotó su presupuesto de cinco pasos en los tres. Los contextos del linaje que aprendió ocuparon hasta 2.934 de 8.192 bytes.

El runtime convierte una recuperación en ejemplo de entrenamiento cuando la tarea se configuró con aprendizaje y un criterio verificable. `corregir` agrega retroalimentación revisada. La exportación usa ejemplos supervisados del perfil y separa por huella los conjuntos de entrenamiento y reserva. El helper usa Torch, Transformers, PEFT y safetensors en modo local. Entrena sobre el tramo de respuesta, fusiona con comprobación de finitud y publica en una ruta nueva. Para una prueba de tamaño pequeño se puede especificar `--dispositivo cpu`. El flujo integrado admite modelos causales Hugging Face y adaptadores PEFT compatibles.

Para automatizar el entrenamiento y la fusión a partir del perfil, usa el siguiente comando en un servicio periódico. Cada conjunto de correcciones y configuración tiene su propia ruta de salida. Si el proceso se interrumpe después del entrenamiento, el siguiente ciclo reutiliza el adaptador. Si los datos no han cambiado, reutiliza el candidato existente.

```bash
harness-vivo lora --perfil taller --python /ruta/al/venv/bin/python -- ciclo \
  --base /modelos/base-hf --salida /modelos/ciclos
```

Sirve los pesos candidatos con un identificador propio y crea un conjunto JSONL de evaluación. Cada línea tiene `entrada` y `exacta` o `contiene`, por ejemplo `{"entrada":"Respuesta a 2+2","exacta":"4"}`. Los criterios se comprueban en ambos modelos. La promoción exige una mejora y preserva cada acierto del modelo activo.

```bash
harness-vivo evaluar taller --casos casos-reservados.jsonl \
  --candidata '{"tipo":"local","url":"http://127.0.0.1:8081/v1","modelo":"candidata"}'
# Agrega --promover para aplicar la candidata que supera la evaluación.
harness-vivo revertir taller
```

Para evaluar dos versiones GGUF ya servidas y guardar las mediciones directas, añade sus archivos al comando. Para promover una candidata GGUF, incluye también casos independientes que ejecute el worker.

```bash
harness-vivo evaluar taller --casos casos-reservados.jsonl \
  --candidata '{"tipo":"local","url":"http://127.0.0.1:8081/v1","modelo":"candidata"}' \
  --gguf-base /modelos/base.gguf --gguf-candidata /modelos/candidata.gguf \
  --banco-worker casos-worker.jsonl --promover
```

Usa el alias que cada servidor devuelve en `/props`. El harness coteja ese alias y la ruta servida con los archivos indicados. Identifica la evaluación por SHA-256 de ambos GGUF, el conjunto de casos, la configuración del servidor y el máximo común de salida. Ajusta ese máximo con `--gguf-max-salida`. SQLite guarda cada medición confirmada por separado. Repite el comando para continuar tras una interrupción. Cambiar los pesos, la plantilla o los casos inicia una evaluación distinta. La promoción guarda la evidencia y actualiza el perfil en una sola transacción. Repetir la promoción de la misma versión y evaluación devuelve el resultado registrado. [Versionado de modelos en MLflow](https://mlflow.org/docs/latest/model-registry/)

El worker comprueba la versión aprobada al usar el motor de un perfil promovido y aplica la comprobación a las sesiones hijas que lo heredan. Si cambia el archivo o la configuración bajo el mismo alias, registra un error antes de ejecutar acciones. Repetir una evaluación con los mismos pesos y `--promover` permite confirmar que una copia nueva corresponde a la versión ya evaluada.

`--banco-worker` ejecuta la misma tarea con ambos modelos en proyectos de lectura y bases SQLite temporales. Usa el presupuesto heredado del perfil, el worker habitual y las opciones de Laya y E5 indicadas en la evaluación. Cada turno termina con una reapertura de SQLite. El oráculo externo comprueba la respuesta final, las herramientas y los hitos exigidos. La candidata debe superar todos los controles del worker y mejorar en al menos uno de los dos bancos, preservando cada acierto directo de la base. Las mediciones directas GGUF se reutilizan y los casos del worker se ejecutan de nuevo al solicitar la evaluación o promoción. Ejecuta el comando sin `--promover` para consultar el informe de ambos bancos. [Harness-Bench](https://arxiv.org/abs/2605.27922)

Cada línea del banco contiene un objetivo y un verificador. `archivos` crea entradas sintéticas del proyecto, `historial` prepara intercambios que la sesión hereda y `recursos` registra memorias o skills heredadas. `requiere_hito` comprueba que la tarea dejó un hito, y `evidencia` comprueba un fragmento en la salida real de una herramienta. Estos requisitos se guardan fuera del prompt.

```json
{"entrada":"Verifica la ficha vigente en ficha.txt y entrega su código.","archivos":{"ficha.txt":"Código vigente VIOLETA-487"},"exacta":"VIOLETA-487","requiere_herramientas":["leer_archivo"],"evidencia":{"leer_archivo":"Código vigente VIOLETA-487"},"pasos":5,"segundos":60}
```

El ensayo directo convirtió a GGUF F16 la base SmolLM2-135M y la candidata fusionada. La candidata acertó 20 de 20 casos frente a 8 de 20 de la base y conservó los ocho aciertos de control. La evaluación retomó cuatro mediciones tras una interrupción. El experimento inicial de promoción usó el perfil de prueba. El worker rechazó un GGUF distinto bajo el mismo alias antes de inferir y la reversión restauró el motor base.

Al incorporar el control del worker a ese mismo banco, la candidata conservó los 20 aciertos directos, agotó el plazo del caso ejecutado y quedó sin promover.

### Ciclo local con evaluación reanudable

`ciclo --evaluar-reserva` fija los datos y la huella del modelo base antes de entrenar. Los casos reservados se evalúan con ambos modelos usando el mismo prompt y generación voraz. `--casos` agrega regresiones independientes. El dictamen exige una mejora estricta en la reserva y conserva cada acierto del modelo base. La evaluación local genera un dictamen de admisión y la promoción del servicio sigue el flujo de `evaluar --promover`.

```bash
harness-vivo lora --perfil taller --python /ruta/al/venv/bin/python -- ciclo \
  --base /modelos/base-hf --salida /modelos/ciclos --dispositivo cpu \
  --formato chat --evaluar-reserva --casos control.jsonl

harness-vivo lora --python /ruta/al/venv/bin/python -- reanudar-ciclo \
  --ciclo /modelos/ciclos/ID

harness-vivo lora --python /ruta/al/venv/bin/python -- reevaluar-ciclo \
  --ciclo /modelos/ciclos/ID --casos control-adicional.jsonl
```

`--formato chat` usa la plantilla del tokenizador y `plano` conserva el formato de texto. Cada ciclo bloquea su carpeta durante la ejecución y publica por separado el adaptador, la candidata, las mediciones por caso y el dictamen. La reanudación comprueba las huellas y reutiliza las etapas completas. Si el worker se interrumpe durante el entrenamiento del adaptador, vuelve a iniciar esa etapa. `reevaluar-ciclo` añade casos a una evaluación terminada y emite un dictamen nuevo con los mismos pesos. Al exportar desde un perfil, el ciclo evaluado omite correcciones de tareas que exigían una herramienta u observación.

`--formato worker` usa el ensamblador del harness para preparar correcciones supervisadas en sesiones aisladas. Conserva la partición del objetivo original y aplica la plantilla del tokenizador al prompt preparado. La exportación usa objetivos y correcciones del perfil, con un historial vacío. Excluye respuestas con observaciones, herramientas o resultados de agentes hijos registrados. Indica el mismo formato en los casos de reserva y control que aportes mediante archivos.

```bash
harness-vivo exportar taller datos-worker.jsonl --para-worker
harness-vivo lora --perfil taller --python /ruta/al/venv/bin/python -- ciclo \
  --base /modelos/base-hf --salida /modelos/ciclos --formato worker \
  --evaluar-reserva --max-tokens 1024
```

Con SmolLM2-135M, el ajuste con este formato acertó los 12 casos de reserva en Transformers. Al servirlo como GGUF, completó tres de cuatro controles del worker frente a cero de la base. Falló el control de copia y perdió dos aciertos del banco directo. El dictamen combinado mantuvo el motor base en el perfil de prueba.

Para incluir los dos formatos, agrega `--incluir-directos` junto a `--perfil` en el comando `lora` y usa `--formato worker` en el ciclo. También puedes combinar `exportar --para-worker --incluir-directos`. La exportación añade el prompt directo solo a los objetivos de entrenamiento. Ambas variantes comparten el identificador, la corrección y la partición original. Los controles adicionales del ciclo declaran su campo `objetivo` dentro de la entrada preparada para detectar solapamientos entre variantes. [Recuperación de capacidades mediante repaso](https://aclanthology.org/2024.acl-long.570/)

En el ensayo mixto se entrenó SmolLM2-135M con 57 objetivos sintéticos, incluidos 12 de repaso, y dos formatos por objetivo. Los 12 prompts de reserva coincidieron byte por byte con los preparados para sesiones hijas. Servida como GGUF, la candidata acertó 24 de 24 casos directos y seis de seis casos del worker. La base acertó 11 y cero, respectivamente. En la repetición para promover se reutilizaron las 48 mediciones directas y se repitieron los controles del worker. Se registró una activación en el perfil de prueba. Una sesión hija resolvió un objetivo nuevo en un turno con el motor heredado.

La prueba local con SmolLM2-135M-Instruct entrenó a partir de 36 errores observados y 9 casos de repaso. La candidata acertó 12 de 12 casos de reserva frente a 0 de 12 del modelo base, y 8 de 9 con formulaciones nuevas frente a 0 de 9. Conservó los 8 controles de copia y formato que el modelo base acertaba. Tras matar el proceso durante la evaluación, la reanudación conservó el adaptador, los pesos fusionados y las dos mediciones ya guardadas. La ejecución concurrente reutilizó el dictamen de la primera. [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

### Ajuste automático desde correcciones

`autoajuste` revisa las correcciones exportables y, por defecto, requiere ocho objetivos de entrenamiento nuevos o modificados y tres objetivos de reserva. Usa los formatos de entrenamiento mixtos y congela los datos y ambos bancos antes de empezar. Después de aprobar la reserva en Transformers, convierte la fusión a GGUF F16, levanta un servidor temporal local y ejecuta los controles directos y el banco del worker contra el GGUF activo del perfil.

Guarda un plan JSON como este. Las rutas relativas parten del directorio del plan. Indica el GGUF que el servidor activo anuncia en `/props` y su base equivalente en formato Hugging Face.

```json
{
  "salida": "./campanas",
  "python": "/ruta/al/venv/bin/python",
  "base_hf": "/modelos/base-hf",
  "base_gguf": "/modelos/base.gguf",
  "conversor": "/ruta/a/llama.cpp/convert_hf_to_gguf.py",
  "llama_server": "/ruta/a/llama.cpp/build/bin/llama-server",
  "casos": "./casos-directos.jsonl",
  "banco_worker": "./casos-worker.jsonl",
  "ajuste": {"min_cambios": 8, "min_reserva": 3, "dispositivo": "cpu"}
}
```

```bash
harness-vivo autoajuste taller --plan plan.json
harness-vivo autoajuste taller --plan plan.json --vigilar --intervalo-segundos 300
```

Al reiniciar con el mismo plan, el coordinador continúa la corrida pendiente antes de incorporar nuevas correcciones. Reutiliza las etapas verificadas y las mediciones GGUF confirmadas. Cada corrida tiene su propio `resultado.json` y guarda `evaluacion.json` cuando llega al banco GGUF. El servidor temporal termina al cerrar la corrida o al morir su coordinador en Linux. Una candidata calificada queda disponible en la carpeta de la corrida. Para activar una versión en un servicio persistente, sírvela y usa `evaluar --promover`. [PR_SET_PDEATHSIG](https://man7.org/linux/man-pages/man2/PR_SET_PDEATHSIG.2const.html)

En una corrida en CPU con 57 objetivos sintéticos de entrenamiento y 12 de reserva, el coordinador entrenó una candidata SmolLM2-135M en una época. La candidata acertó 24 de 24 casos directos y 6 de 6 casos del worker, frente a 11 y 0 del modelo base. La siguiente revisión devolvió `sin_novedades`. En un ensayo de interrupción independiente, el coordinador cayó con seis mediciones directas guardadas. Su servidor temporal cerró y la reanudación recuperó las seis mediciones de la corrida original.

### Inkling 2 Loop

`preparar-inkling` exporta mensajes en el formato del entrenador Inkling. El conjunto de reserva queda en `reserva.jsonl` con los criterios exactos que consume `evaluar`. Al usar `--perfil`, se excluyen las respuestas que dependían de herramientas u observaciones frescas, cuyos procedimientos se conservan como lecciones. El comando `fusionar-inkling` admite un adaptador GGUF nativo o un directorio PEFT con el convertidor de Inkling. [Método QLoRA](https://arxiv.org/abs/2305.14314) · [PEFT sobre fusión cuantizada](https://huggingface.co/docs/peft/developer_guides/quantization)

```bash
harness-vivo lora --perfil taller -- preparar-inkling --salida /modelos/datos-inkling

harness-vivo lora --python /ruta/al/venv/bin/python -- fusionar-inkling \
  --base /modelos/inkling-base.gguf --adaptador /modelos/adapter-peft \
  --exportador /ruta/a/inkling-brevedad/convertir_adapter.py \
  --ggml /ruta/a/llama.cpp/build/bin/libggml-base.so \
  --salida /modelos/candidata-inkling
```

El intérprete de fusión necesita `numpy` y `gguf`, y el convertidor de PEFT también necesita `safetensors`. `--nucleo` selecciona el formato PEFT entrenado sobre las capas 6 a 17. La fusión aplica los factores de atención con GGML compatible, mantiene el tipo y tamaño de cada tensor y comprueba todos los bytes fuera de las regiones modificadas. El directorio publicado incluye `modelo.gguf`, `fusion.json` y el adaptador nativo si hubo conversión desde PEFT. El manifiesto identifica la base, el adaptador, la candidata y los tensores cambiados por huella o nombre.

En el ensayo local, el tokenizador y la máscara del entrenador Inkling aceptaron los mensajes exportados. La fusión del adaptador v5 sobre la base Inkling IQ3_XXS modificó 104 tensores Q8_0 y 16 Q6_K. La candidata arrancó en un servidor temporal en CPU y pasó los tres casos funcionales, igual que el modelo activo. El requisito de mejora de `evaluar` dejó la candidata sin promover.

## Diseño y referencias

La evolución de políticas es un eje distinto del ajuste de pesos. OO-Harness agrupa tareas por fallos observados, extiende comportamientos mediante herencia y conserva un catálogo congelado para evaluar la selección con respuestas y calificaciones reservadas. La mejora más transferible a Harness Vivo es enrutar a un especialista ante una señal específica de la ejecución y conservar el perfil base cuando sigue avanzando. Una primera comparación debe fijar Inkling, separar descubrimiento de reserva y medir el coste total de herramientas y decisiones. Las opciones `--exacta` y `--contiene` del worker son criterios visibles de trabajo. Para medir generalización, un evaluador externo debe comparar el resultado terminal con el criterio reservado. [Object-Oriented Harness, §§3.4–3.5 y 5.1](https://arxiv.org/abs/2610.28380v1)

- Los contratos `Motor`, `FabricaMotores`, `Memoria` y `SelectorSistema1` permiten sustituir implementaciones. La composición mantiene un linaje de perfiles persistente y una ventana de trabajo por turno. El diseño toma la distinción entre archivo y memoria de trabajo de [MemGPT](https://arxiv.org/abs/2310.08560) y los hitos de trabajo prolongado de [Anthropic](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents).
- La carga diferida usa el formato `SKILL.md` de [Agent Skills](https://agentskills.io/specification). La cola usa transacciones y modo WAL de [SQLite](https://www.sqlite.org/wal.html). La fusión usa la API de [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora).

- **Checkpoints y `/rollback`:** antes de cada `editar_archivo` o `escribir_archivo`, SQLite guarda el estado previo del archivo (`checkpoints` y `rollback NOMBRE_TAREA [--hasta ID]`) respetando los límites del proyecto sin seguir symlinks externos.
- **Cuaderno acotado y skills autónomas (`--memoria-autonoma`):** habilita `gestionar_memoria` (`usuario` 1.400 B, `proyecto` 2.200 B; rechaza con el contenido actual si se desborda para forzar compactación, y queda congelado por tramo para preservar caché KV) y `guardar_skill` (`SKILL.md` validado). Ambos quedan bloqueados automáticamente en subagentes hoja (junto con un máximo de 3 hijos simultáneos por tarea).
- **Especialización de perfiles y trayectorias:** `heredar` acepta `--rol` y `--motor` propio por especialista; `exportar-trayectorias PERFIL salida.jsonl` exporta sesiones multi-turno con herramientas (filtrando cortes) para entrenamiento supervisado o RL.

## Verificar

```bash
cargo test --locked --all-features
cargo fmt --check
```
