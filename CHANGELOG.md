# Changelog

Versiones internas del harness (la versión del crate sigue en `0.1.0`). Mediciones y reglas de aprobación en `docs/mvp.md`.

## Sin versionar — Proyecto continuo de 10 horas
- `scripts/eval_continua.py`: una sola sesión escribe un intérprete del lenguaje Pampa durante horas (`scripts/proyecto_pampa/`: especificación, esqueleto, 203 casos en 14 etapas y una referencia que pasa los 203). Tras cada turno mide los casos con las respuestas quitadas, guarda el avance y sigue desde ahí con `--reanudar`. Para con todos los casos, al acabar las horas o tras N turnos sin mejorar. Avisa si el modelo tocó las pruebas y cuánto se parece su código a la referencia.
- Cuaderno de Colab: `SOLO_CONTINUA` corre solo el proyecto continuo con un modelo; el estado en vivo muestra horas, turno y casos que pasan. El espacio de trabajo del proyecto se guarda en Drive tras cada turno.

## N39 — Sandbox portable, contraste sin falsos positivos y sin Inkling
- Sandbox: `/bin`, `/sbin`, `/lib` y `/lib64` se montan como están en el sistema (antes se suponía el esquema de Arch y en Debian/Ubuntu fallaba `execvp /usr/bin/true`), y se monta `/etc/alternatives` (cc, python3).
- `conductas`: una anti-conducta que no aparece en ningún modelo queda `AUSENTE` (antes salía como `ERRADICADA`); `--contrastar-modelos` con un solo modelo en la ventana avisa en vez de compararlo consigo mismo.
- Fuera Inkling: `lora preparar-inkling` / `fusionar-inkling` y su export; `--perfil` queda para `entrenar` y `ciclo`.
- Fuera también `hpd_lora.py exportar-gguf` (adaptador `inkling2_loop`) y la base Inkling por defecto de `colab_entrenar.py`: `--modelo-base` ahora es obligatorio y `descargar` ya no exporta ni fusiona GGUF. `fusionar-gguf` sigue, para un adaptador GGUF de la misma arquitectura que la base.
- `editar_archivo` con `texto_viejo` vacío y `todas=true` metía `texto_nuevo` entre cada letra del archivo; ahora se rechaza salvo en un archivo vacío.
- `conductas --contrastar-modelos` atribuye cada tarea al modelo con que corrió (columna nueva `tareas.modelo`, que el worker llena en el primer paso). Antes usaba el modelo actual del perfil y, si la consola cambiaba de modelo, las tareas anteriores pasaban al nuevo. Las tareas anteriores a la columna siguen usando el perfil. La base no cambia de versión: un binario anterior la sigue abriendo.
- JEPA: la directiva de atención se anotaba como dada aunque otro aviso del turno la dejara fuera, y eso la silenciaba 6 pasos sin que el modelo la viera. Ahora la señal guarda solo la `propuesta` y la entrega queda en un `aviso_jepa`, que es lo que cuenta para el enfriamiento y el diagnóstico.
- JEPA: el entrenamiento dejaba fuera las ventanas cambiadas por un freno pero no las cambiadas por una directiva de atención, y el adaptador FiLM aprendía de todas. Ahora los dos excluyen las mismas ventanas que `jepa_nucleo_entrenar.py`.
- Interruptor nuevo `atencion_jepa` (encendido): apaga solo la directiva de atención, para medirla en una A/B sin tocar el resto de JEPA.
- JEPA, adaptador v2 (interruptor experimental `jepa_adaptador_v2`, apagado): corrige el prior de cada modelo con conteos que olvidan un 10 % por tarea, aprende una temperatura, entrena el FiLM con AdaGrad y mezcla tres expertos (red, red con prior, red con prior + temperatura + FiLM) con Hedge de parte fija. En las pruebas con un modelo que siempre se atasca, la pérdida en la tarea siguiente baja de 1,07 (v1) a 0,54 tras una tarea, y tras tres (0,04) ya es menor que la de la v1 tras diez (0,25). Guarda su estado en `adaptador_jepa_v2`, aparte de la v1, y no entra al prompt.
- `harness-vivo jepa-repasar --lista`: repasa tareas ya corridas en orden y mide, antes de aprender de cada una, la red sola, la v1 y la v2 (log-loss, acierto, Brier), por modelo. `diagnostico` muestra también el adaptador v2.
- Suites A/B configurables por entorno, `--modelo-a/--modelo-b` en la de estrés y `--brazos` en las dos (cada brazo con su modelo y sus interruptores). El cuaderno de Colab L4 (`notebooks/`) corre todas las pruebas: Rust y Python, las dos suites, la A/B de JEPA (v1, apagada, v2 y sin atención) y el repaso de JEPA.
- Otros modelos: el razonamiento que llega en el texto (`<think>…</think>`, o solo el cierre como en Qwen3) pasa a `reasoning_content`. Antes DeepSeek-R1, QwQ o Qwen3 podían cerrar la tarea con su razonamiento como respuesta, y JEPA y las conductas no lo veían.
- Otros modelos: las llamadas que Mistral (`[TOOL_CALLS]`), Llama 3.x (`<|python_tag|>`, `<function=…>`) y Granite (`<|tool_call|>`) dejan en el texto se convierten en llamadas reales, solo si llegan hasta el final del mensaje y son a herramientas del catálogo. `parameters` vale como `arguments`.
- Un llama.cpp con `--jinja` cuya plantilla sabe llamar herramientas usa herramientas nativas; antes solo el fork de Strata.
- Un lote de escrituras con `path` o `file_path` en vez de `ruta` se descartaba entero salvo la primera; ahora se reparan los alias antes de armar el lote. Una escritura idéntica repetida en el mismo turno se aplica una vez.
- La memoria del proceso compara sin tildes, como ya hacía la de SQLite: "edicion rapida" encuentra "edición rápida".
- `oop::dialecto`: un `Dialecto` por familia de modelos (qwen, deepseek, mistral, llama, granite y uno genérico) lleva su razonamiento y sus llamadas a una sola forma. Cada familia acepta solo sus propias marcas; sumar un modelo es sumar su familia con sus pruebas.
- Sin modelo indicado, el harness pregunta al servidor (`GET /models`) qué modelo sirve, en vez de asumir Qwen4. Antes, con otro modelo, JEPA y la experiencia aprendían a nombre de Qwen4 y se le aplicaba el perfil de Qwen4.
- Cuaderno de Colab: cada modelo en su carpeta de Drive (`MyDrive/modelos/<id>/`, por defecto `qwen4-hpd8-auto`), con su propia tabla n-gram si la trae. Si falta un modelo, las A/B entre modelos se saltan solas y la A/B de JEPA corre con el que está.
- `HARNESS_VIVO_SIN_AISLAMIENTO=1`, solo para entornos sin espacios de nombres como Colab: los comandos del modelo corren sin jaula (con red y viendo el disco), con el mismo entorno limpio, carpeta, topes y `/tmp`. El harness se llama a sí mismo en lugar de `bwrap` con las mismas opciones. Sin la variable nada cambia y sin Bubblewrap sigue sin haber bash; la evolución del harness se niega igual. Las pruebas que necesitan Bubblewrap se saltan si no corre.
- Cuaderno de Colab: si `bwrap` no corre, copia todo al disco local, desmonta Drive antes de las tareas y lo vuelve a montar al final para guardar. Corre también las mismas tareas con el harness de `main`, para comparar antes de fusionar, y guarda el commit de cada uno. Deja hecho el entorno de Python de PolyStrata, porque el `python3` de Colab no trae `ensurepip` y `setup.sh` se detenía. Ya no le impone `--family qwen4-gsq` a `setup.sh --custom-gguf`, que elige la familia por la cabecera y se detenía si no coincidía; copia los GGUF con su nombre de Drive (de ahí lee la cuantización) y guarda la salida de cada setup en `/content/setup-<id>.log`.
- Cuaderno de Colab para usar desde el teléfono: la corrida entera (preparar, compilar, servidor y suites) corre en segundo plano con `notebooks/colab_corrida.py` y sigue aunque se cierre la pestaña o se interrumpa una celda; la celda de estado se refresca sola cada 10 s con el porcentaje de tareas, cuánto falta más o menos, el paso y la tarea de ahora y las últimas líneas del registro (detenerla no detiene la corrida), y no se lanza una segunda corrida si ya hay una. La celda para detener ya no lo hace con *Ejecutar todas*: hay que poner `DETENER = True`. El servidor de PolyStrata ya no usa el puerto 8080, que en Colab estaba ocupado y detenía la corrida en ese paso: toma el primer puerto libre desde el 8090, y si el servidor se cae el error trae sus últimas líneas. Tras cada tarea guarda resultados y estado en Drive (lo monta solo entre tareas, con todo en pausa, y lo desmonta antes de seguir). Si se pierde el entorno, al volver a ejecutar el cuaderno sigue desde la última tarea guardada: las dos suites aceptan `--reanudar`, que conserva la base de cada brazo y salta las tareas ya hechas (`scripts/eval_reanudar.py`).
- JEPA aprende también de las tareas que el modelo cerró: ahí el final no corta la trayectoria, así que basta 1 paso después de la ventana (antes 3). En la corrida de Colab del 15-12 solo 1 de 112 tareas dejó ventanas; una tarea completa de 7 u 8 pasos ahora deja 1 o 2. Las que fallan o se cancelan siguen pidiendo 3.
- JEPA no da la directiva «atascado compilando» si los errores abiertos bajaron desde la compilación anterior; la señal lo anota como `avanzando`.
- Suite nueva de tareas largas (`scripts/eval_ab_largas.py`, `scripts/tareas_largas.py`): 8 repos de 9 pasos o más con pruebas, cada una con su arreglo de referencia probado; una tarea vale solo si pasan las pruebas originales (se reponen antes de evaluar) y se anota si el modelo las tocó. Con `--rondas N` repite las tareas para que el adaptador aprenda entre rondas. El cuaderno la corre en la A/B de JEPA (2 rondas) y en rama contra main; la A/B de JEPA de 16 tareas queda apagada por defecto, porque en la corrida anterior todos los brazos dieron 16/16.
- Otros agentes: los nombres con que Claude Code, Gemini CLI, OpenHands, Cline, Codex o SWE-agent llaman a las mismas herramientas (`Bash`, `Read`, `Edit`, `Grep`, `LS`, `execute_bash`, `run_shell_command`, `list_directory`, `functions.bash`, `leer-archivo`…) van a la del catálogo, y `str_replace_editor` se hace con `leer_archivo`, `escribir_archivo` o `editar_archivo` según su `command`. `finish`, `final_answer`, `attempt_completion` o `submit` cierran, y `finalizar {"answer": …}` ya no cierra con la respuesta vacía.
- Argumentos casi JSON (coma antes de `}`, comillas simples, `True`/`None`, saltos de línea sin escapar) se reparan; `bash` con `comando` como lista (`["bash", "-lc", "…"]`) se une en una línea.
- Llamadas en el texto: un bloque ```` ```json ```` al final con `{"name", "arguments"}`, el ```` ```tool_code ```` de Gemma, el formato harmony de gpt-oss (también su razonamiento y su respuesta final) y una llamada seguida de un fin de turno (`</s>`, `<end_of_turn>`…). Antes cerraban la tarea con la llamada como respuesta. Con dos o más `<tool_call>` seguidos se ejecutaba solo el último; ahora el primero, y los demás quedan en cola como con `tool_calls`. Todo solo si la llamada ocupa el final del mensaje y la herramienta está en el catálogo.
- El aviso de que una llamada usó otro nombre se da la primera vez en la tarea. Repetido en cada paso ocupaba el lugar de la directiva de JEPA y cortaba la caché del prompt; los errores de formato se siguen avisando siempre.
- README de 394 a 82 líneas; el detalle pasó a `docs/detalle.md`.
- En una VM Ubuntu sin GPU, con `--no-default-features`: 528 pruebas pasan, 1 falla por el entorno (registro de cargo sin red), 2 ignoradas. Con un `bwrap` roto como el de Colab: 529 pasan, 0 fallan.

## N38 — Conductas a erradicar y contraste entre LoRAs
- `PolaridadConducta::{Construir, Erradicar}` y 4 anti-conductas (`erradicar_sobrediagnostico_auditoria`, `erradicar_pipe_enmascarador`, `erradicar_edicion_ciega`, `erradicar_paralisis_relectura`).
- `harness-vivo conductas --contrastar <DB>` / `--contrastar-modelos`.
- `corregida` se calcula por evento (antes marcaba todo como corregido si la tarea cerraba).
- Scripts de A/B pareado y de mapeo/ablación de circuitos de Qwen4-35B-A3B.
- 501 pruebas pasan, 0 fallan, 4 ignoradas.

## N37 — Hallazgos de la auto-auditoría de Qwen4
- 7 bugs silenciosos corregidos en `cosechar_lora.py`, `oop/conductas.rs` y `diagnostico.rs` (privacidad por defecto, prefijo de ruta con separador, filtro de reservadas sin truncar, `fallas: 0`, pesos `0.0`, emparejado DPO por conducta, mapa de último fallo por herramienta, ejecutor de pruebas por segmento).

## N36 — Auditoría extremo a extremo
- Lectura correcta de `razonamiento_paso`, `revision.fallas` booleano y marcas de anomalía en minúsculas.
- `CodificadorConCache` y caché de la caja de conductas: `contexto_ms` de 46–167 ms a ~1 ms.

## N35 — Meta-Caja de Conductas, ergonomía de herramientas y cosecha RL
- `FabricaConductas → CajaConductas → Conducta` con skills editables, inyección de razonamiento agnóstica al modelo, política RL (GRPO/DPO).
- `FiltroCoercionTipos`, alias y tolerancias de edición; juez OpenRouter `:free` con respaldos y ZDR.

## N34 — Memoria acotada y detector de falsos verdes
- Límites SQLite/WAL, atlas de pasos retirados, `auditar_verde_silencioso`, `diagnostico`, JEPA con atención adaptativa y `ciclo-diario`.

## N33 — Revisión al cerrar, tramos y endurecimiento
- Revisión con ojos frescos, pasos por tramos, turno de cierre fiable, corte por fallos con resumen, sandbox y consola endurecidos.
