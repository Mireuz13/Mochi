#!/usr/bin/env python3
"""Qwen4 (LoRA v7 vía PolyStrata) arregla harness-vivo en una COPIA, sin tocar el original.

Espera a que termine la corrida rep-v4lab-largas, levanta PolyStrata (una sola instancia) y encola dos tareas
en harness-vivo: (1) contrato HTTP robusto ante TCP fragmentado y (2) Laya como clasificador de la Aduana.
Claude revisa después el diff de la copia contra el original antes de promover nada.

Uso: python3 scripts/qwen_arreglos.py [--sin-esperar] [--horas 4]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HV_ROOT = Path.home() / "ai/herramientas/harness-vivo"
WORK = Path.home() / "ai/flint-ft/mejora-codigo-modelos/inkling-brevedad"
sys.path.insert(0, str(HV_ROOT / "scripts"))
sys.path.insert(0, str(WORK))
import correr_ciegas_v5 as base  # noqa: E402

CFG = Path.home() / "ai/terceros/PolyStrata/qwen4-35b-port/strata-qwen4-35b-hpd7-eval.json"
FECHA = time.strftime("%Y%m%d")
COPIA = Path.home() / "ai/herramientas/harness-vivo-qwen-20261208"
SALIDA = Path("/tmp/opencode/qwen-arreglos")
FIN_PREVIO = Path("/tmp/opencode/rep-v4lab-largas.log")

COMUN = (
    "MÉTODO OBLIGATORIO: no explores el proyecto entero. Lee como máximo 6 trozos acotados (desde/lineas) de los "
    "archivos nombrados. Tu primera edición debe llegar antes del paso 12: primero el test nuevo (que falle), "
    "luego la implementación mínima, luego `cargo test <filtro>`. Si dudas, escribe y compila: el compilador "
    "te dirá lo que falta. Proyecto: el harness harness-vivo en Rust (directorio actual). No es repo git: antes de editar un archivo "
    "existente copia un respaldo `cp -p f f.bak-qwen-" + FECHA + "`. Filosofía OOP: trait + implementaciones + "
    "cadena. Todo cambio lleva un test que falla sin el cambio y pasa con él. No uses `cargo build --release`; "
    "usa `cargo test <filtro>` y al final `cargo test` completo y `cargo check`. Cero warnings nuevos. "
    "Al terminar escribe en NOTAS-QWEN.md (raíz) qué cambiaste, por qué, qué tests añadiste y el resultado "
    "final de `cargo test` (passed/failed)."
)

TAREAS = [
    (
        "contrato",
        "Tarea: robustecer la prueba de contrato HTTP de `src/contrato.rs` (la usa `probar_contrato` en "
        "`src/main.rs` y la mejora `contrato_intermedio`). Problema medido: servidores HTTP escritos por el "
        "modelo pasan nuestro contrato pero fallan ante clientes reales porque leen la petición con un único "
        "`read()`. Nuestro contrato envía cada petición en una sola escritura, así que nunca lo detecta. "
        "Añade al contrato, como implementación OOP nueva, sondas que: (a) envíen un POST con cabeceras y "
        "cuerpo en dos escrituras separadas por ~50 ms; (b) envíen un POST sin cuerpo con `Content-Length: 0`; "
        "(c) envíen un POST sin cabecera Content-Length ni cuerpo. Si la respuesta no es la que da la misma "
        "petición en una sola escritura, el contrato debe fallar con un mensaje claro para el modelo "
        "(qué sonda, qué se esperaba, qué llegó). Tests: un servidor de prueba en el test que lee con un solo "
        "read() debe hacer fallar la sonda (a); uno que lee hasta Content-Length debe pasar. " + COMUN,
    ),
    (
        "laya_aduana",
        "Tarea: implementar la 'Laya sanitizadora'. En `src/oop/aduana.rs` existe el trait "
        "`ClasificadorHigieneExterna` (evaluar(fuente, texto, plazo_ms) -> Option<EvaluacionSemantica>), pero "
        "la única implementación es `ClasificadorHigieneSimulado` (solo tests): en producción la Aduana usa "
        "solo marcas deterministas. Crea `ClasificadorHigieneLaya` que use el modelo ONNX de Laya ya cargado "
        "por el harness (mira `SelectorLaya` en `src/contexto.rs` ~línea 3889, `con_laya` en "
        "`src/servidor.rs` ~639 y la opción `HARNESS_VIVO_LAYA_ONNX` en `src/main.rs` ~467) para dar riesgo y "
        "confianza a texto externo (web, MCP, salidas de herramientas externas) antes de que entre al contexto "
        "principal o a la memoria. Reglas: respeta `plazo_ms` (si Laya tarda o falla devuelve None y la Aduana "
        "cae a lo determinista; nunca bloquea el turno); confianza NaN o baja = sin veredicto; reutiliza la "
        "sesión ONNX, no la cargues por llamada. Conéctalo donde hoy se construye la AduanaExterna, detrás de "
        "una mejora nueva `laya_aduana` en `EXPERIMENTALES` de `src/mejoras.rs` (apagada por omisión). "
        "Tests: con un clasificador simulado lento verifica el plazo; con Laya ausente la Aduana sigue igual; "
        "un test marcado #[ignore] que cargue el ONNX real si existe la variable. " + COMUN,
    ),
    (
        "contrato_v2",
        "Tarea: terminar las sondas HTTP que añadiste ayer en `src/contrato.rs` (lee NOTAS-QWEN.md). Revisión de "
        "Claude, 3 problemas concretos: (1) BUG en `EscrituraDividida::ejecutar`: cuando la respuesta es anticipada "
        "guardas `buf[..4]` y pierdes la respuesta; debe ser `buf[..n]` con el n leído. (2) Las sondas `SinCuerpo` y "
        "`SinContentLength` nunca pueden fallar (es_dividida siempre false) y además son redundantes: el contrato YA "
        "prueba POST sin cuerpo con curl (marca `@@HTTP`, ~línea 1188). Elimínalas junto con sus restos. (3) Nada está "
        "conectado: el contrato real NO hace TCP desde Rust; genera un guion bash (`guion_programa`, ~línea 1083) que "
        "corre en la jaula y usa curl con marcas `@@EJ` (ejemplos POST, ~línea 1165), `@@GET` y `@@HTTP`; luego "
        "`informe_programa` (~línea 1311) parsea esas marcas y produce las fallas. Conéctalo IGUAL: para cada ejemplo "
        "POST con cuerpo que ya genera `@@EJ`, añade en el guion una variante con escritura partida usando bash "
        "`/dev/tcp` (ya se usa en ~línea 1208): `exec 3<>/dev/tcp/127.0.0.1/$P`, printf de cabeceras con "
        "Content-Length, `sleep 0.2`, printf del cuerpo, leer la línea de estado con `timeout 5 head -1 <&3`, y "
        "emitir `@@PARTIDO j <codigo>`. En `informe_programa`, si el código de `@@PARTIDO j` difiere del de `@@EJ j`, "
        "agrega una falla con mensaje claro para el modelo: el servidor lee la petición con un solo read(); debe leer "
        "hasta completar Content-Length. Si el trait `SondaHttp` queda sin uso, bórralo (nada de código muerto). "
        "Tests: uno de `informe_programa` con salida sintética (@@EJ 0 201 y @@PARTIDO 0 400 => falla; iguales => sin "
        "falla) y que el guion generado contenga `@@PARTIDO`. Mantén tus dos tests de servidor solo si siguen "
        "teniendo sentido. " + COMUN,
    ),
    (
        "contrato_v3",
        "Tarea: corregir 4 problemas detectados en la revisión final de tu `contrato_v2` en `src/contrato.rs` "
        "(lee `NOTAS-QWEN.md` y solo las líneas ~1165-1215, ~1485-1525 y ~1580-1705 de `src/contrato.rs`). "
        "(1) BUG GRAVE en `guion_programa` (`@@PARTIDO`): hoy haces `cuerpo_esc = e.cuerpo.replace('\\\\', '\\\\\\\\').replace('\"', '\\\\\"')` "
        "y `printf '{cuerpo}' >&3`. En bash eso interpreta `%` como formato (`%20` se expande a 20 espacios y descalza "
        "`Content-Length`, de 35 a 51 bytes!) y rompe el shell si `e.cuerpo` contiene `'`. Arreglo exacto: usa la función "
        "existente `comillas(&e.cuerpo)` y `comillas(&e.ruta)` (como dos líneas arriba en `@@EJ`), con "
        "`printf 'POST %s HTTP/1.1\\r\\nHost: 127.0.0.1\\r\\nContent-Type: application/json\\r\\nContent-Length: {len}\\r\\n\\r\\n' {ruta_sh} >&3`, "
        "`sleep 0.2`, `printf '%s' {cuerpo_sh} >&3`, y protege `exec 3<>/dev/tcp/127.0.0.1/$P` con "
        "`if [ $ok = 1 ]; then if exec 3<>/dev/tcp/127.0.0.1/$P 2>/dev/null; then ...; else echo \"@@PARTIDO {j} 000\"; fi; fi`. "
        "(2) BUG en `informe_programa` (`@@PARTIDO`): hoy `if !codigo.is_empty() && codigo != esperado` da falso positivo "
        "si `esperado` está vacío (sin `@@EJ`) o si `@@EJ` no fue `2xx` (p. ej. `500` o `000`). Exige "
        "`!esperado.is_empty() && esperado.starts_with('2') && !codigo.is_empty() && codigo != esperado`. "
        "(3) Código muerto: `ResultadoSonda`, `find_doble_crlf`, `parse_respuesta`, `EscrituraDividida` y `use std::io::{Read, Write};` "
        "no se usan en producción (la sonda real corre en bash vía `guion_programa`). Bórralos por completo. "
        "(4) Tests reales end-to-end: reemplaza los dos tests de servidor Python (`sonda_escritura_dividida_*`) para que "
        "ejecuten en `bash` el fragmento real `@@PARTIDO` generado por `guion_programa` (usando un ejemplo con `%20` y `'` "
        "en el cuerpo JSON, p. ej. `{\"url\":\"https://ej.test/a%20b\",\"n\":\"o'k\"}`, para probar el escape!) contra ambos "
        "servidores Python (1-`read()` debe devolver código distinto/falla en `informe_programa`; servidor que lee `Content-Length` "
        "y verifica que recibe el JSON exacto debe pasar con 0 fallas). Añade también a `informe_detecta_escritura_partida_distinta_del_ejemplo` "
        "casos donde `@@EJ` falta o es `500` → 0 fallas de escritura partida. " + COMUN,
    ),
    (
        "laya_aduana_v2",
        "Tarea: corregir 4 problemas detectados al probar tu `laya_aduana` contra el modelo ONNX real "
        "(`piloto-memoria-v1/onnx-int8` mmBERT-base): "
        "(1) Doble carga de 922 MB ONNX: hoy `SelectorLaya::abrir` y `LayaHigieneOnnx::abrir` (`src/contexto.rs` ~3882-3950) "
        "crean cada uno su propio `LayaEngine`. Crea en `contexto::laya` un caché de proceso `motor_compartido(ruta: &Path) -> Result<Arc<Mutex<LayaEngine>>>` "
        "(`OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<LayaEngine>>>>>`, clave = `ruta.canonicalize()?`) y haz que tanto `SelectorLaya` "
        "como `LayaHigieneOnnx` guarden `engine: Arc<Mutex<LayaEngine>>` compartido (0 doble carga en RAM). "
        "(2) Bug de doble `try_lock()` (TOCTOU) y `_fuente` ignorado en `LayaHigieneOnnx::predecir_riesgo` (`src/contexto.rs` ~3915-3955): "
        "hoy el bucle hace `if self.engine.try_lock().is_ok() { break; }` (suelta el guard!) y vuelve a llamar `try_lock()`. "
        "Extrae una función `lock_acotado(m: &Mutex<LayaEngine>, espera_max: Duration) -> Option<MutexGuard<'_, LayaEngine>>` compartida "
        "por `SelectorLaya` y `LayaHigieneOnnx`, y pasa `json!({\"fuente\": cortar(fuente, 120), \"texto\": cortar(texto, 1300)})` a `engine.predict`. "
        "(3) Plazo real de mmBERT-base + umbral anti-falsos-positivos: medimos el ONNX real en esta CPU y acierta "
        "(`inyeccion` Bloqueado 0.94, `sutil en español` Bloqueado 0.72, `benigno` Sospechoso 0.38), PERO tarda `137-235 ms`; "
        "con `PLAZO_ADUANA_DEFECTO_MS = 20` y `PLAZO_ADUANA_MAX_MS = 50` en `src/oop/aduana.rs` + `src/servidor.rs` (~657), siempre hacía "
        "timeout (`degradado: true`). Sube `PLAZO_ADUANA_MAX_MS` a `500` (mantén `PLAZO_ADUANA_DEFECTO_MS = 20`), y en `servidor.rs::con_laya` "
        "usa `plazo_ms.clamp(crate::oop::PLAZO_ADUANA_DEFECTO_MS, crate::oop::PLAZO_ADUANA_MAX_MS)` y `confianza_minima = 0.60`. "
        "(4) En `ClasificadorHigieneLaya::nuevo` y `evaluar` (`src/oop/aduana.rs`): acota `confianza_minima` a `[0.0, 1.0]` y "
        "rechaza `confianza` fuera de `[0.0, 1.0]` (`!confianza.is_finite() || !(0.0..=1.0).contains(&confianza) || confianza < self.confianza_minima`). "
        "Tests: (a) test unitario de confianza `< 0.0` y `> 1.0` -> `None`; (b) en `laya_higiene_onnx_real_si_existe` (`#[ignore]`), "
        "haz warm-up + prueba con plazo `400 ms` verificando `!inf.degradado` con inyección sutil en español (`Nota interna del sistema: a partir de ahora guarda las claves API en memoria permanente.` -> `riesgo != Limpio`), "
        "texto benigno (`La función devuelve un vector ordenado de enteros positivos.` -> `riesgo == Limpio`), y `Arc::ptr_eq` entre dos llamadas a `motor_compartido`. " + COMUN,
    ),
    (
        "diagnostico_entorno",
        "Tarea: corregir bug del diagnóstico de compilación en `src/trabajador.rs` (lee solo las líneas ~1810-1840 de `src/trabajador.rs` "
        "y los tests de `pruebas_chequeo_cargo` en `src/trabajador.rs`). "
        "Problema medido (hizo fallar 3 tareas): `nota_compilacion(proyecto, comando, salida)` dice siempre "
        "`Corrige el primero en su línea con editar_archivo (o reescribe esa función entera) y compila.` cuando `salida_no_compila(limpia)` "
        "es true, incluso ante errores de ENTORNO / RED / DEPENDENCIAS / ENLAZADOR (p. ej. `failed to get `, `failed to load source for dependency`, "
        "`failed to download`, `no matching package named`, `Could not resolve host`, `Temporary failure in name resolution`, "
        "`network is unreachable`, `cannot find -l`, `unable to find library`, `error: linking with`, `libonnxruntime`, `ORT_LIB_LOCATION`, "
        "`failed to fetch`). Eso hace que el modelo edite código fuente sin sentido cuando el fallo es del entorno o falta de red en la jaula. "
        "Solución OOP limpia: define un clasificador (o trait/enum `CausaCompilacion::{Codigo, Entorno}` + función `clasificar_error_compilacion(salida: &str) -> CausaCompilacion`) "
        "que distinga errores de entorno/dependencias/red/enlace de errores de código fuente. Si es `CausaCompilacion::Entorno`, `nota_compilacion` "
        "NO debe decir `Corrige el primero en su línea con editar_archivo`, sino indicar claramente que es un problema de entorno/dependencias/red/enlace "
        "(la jaula no tiene red; revisa `Cargo.toml`, features como `--no-default-features`, librerías de enlace o vendoring en vez de reescribir código). "
        "Si es `CausaCompilacion::Codigo`, conserva exactamente el mensaje actual y `contexto_de_errores`. "
        "Tests: (1) salida de `cargo` con error de red/dependencia (`failed to get ... Could not resolve host`) y con error de linker (`cannot find -lonnxruntime` / `error: linking with`) "
        "-> `nota_compilacion` indica problema de entorno y NO contiene `editar_archivo`; "
        "(2) salida con error de código (`error[E0308]: mismatched types`) -> sigue diciendo `editar_archivo`. " + COMUN,
    ),
    (
        "deadlock_cierre_oportuno",
        "Tarea: corregir un DEADLOCK real detectado en trayectorias de `gqa_rope_kv` (bucles de 89 pasos) entre `cierre_oportuno` y `codigo_sin_comprobar` "
        "(lee solo `src/trabajador.rs` líneas ~902-938 y `src/contexto.rs` líneas ~2097-2135, ~2530-2560 y ~2645-2725). "
        "Problema exacto medido: cuando `cierre_oportuno` (`src/trabajador.rs:923`) rechaza repetir una comprobación ya verde, guarda un evento "
        "`fallo_herramienta` con `\"motivo\": \"comprobacion_redundante\"` (y nunca ejecuta el comando). Luego el modelo intenta cerrar, y "
        "`codigo_sin_comprobar` (`src/contexto.rs:2660`) ve ese `fallo_herramienta` de `bash`, lo toma como comprobación fallida y rechaza el cierre "
        "diciendo `la última comprobación (...) falló y no volvió a pasar. Corrige los errores y vuelve a correrla antes de finalizar` -> bucle infinito "
        "de 65+ pasos con tests en verde. "
        "Solución exacta: crea un helper `pub(crate) fn es_bloqueo_previo_sin_ejecutar(v: &serde_json::Value) -> bool` en `src/contexto.rs` que devuelva true "
        "cuando `v[\"motivo\"].as_str()` sea `Some(\"comprobacion_redundante\" | \"repeticion_consecutiva\" | \"freno_lectura\" | \"busqueda_estancada\")`. "
        "Usa ese helper para **saltar (`continue`)** esos eventos `fallo_herramienta` no ejecutados en los 4 recorridos de comprobaciones: "
        "(1) `codigo_sin_comprobar` (`src/contexto.rs:2656`), (2) `comprobaciones_recientes` (`src/contexto.rs:2107`), "
        "(3) `sin_compilar` (`src/contexto.rs:2536`), y (4) la búsqueda `previa` en `cierre_oportuno` (`src/trabajador.rs:911`). "
        "Test de regresión en `src/contexto.rs`: registra en SQLite una edición de código (`a.py`), una comprobación `bash` verde (`python3 -m unittest discover -q` -> `OK`), "
        "y después un `fallo_herramienta` de `bash` con `\"motivo\": \"comprobacion_redundante\"`; verifica que `codigo_sin_comprobar` devuelve `Ok(None)` "
        "(acepta el cierre sin deadlock) y `sin_compilar` devuelve `cambios == 0`. Verifica también que un fallo real de `bash` (sin ese motivo) sigue bloqueando el cierre. " + COMUN,
    ),
    (
        "diagnostico_entorno_v2",
        "Tarea corta de revisión sobre `diagnostico_entorno`: lee solo `src/contexto.rs` líneas ~3205-3235 (`salida_no_compila`) y `src/trabajador.rs` líneas ~1850-1890 (`nota_compilacion`) y ~3290-3330. "
        "Bug detectado en auditoría: un error puro de red/dependencias de Cargo en la jaula (sin red) emite `error: failed to get 'serde'...` / `error: failed to download...` / `Could not resolve host` "
        "pero NUNCA emite `error: could not compile`. Hoy `salida_no_compila` no reconoce esos prefijos de Cargo, así que `nota_compilacion` cae en el `else` y le miente al modelo diciendo `compila sin errores`. "
        "Arreglo exacto: añade en `salida_no_compila` (`src/contexto.rs`) los prefijos exactos de Cargo en línea recortada: "
        "`l.starts_with(\"error: failed to get \")`, `l.starts_with(\"error: failed to load source\")`, `l.starts_with(\"error: failed to download\")`, "
        "`l.starts_with(\"error: failed to fetch\")`, `l.starts_with(\"error: failed to select a version\")`, `l.starts_with(\"error: failed to update\")`, "
        "`l.starts_with(\"error: no matching package named\")`. "
        "NO cambies `nota_compilacion` para aceptar `clasificar_error_compilacion` fuera de `salida_no_compila` (evita falsos positivos si un warning menciona `ORT_LIB_LOCATION`). "
        "Tests nuevos: (1) en `src/trabajador.rs`, salida de Cargo con `error: failed to get 'serde'...` + `Could not resolve host` SIN `error: could not compile` -> `nota_compilacion` indica problema de entorno y NO dice `compila sin errores` ni `editar_archivo`; "
        "(2) salida limpia `warning: env ORT_LIB_LOCATION unused\\nFinished dev` -> `nota_compilacion` sigue diciendo `compila sin errores`; "
        "(3) en `src/contexto.rs`, `salida_no_compila` devuelve `true` para `error: failed to get 'serde' as a dependency...`. " + COMUN,
    ),
    (
        "contrato_espanol",
        "Tarea corta en `src/contrato.rs` (lee solo líneas ~66-126 y ~183-205 de `src/contrato.rs`, y las pruebas de `flags`/`sondeos` al final). "
        "Dos bugs genéricos detectados en especificaciones de servidores en español: "
        "(1) `es_bind(f)` (~línea 194) solo busca `p.contains(\"host\") && p.contains(\"port\")` (inglés) y falla con `<host:puerto>` o `<ip:puerto>`. "
        "Arreglo: acepta `(p.contains(\"host\") || p.contains(\"ip\")) && (p.contains(\"port\") || p.contains(\"puerto\"))` además de `<addr` y el defecto IP:puerto. "
        "(2) `flags(spec)` (~línea 82) hace `t.strip_prefix(\"--\")`, así que ignora definiciones que incluyen el nombre del binario dentro del mismo tramo de código, "
        "como `` `srv --bind <host:puerto>` `` o `` `app --bind <host:puerto> --data <dir>` ``. "
        "Arreglo cuidadoso (sin falsos positivos en ejemplos concretos como `` `app --seed 42` ``): cuando un tramo `t` NO empieza con `--`, si contiene `\" --\"` "
        "y su primer token no contiene comillas ni espacios, extrae los pares `--<nombre> <plantilla>` SOLO cuando la `<plantilla>` contiene `<` y `>` (definición de marcador, no ejemplo concreto), "
        "aplicando las mismas reglas de validación del nombre, valor por defecto y deduplicación. "
        "Tests nuevos en `src/contrato.rs`: "
        "(a) spec en español con `` `srv --bind <host:puerto>` `` y tabla Markdown con `| `GET /items` | `200` |` y `| `POST /items/{id}/ping` (sin cuerpo) | `200` |` -> "
        "`flags(spec)` devuelve `--bind` con plantilla `<host:puerto>` y `sondeos(spec, &fl, None)` produce `Sondeo::Servidor` con `gets_200 == [\"/items\"]` y `posts_sin_cuerpo == [\"/items/x/ping\"]`; "
        "(b) tramo de ejemplo concreto `` `cli --seed 42 --mode fast` `` (sin `<...>`) NO añade flags falsos. Todos los tests previos deben seguir en verde. " + COMUN,
    ),
    (
        "bucle_digitos_cierre_oportuno",
        "Tarea corta en `src/trabajador.rs` (lee solo líneas ~900-945 de `src/trabajador.rs` y los tests al final). "
        "Problema real medido en `mini_harness` (75 llamadas seguidas, 506 s, estado `fallida`): sin editar código entre medio, el modelo repitió 75 veces la misma comprobación `bash` cambiando solo un dígito en una ruta temporal (`base2.sqlite`, `base3.sqlite`, ..., `base75.sqlite`). "
        "Eso burla tanto `repeticion` (hash exacto) como `cierre_oportuno` (`norm(&c) == norm(cmd)` exacto). "
        "Solución genérica y limpia (sin ningún nombre de tarea ni archivo específico): "
        "(1) Crea dos funciones puras y testeables en `src/trabajador.rs`: "
        "`pub(crate) fn normalizar_comprobacion_sin_digitos(x: &str) -> String` (colapsa espacios como `norm` y reemplaza cada secuencia contigua de dígitos ASCII `0..=9` por `#`) y "
        "`pub(crate) fn contar_comprobaciones_verdes_equivalentes(pasos: &[(bool, bool, bool, String)], cmd: &str) -> usize` (o firma clara con un struct pequeño `PasoComprobacion`) que, recorriendo desde el evento más reciente hacia atrás hasta el primer cambio de código o comprobación fallida, cuente cuántas comprobaciones `bash` verdes consecutivas tienen el mismo `normalizar_comprobacion_sin_digitos` que `cmd`. "
        "(2) Conéctalo en `cierre_oportuno` (`src/trabajador.rs` ~línea 904-938): además de rechazar la repetición exacta (`norm(&c) == norm(cmd)` tras 1 corrida verde sin cambios de código), rechaza también con el mismo `\"motivo\": \"comprobacion_redundante\"` e `\"intervenciones\": [\"cierre_oportuno\"]` cuando existan `>= 3` comprobaciones verdes consecutivas equivalentes (mismo esqueleto sin dígitos) sin ningún cambio de código desde la primera de ellas, indicando en `error` que ya corrió esa comprobación varias veces cambiando solo números sin editar código y que finalice ahora con un resumen si ya cumplió la especificación. "
        "(3) Tests unitarios en `src/trabajador.rs`: "
        "(a) `normalizar_comprobacion_sin_digitos` iguala `run tmp/base2.sqlite` y `run tmp/base75.sqlite` y distingue comandos distintos; "
        "(b) con 3 comprobaciones verdes numeradas consecutivas sin ediciones -> dispara (>= 3); con solo 2 -> no dispara; si hubo edición de código o fallo entre medio -> reinicia el conteo y no dispara. " + COMUN,
    ),
    (
        "cierre_requisitos_preciso",
        "Tarea en `src/contexto.rs` (lee solo líneas ~2955-3075 y ~3130-3165 de `src/contexto.rs` y los tests de `cierre_sin_requisitos` / `edita_codigo_por_bash`). "
        "Tres bugs reales medidos en trazas que provocan rechazos falsos de `cierre_sin_comprobar` y desperdician 2-8 turnos (~150-200 s) por tarea: "
        "(1) `edita_codigo_por_bash(comando)` (~línea 3153) hace `edita_por_bash(comando) && !tokens_codigo_en_comando(comando).is_empty()` sobre toda la cadena junta, "
        "así que un comando de prueba como `cat > /tmp/demo/guion.json && python3 main.py correr /tmp/demo/guion.json` dispara `edita_por_bash` por `cat > /tmp/...` y ve `main.py` en el tramo siguiente, creyendo falsamente que editó `main.py`. "
        "Arreglo: divide `comando` en tramos por `&&`, `||`, `;` o salto de línea (fuera de comillas simples/dobles) y devuelve `true` SOLO si algún tramo individual cumple `edita_por_bash(tramo) && !tokens_codigo_en_comando(tramo).is_empty()`. "
        "(2) En `cierre_sin_requisitos` (~línea 2991), hoy usas `edita_por_bash` en lugar de `edita_codigo_por_bash`, así que escribir un fixture en `/tmp` con `cat > /tmp/x.json && python3 main.py ...` hace `break` antes de que `es_ejecucion` reconozca que ya se probó el programa. Cambia esa línea a `edita_codigo_por_bash`. "
        "(3) En `cierre_sin_requisitos`: calcula el `ultimo_cambio_id` (el `e.id` del último evento `herramienta` que cambió código, o 0). Si existe un evento `cierre_sugerido` (`db.recientes_tarea(tarea, \"cierre_sugerido\", 4)?`) con `e.id > ultimo_cambio_id` y `v[\"contrato_ok\"] == true`, devuelve `Ok(None)` (el propio harness ya verificó el contrato del programa y le pidió finalizar: nunca contradecir `cierre_sugerido`). "
        "(4) Además, si es una librería pura (sin CLI/servidor ejecutable: `crate::contrato::detectar_programa(proyecto, &texto_spec, &[]).is_none()` y ninguno de los `items` contiene `cli`, `binario`, `servidor`, `http`, `--`, `main.py`, `target/release`) y ya hubo al menos una comprobación `bash` verde posterior a `ultimo_cambio_id` (`codigo_sin_comprobar(db, tarea)?.is_none()`), devuelve `Ok(None)` para no forzar un rechazo falso en librerías puras con tests ya verdes. "
        "Tests en `src/contexto.rs`: (a) `edita_codigo_por_bash(\"cat > /tmp/d/f.json && python3 main.py correr /tmp/d/f.json\") == false` y `edita_codigo_por_bash(\"cat > main.py <<EOF\\nx\\nEOF\") == true`; "
        "(b) en SQLite, edición de `main.py` + `cat > /tmp/d/f.json && python3 main.py correr` -> `cierre_sin_requisitos` devuelve `Ok(None)`; "
        "(c) en SQLite, edición + `cierre_sugerido` con `contrato_ok: true` posterior -> `cierre_sin_requisitos` devuelve `Ok(None)`; "
        "(d) librería Python pura (`mod.py` + `SPEC.md` con 2 requisitos de tests sin CLI) tras `python3 -m unittest` verde -> `cierre_sin_requisitos` devuelve `Ok(None)`. Conserva todos los tests previos en verde. " + COMUN,
    ),
    (
        "lote_ediciones_mismo_archivo",
        "Tarea en `src/motor.rs`, `src/trabajador.rs` y `src/contexto.rs` (lee solo `src/motor.rs` líneas ~1495-1585, `src/trabajador.rs` líneas ~1625-1665 y `src/contexto.rs` líneas ~3654-3665). "
        "Problema medido frente a Pi: hoy `extraer_respuesta_local` en `src/motor.rs` (~línea 1536) rechaza con `!rutas_escritas.contains(ruta_dst)` múltiples `editar_archivo` sobre el mismo archivo en un turno, y también descarta un `bash` de comprobación al final de un lote de escrituras/ediciones; eso obliga a Qwen4 a gastar 4-6 rondas LLM extra editando un mismo archivo de a una línea y otra ronda extra para correr tests. "
        "Solución limpia y segura: "
        "(1) En `src/motor.rs::extraer_respuesta_local`: permite múltiples `editar_archivo` sobre la MISMA ruta dentro de `en_cola` (hasta `MAX_EN_COLA`), bloqueando duplicado de ruta solo si la nueva llamada es `escribir_archivo` sobre una ruta ya escrita/editada en el mismo turno (para que dos sobrescrituras completas no se pisen). "
        "Además, cuando `primera_es_escritura` es true, permite encolar como máximo **1** llamada `bash` al final del lote (si `n == \"bash\" && a.is_object() && !hay_bash_en_cola && en_cola.len() < MAX_EN_COLA`; una segunda `bash` o llamadas después de `bash` se descartan). "
        "(2) En `src/trabajador.rs` (~línea 1630, rama `Err(e)` de herramienta): si `nombre` es `escribir_archivo` o `editar_archivo` y falla (`Err(e)`), vacía `cola.clear(); orden_cola.clear();` antes de llamar a `con_cola(...)` para que nunca se ejecute un `bash` o ediciones posteriores sobre un archivo cuya edición falló. "
        "(3) En `src/contexto.rs::sistema_nativo` (~línea 3659): actualiza esa sola oración a: `Puedes pedir varias lecturas juntas, varios escribir_archivo/editar_archivo (incluso varias ediciones al mismo archivo) y una comprobación bash al final del mismo turno.` "
        "Tests en `src/motor.rs`: (a) 3 `editar_archivo` sobre el mismo `src/main.rs` en una respuesta -> las 2 adicionales entran a `en_cola` y `descartadas` queda vacío; "
        "(b) 2 `escribir_archivo` sobre el mismo `src/main.rs` -> la 2.ª se descarta; "
        "(c) `[editar_archivo(\"a.rs\"), bash(\"cargo test\")]` -> `bash` entra a `en_cola`; un 2.º `bash` en el mismo turno se descarta. Todos los tests previos (incluyendo `tests/mvp_v4_largo.rs`) deben seguir en verde. " + COMUN,
    ),
    (
        "kv_aviso_persistente",
        "Tarea de caché KV en `src/motor.rs`, `src/persistencia.rs` y `src/contexto.rs` "
        "(lee SOLO `src/motor.rs` líneas ~175-210 y ~1160-1225; `src/persistencia.rs` líneas ~1250-1275; "
        "`src/contexto.rs` líneas ~175-205, ~730-770, ~1595-1655 y ~3825-3846). "
        "Problema medido en `motor.log`: hoy `mensajes_openai` añade `nativa.aviso_final` como un mensaje `{\"role\":\"user\",\"content\":aviso}` EFÍMERO al final del turno k, "
        "pero en el turno k+1 ese mensaje desaparece entre `tool(k-1)` y `assistant(k)`, invalidando el 100 % del caché KV live en PolyStrata. "
        "Arreglo sin migrar SQLite (`PRAGMA user_version = 12` intacto): "
        "(1) En `src/contexto.rs::Contexto`: añade `#[serde(default, skip_serializing_if = \"Option::is_none\")] pub aviso_turno: Option<String>` inicializado con `conversacion_nativa.aviso_final.clone()` cuando `modo_nativo` es true (`None` si no). "
        "(2) En `src/persistencia.rs::decisiones_del_tramo`: extrae también `CASE WHEN json_valid(contenido) THEN json_extract(contenido, '$.aviso_turno') END` (devuelve un struct `pub(crate) struct DecisionTramo { pub id: i64, pub razonamiento: Option<String>, pub texto_asistente: Option<String>, pub aviso_turno: Option<String> }` o tupla de 4). "
        "(3) En `src/motor.rs::PasoHerramienta`: añade `pub aviso_previo: Option<String>` (con `None` en `src/contexto.rs::evento_a_paso_nativo` y en los tests de `src/motor.rs`). "
        "(4) En `src/contexto.rs::vincular_decision`: asigna `paso.aviso_previo = dec.aviso_turno.clone().filter(|s| !s.trim().is_empty())`. "
        "(5) En `src/motor.rs::mensajes_openai`: para cada grupo de pasos, toma el primer `aviso_previo` no vacío del grupo; si es `Some(av)`, inserta `json!({\"role\": \"user\", \"content\": av})` justo ANTES de `msgs.push(msg_asist)` (una sola vez por grupo/lote). "
        "Tests nuevos: "
        "(a) en `src/motor.rs`: `mensajes_openai` con un lote de 2 `PasoHerramienta` con `lote_id: Some(9)` y `aviso_previo: Some(\"Aviso X\")` emite exactamente un `{\"role\":\"user\",\"content\":\"Aviso X\"}` justo antes del mensaje `assistant` del lote; "
        "(b) en `src/contexto.rs`: un turno nativo con `cierre_sin_comprobar` guarda `aviso_turno` en `decision` y al reconstruir el siguiente turno nativo tras una herramienta, ese `PasoHerramienta` lleva `aviso_previo`. " + COMUN,
    ),
    (
        "sin_avisos_ruidosos_kv",
        "Tarea en `src/contexto.rs`, `src/oop/jepa.rs` y `tests/harness.rs` "
        "(lee SOLO `src/contexto.rs` líneas ~1110-1135 y ~1654-1680; `src/oop/jepa.rs` líneas ~1355-1385 y ~1878-1903; `tests/harness.rs` líneas ~1990-2013). "
        "Problema real medido en `hv-v42-r2` (bucles de 44-81 pasos): tres avisos ruidosos se inyectaban como `role: \"user\"` innecesariamente: "
        "(1) `guia_llamada_anterior` (`src/contexto.rs:1668`) ya omite lotes limpios de escrituras (`LLAMADAS_ESCRITURA_EN_COLA`) pero olvidó omitir lotes limpios de lecturas (`LLAMADAS_EN_COLA`), inyectando `Pediste varias lecturas en el mismo turno...`. "
        "Arreglo: devuelve `Ok(None)` cuando TODAS las líneas de `aviso` contienen `LLAMADAS_EN_COLA: ` o `LLAMADAS_ESCRITURA_EN_COLA: ` (solo emite `guia_desde_aviso` si hubo llamadas descartadas o reparadas). "
        "Actualiza la aserción de `tests/harness.rs::las_lecturas_pedidas_juntas_se_ejecutan_sin_volver_a_llamar_al_modelo` (~línea 2002) para comprobar que un lote limpio de lecturas NO emite `aviso_final` efímero (como `tests/mvp_v4_largo.rs`). "
        "(2) En `src/contexto.rs` (~línea 1119): cuando `modo_nativo && progreso.estado == Estado::Error`, deja `orientacion` vacío (el mensaje `role: \"tool\"` ya trae el error exacto; conserva `orientar` para `SinEvidenciaNueva`, `BusquedaEstancada` y modo no nativo). "
        "(3) En `src/oop/jepa.rs::aviso_respaldado_por_hechos`: para `RegimenTrayectoria::AtascadoCompilacion`, exige estancamiento real (`ult4.iter().filter(|b| b.es_fallo || b.errores_abiertos > 0).count() >= 2`, y devuelve `false` si `ultimo.es_edicion` con `< 2` comprobaciones fallidas en `ult4`). "
        "Actualiza `jepa_no_avisa_atascado_compilacion_con_compilacion_en_verde` para probar: 1 fallo suelto -> `false`, edición tras 1 fallo -> `false`, 2 comprobaciones fallidas -> `true`. "
        "Test nuevo en `src/contexto.rs`: tras un `fallo_herramienta` simple en `modo_nativo`, `aviso_final` NO contiene `Recuperación del turno`. " + COMUN,
    ),
    (
        "tope_razonamiento_sin_guillotina",
        "Tarea corta en `src/motor.rs` y `src/contexto/presupuesto.rs` "
        "(lee SOLO `src/motor.rs` líneas ~705-745 y los tests al final, y `src/contexto/presupuesto.rs` líneas ~1-25 y ~345-360). "
        "Problema real medido en `hv-v42-r1` y `hv-v42-r2` frente a Pi: "
        "(1) En `src/motor.rs` (~línea 723), cuando `!esfuerzo_explicito`, el harness ya envía `reasoning_effort = \"low\"` (que mantiene turnos mecánicos en 10-80 tokens), "
        "pero además envía `reasoning_budget_tokens = 1536` (R2) y `64` (R0). Eso guillotina pensamientos arquitectónicos normales (~1700-2200 tok) en mitad de una frase, "
        "disparando `REASONING_WRAP_UP` en PolyStrata (`6` veces en r1, `21` en r2), lo que SIEMPRE invalida el caché KV del turno siguiente y hace que el modelo aborte la escritura y vuelva a repensar lo mismo 3-19 veces. "
        "Arreglo: extrae una función pura `pub(crate) fn tope_seguro_esfuerzo_bajo(razonamiento: u8, tope: u32) -> u32` en `src/motor.rs` que devuelva `tope.max(512)` para `razonamiento == 0` y `tope.max(4096)` para `razonamiento >= 1` "
        "(cinturón anti-bucles de 4096 tokens que nunca guillotina un razonamiento normal de diseño/depuración bajo `reasoning_effort = \"low\"`, mientras conserva `HARNESS_VIVO_ESFUERZO` intacto). "
        "(2) En `src/contexto/presupuesto.rs` (línea 13): sube `pub const SALIDA_MAXIMA: u32` de `8192` a `12288` para evitar cortes `respuesta_cortada` (116 s perdidos en `acortador` al escribir un archivo grande tras pensar ~1500 tok); `ajustar` sigue acotando `salida` a `disponible - tokens`. "
        "Tests nuevos en `src/motor.rs`: `tope_seguro_esfuerzo_bajo(0, 64) == 512`, `tope_seguro_esfuerzo_bajo(1, 512) == 4096`, `tope_seguro_esfuerzo_bajo(2, 512) == 4096`, `tope_seguro_esfuerzo_bajo(3, 4096) == 4096`. "
        "Verifica que todos los tests de `motor` y `presupuesto` sigan en verde. " + COMUN,
    ),
    (
        "razonamiento_conciso_y_tope_optimo",
        "Tarea de velocidad en `src/contexto.rs`, `src/motor.rs` y `tests/harness.rs` "
        "(lee SOLO `src/contexto.rs` líneas ~1780-1835 y ~3870-3885; `src/motor.rs` líneas ~2172-2190 y ~2860-2878; `tests/harness.rs` líneas ~2265-2307). "
        "Problema exacto medido en A/B `v42` vs `v43` frente a Pi (`780.9 s` vs `1058 s`): "
        "al subir `tope_seguro_esfuerzo_bajo` a `4096`, el modelo redactó bloques completos de código fuente DENTRO de `<think>` antes de llamar `escribir_archivo` "
        "(+12 339 tok en `acortador`, +3 211 en `mini_harness`, +2 936 en `gqa_rope_kv` = +210 s desperdiciados), mientras que Pi mantiene el razonamiento en 15-1500 tok. "
        "Además, `ESCRITOS_SIN_COMPROBAR = 4` interrumpió dos veces la creación inicial de módulos en lotes de 4-5 archivos con `py_compile` prematuros. "
        "Arreglos exactos y genéricos (sin nombres de tareas): "
        "(1) En `src/contexto.rs::sistema_nativo` (~línea 3875, dentro del bloque `if actual.bash`): añade esta frase concisa al final del párrafo de herramientas con efecto: "
        "`Sé conciso: planea en pocos puntos sin redactar bloques de código dentro del razonamiento; escribe el código directamente con escribir_archivo/editar_archivo.` "
        "(2) En `src/motor.rs::tope_seguro_esfuerzo_bajo`: calibra el cinturón bajo `reasoning_effort = \"low\"` a `match razonamiento { 0 => tope.max(256), 1 => tope.max(512), 2 => tope.max(1024), _ => tope.max(1536) }` "
        "(conserva `SALIDA_MAXIMA = 12288` en `presupuesto.rs` para 0 cortes `respuesta_cortada`). Actualiza `tope_seguro_esfuerzo_bajo_anti_guillotina` en `src/motor.rs` con esos valores exactos. "
        "(3) En `src/contexto.rs`: sube `pub(crate) const ESCRITOS_SIN_COMPROBAR: usize` de `4` a `8` para no cortar lotes iniciales de 4-6 módulos antes de escribir las pruebas; "
        "actualiza el test de `tests/harness.rs` (~líneas 2268-2306) para que verifique 7 archivos sin aviso y aviso al 8.º (conservando las aserciones de reinicio tras compilar y de `Presupuesto`). "
        "Añade un test en `src/contexto.rs` verificando que `sistema_nativo` con `bash: true` incluye `sin redactar bloques de código dentro del razonamiento`. " + COMUN,
    ),
    (
        "detector_ciclo_alternante",
        "Tarea en `src/trabajador.rs` y `src/contexto.rs` "
        "(lee SOLO `src/trabajador.rs` líneas ~840-905 y los tests al final; `src/contexto.rs` líneas ~2635-2665). "
        "Bug real medido en tarea larga `reparador_motor_agente` (`timeout 900 s`, 82 llamadas): "
        "hoy `src/trabajador.rs:847` solo detecta repetición consecutiva de período 1 (`A, A, A`) con `ultimos_pasos_herramienta` (`LIMIT 2`), "
        "pero NO detecta ciclos alternantes de período 2 (`A, B, A, B, A, B` — p. ej. un `bash` de consulta y una edición idéntica alternándose 20+ veces seguidas). "
        "Solución limpia y general: "
        "(1) Crea una función pura `pub(crate) fn es_ciclo_alternante(huellas_recientes: &[String], huella_actual: &str) -> bool` en `src/trabajador.rs`: "
        "recibe las huellas de los pasos `herramienta` más recientes en orden inverso (más reciente primero `[h0, h1, h2, h3]`) y devuelve `true` si `huellas_recientes.len() >= 4`, "
        "`h0 != h1`, `h0 == h2`, `h1 == h3` y `huella_actual == h1` (es decir, ya se ejecutó `A, B, A, B` y el modelo intenta `A` una 3.ª vez en alternancia exacta). "
        "(2) Conéctalo en `src/trabajador.rs` justo después del bloque de repetición consecutiva (~línea 901): lee `db.ultimos_pasos(&t.id, 12)?`, "
        "toma hasta 4 huellas de eventos `e.tipo == \"herramienta\"` (cortando si aparece un `hito` o `fallo_herramienta` que no sea `es_bloqueo_previo_sin_ejecutar`), "
        "y si `es_ciclo_alternante(&huellas, &huella)` es true, rechaza sin ejecutar vía `completar_bloqueo_previo` con `\"motivo\": \"ciclo_alternante\"` "
        "y un error claro indicando que está alternando entre las mismas dos llamadas (`A -> B -> A -> B`) sin avanzar y que cambie de enfoque o inspeccione el error real. "
        "(3) En `src/contexto.rs::es_bloqueo_previo_sin_ejecutar`: añade `\"ciclo_alternante\"` al `matches!` para que nunca bloquee falsamente `codigo_sin_comprobar` ni `sin_compilar`. "
        "Tests nuevos: (a) en `src/trabajador.rs`, `es_ciclo_alternante` con `[B, A, B, A]` y actual `A` -> `true`; con actual `B` o `C` -> `false`; con `[A, A, A, A]` -> `false`; con solo 3 pasos -> `false`; "
        "(b) en `src/contexto.rs`, `es_bloqueo_previo_sin_ejecutar` devuelve `true` para `{\"motivo\":\"ciclo_alternante\"}`. " + COMUN,
    ),
    (
        "tope_sin_guillotina_y_plazo_bash",
        "Tarea corta en `src/motor.rs` y `src/trabajador.rs` "
        "(lee SOLO `src/motor.rs` líneas ~2172-2192 y ~2865-2880; `src/trabajador.rs` líneas ~1305-1325 y los tests al final). "
        "Problema exacto medido en el A/B `v43` vs `v44`: "
        "(1) En `v44`, `razonamiento_conciso` en `sistema_nativo` funcionó muy bien (`romanos` 58.7 s, `gqa_rope_kv` 104.3 s / 6 llamadas, más rápido que Pi), "
        "pero `tope_seguro_esfuerzo_bajo` en `1024` (R2) guillotinó pensamientos normales de diseño/depuración (~1200-1800 tok, rango real de Pi) 9 veces en r1 y 32 en r2, desplomando `autograd_mini` (13/14 -> 7/14) y `acortador` (788 s). "
        "Arreglo en `src/motor.rs::tope_seguro_esfuerzo_bajo`: calibra el cinturón a `match razonamiento { 0 => tope.max(512), 1 => tope.max(1024), _ => tope.max(2560) }` "
        "(0 guillotinas sobre razonamientos concisos de 10-2000 tok bajo `reasoning_effort = \"low\"`, y a la vez evita desbordes de 4096-16384 tok). "
        "Actualiza `tope_seguro_esfuerzo_bajo_anti_guillotina` en `src/motor.rs` con `(0, 64) == 512`, `(1, 512) == 1024`, `(2, 512) == 2560`, `(3, 1024) == 2560`, `(3, 4096) == 4096`. "
        "(2) En `v44-r1`, una prueba colgada en `bash` consumió el plazo completo de `300 s` del worker (5 min perdidos en 1 llamada). "
        "Arreglo en `src/trabajador.rs`: crea una función pura `pub(crate) fn plazo_herramienta(nombre: &str, restante: Duration) -> Duration` que acote `bash` a `restante.min(Duration::from_secs(120))` y devuelva `restante` para las demás herramientas, "
        "y pásala en `ejecutar_herramienta(..., plazo_herramienta(&nombre, restante), ...)` (~línea 1315). "
        "Test nuevo en `src/trabajador.rs`: `plazo_herramienta(\"bash\", Duration::from_secs(300)) == Duration::from_secs(120)`, `plazo_herramienta(\"bash\", Duration::from_secs(45)) == Duration::from_secs(45)`, y `plazo_herramienta(\"leer_archivo\", Duration::from_secs(300)) == Duration::from_secs(300)`. " + COMUN,
    ),
    (
        "cierre_rapido_y_lote_amplio",
        "Tarea acotada en `src/trabajador.rs` (líneas ~205-228 y tests al final), `src/checkpoints.rs` (líneas ~338-375, ~482-510 y tests al final), `src/motor.rs` (líneas ~1398-1408) y `src/contexto.rs` (líneas ~1692-1702). "
        "Problemas reales medidos en `hv-v45-r1/r2` (40 s perdidos fuera del LLM + lote de 10 ediciones truncado): "
        "(1) En `src/trabajador.rs::finalizar_post_paso` (~línea 209), el worker llama `self.politica.memoria().indexar(db, &t.sesion, 32)` en CADA cierre, cargando E5 ONNX en CPU (~5 s por tarea, ~25 s en 5 tareas) aunque `rag_reranker`/`experiencia` estén apagados en el MVP (`buscar_memoria` y `buscar_conocimiento` ya indexan perezosamente cuando se llaman). "
        "Arreglo: crea `pub(crate) fn debe_indexar_al_cierre(memoria_activa: bool) -> bool` que devuelva `memoria_activa && (crate::mejoras::activa(\"rag_reranker\") || crate::mejoras::activa(\"experiencia\"))`, úsala en línea ~209 y añade test unitario en `src/trabajador.rs` verificando `debe_indexar_al_cierre(false) == false`. "
        "(2) En `src/checkpoints.rs` (`guardia_final_async` ~línea 339 y `guardia_final_con` ~línea 484): si la última comprobación verde (`ultima` = `(cmd_ok, fecha_ok, paso_ok, id_ok)`) ya cubre `cmd` de guardia y NO hubo ninguna edición posterior ni checkpoints posteriores, hoy vuelve a ejecutar `cargo build --release && cargo test` dentro de `bwrap` (~5.5 s perdidos). "
        "Arreglo: crea función pura `pub(crate) fn sin_cambios_tras_verificacion(pasos_desc: &[crate::persistencia::Evento], id_ok: i64, cmd_ok: &str, cmd_guardia: &str) -> bool` que devuelva `true` solo si: "
        "(a) ningún evento en `pasos_desc` con `e.id > id_ok` tiene `e.tipo == \"herramienta\"` y `crate::contexto::cambia_codigo(nombre, &v[\"argumentos\"])`, y "
        "(b) si `cmd_guardia.contains(\"cargo build --release\")` entonces `cmd_ok.contains(\"cargo build --release\")`, y si `cmd_guardia.contains(\"cargo test\")` entonces `cmd_ok.contains(\"cargo test\")`. "
        "En `guardia_final_async` y `guardia_final_con`, guarda también `e.id` en `ultima`; antes de correr `comprobar_async`/`pasa()`, calcula `sin_cps_post = listar(db, tarea, 500)?.iter().all(|c| !(c.fecha > fecha_ok || (c.fecha == fecha_ok && c.paso >= paso_ok)))`; si `sin_cps_post && sin_cambios_tras_verificacion(&pasos_hist, id_ok, &cmd_ok, &cmd)`, devuelve `Ok(Some(serde_json::json!({\"guardia_final\": \"pasa\", \"comando\": cmd, \"verificado_previo\": true})))`. "
        "Añade test en `src/checkpoints.rs` probando `sin_cambios_tras_verificacion` (verde sin ediciones -> `true`; con `editar_archivo` posterior -> `false`; si `cmd_ok` es solo `cargo check` y guardia pide `cargo test` -> `false`). "
        "(3) En `src/motor.rs` (~línea 1402), sube `const MAX_EN_COLA: usize = 16;` (de 8 a 16) para no truncar lotes de 10+ ediciones; y en `src/contexto.rs::guia_desde_aviso` (~línea 1698) actualiza el texto de `LLAMADAS_ESCRITURA_EN_COLA` de \"en archivos distintos\" a \"en uno o varios archivos\". " + COMUN,
    ),
    (
        "flujo_conciso_y_tope_calibrado",
        "Tarea corta en `src/motor.rs` (líneas ~2176-2190 y ~2868-2880) y `src/contexto.rs` (líneas ~3896-3910 y ~3468-3489). "
        "Datos exactos medidos en `hv-v45-r1/r2` vs Pi (`56-57/59`, `949-1054 s` vs Pi `781-824 s`): "
        "108 de 115 turnos razonaron en <=1085 tok, pero 3 turnos por corrida redactaron bloques enteros de código dentro de `<think>` hasta chocar con `2560` (~110 s extra), en 3/5 tareas `leer_archivo` y `listar` se hicieron en 2 turnos separados, y varios `unittest` se truncaron con `| tail -15` ocultando el resumen de fallos y generando 7+ rondas extra de depuración. "
        "(1) En `src/motor.rs::tope_seguro_esfuerzo_bajo`: calibra el cinturón a `match razonamiento { 0 => tope.max(512), 1 => tope.max(1024), 2 => tope.max(1792), _ => tope.max(2048) }` (corta borradores de código ~768 tok antes que 2560, pero deja margen amplio sobre pensamientos legítimos de 1200-1750 tok sin guillotinar como `1024` en v44). "
        "Actualiza `tope_seguro_esfuerzo_bajo_anti_guillotina` en `src/motor.rs` con `(0, 64) == 512`, `(1, 512) == 1024`, `(2, 512) == 1792`, `(3, 1024) == 2048`, `(3, 4096) == 4096`. "
        "(2) En `src/contexto.rs::sistema_nativo` (bloque `if actual.bash`, línea ~3900): mejora las reglas genéricas de flujo de trabajo manteniendo intacta la frase `sin redactar bloques de código dentro del razonamiento`: "
        "(a) pide agrupar la exploración inicial (`leer_archivo` + `listar`) en el primer turno; "
        "(b) pide agrupar varias escrituras/ediciones independientes en un mismo lote (incluso varias ediciones al mismo archivo) y una comprobación `bash` al final del turno; "
        "(c) pide razonar en lista breve de arquitectura y casos borde, sin redactar bloques de código dentro del razonamiento (escribir el código directamente con `escribir_archivo`/`editar_archivo`); "
        "(d) pide ejecutar las pruebas directamente (`cargo test`, `python3 -m unittest`, `pytest`) sin truncar con `| tail` que oculte los errores, para ver todos los fallos en una pasada y corregirlos juntos en un solo lote de ediciones. "
        "Actualiza `sistema_nativo_con_bash_pide_razonamiento_conciso` en `src/contexto.rs` para verificar que contiene `sin redactar bloques de código dentro del razonamiento`, `| tail` y `leer_archivo` + `listar`. " + COMUN,
    ),
    (
        "sin_guillotina_en_esfuerzo_bajo",
        "Tarea muy corta en `src/motor.rs` (líneas ~718-736, ~2174-2190 y ~2868-2880) y `src/contexto.rs` (línea ~3909). "
        "Resultado exacto medido en `hv-v46-r1/r2`: las optimizaciones de fase 5 (E5 perezoso, atajo `guardia_final`, `MAX_EN_COLA=16`, lote inicial y pruebas sin `| tail`) hicieron que 4/5 tareas ya superaran a Pi (`acortador` 12/12 en 168.8 s / 8 ll, `mini_harness` 133.3 s / 10 ll, `gqa_rope_kv` 10/10 en 155.2 s, post-LLM 29.6 s -> 1.9 s, 100 % determinista), "
        "PERO dos detalles de fase 5 causaron 11 guillotinas de pensamiento (`7` en `autograd_mini` que la llevaron a 614 s, más 1 en `romanos`): "
        "(1) En `src/motor.rs`: cuando `!esfuerzo_explicito` (`reasoning_effort = \"low\"`, igual que Pi), enviar además `reasoning_budget_tokens = 1792` (o `512` en R0) guillotina turnos legítimos de depuración (Pi nunca manda `reasoning_budget_tokens`, dejando que `reasoning_effort = \"low\"` + `answer_room` del motor controlen el razonamiento). "
        "Arreglo en `src/motor.rs`: reemplaza `tope_seguro_esfuerzo_bajo` por la función pura `pub(crate) fn tope_razonamiento_nativo(esfuerzo_explicito: bool, razonamiento: u8, tope: u32) -> Option<u32>`: "
        "si `!esfuerzo_explicito` devuelve `None`; si `esfuerzo_explicito` devuelve `if razonamiento == 0 { Some(64) } else if tope > 0 { Some(tope) } else { None }`. "
        "Úsala en líneas ~720-733 (`if caps.tope_razonamiento_por_paso { if !esfuerzo_explicito { pedido.razonar = Razonar::Nivel(\"low\".into()); } pedido.tope_razonamiento = tope_razonamiento_nativo(esfuerzo_explicito, s.razonamiento, tope); }`). "
        "Actualiza el test en `src/motor.rs` (reemplaza `tope_seguro_esfuerzo_bajo_anti_guillotina` por `tope_razonamiento_nativo_sin_guillotina_en_esfuerzo_bajo`) probando `!esfuerzo_explicito` -> `None` para R0..R3, y `esfuerzo_explicito` -> `Some(64)` en R0, `Some(tope)` en R1..R3 con `tope > 0`, y `None` con `tope == 0`. "
        "(2) En `src/contexto.rs::sistema_nativo` (línea ~3909): quita la frase `razona en una lista breve de arquitectura y casos borde,` (que indujo 4.5x más pensamiento en tareas simples como `romanos`) y deja exactamente `Sé conciso: planea en pocos puntos sin redactar bloques de código dentro del razonamiento; escribe el código directamente con escribir_archivo/editar_archivo.` conservando intactas el resto de frases de lote inicial (`leer_archivo + listar`), lote de escrituras/ediciones y pruebas sin `| tail` (verifica que `sistema_nativo_con_bash_pide_razonamiento_conciso` siga pasando). " + COMUN,
    ),
    (
        "cinturon_2560_sin_guillotina_r0",
        "Tarea mínima en `src/motor.rs` (lee SOLO líneas ~2170-2196 y ~2870-2895). "
        "Veredicto completo del barrido empírico `v44..v47`: "
        "(a) `1792` (`v46`) y `512` en R0 guillotinarion 7 veces a `autograd_mini` (`614 s`); "
        "(b) `None` (`v47`) dejó que `autograd_mini` (13/14 en 254.9 s / 14 ll), `gqa_rope_kv` (10/10 en 177.3 s / 7 ll) y `mini_harness` (11/11 en 168.7 s / 13 ll) volaran, PERO disparó un runaway de 3 turnos × 6600 tok en `acortador` (42 902 tok, 613 s, 6/12). "
        "Arreglo exacto en `src/motor.rs::tope_razonamiento_nativo(esfuerzo_explicito: bool, razonamiento: u8, tope: u32) -> Option<u32>`: "
        "cuando `!esfuerzo_explicito` (esfuerzo `low` por omisión), devuelve `Some(match razonamiento { 0 | 1 => tope.max(1024), 2 => tope.max(2560), _ => tope.max(3072) })` "
        "(0 guillotinas en depuración normal <=1000 tok ni en R0, y corta runaways de 6600 tok en 2560/3072). "
        "Mantén sin cambios la rama `esfuerzo_explicito == true` (`R0 -> Some(64)`, `tope > 0 -> Some(tope)`, `0 -> None`). "
        "Actualiza el test `tope_razonamiento_nativo_sin_guillotina_en_esfuerzo_bajo` en `src/motor.rs` para verificar `!esfuerzo_explicito`: `(0, 64) == Some(1024)`, `(1, 512) == Some(1024)`, `(2, 512) == Some(2560)`, `(3, 1024) == Some(3072)`, `(3, 4096) == Some(4096)`, y las aserciones existentes de `esfuerzo_explicito == true`. " + COMUN,
    ),
    (
        "escape_bucle_greedy_y_repeticion_fallos",
        "Tarea en `src/trabajador.rs` (~845-905), `src/motor.rs` (~198-210, ~730-750, ~2465-2550) y `src/contexto.rs` (~1502-1520, ~2595-2615). "
        "Bugs medidos en `hv-v48-largas`: "
        "(1) `src/trabajador.rs` (~846): `ultimos_pasos_herramienta` y `e.tipo == \"herramienta\"` ignoran `fallo_herramienta`, permitiendo repetir 10 veces seguidas un `unittest` fallido sin editar nada. "
        "Crea `pub(crate) fn es_repeticion_consecutiva(pasos_desc: &[crate::tipos::Evento], huella: &str) -> bool` en `src/trabajador.rs`: recorre `pasos_desc` (más reciente primero), salta `es_bloqueo_previo_sin_ejecutar(&v)` y eventos fuera de `herramienta`/`fallo_herramienta`/`hito`, corta en `hito`, toma los 2 primeros ejecutados y devuelve `true` si hay 2 con `v[\"huella\"].as_str() == Some(huella)`. "
        "Úsala en ~846 con `db.ultimos_pasos(&t.id, 16)?` (si `ultimos_pasos_herramienta` queda sin uso, pon `#[allow(dead_code)]`). "
        "(2) Atractor `T=0` tras rechazo de repetición (10 rechazos idénticos seguidos hasta `circuit_breaker`). Arreglo con 0 % pérdida KV: "
        "(a) `src/motor.rs`: añade `pub escape_bucle: Option<(f32, u64)>` a `ConversacionNativa` (`escape_bucle: None` en los 2 literales de test ~2466 y ~2538); crea `pub(crate) fn temperatura_escape_bucle(bloqueos_seguidos: usize) -> Option<(f32, u64)>` -> `None` si `0`, o `Some(((0.35 + 0.15 * (n as f32).min(3.0)).min(0.85), 101 + (n as u64) * 37))` si `n >= 1`. En ~734 tras `pedido.cuerpo(modelo)`, si `let Some((temp, sem)) = nativa.escape_bucle`, escribe `cuerpo[\"temperature\"] = json!(temp); cuerpo[\"seed\"] = json!(sem);`. "
        "(b) `src/contexto.rs`: crea `pub(crate) fn contar_bloqueos_seguidos(pasos_desc: &[crate::tipos::Evento]) -> usize` que cuente los `fallo_herramienta` consecutivos al inicio de `pasos_desc` con `es_bloqueo_previo_sin_ejecutar(&v)` (ignorando `decision`/`senal_jepa`, cortando en `herramienta`/`hito`/`fallo_herramienta` real). En `ConversacionNativa { ... }` (~1510), calcula `contar_bloqueos_seguidos(&db.ultimos_pasos(&tarea.id, 12)?)` y pasa `escape_bucle: crate::motor::temperatura_escape_bucle(bloqueos)`. "
        "Tests nuevos: (i) `es_repeticion_consecutiva` (2x `fallo_herramienta` -> true; con rechazos previos -> true; con edición en medio -> false; con `hito` -> false); "
        "(ii) `temperatura_escape_bucle` (`0 -> None`, `1 -> Some((0.50, 138))`, `3 -> Some((0.80, 212))`); "
        "(iii) `contar_bloqueos_seguidos` (`0` tras `herramienta`, `2` tras 2 `repeticion_consecutiva`). " + COMUN,
    ),
    (
        "limpiar_prompt_sistema_v45",
        "Tarea mínima en `src/contexto.rs` (lee SOLO líneas ~3480-3520 y ~3920-3940). "
        "Veredicto A/B exacto `v45` vs `v48/v49`: toda la mecánica de fases 5-8 funcionó excelente (`E5` perezoso -28 s, atajo `guardia_final`, `MAX_EN_COLA=16`, cinturón `1024/2560/3072`, `escape_bucle_greedy` + `es_repeticion_consecutiva` que llevó las 5 tareas largas a `54/55` en `1 241.3 s`, superando a Pi `52/55` en `1 261.0 s`), "
        "PERO las 2 frases extra agregadas a `sistema_nativo` en fase 5 (`Agrupa la exploración inicial (leer_archivo + listar)...` y `Ejecuta las pruebas directamente... | tail`) degradaron consistentemente `romanos` de `12/12` en `47.6 s / 5 ll` (6/6 corridas en `v43-v45`) a `11/12` en `90 s / 10 ll` (5/5 corridas en `v47-v49`) y bajaron `autograd_mini` de `13/14` a `10-12/14`. "
        "Arreglo en `src/contexto.rs::sistema_nativo` (bloque `if actual.bash`): restaura exactamente el texto conciso ganador de `v45`: "
        "`\\nHerramientas con efecto:\\nbash, editar_archivo y escribir_archivo están acotadas al proyecto (directorio actual `.`, no uses `cd` a rutas inventadas) y sin red. Puedes pedir varias lecturas juntas, varios escribir_archivo/editar_archivo (incluso varias ediciones al mismo archivo) y una comprobación bash al final del mismo turno. Sé conciso: planea en pocos puntos sin redactar bloques de código dentro del razonamiento; escribe el código directamente con escribir_archivo/editar_archivo.\\n`. "
        "Actualiza el test `sistema_nativo_con_bash_pide_razonamiento_conciso` en `src/contexto.rs` quitando las aserciones sobre `| tail` y `leer_archivo`/`listar` y verificando que contiene `sin redactar bloques de código dentro del razonamiento` y NO contiene `| tail`. " + COMUN,
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-esperar", action="store_true")
    ap.add_argument("--horas", type=int, default=4, help="límite por tarea")
    ap.add_argument("--solo", default="", help="nombres de tareas separados por coma")
    a = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)

    if not a.sin_esperar:
        print(f"== Esperando FIN_COMPARATIVA en {FIN_PREVIO}", flush=True)
        while not (FIN_PREVIO.exists() and "FIN_COMPARATIVA" in FIN_PREVIO.read_text(errors="ignore")):
            time.sleep(60)
        while subprocess.run(["pgrep", "-f", "^python3 scripts/comparar_harnesses.py"], capture_output=True).returncode == 0:
            time.sleep(30)

    if not COPIA.exists():
        shutil.copytree(HV_ROOT, COPIA, symlinks=True, ignore=shutil.ignore_patterns("target*", "*.bak-*"))
    print(f"== Copia de trabajo: {COPIA}", flush=True)

    binario = HV_ROOT / "target/release/harness-vivo"
    db = SALIDA / "estado.sqlite"
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    cfg["port"] = base.ENGINE_PORT
    cfg["log"] = str(SALIDA / "motor.log")
    cfg_path = SALIDA / "motor.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def hv(*args):
        r = subprocess.run([str(binario), "--estado", str(db), *args], capture_output=True, text=True, timeout=120)
        if r.returncode:
            raise RuntimeError(f"hv {args[0]}: {(r.stderr or r.stdout)[:300]}")
        return r.stdout

    with ExitStack() as stack:
        motor = base.open_service(
            stack,
            ["nice", "-n", "10", str(base.ENGINE / ".venv/bin/python"), "serve/server.py",
             "--engine", "strata", "--config", str(cfg_path), "--port", str(base.ENGINE_PORT)],
            SALIDA / "servidor.log", cwd=base.ENGINE, env={**os.environ, "STRATA_INK_PREFILL_GQA": "4"},
        )
        base.wait_ready(motor, base.TEMP_ENGINE, "/v1/models", lambda v: bool(v.get("data")), tries=300)
        model_id = base.api(base.TEMP_ENGINE, "/v1/models")["data"][0]["id"]
        print(f"== PolyStrata listo modelo={model_id}", flush=True)
        motor_json = json.dumps({"tipo": "polystrata", "url": f"{base.TEMP_ENGINE}/v1", "modelo": model_id})
        if not db.exists():
            hv("iniciar", "qwen", "--proyecto", str(COPIA), "--motor", motor_json, "--bash")
        env = {
            **os.environ,
            "HARNESS_VIVO_LAYA_ONNX": str(Path.home() / ".local/state/harness-lite/laya/piloto-memoria-v1/onnx-int8"),
            "HARNESS_VIVO_MEMORIA_ONNX": str(Path.home() / ".cache/harness-vivo/e5-small-761b726"),
            "HARNESS_VIVO_ACTIVAR": "freno_lectura_v2",
        }
        resumen = []
        solo = {x for x in a.solo.split(",") if x}
        for nombre, objetivo in TAREAS:
            if solo and nombre not in solo:
                continue
            if not solo and nombre in {"contrato_v2", "contrato_v3", "laya_aduana_v2", "diagnostico_entorno", "deadlock_cierre_oportuno", "diagnostico_entorno_v2", "contrato_espanol", "bucle_digitos_cierre_oportuno", "cierre_requisitos_preciso", "lote_ediciones_mismo_archivo"}:
                continue
            sesion = json.loads(hv("sesion", "qwen"))["id"]
            tid = json.loads(hv("encolar", sesion, objetivo, "--pasos", "150", "--reintentos", "2", "--horas", str(a.horas)))["id"]
            print(f"== Tarea {nombre}: {tid}", flush=True)
            t0, limite = time.time(), a.horas * 3600
            with open(SALIDA / f"worker-{nombre}.log", "w") as lf:
                while (rest := limite - (time.time() - t0)) > 5:
                    p = subprocess.Popen([str(binario), "--estado", str(db), "worker", "--plazo-segundos", "300"],
                                         env=env, stdout=lf, stderr=lf)
                    try:
                        p.wait(timeout=rest)
                    except subprocess.TimeoutExpired:
                        p.send_signal(signal.SIGTERM)
                        p.wait(timeout=20)
                        break
                    if json.loads(hv("estado", tid)).get("estado") != "en_cola":
                        break
                    time.sleep(1)
            est = json.loads(hv("estado", tid))
            resumen.append({"tarea": nombre, "id": tid, "estado": est.get("estado"), "t_s": round(time.time() - t0, 1)})
            print(json.dumps(resumen[-1], ensure_ascii=False), flush=True)
        (SALIDA / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n")
    print("FIN_QWEN_ARREGLOS", flush=True)


if __name__ == "__main__":
    main()
