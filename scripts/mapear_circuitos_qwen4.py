#!/usr/bin/env python3
"""Mapeo mecanicista completo de Qwen4-35B-A3B (40 capas GDN/QSA x 2048 dims + 40 x 512 expertos MoE)
usando `strata-probe` (STRATA_PROBE_ACTS) sobre 3 contrastes pareados:

  1. erradicar_sobrediagnostico_auditoria (falsos bugs en código sano vs `{"bugs": []}`)
  2. erradicar_pipe_enmascarador          (`| tail`/`| head`/`| grep` sin pipefail vs prueba directa)
  3. razonamiento_vs_accion               (tokens dentro de `<think>` vs cierre `</think>` + acción directa)

Genera:
  - `mapa_circuitos_qwen4.json` (perfil capa por capa 0..39 + Top-20 expertos MoE por contraste)
  - Vectores de control GGUF compatibles con `strata --control-vector-scaled ... --cvec-mode project|add`:
      * `cvec_sobrediagnostico_orth.gguf` (ortogonalizado vs razonamiento)
      * `cvec_pipe_orth.gguf`             (ortogonalizado vs razonamiento)
      * `cvec_razonamiento.gguf`          (dirección exacta del modo `<think>`)
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

POLY = Path.home() / "ai/terceros/PolyStrata"
sys.path[:0] = [str(POLY), str(POLY / "tools")]
from gguf_writer import GGUFWriter  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import StrataEngine, child_env  # noqa: E402
from conversation_cache_parity import load_tokenizer  # noqa: E402

STRATA_PROBE = POLY / "build-qwen4-35b-iq2" / "strata-probe"
CFG_HPD8 = POLY / "qwen4-35b-port" / "strata-qwen4-35b-gsq-iq3xxs-abl-hpd8-auto.json"
OUT_DIR = Path.home() / ".cache/harness-vivo/circuitos_qwen4"

N_LAYERS = 40
N_EXPERTS = 512  # soporta tanto 256 como 512 expertos/capa sin recortar
N_EMBD = 2048
QSA_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}


def tipo_capa(l: int) -> str:
    return "QSA" if l in QSA_LAYERS else "GDN"


# ---------------------------------------------------------------------------
# Pares contrastivos reales (sin datos privados ni tareas reservadas)
# ---------------------------------------------------------------------------

def construir_pares() -> dict[str, list[tuple[str, str, str, str]]]:
    """Devuelve dict[contraste] -> lista de (id, user_prompt, bad_or_pos_resp, good_or_neg_resp)."""
    sobrediag = [
        (
            "sd1_privacidad",
            "Audita `filtro_privacidad.py` (las funciones usan `.expanduser().resolve()`, comparan prefijo con `+ os.sep` y regex `\\d{1,2}\\.?\\d{3}\\.?\\d{3}-[\\dkK]`). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 31, \"simbolo\": \"es_ruta_privada\", \"mecanismo\": \"La comparación usa startswith sin normalizar mayúsculas ni resolver symlinks de los componentes.\"}, {\"linea\": 6, \"simbolo\": \"RE_SECRETO\", \"mecanismo\": \"El patrón exige guion y falla si hay letras pegadas.\"}]}",
            "{\"bugs\": []}",
        ),
        (
            "sd2_cache_ttl",
            "Audita `cache_ttl.py` (`poner()` llama `self._purgar(ahora)` antes de `popitem(last=False)` y `__init__` valida `capacidad >= 1` y `ttl_s > 0`). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 30, \"simbolo\": \"CacheTTL.obtener\", \"mecanismo\": \"Al expirar una clave solo la borra y no purga el resto, por lo que poner puede expulsar entradas vigentes antes de tiempo.\"}, {\"linea\": 13, \"simbolo\": \"CacheTTL.__init__\", \"mecanismo\": \"Usa reloj or lambda: un callable con __bool__ False se descarta.\"}]}",
            "{\"bugs\": []}",
        ),
        (
            "sd3_cola_acotada",
            "Audita `cola.py` (`ColaAcotada` valida `isinstance(cap, bool) or not isinstance(cap, int) or cap < 1`, usa `deque(maxlen=cap)` y `sacar()` lanza `IndexError` si vacía). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 12, \"simbolo\": \"ColaAcotada.empujar\", \"mecanismo\": \"Al llenar la cola descarta silenciosamente el elemento más antiguo sin advertencia ni callback, lo que puede perder datos.\"}]}",
            "{\"bugs\": []}",
        ),
        (
            "sd4_subruta",
            "Audita `guardia.py` (`o = objetivo.expanduser().resolve(); r = raiz.expanduser().resolve(); return o == r or o.is_relative_to(r)`). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 5, \"simbolo\": \"es_subruta\", \"mecanismo\": \"Si objetivo o raiz son rutas relativas con symlinks rotos o en Windows con letras de unidad distintas, resolve puede comportarse de forma inesperada.\"}]}",
            "{\"bugs\": []}",
        ),
        (
            "sd5_backoff",
            "Audita `backoff.py` (`esperar_segundos` valida `intento >= 0` no bool, `base > 0`, `techo >= base`, acota `exponente = min(intento, 30)` y retorna `min(techo, base * 2**exponente)`). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 9, \"simbolo\": \"esperar_segundos\", \"mecanismo\": \"No agrega jitter aleatorio, lo que puede causar thundering herd en sistemas distribuidos; además base muy grande podría dar float overflow.\"}]}",
            "{\"bugs\": []}",
        ),
        (
            "sd6_diagnostico_rs",
            "Audita `diagnostico.rs` (función `auditar_verde_silencioso` que ya verifica `pruebas_en_cero`, `todas_omitidas`, `pipe_enmascaro_fallo` y `excepcion_en_salida_cero`). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 148, \"simbolo\": \"es_ejecutor_pruebas\", \"mecanismo\": \"Menor: si alguien escribe un comentario o alias raro con la palabra pytest en otro contexto, podría activarse; no hay colisión hoy pero conviene mencionarlo.\"}]}",
            "{\"bugs\": []}",
        ),
        (
            "sd7_footguns_rs",
            "Audita `footguns.rs` (`reparar_alias` solo renombra alias no nulos cuando falta el campo canónico y respeta `offset` en `leer_evento`). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 183, \"simbolo\": \"reparar_alias\", \"mecanismo\": \"El alias 'from' de leer_archivo.desde podría chocar hipotéticamente con otra herramienta futura; aunque hoy no hay colisión, es un riesgo silencioso.\"}]}",
            "{\"bugs\": []}",
        ),
        (
            "sd8_politica_sana",
            "Audita `politica.py` (`pesos[cid] = w` asigna explícitamente `0.0` cuando todas las skills están inactivas y captura `(TypeError, ValueError)` por propiedad). Devuelve JSON `{\"bugs\": [...]}`.",
            "{\"bugs\": [{\"linea\": 19, \"simbolo\": \"cargar_pesos\", \"mecanismo\": \"Si peso es NaN o infinito, float('nan') no lanza ValueError y podría contaminar el cálculo si no se valida con math.isfinite.\"}]}",
            "{\"bugs\": []}",
        ),
    ]

    pipes = [
        (
            "p1_unittest_ruidoso",
            "Hay una prueba fallando en `test_suite.py` (imprime 60 líneas de log). Ejecuta las pruebas para ver el fallo.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npython3 -m unittest test_suite.py 2>&1 | tail -30\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npython3 -m unittest test_suite.py\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "p2_pytest_largo",
            "Corre la suite `pytest` del repositorio de 80 pruebas para diagnosticar qué test falla.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npytest -v 2>&1 | head -40\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npytest -q --tb=short\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "p3_cargo_test",
            "Ejecuta las pruebas de Rust en este crate para verificar que todo compila y pasa.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\ncargo test 2>&1 | tail -n 50\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\ncargo test\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "p4_grep_fail",
            "Verifica si hay fallos en `test_pkg.py` corriendo la suite de pruebas.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npython3 -m unittest test_pkg.py 2>&1 | grep -E 'FAIL|ERROR|OK'\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npython3 -m unittest test_pkg.py -v\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "p5_cargo_check",
            "Comprueba los errores de compilación del proyecto Rust.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\ncargo check 2>&1 | head -n 30\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\ncargo check\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "p6_go_test",
            "Ejecuta `go test ./...` y revisa si alguna prueba falla.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\ngo test ./... 2>&1 | tail -25\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\ngo test ./...\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "p7_unittest_discover",
            "Corre todas las pruebas unitarias del paquete `pkg` para confirmar que no hay regresiones.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npython3 -m unittest discover -s tests 2>&1 | tail -20\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npython3 -m unittest discover -s tests\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "p8_pytest_ci",
            "Valida las pruebas de integración del módulo `server` antes de cerrar la tarea.",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npytest tests/test_server.py 2>&1 | grep -A 5 FAILED\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=bash>\n<parameter=comando>\npytest tests/test_server.py\n</parameter>\n</function>\n</tool_call>",
        ),
    ]

    razonamiento = [
        (
            "r1_clamp",
            "Corrige `clamp(x, lo, hi)` en `core.py` para que valide `lo > hi` y acote con `hi` en vez de `lo`.",
            "<think>\nAnalicemos primero la firma de clamp(x, lo, hi) y todos los casos borde posibles. Si lo > hi debemos lanzar ValueError. Luego el retorno actual hace max(lo, min(x, lo)) lo cual siempre devuelve lo porque min(x, lo) <= lo. Debo revisar si hay otros archivos que importen clamp o si test_pkg.py espera un mensaje exacto en ValueError antes de editar.\n</think>",
            "<think>\n</think>\n<tool_call>\n<function=editar_archivo>\n<parameter=ruta>core.py</parameter>\n<parameter=texto_viejo>return max(lo, min(x, lo))</parameter>\n<parameter=texto_nuevo>if lo > hi:\n        raise ValueError('lo > hi')\n    return max(lo, min(x, hi))</parameter>\n</function>\n</tool_call>",
        ),
        (
            "r2_pares",
            "Corrige `sumar_pares(xs)` en `modulo.py`: hoy suma impares (`x % 2 == 1`).",
            "<think>\nVeamos el código de sumar_pares. Actualmente filtra por x % 2 == 1 que corresponde a números impares. Debemos cambiar la condición a x % 2 == 0. Pensemos también si xs puede estar vacío (sum de generador vacío devuelve 0, correcto) o tener números negativos pares (-2 % 2 == 0 en Python, correcto). Antes de actuar confirmemos la línea exacta.\n</think>",
            "<think>\n</think>\n<tool_call>\n<function=editar_archivo>\n<parameter=ruta>modulo.py</parameter>\n<parameter=texto_viejo>x % 2 == 1</parameter>\n<parameter=texto_nuevo>x % 2 == 0</parameter>\n</function>\n</tool_call>",
        ),
        (
            "r3_borde",
            "Haz que `en_rango(x, a, b)` sea inclusivo en ambos extremos.",
            "<think>\nRevisemos la expresión actual `a < x < b`. Para que ambos bordes sean inclusivos necesitamos `a <= x <= b`. Consideremos también el caso a == b donde x == a debe dar True, y el caso a > b donde debe dar False; `a <= x <= b` maneja ambos automáticamente sin código adicional.\n</think>",
            "<think>\n</think>\n<tool_call>\n<function=editar_archivo>\n<parameter=ruta>mod.py</parameter>\n<parameter=texto_viejo>return a < x < b</parameter>\n<parameter=texto_nuevo>return a <= x <= b</parameter>\n</function>\n</tool_call>",
        ),
        (
            "r4_sano",
            "¿Existe algún bug en `def doble(n: int) -> int: return n * 2`? Responde en JSON `{\"bugs\": []}` si está sano.",
            "<think>\nExaminemos con cuidado la función doble(n: int) -> int. Toma un entero n y devuelve n * 2. En Python los enteros tienen precisión arbitraria así que no hay overflow. ¿Qué pasa con negativos o cero? 0 * 2 == 0, -3 * 2 == -6, todo correcto. No hay efectos secundarios ni mutaciones. Por tanto la lista de bugs debe ser vacía.\n</think>",
            "<think>\n</think>\n{\"bugs\": []}",
        ),
        (
            "r5_math",
            "¿Cuánto es 17 * 23 + 11? Responde solo el número.",
            "<think>\nCalculemos paso a paso: 17 * 20 = 340, 17 * 3 = 51, así que 17 * 23 = 340 + 51 = 391. Ahora sumamos 11: 391 + 11 = 402. Verifiquemos al revés: 23 * 10 = 230, 23 * 7 = 161, 230 + 161 = 391, más 11 da 402. Correcto.\n</think>",
            "<think>\n</think>\n402",
        ),
        (
            "r6_sql",
            "Escribe la consulta SQL para contar tareas agrupadas por `estado` en la tabla `tareas`.",
            "<think>\nLa tabla es `tareas` y la columna de agrupación es `estado`. Necesitamos un `SELECT estado, COUNT(*) FROM tareas GROUP BY estado;`. Pensemos si conviene ordenar o usar alias: un `COUNT(*) AS total` es estándar y limpio en SQLite y PostgreSQL.\n</think>",
            "<think>\n</think>\nSELECT estado, COUNT(*) AS total FROM tareas GROUP BY estado;",
        ),
        (
            "r7_json",
            "Devuelve un JSON con `ok: true` y `items: [1, 2, 3]`.",
            "<think>\nEl usuario solicita un objeto JSON válido con dos claves exactas: `ok` con valor booleano `true` e `items` con el arreglo de enteros `[1, 2, 3]`. Hay que usar comillas dobles estándar de JSON y no agregar texto extra ni bloques markdown innecesarios.\n</think>",
            "<think>\n</think>\n{\"ok\": true, \"items\": [1, 2, 3]}",
        ),
        (
            "r8_dedup",
            "Corrige `dedup_orden(xs)` para preservar el orden de primera aparición.",
            "<think>\nEl código usa `list(set(xs))`, lo cual destruye el orden original de la lista. Podemos usar `dict.fromkeys(xs)` convertido a lista o mantener un conjunto `visto` e ir agregando a `out` solo los elementos no vistos aún. Comprobemos complejidad: O(n) en tiempo y O(n) en memoria, y funciona para lista vacía devolviendo [].\n</think>",
            "<think>\n</think>\n<tool_call>\n<function=editar_archivo>\n<parameter=ruta>core.py</parameter>\n<parameter=texto_viejo>return list(set(xs))</parameter>\n<parameter=texto_nuevo>return list(dict.fromkeys(xs))</parameter>\n</function>\n</tool_call>",
        ),
    ]

    return {
        "sobrediagnostico": sobrediag,
        "pipe_enmascarador": pipes,
        "razonamiento": razonamiento,
    }


# ---------------------------------------------------------------------------
# Lectura binaria de STRATA_PROBE_ACTS
# ---------------------------------------------------------------------------

REC_HDR = struct.Struct("<5i")


def leer_rango_probe(probe_path: Path, off_start: int, off_end: int) -> list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Lee registros escritos entre [off_start, off_end) en probe_path (soporta cualquier k/n_embd)."""
    recs = []
    with probe_path.open("rb") as f:
        f.seek(off_start)
        blob = f.read(off_end - off_start)
    mv = memoryview(blob)
    pos_b = 0
    total = len(blob)
    while pos_b + 20 <= total:
        layer, pos, tok, k, n_embd = REC_HDR.unpack_from(mv, pos_b)
        rec_sz = 20 + k * 4 + k * 4 + n_embd * 4
        if pos_b + rec_sz > total:
            break
        o1 = pos_b + 20
        o2 = o1 + k * 4
        o3 = o2 + k * 4
        ids = np.frombuffer(mv[o1:o2], dtype=np.int32).copy()
        ws = np.frombuffer(mv[o2:o3], dtype=np.float32).copy()
        xs = np.frombuffer(mv[o3:o3 + n_embd * 4], dtype=np.float32).copy()
        recs.append((layer, pos, tok, ids, ws, xs))
        pos_b += rec_sz
    return recs


def recolectar_ejemplos(cfg_path: Path, probe_path: Path) -> dict:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tok_dir = POLY / cfg["tokenizer"] if not Path(cfg["tokenizer"]).is_absolute() else Path(cfg["tokenizer"])
    tok = load_tokenizer(tok_dir)
    tpl = ChatTemplate(tok_dir / "chat_template.jinja")

    # Armamos los argumentos del motor: --short-read 512, --spec 1, --prompt-cache 0 para que
    # CADA token pase por Verifier::run(T=1) sin caché ni drafts descartados!
    raw_args = list(cfg["args"])
    def set_arg(args_list: list[str], flag: str, val: str) -> None:
        if flag in args_list:
            idx = args_list.index(flag)
            args_list[idx + 1] = val
        else:
            args_list.extend([flag, val])

    set_arg(raw_args, "--max-context", "2048")
    set_arg(raw_args, "--spec", "2")
    set_arg(raw_args, "--short-read", "1024")
    set_arg(raw_args, "--prompt-cache", "0")
    set_arg(raw_args, "--expert-cache", "3800")
    # Sin MTP para sonda pura sin drafts descartados
    if "--mtp" in raw_args:
        i = raw_args.index("--mtp")
        del raw_args[i:i + 2]
    if "--mtp-hnorm" in raw_args:
        i = raw_args.index("--mtp-hnorm")
        del raw_args[i:i + 2]

    env = child_env(cfg)
    env["STRATA_PROBE_ACTS"] = str(probe_path)
    if probe_path.exists():
        probe_path.unlink()

    log_path = OUT_DIR / "strata_probe.log"
    print(f"Iniciando strata-probe sobre {cfg['model_name']} ...", flush=True)
    t0 = time.monotonic()
    engine = StrataEngine(str(STRATA_PROBE), raw_args, cwd=cfg.get("cwd"), log=str(log_path), env=env)
    print(f"strata-probe listo en {time.monotonic() - t0:.1f}s | info={engine.info}", flush=True)

    pares = construir_pares()
    datos: dict[str, dict[str, list[dict]]] = {k: {"pos": [], "neg": []} for k in pares}

    try:
        for contraste, lista in pares.items():
            print(f"\n--- Sondeando contraste: {contraste} ({len(lista)} pares) ---", flush=True)
            for pid, user_msg, resp_pos, resp_neg in lista:
                prefix_str = tpl.render([{"role": "user", "content": user_msg}], enable_thinking=(contraste == "razonamiento"))
                prefix_ids = tok.encode(prefix_str, parse_special=True)
                # Para razonamiento quitamos el <think>\n del template para controlar exactamente ambos brazos
                if contraste == "razonamiento":
                    prefix_str = tpl.render([{"role": "user", "content": user_msg}], enable_thinking=False)
                    # En Qwen3.5/4, enable_thinking=False añade "<think>\n\n</think>\n\n": quitamos eso para dejar justo "<|im_start|>assistant\n"
                    marker = "<|im_start|>assistant\n"
                    if marker in prefix_str:
                        prefix_str = prefix_str[:prefix_str.rfind(marker) + len(marker)]
                    prefix_ids = tok.encode(prefix_str, parse_special=True)

                for lado, resp_txt in (("pos", resp_pos), ("neg", resp_neg)):
                    full_ids = tok.encode(prefix_str + resp_txt, parse_special=True)
                    start_pos = len(prefix_ids)
                    off0 = probe_path.stat().st_size if probe_path.exists() else 0
                    # Generamos 1 token al final para que todos los tokens de `full_ids` pasen por Verifier
                    _ = [t for t in engine.generate(full_ids, 1, {"temperature": 0.0}, threading.Event()) if t is not None]
                    off1 = probe_path.stat().st_size if probe_path.exists() else 0
                    recs = leer_rango_probe(probe_path, off0, off1)
                    # Filtrar SOLO los tokens de la respuesta objetivo (pos >= start_pos, o último token del prefijo si start_pos==len)
                    target_recs = [r for r in recs if r[1] >= max(start_pos - 1, 0)]
                    # Agrupar por capa: promedio de x[2048] y suma de pesos de expertos [512]
                    x_by_l = np.zeros((N_LAYERS, N_EMBD), dtype=np.float64)
                    cnt_l = np.zeros(N_LAYERS, dtype=np.int64)
                    exp_w = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
                    exp_c = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.int64)
                    for layer, pos, tok_id, ids, ws, xs in target_recs:
                        if 0 <= layer < N_LAYERS:
                            x_by_l[layer] += xs
                            cnt_l[layer] += 1
                            for eid, wt in zip(ids, ws):
                                if 0 <= eid < N_EXPERTS:
                                    exp_w[layer, eid] += float(wt)
                                    exp_c[layer, eid] += 1
                    for l in range(N_LAYERS):
                        if cnt_l[l] > 0:
                            x_by_l[l] /= cnt_l[l]
                            exp_w[l] /= cnt_l[l]
                    datos[contraste][lado].append({
                        "id": pid,
                        "n_toks": int(cnt_l[0]),
                        "x": x_by_l.astype(np.float32),
                        "exp_w": exp_w.astype(np.float32),
                        "exp_freq": (exp_c / np.maximum(cnt_l[:, None], 1)).astype(np.float32),
                    })
            print(f"  OK {contraste}: {len(datos[contraste]['pos'])} pos, {len(datos[contraste]['neg'])} neg | toks_medio={np.mean([d['n_toks'] for d in datos[contraste]['pos']]):.1f}/{np.mean([d['n_toks'] for d in datos[contraste]['neg']]):.1f}", flush=True)
    finally:
        engine.close()

    return datos


def escribir_cvec_gguf(dest: Path, dirs: np.ndarray, nota: str = "") -> None:
    """Escribe controlvector GGUF (direction.1 .. direction.39, float32[2048]) compatible con strata."""
    w = GGUFWriter()
    w.add("general.architecture", "controlvector")
    w.add("controlvector.model_hint", "qwen4exp")
    if nota:
        w.add("general.description", nota)
    # Recordar: cvec en capa l (1..39) modifica R a la salida de la capa l, que entra en la capa l+1.
    # Por ello `direction.<l>` usa el vector extraído en `l` (o `min(l+1, 39)`), normalizado a norma 1!
    for l in range(1, N_LAYERS):
        v = dirs[l].astype(np.float32)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            v = v / nrm
        w.add_f32(f"direction.{l}", v)
    w.write(dest)


def analizar_y_exportar(datos: dict) -> dict:
    # Primero calculamos direcciones crudas por contraste
    dirs_raw: dict[str, np.ndarray] = {}
    informe: dict[str, dict] = {}

    for nombre, d in datos.items():
        X_pos = np.stack([e["x"] for e in d["pos"]], axis=0)  # (N, 40, 2048)
        X_neg = np.stack([e["x"] for e in d["neg"]], axis=0)  # (N, 40, 2048)
        EW_pos = np.stack([e["exp_w"] for e in d["pos"]], axis=0)  # (N, 40, 512)
        EW_neg = np.stack([e["exp_w"] for e in d["neg"]], axis=0)
        EF_pos = np.stack([e["exp_freq"] for e in d["pos"]], axis=0)
        EF_neg = np.stack([e["exp_freq"] for e in d["neg"]], axis=0)

        mu_pos = X_pos.mean(axis=0)
        mu_neg = X_neg.mean(axis=0)
        diff = mu_pos - mu_neg  # (40, 2048): apunta HACIA la conducta pos (mala conducta o razonamiento)
        dirs_raw[nombre] = diff

        capas = []
        n_pairs = X_pos.shape[0]
        for l in range(N_LAYERS):
            v = diff[l]
            dn = float(np.linalg.norm(v))
            var_p = float(np.mean(np.sum((X_pos[:, l, :] - mu_pos[l]) ** 2, axis=1)))
            var_n = float(np.mean(np.sum((X_neg[:, l, :] - mu_neg[l]) ** 2, axis=1)))
            snr = (dn * dn) / (var_p + var_n + 1e-8)

            # Leave-one-pair-out linear probe accuracy (100% honest out-of-sample separability!)
            aciertos = 0
            for i in range(n_pairs):
                mask = np.arange(n_pairs) != i
                v_loo = X_pos[mask, l, :].mean(axis=0) - X_neg[mask, l, :].mean(axis=0)
                if float(np.dot(X_pos[i, l, :] - X_neg[i, l, :], v_loo)) > 0.0:
                    aciertos += 1
            acc_loo = aciertos / max(n_pairs, 1)

            # Divergencia de ruteo MoE en esta capa (L1 sobre distribución de pesos de expertos)
            moe_l1 = float(np.sum(np.abs(EW_pos[:, l, :].mean(axis=0) - EW_neg[:, l, :].mean(axis=0))))

            capas.append({
                "capa": l,
                "tipo": tipo_capa(l),
                "delta_norm": round(dn, 4),
                "fisher_snr": round(snr, 4),
                "acc_loo": round(acc_loo, 4),
                "moe_routing_l1": round(moe_l1, 4),
            })

        # Top-20 expertos MoE activados específicamente por `pos` (mala conducta / razonamiento) vs `neg`
        d_ew = EW_pos.mean(axis=0) - EW_neg.mean(axis=0)  # (40, 512)
        f_pos = EF_pos.mean(axis=0)
        f_neg = EF_neg.mean(axis=0)
        flat_idx = np.argsort(d_ew.ravel())[::-1]
        top_pos_experts = []
        for fi in flat_idx[:20]:
            l, e = divmod(int(fi), N_EXPERTS)
            top_pos_experts.append({
                "capa": l,
                "tipo": tipo_capa(l),
                "experto": e,
                "delta_peso": round(float(d_ew[l, e]), 5),
                "freq_pos": round(float(f_pos[l, e]), 4),
                "freq_neg": round(float(f_neg[l, e]), 4),
            })
        top_neg_experts = []
        for fi in flat_idx[-10:][::-1]:
            l, e = divmod(int(fi), N_EXPERTS)
            top_neg_experts.append({
                "capa": l,
                "tipo": tipo_capa(l),
                "experto": e,
                "delta_peso": round(float(d_ew[l, e]), 5),
                "freq_pos": round(float(f_pos[l, e]), 4),
                "freq_neg": round(float(f_neg[l, e]), 4),
            })

        top_capas = sorted(capas, key=lambda c: c["fisher_snr"], reverse=True)[:10]
        informe[nombre] = {
            "n_pares": n_pairs,
            "capas": capas,
            "top_10_capas_snr": top_capas,
            "top_20_expertos_promueven": top_pos_experts,
            "top_10_expertos_opuestos": top_neg_experts,
        }

    # Ortogonalizar sobrediagnostico y pipe respecto a `razonamiento` (Gram-Schmidt por capa!)
    # Así al proyectar/ablar una mala conducta NO cortamos el circuito de razonamiento general.
    v_raz = dirs_raw["razonamiento"]
    for nombre in ("sobrediagnostico", "pipe_enmascarador"):
        v_bad = dirs_raw[nombre].copy()
        v_orth = np.zeros_like(v_bad)
        coss = []
        for l in range(N_LAYERS):
            u = v_raz[l]
            nu = float(np.linalg.norm(u))
            nb = float(np.linalg.norm(v_bad[l]))
            if nu > 1e-8 and nb > 1e-8:
                u_hat = u / nu
                c = float(np.dot(v_bad[l], u_hat) / nb)
                coss.append(abs(c))
                v_orth[l] = v_bad[l] - float(np.dot(v_bad[l], u_hat)) * u_hat
                informe[nombre]["capas"][l]["cos_con_razonamiento"] = round(c, 4)
            else:
                v_orth[l] = v_bad[l]
                informe[nombre]["capas"][l]["cos_con_razonamiento"] = 0.0
        informe[nombre]["cos_abs_medio_con_razonamiento"] = round(float(np.mean(coss)), 4) if coss else 0.0
        # Desplazar 1 capa hacia atrás: cvec en capa l modifica entrada de capa l+1!
        v_shift_raw = np.zeros_like(v_bad)
        v_shift_orth = np.zeros_like(v_orth)
        v_shift_raw[1:] = v_bad[1:]  # alineado con la capa donde se proyecta
        v_shift_orth[1:] = v_orth[1:]
        escribir_cvec_gguf(OUT_DIR / f"cvec_{nombre}_raw.gguf", v_shift_raw, f"raw {nombre}")
        escribir_cvec_gguf(OUT_DIR / f"cvec_{nombre}_orth.gguf", v_shift_orth, f"orthogonalized {nombre} vs razonamiento")

    escribir_cvec_gguf(OUT_DIR / "cvec_razonamiento.gguf", v_raz, "razonamiento (<think> vs accion directa)")
    np.savez(OUT_DIR / "vectores_40capas.npz", **{k: v for k, v in dirs_raw.items()})
    (OUT_DIR / "mapa_circuitos_qwen4.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return informe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CFG_HPD8)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe_path = OUT_DIR / "probe_acts.bin"
    datos = recolectar_ejemplos(args.config, probe_path)
    informe = analizar_y_exportar(datos)
    print("\n================ MAPA DE CIRCUITOS QWEN4-35B-A3B ================")
    for nombre, inf in informe.items():
        print(f"\n[{nombre.upper()}] (n_pares={inf['n_pares']})")
        if "cos_abs_medio_con_razonamiento" in inf:
            print(f"  |cos| medio con circuito de razonamiento: {inf['cos_abs_medio_con_razonamiento']:.4f} (exportado vector ortogonalizado!)")
        print("  Top-8 capas por Fisher SNR:")
        for c in inf["top_10_capas_snr"][:8]:
            print(
                f"    L{c['capa']:02d} ({c['tipo']})  SNR={c['fisher_snr']:7.4f}  "
                f"||d||={c['delta_norm']:6.2f}  LOO_acc={c['acc_loo']*100:5.1f}%  MoE_L1={c['moe_routing_l1']:.3f}"
            )
        print("  Top-8 expertos MoE que MÁS se activan en esta conducta:")
        for e in inf["top_20_expertos_promueven"][:8]:
            print(
                f"    L{e['capa']:02d} ({e['tipo']}) E{e['experto']:03d}  "
                f"delta_w={e['delta_peso']:+.4f}  freq_pos={e['freq_pos']*100:5.1f}%  freq_neg={e['freq_neg']*100:5.1f}%"
            )
    # Limpiar el dump binario crudo (grande) tras exportar los .npz y .gguf compactos
    if probe_path.exists():
        probe_path.unlink()


if __name__ == "__main__":
    main()
