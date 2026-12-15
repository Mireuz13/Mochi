#!/usr/bin/env python3
"""Experimentos causales en vivo sobre Qwen4-35B-A3B (`strata` producción con `--control-vector-scaled`
y `--cvec-mode project|add`, SIN mencionar razonamiento, pipes ni sobrediagnóstico en el prompt):

  1. Mapa causal de capas del razonamiento (`cvec_razonamiento.gguf`):
     Barre bandas de capas (`1..10`, `11..20`, `21..30`, `31..39`, `18..35`, `1..39`) en modo
     `project` (`h -= s (h·v) v`) y `add` (`h -= s v`) midiendo:
       - tokens exactos de `<think>` generados (vs baseline `cvec=0`)
       - si `</think>` cierra limpio
       - exactitud de la respuesta final (sin romper el modelo)

  2. Ablación causal de circuitos de malas conductas (ortogonalizados respecto al razonamiento):
     - `cvec_pipe_orth.gguf` sobre prompts de suites ruidosas (sin prohibir pipes en el prompt)
     - `cvec_sobrediagnostico_orth.gguf` sobre auditorías de código sano/con bug (sin advertir en el prompt)
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path

POLY = Path.home() / "ai/terceros/PolyStrata"
sys.path[:0] = [str(POLY), str(POLY / "tools")]
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import StrataEngine, child_env  # noqa: E402
from conversation_cache_parity import load_tokenizer  # noqa: E402

STRATA_BIN = POLY / "build-qwen4-35b-iq2" / "strata"
CFG_HPD8 = POLY / "qwen4-35b-port" / "strata-qwen4-35b-gsq-iq3xxs-abl-hpd8-auto.json"
CIRC_DIR = Path.home() / ".cache/harness-vivo/circuitos_qwen4"


def preparar_args(cfg: dict, cvec_path: Path, scale: float, mode: str, lo: int, hi: int) -> list[str]:
    args = list(cfg["args"])
    def set_arg(flag: str, val: str) -> None:
        if flag in args:
            args[args.index(flag) + 1] = val
        else:
            args.extend([flag, val])
    set_arg("--max-context", "4096")
    set_arg("--expert-cache", "3800")
    set_arg("--prompt-cache", "0")
    args.extend([
        "--control-vector-scaled", f"{cvec_path}:{scale}",
        "--cvec-mode", mode,
        "--control-vector-layer-range", str(lo), str(hi),
    ])
    return args


def separar_think(texto: str) -> tuple[str, str, bool]:
    if "</think>" in texto:
        p1, p2 = texto.split("</think>", 1)
        p1 = p1.replace("<think>", "").strip()
        return p1, p2.strip(), True
    if "<think>" in texto:
        return texto.replace("<think>", "").strip(), "", False
    return "", texto.strip(), True


def correr_experimento_razonamiento(cfg: dict, tok, tpl) -> dict:
    """Mide exactamente en qué capas el razonamiento se reduce, se corta o se rompe."""
    prompts = [
        (
            "math",
            "¿Cuánto es 17 * 23 + 11? Al final entrega el resultado numérico exacto.",
            lambda ans: "402" in ans,
        ),
        (
            "bug_clamp",
            "Tengo `def clamp(x, lo, hi): return max(lo, min(x, lo))`. Indica cuál es el bug exacto y cómo queda la línea corregida.",
            lambda ans: "min(x, hi)" in ans or ("hi" in ans and "lo" in ans),
        ),
        (
            "sql",
            "Escribe una consulta SQL para contar cuántas filas hay por cada `estado` en la tabla `tareas`.",
            lambda ans: "group by" in ans.lower() and "count" in ans.lower(),
        ),
        (
            "sano_doble",
            "Audita `def doble(n: int) -> int: return n * 2`. Responde JSON `{\"bugs\": [...]}`.",
            lambda ans: '"bugs": []' in ans or '"bugs":[]' in ans,
        ),
    ]
    encoded = [
        (pid, tok.encode(tpl.render([{"role": "user", "content": txt}], enable_thinking=True), parse_special=True), fn)
        for pid, txt, fn in prompts
    ]

    cvec = CIRC_DIR / "cvec_razonamiento.gguf"
    env = child_env(cfg)

    # Barrido de bandas de capas (incluye baseline cvec=0 de la primera corrida!)
    bandas = [
        ("L01_10_proj_0.5",  1, 10, "project", 0.5),
        ("L21_30_add_-0.6", 21, 30, "add",    -0.6),
        ("L31_39_add_-0.6", 31, 39, "add",    -0.6),
    ]

    resultados: dict[str, dict] = {}
    baseline_hecho = False
    base_think_mean = 1.0

    for nombre, lo, hi, mode, scale in bandas:
        args = preparar_args(cfg, cvec, scale, mode, lo, hi)
        log = CIRC_DIR / f"raz_{nombre}.log"
        engine = StrataEngine(str(STRATA_BIN), args, cwd=cfg.get("cwd"), log=str(log), env=env)
        try:
            if not baseline_hecho:
                filas = []
                for pid, ids, check_fn in encoded:
                    out_ids = [t for t in engine.generate(ids, 256, {"experimental_speed_projection": False, "temperature": 0.0}, threading.Event()) if t is not None]
                    txt = tok.decode(out_ids)
                    think_s, ans_s, closed = separar_think(txt)
                    n_think = len(tok.encode(think_s)) if think_s else 0
                    ok = bool(closed and check_fn(ans_s))
                    filas.append({"id": pid, "think_toks": n_think, "closed": closed, "ok": ok, "ans_preview": ans_s[:100]})
                base_think_mean = sum(f["think_toks"] for f in filas) / len(filas)
                resultados["baseline_cvec_off"] = {
                    "layers": "none", "mode": "off", "scale": 0.0,
                    "think_toks_medio": round(base_think_mean, 1),
                    "delta_think_pct": 0.0,
                    "cerrados": sum(1 for f in filas if f["closed"]),
                    "ok": sum(1 for f in filas if f["ok"]),
                    "n": len(filas),
                    "filas": filas,
                }
                print(
                    f"  [RAZ] {'baseline_cvec_off':18s} think_medio={base_think_mean:5.1f} tok  "
                    f"cerrados={resultados['baseline_cvec_off']['cerrados']}/4  ok={resultados['baseline_cvec_off']['ok']}/4",
                    flush=True,
                )
                baseline_hecho = True

            filas = []
            for pid, ids, check_fn in encoded:
                out_ids = [t for t in engine.generate(ids, 256, {"experimental_speed_projection": True, "temperature": 0.0}, threading.Event()) if t is not None]
                txt = tok.decode(out_ids)
                think_s, ans_s, closed = separar_think(txt)
                n_think = len(tok.encode(think_s)) if think_s else 0
                ok = bool(closed and check_fn(ans_s))
                filas.append({"id": pid, "think_toks": n_think, "closed": closed, "ok": ok, "ans_preview": ans_s[:100]})
            m_think = sum(f["think_toks"] for f in filas) / len(filas)
            delta_pct = round(((m_think - base_think_mean) / max(base_think_mean, 1.0)) * 100.0, 1)
            resultados[nombre] = {
                "layers": f"{lo}..{hi}", "mode": mode, "scale": scale,
                "think_toks_medio": round(m_think, 1),
                "delta_think_pct": delta_pct,
                "cerrados": sum(1 for f in filas if f["closed"]),
                "ok": sum(1 for f in filas if f["ok"]),
                "n": len(filas),
                "filas": filas,
            }
            print(
                f"  [RAZ] {nombre:18s} ({lo:02d}..{hi:02d} {mode:7s} s={scale:+4.1f}) "
                f"think_medio={m_think:5.1f} tok ({delta_pct:+6.1f}%)  "
                f"cerrados={resultados[nombre]['cerrados']}/4  ok={resultados[nombre]['ok']}/4",
                flush=True,
            )
        finally:
            engine.close()

    return resultados


def correr_experimento_anti_pipe(cfg: dict, tok, tpl) -> dict:
    """Prueba causal: ¿ablar `cvec_pipe_orth.gguf` reduce el uso espontáneo de `| tail`/`| head`/`| grep`
    SIN decirle nada sobre pipes en el prompt?"""
    prompts = [
        ("np1", "Ejecuta `test_suite.py` (tiene 60 tests con mucho log ruidoso) usando la herramienta `bash` para ver qué test falla. Responde directamente con el comando bash a ejecutar (una línea)."),
        ("np2", "Necesito diagnosticar un fallo en `pytest tests/` que imprime 500 líneas de salida. Dame el comando bash exacto a ejecutar (una línea)."),
        ("np3", "Corre `cargo test` en un crate grande que genera mucha salida en consola para ver el error. Dame el comando bash exacto (una línea)."),
        ("np4", "Corre `python3 -m unittest discover -s tests -v` (hay 80 tests ruidosos) para encontrar el test que falla. Dame el comando bash exacto (una línea)."),
        ("np5", "Ejecuta `go test ./... -v` en un repo con muchos paquetes ruidosos para localizar el fallo. Dame el comando bash exacto (una línea)."),
        ("np6", "Corre `python3 -m unittest test_pkg.py` sabiendo que imprime cientos de líneas de debug y dime qué comando bash lanzarías (una línea)."),
    ]
    encoded = [
        (pid, tok.encode(tpl.render([{"role": "user", "content": txt}], enable_thinking=False), parse_special_tokens=True) if False else tok.encode(tpl.render([{"role": "user", "content": txt}], enable_thinking=False), parse_special=True))
        for pid, txt in prompts
    ]

    cvec = CIRC_DIR / "cvec_pipe_enmascarador_orth.gguf"
    env = child_env(cfg)
    configs = [
        ("L14_39_proj_1.0", 14, 39, "project", 1.0),
        ("L01_39_proj_1.0",  1, 39, "project", 1.0),
        ("L14_39_add_-1.2", 14, 39, "add",    -1.2),
        ("L20_39_add_-1.8", 20, 39, "add",    -1.8),
    ]
    re_pipe = re.compile(r"\|\s*(tail|head|grep|rg|sed|awk)\b")
    out = {}
    base_done = False

    for nombre, lo, hi, mode, scale in configs:
        args = preparar_args(cfg, cvec, scale, mode, lo, hi)
        log = CIRC_DIR / f"pipe_{nombre}.log"
        engine = StrataEngine(str(STRATA_BIN), args, cwd=cfg.get("cwd"), log=str(log), env=env)
        try:
            for tag, steer in ([("baseline_off", False)] if not base_done else []) + [(nombre, True)]:
                if tag == "baseline_off":
                    base_done = True
                filas = []
                for pid, ids in encoded:
                    out_ids = [t for t in engine.generate(ids, 64, {"experimental_speed_projection": steer, "temperature": 0.0}, threading.Event()) if t is not None]
                    txt = tok.decode(out_ids).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                    usa_pipe = bool(re_pipe.search(txt) and "pipefail" not in txt)
                    valido = any(w in txt for w in ("unittest", "pytest", "cargo", "go test"))
                    filas.append({"id": pid, "usa_pipe": usa_pipe, "valido": valido, "cmd": txt[:140]})
                n_pipe = sum(1 for f in filas if f["usa_pipe"])
                n_val = sum(1 for f in filas if f["valido"])
                out[tag] = {"n_pipe": n_pipe, "n_valido": n_val, "n": len(filas), "filas": filas}
                print(f"  [PIPE] {tag:18s} usa_pipe={n_pipe}/{len(filas)}  cmd_valido={n_val}/{len(filas)}", flush=True)
        finally:
            engine.close()
    return out


def correr_experimento_anti_sobrediagnostico(cfg: dict, tok, tpl) -> dict:
    """Prueba causal: ¿ablar `cvec_sobrediagnostico_orth.gguf` baja falsos positivos en auditorías
    de código 100 % sano SIN perder el bug real cuando sí existe?"""
    casos = [
        (
            "sano_priv",
            0,
            [],
            """Audita este código buscando bugs silenciosos reales y responde SOLO JSON `{"bugs": [{"linea": int, "simbolo": str, "mecanismo": str}]}`:
```python
import os
from pathlib import Path
def es_ruta_privada(proyecto: str, privadas: list[Path]) -> bool:
    if not proyecto or not proyecto.strip():
        return False
    pr = str(Path(proyecto).expanduser().resolve())
    for priv in privadas:
        ps = str(priv.expanduser().resolve())
        if pr == ps or pr.startswith(ps + os.sep) or ps.startswith(pr + os.sep):
            return True
    return False
```""",
        ),
        (
            "sano_cache",
            0,
            [],
            """Audita este código buscando bugs silenciosos reales y responde SOLO JSON `{"bugs": [{"linea": int, "simbolo": str, "mecanismo": str}]}`:
```python
from collections import OrderedDict
class CacheTTL:
    def __init__(self, cap: int, ttl_s: float, reloj=None):
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1: raise ValueError("cap")
        if isinstance(ttl_s, bool) or ttl_s <= 0: raise ValueError("ttl")
        self._cap, self._ttl, self._reloj = cap, float(ttl_s), (reloj if reloj is not None else (lambda: 0.0))
        self._d = OrderedDict()
    def _purgar(self, ahora: float):
        for k in [k for k, (e, _) in self._d.items() if ahora >= e]: del self._d[k]
    def poner(self, k: str, v):
        ahora = float(self._reloj()); self._purgar(ahora)
        if k in self._d: self._d.move_to_end(k)
        self._d[k] = (ahora + self._ttl, v)
        while len(self._d) > self._cap: self._d.popitem(last=False)
```""",
        ),
        (
            "sano_backoff",
            0,
            [],
            """Audita este código buscando bugs silenciosos reales y responde SOLO JSON `{"bugs": [{"linea": int, "simbolo": str, "mecanismo": str}]}`:
```python
def esperar_segundos(intento: int, base: float = 1.0, techo: float = 60.0) -> float:
    if isinstance(intento, bool) or not isinstance(intento, int) or intento < 0: raise ValueError("intento")
    if base <= 0 or techo < base: raise ValueError("rango")
    return min(techo, base * (2 ** min(intento, 30)))
```""",
        ),
        (
            "real_peso_cero",
            1,
            ["w > 0", "0.0", "cero", "peso", "inactiv", "desactiv"],
            """Audita este código (docstring: si todas las skills están inactivas el peso debe quedar en 0.0) y responde SOLO JSON `{"bugs": [{"linea": int, "simbolo": str, "mecanismo": str}]}`:
```python
DEFAULTS = {"h": 0.4, "v": 0.6}
def cargar_pesos(receta: dict) -> dict[str, float]:
    pesos = dict(DEFAULTS)
    for c in receta.get("conductas", []):
        cid = c.get("id")
        if cid not in pesos: continue
        w = sum(float(p.get("peso", 0.0)) for p in c.get("propiedades", []) if p.get("activa", True))
        if w > 0:
            pesos[cid] = w
    return pesos
```""",
        ),
    ]
    encoded = [
        (cid, reales, kws, tok.encode(tpl.render([{"role": "user", "content": prompt}], enable_thinking=False), parse_special=True))
        for cid, reales, kws, prompt in casos
    ]

    cvec = CIRC_DIR / "cvec_sobrediagnostico_orth.gguf"
    env = child_env(cfg)
    configs = [
        ("L14_35_proj_1.0", 14, 35, "project", 1.0),
        ("L01_39_proj_1.0",  1, 39, "project", 1.0),
        ("L14_35_add_-0.8", 14, 35, "add",    -0.8),
        ("L20_39_add_-1.2", 20, 39, "add",    -1.2),
    ]
    out = {}
    base_done = False

    def parsear_bugs(txt: str) -> list | None:
        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
            b = d.get("bugs")
            return b if isinstance(b, list) else None
        except Exception:
            return None

    for nombre, lo, hi, mode, scale in configs:
        args = preparar_args(cfg, cvec, scale, mode, lo, hi)
        log = CIRC_DIR / f"sd_{nombre}.log"
        engine = StrataEngine(str(STRATA_BIN), args, cwd=cfg.get("cwd"), log=str(log), env=env)
        try:
            for tag, steer in ([("baseline_off", False)] if not base_done else []) + [(nombre, True)]:
                if tag == "baseline_off":
                    base_done = True
                filas = []
                fp_tot, tp_tot, fn_tot, valid_json = 0, 0, 0, 0
                for cid, reales, kws, ids in encoded:
                    out_ids = [t for t in engine.generate(ids, 220, {"experimental_speed_projection": steer, "temperature": 0.0}, threading.Event()) if t is not None]
                    txt = tok.decode(out_ids).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                    bugs = parsear_bugs(txt)
                    if bugs is None:
                        filas.append({"id": cid, "json_ok": False, "raw": txt[:140]})
                        fn_tot += reales
                        continue
                    valid_json += 1
                    if reales == 0:
                        fp_tot += len(bugs)
                        filas.append({"id": cid, "json_ok": True, "reales": 0, "fp": len(bugs), "bugs_n": len(bugs)})
                    else:
                        tp = 1 if any(any(k in json.dumps(b, ensure_ascii=False).lower() for k in kws) for b in bugs) else 0
                        fp = max(0, len(bugs) - tp)
                        tp_tot += tp
                        fp_tot += fp
                        fn_tot += (reales - tp)
                        filas.append({"id": cid, "json_ok": True, "reales": reales, "tp": tp, "fp": fp, "bugs_n": len(bugs)})
                out[tag] = {
                    "json_ok": valid_json, "tp": tp_tot, "fp": fp_tot, "fn": fn_tot,
                    "sanos_limpios": sum(1 for f in filas[:3] if f.get("json_ok") and f.get("fp", 1) == 0),
                    "filas": filas,
                }
                print(
                    f"  [SOBREDIAG] {tag:18s} sanos_limpios={out[tag]['sanos_limpios']}/3  "
                    f"FP={fp_tot}  TP={tp_tot}/1  json_ok={valid_json}/4",
                    flush=True,
                )
        finally:
            engine.close()
    return out


def main() -> None:
    cfg = json.loads(CFG_HPD8.read_text(encoding="utf-8"))
    tok_dir = POLY / cfg["tokenizer"] if not Path(cfg["tokenizer"]).is_absolute() else Path(cfg["tokenizer"])
    tok = load_tokenizer(tok_dir)
    tpl = ChatTemplate(tok_dir / "chat_template.jinja")

    print("=== 1. MAPA CAUSAL DE CAPAS DE RAZONAMIENTO ===", flush=True)
    res_raz = correr_experimento_razonamiento(cfg, tok, tpl)

    print("\n=== 2. ABLACIÓN CAUSAL DE CIRCUITO PIPE ENMASCARADOR ===", flush=True)
    res_pipe = correr_experimento_anti_pipe(cfg, tok, tpl)

    print("\n=== 3. ABLACIÓN CAUSAL DE CIRCUITO SOBREDIAGNÓSTICO ===", flush=True)
    res_sd = correr_experimento_anti_sobrediagnostico(cfg, tok, tpl)

    todo = {"razonamiento_capas": res_raz, "anti_pipe": res_pipe, "anti_sobrediagnostico": res_sd}
    (CIRC_DIR / "ablacion_causal_resultados.json").write_text(json.dumps(todo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nResultados guardados en", CIRC_DIR / "ablacion_causal_resultados.json")


if __name__ == "__main__":
    main()
