#!/usr/bin/env python3
"""Puerta de autopsia del Nivel 3 (meta-harness, 2026-12-06).

Resume cada corrida (estado-<etiqueta>.sqlite + su línea del log de evaluar_vivo) en una ficha causal compacta, para no
leer trazas crudas: dónde murió, qué comprobaciones fallaron, cuántas lecturas / ediciones / comprobaciones / cortes /
repeticiones / frenos / contratos hubo, si el proyecto compilaba al final y una CUBETA PROBABLE (heurística):

  atasco_pasos     no terminó (agotada, plazo o worker caído) y al final no compilaba o se repetía / solo leía
  no_compila       terminó pero dejó el proyecto sin compilar o con cargo test en rojo
  requisitos_o_logica  compila y sus pruebas pasan, pero el juez marca comprobaciones en rojo (separar a mano: requisito
                   olvidado de la SPEC vs. bug de lógica no cubierto por sus pruebas)
  ok               puntaje completo
"techo del modelo" no se puede decidir automáticamente: queda para revisión manual con la ficha.

Aislamiento de holdouts: las tareas reservadas (RESERVADA = True en tareas_diversas) y TinyQuery NO se analizan.

Uso:  python3 autopsia.py --resultados DIR --logs DIR [--patron 'fl2-*'] [--json salida.json]
"""
from __future__ import annotations

import re as _re_tipo
import argparse
import fnmatch
import glob
import importlib.util
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

LECTURA = {"leer_archivo", "listar", "buscar", "leer_evento", "leer_skill"}
EDICION = {"escribir_archivo", "editar_archivo"}
COMPROBACION = re.compile(r"\bcargo\s+(build|test|check|run)\b")
ROJO = re.compile(r"error(\[E\d+\])?:|could not compile|test result: FAILED|panicked at|exit status: [1-9]")
LINEA_EVAL = re.compile(r'"etiqueta": "([^"]+)"')


def tipo_tarea(etiqueta: str) -> str:
    """Tipo de tarea de una etiqueta `<tarea>_<modelo>-<corrida>`: todo lo anterior al modelo (las tareas pueden llevar
    '_' en el nombre, p. ej. cusum_atasco; cortar en el primer '_' dejaba pasar reservadas)."""
    return _re_tipo.split(r"_(?:qwen|gemma|minicpm|inkling|base|caveling)", etiqueta, maxsplit=1)[0].lower()


def reservadas(dir_tareas: Path | None) -> set[str]:
    out = {"tinyquery"}
    if dir_tareas and dir_tareas.is_dir():
        for o in dir_tareas.glob("*/oraculo.py"):
            spec = importlib.util.spec_from_file_location("o", o)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            if getattr(m, "RESERVADA", False):
                out.add(o.parent.name)
    return out


def resultados_eval(dir_logs: Path) -> dict[str, dict]:
    """etiqueta → línea JSON del juez (las líneas viejas cortadas a 600 caracteres quedan con solo el puntaje)."""
    out: dict[str, dict] = {}
    for f in glob.glob(str(dir_logs / "eval-*.log")):
        for l in open(f, errors="replace"):
            if not l.startswith('{"etiqueta"'):
                continue
            try:
                d = json.loads(l)
            except ValueError:
                m = LINEA_EVAL.search(l)
                p = re.search(r'"puntaje": "(\d+)/(\d+)"', l)
                if not m:
                    continue
                d = {"etiqueta": m.group(1), "puntaje": f"{p.group(1)}/{p.group(2)}" if p else None, "checks": None}
            out[d["etiqueta"]] = d
    return out


def ficha(db_path: Path, juez: dict | None) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cols = [r[1] for r in db.execute("pragma table_info(tareas)")]
    t = dict(zip(cols, db.execute("select * from tareas limit 1").fetchone()))
    ev = []
    for tipo, cont in db.execute("select tipo, contenido from eventos order by id"):
        try:
            v = json.loads(cont) if cont.startswith("{") else {}
        except ValueError:
            v = {"_json_roto": True}
        ev.append((tipo, v))
    herr = Counter()
    lect = edic = comp = comp_fallan = 0
    motivos = Counter()
    ultima_comp_ok = None
    contratos_con_fallas = 0
    json_roto = 0
    seq = []
    for tipo, v in ev:
        if v.get("_json_roto"):
            json_roto += 1
        if tipo in ("herramienta", "fallo_herramienta"):
            n = v.get("nombre", "?")
            a = v.get("argumentos") if isinstance(v.get("argumentos"), dict) else {}
            herr[n] += 1
            if tipo == "fallo_herramienta":
                motivos[v.get("motivo") or "error"] += 1
            cmd = a.get("comando", "") if n == "bash" else ""
            if n in LECTURA:
                lect += 1
                seq.append("L")
            elif n in EDICION:
                edic += 1
                seq.append("E")
            elif cmd and COMPROBACION.search(cmd):
                comp += 1
                # un cargo que falla suele quedar como "herramienta" con el error en la salida: se mira la salida
                ok = tipo == "herramienta" and not ROJO.search(str(v.get("salida", "")))
                comp_fallan += not ok
                ultima_comp_ok = ok
                seq.append("C" if ok else "c")
            else:
                seq.append(".")
        elif tipo == "contrato_intermedio" and v.get("fallas"):
            contratos_con_fallas += 1
    pasos = len(seq)
    ultimos = seq[-30:]
    checks = (juez or {}).get("checks")
    fallan = [k for k, x in (checks or {}).items() if not x] if checks else None
    compila_final = None if checks is None else bool(checks.get("cargo_build_release_ok", True))
    tests_final = None if checks is None else bool(next((x for k, x in checks.items() if k.startswith("cargo_test")), True))
    puntaje = (juez or {}).get("puntaje")
    completo = bool(puntaje) and puntaje.split("/")[0] == puntaje.split("/")[1]
    termino = t.get("estado") == "completa"
    repeticiones = motivos.get("repeticion_consecutiva", 0)
    frac_lect_30 = round(ultimos.count("L") / max(1, len(ultimos)), 2)
    if completo:
        cubeta = "ok"
    elif not termino and (compila_final is False or repeticiones >= 5 or frac_lect_30 > 0.5
                          or t.get("estado") == "activa" or any(x[0] == "agotada" for x in ev)):
        cubeta = "atasco_pasos"
    elif compila_final is False or tests_final is False:
        cubeta = "no_compila"
    elif fallan:
        cubeta = "requisitos_o_logica"
    else:
        cubeta = "sin_datos_del_juez"
    return {
        "corrida": db_path.stem.removeprefix("estado-"),
        "estado": t.get("estado"), "paso": t.get("paso"), "max_pasos": t.get("max_pasos"),
        "puntaje": puntaje, "t_s": (juez or {}).get("t_s"), "llamadas": (juez or {}).get("llamadas"),
        "cubeta": cubeta, "fallan": fallan,
        "compila_final": compila_final, "tests_final": tests_final, "ultima_comprobacion_ok": ultima_comp_ok,
        "lecturas": lect, "ediciones": edic, "comprobaciones": comp, "comprobaciones_rojas": comp_fallan,
        "frac_lecturas_ult30": frac_lect_30, "fallos_por_motivo": dict(motivos),
        "contratos_con_fallas": contratos_con_fallas,
        "rollback": sum(1 for x in ev if x[0] == "rollback"), "agotada": any(x[0] == "agotada" for x in ev),
        "eventos_json_roto": json_roto, "ultimos_30": "".join(ultimos),
        "herramientas_top": herr.most_common(5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", type=Path, required=True)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--tareas-diversas", type=Path, default=None)
    ap.add_argument("--patron", default="*", help="filtro sobre la etiqueta (glob), p. ej. 'fl2-*' o 'ledger_*'")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    prohibidas = reservadas(a.tareas_diversas)
    jueces = resultados_eval(a.logs)
    fichas, saltadas = [], 0
    for f in sorted(a.resultados.glob("estado-*.sqlite")):
        etiqueta = f.stem.removeprefix("estado-")
        if not fnmatch.fnmatch(etiqueta, a.patron):
            continue
        tarea = tipo_tarea(etiqueta)
        if tarea in prohibidas:
            saltadas += 1
            continue
        fichas.append(ficha(f, jueces.get(etiqueta)))
    print(f"{'corrida':42s} {'estado':9s} {'paso':>4s} {'puntaje':7s} {'cubeta':20s} {'L/E/C(rojas)':14s} motivos")
    for x in fichas:
        lec = f"{x['lecturas']}/{x['ediciones']}/{x['comprobaciones']}({x['comprobaciones_rojas']})"
        print(f"{x['corrida'][:42]:42s} {str(x['estado']):9s} {str(x['paso']):>4s} {str(x['puntaje']):7s} "
              f"{x['cubeta']:20s} {lec:14s} {x['fallos_por_motivo']}")
    print(f"\n{len(fichas)} corridas; {saltadas} saltadas por ser tareas reservadas (holdout) o TinyQuery.")
    print("Cubetas:", dict(Counter(x["cubeta"] for x in fichas)))
    if a.json:
        a.json.write_text(json.dumps(fichas, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
