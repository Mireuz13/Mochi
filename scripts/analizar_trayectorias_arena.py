#!/usr/bin/env python3
"""Analizador forense de trayectorias y resultados consolidados de la Arena de Harnesses.

Lee todos los directorios de `resultados/comparativa-harnesses/` (`resumen.json` y trazas
`proxy-*.jsonl`) para:
1. Consolidar la tabla completa por ola/modelo bajo la regla Harness Arena
   (corrección primero, eficiencia solo en empate).
2. Extraer métricas forenses de trayectoria por harness:
   - paralelismo de llamadas de herramienta (`tools/turno` promedio y máximo),
   - crecimiento de prompt (`prompt_paso_1`, `tok_in` total, `dur_s/turno`),
   - frecuencia de herramientas invocadas,
   - checks fallidos más repetidos y causas de fallo (cierre prematuro, timeout, etc.).

Uso:
  python3 scripts/analizar_trayectorias_arena.py
  python3 scripts/analizar_trayectorias_arena.py --etiqueta arena-v7-5-ola1-core
  python3 scripts/analizar_trayectorias_arena.py --json-out /tmp/arena_forense.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

RES_ROOT = Path.home() / "ai/flint-ft/mejora-codigo-modelos/inkling-brevedad/resultados/comparativa-harnesses"


def _parse_score(s: str | None) -> tuple[int, int]:
    if not s or "/" not in str(s):
        return 0, 0
    a, b = str(s).split("/", 1)
    try:
        return int(a), int(b)
    except ValueError:
        return 0, 0


def analizar_proxy_trace(trace_path: Path) -> dict[str, Any]:
    if not trace_path.exists():
        return {}
    turnos_llm = 0
    durs: list[float] = []
    tools_por_turno: list[int] = []
    tool_counts: Counter[str] = Counter()
    finishes: Counter[str] = Counter()
    tok_ins: list[int] = []
    tok_outs: list[int] = []
    for linea in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(linea)
        except ValueError:
            continue
        if not ev.get("llm"):
            continue
        turnos_llm += 1
        if ev.get("dur_s") is not None:
            durs.append(float(ev["dur_s"]))
        if ev.get("tok_in"):
            tok_ins.append(int(ev["tok_in"]))
        if ev.get("tok_out"):
            tok_outs.append(int(ev["tok_out"]))
        ts = ev.get("tools") or []
        tools_por_turno.append(len(ts))
        for name in ts:
            tool_counts[str(name)] += 1
        if ev.get("finish"):
            finishes[str(ev["finish"])] += 1
    if turnos_llm == 0:
        return {}
    turnos_con_tools = [n for n in tools_por_turno if n > 0]
    return {
        "turnos_llm": turnos_llm,
        "dur_prom_s": round(sum(durs) / len(durs), 2) if durs else 0.0,
        "dur_max_s": round(max(durs), 2) if durs else 0.0,
        "tools_total": sum(tools_por_turno),
        "tools_por_turno_con_tool": round(sum(turnos_con_tools) / len(turnos_con_tools), 2) if turnos_con_tools else 0.0,
        "max_tools_en_un_turno": max(tools_por_turno) if tools_por_turno else 0,
        "turnos_paralelos": sum(1 for n in tools_por_turno if n >= 2),
        "p1_real": tok_ins[0] if tok_ins else 0,
        "p_max": max(tok_ins) if tok_ins else 0,
        "top_tools": tool_counts.most_common(6),
        "finishes": dict(finishes),
    }


def analizar_directorio(d: Path) -> dict[str, Any]:
    res_p = d / "resumen.json"
    if not res_p.exists():
        return {}
    rows = json.loads(res_p.read_text(encoding="utf-8"))
    por_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        por_h[r["harness"]].append(r)

    resumen_h: list[dict[str, Any]] = []
    for h, filas in por_h.items():
        ok = sum(_parse_score(f.get("puntaje"))[0] for f in filas)
        tot = sum(_parse_score(f.get("puntaje"))[1] for f in filas)
        perf = sum(1 for f in filas if _parse_score(f.get("puntaje"))[0] == _parse_score(f.get("puntaje"))[1] > 0)
        tos = sum(1 for f in filas if f.get("estado") == "timeout")
        t_tot = round(sum(float(f.get("t_s") or 0) for f in filas), 1)
        tok_out = sum(int(f.get("tok_salida") or 0) for f in filas)
        tok_in = sum(int(f.get("tok_entrada") or 0) for f in filas)
        p1s = [int(f.get("prompt_paso_1") or 0) for f in filas if int(f.get("prompt_paso_1") or 0) > 0]
        p1_avg = round(sum(p1s) / len(p1s)) if p1s else 0

        # Traza forense por tarea
        checks_fallidos: Counter[str] = Counter()
        tools_global: Counter[str] = Counter()
        turnos_paralelos = 0
        max_tools_turno = 0
        total_tools = 0
        turnos_llm_tot = 0
        trazas_leidas = 0
        for f in filas:
            for ck, paso in (f.get("checks") or {}).items():
                if not paso:
                    checks_fallidos[f"{f['tarea']}:{ck}"] += 1
            safe_h = h.replace("+", "_")
            tp = d / f"proxy-{f['tarea']}_{safe_h}_{d.name}.jsonl"
            tr = analizar_proxy_trace(tp)
            if tr:
                trazas_leidas += 1
                turnos_paralelos += tr["turnos_paralelos"]
                max_tools_turno = max(max_tools_turno, tr["max_tools_en_un_turno"])
                total_tools += tr["tools_total"]
                turnos_llm_tot += tr["turnos_llm"]
                for name, cnt in tr["top_tools"]:
                    tools_global[name] += cnt

        resumen_h.append({
            "harness": h,
            "tareas": len(filas),
            "checks_ok": ok,
            "checks_total": tot,
            "pct": round(100.0 * ok / tot, 1) if tot else 0.0,
            "perfectas": perf,
            "timeouts": tos,
            "t_total_s": t_tot,
            "tok_salida": tok_out,
            "tok_entrada": tok_in,
            "prompt_paso_1_prom": p1_avg,
            "trazas_proxy": trazas_leidas,
            "turnos_llm": turnos_llm_tot,
            "tools_total": total_tools,
            "turnos_paralelos": turnos_paralelos,
            "max_tools_turno": max_tools_turno,
            "top_tools": tools_global.most_common(5),
            "checks_fallidos": list(checks_fallidos.keys()),
        })

    resumen_h.sort(key=lambda r: (-r["checks_ok"], -r["perfectas"], r["timeouts"], r["t_total_s"], r["tok_salida"]))
    return {"etiqueta": d.name, "n_corridas": len(rows), "harnesses": resumen_h}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", default="", help="Filtra por prefijo o nombre exacto de carpeta")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    dirs = sorted(p for p in RES_ROOT.iterdir() if p.is_dir() and (p / "resumen.json").exists())
    if args.etiqueta:
        dirs = [d for d in dirs if args.etiqueta in d.name]

    reportes = []
    for d in dirs:
        rep = analizar_directorio(d)
        if not rep:
            continue
        reportes.append(rep)
        print(f"\n=== {rep['etiqueta']} ({rep['n_corridas']} corridas) ===")
        for i, h in enumerate(rep["harnesses"], 1):
            par_str = f"par={h['turnos_paralelos']}(max {h['max_tools_turno']})" if h["trazas_proxy"] else "sin-traza-tools"
            print(
                f"  #{i:<2d} {h['harness']:20s} | {h['checks_ok']:2d}/{h['checks_total']:<2d} ({h['pct']:5.1f}%) "
                f"| perf={h['perfectas']}/{h['tareas']} | to={h['timeouts']} | {h['t_total_s']:7.1f}s "
                f"| p1={h['prompt_paso_1_prom']:6d} | out={h['tok_salida']:7d} | {par_str}"
            )
            if h["checks_fallidos"]:
                print(f"       fallos: {', '.join(h['checks_fallidos'][:6])}" + (" ..." if len(h["checks_fallidos"]) > 6 else ""))

    if args.json_out:
        args.json_out.write_text(json.dumps(reportes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nJSON forense escrito en: {args.json_out}")


if __name__ == "__main__":
    main()
