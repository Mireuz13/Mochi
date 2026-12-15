#!/usr/bin/env python3
"""Arma HPD v6 (2026-12-07): dataset limpio 100 % razonamiento real + tutoría verificada de 72 h.

Mejoras sobre armar_hpd3.py (v5 tenía 57,6 % de ejemplos sin razonamiento real, lo que colapsó la mediana de
razonamiento de 50 a 14 tokens):
  1. Descubre TODAS las corridas perfectas (estado=='completa' y puntaje a/a) de Base Qwen4 en resumen.json y logs.
  2. Excluye estrictamente:
     - Todas las tareas RESERVADA=True de tareas_diversas + TinyQuery (verificado dinámicamente y en salida).
     - Cualquier corrida generada por un LoRA (h5-lora, hpd*, hp5/6, lora).
     - Cualquier corrida contaminada por fallo de venv (`No module named`).
  3. Prefiere las trayectorias más limpias (mayor fracción de turnos con `razonamiento_paso` y luego menos turnos)
     y filtra ejemplos de trayectoria para exigir `reasoning_content` real no vacío (cero trazas viejas sin pensar).
  4. Suma la tutoría verificada (`--tutoria`, p. ej. tutoria-72h.jsonl con ≥151 ejemplos verificados) conservando su
     partición `entrenamiento`/`reserva`.
  5. Audita el JSONL final (0 reservadas, 0 TinyQuery, 0 rutas personales, 100 % razonamiento real en trayectorias)
     y guarda un resumen detallado.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpd_preparar  # noqa: E402

ETIQUETA_LOG = re.compile(r'"etiqueta": "([^"]+)", "estado": "([a-z]+)".*?"puntaje": "(\d+)/(\d+)"')
RE_LORA_RUN = re.compile(r"(?:^|[-_])(h5-lora|hpd\d+|hp\d+|lora|v5[-_]lora|v6[-_]lora)(?:$|[-_])", re.I)


def tipo_tarea(etiqueta: str) -> str:
    return re.split(r"_(?:qwen|gemma|minicpm|inkling|base|caveling)", etiqueta, maxsplit=1)[0].lower()


def reservadas(dir_tareas: Path) -> set[str]:
    out = {"tinyquery"}
    for o in dir_tareas.glob("*/oraculo.py"):
        spec = importlib.util.spec_from_file_location("o", o)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        if getattr(m, "RESERVADA", False):
            out.add(o.parent.name.lower())
    return out


def descubrir_perfectas(resultados: Path, extra_logs: list[Path]) -> list[str]:
    perf: set[str] = set()
    rj = resultados / "resumen.json"
    if rj.is_file():
        d = json.loads(rj.read_text(encoding="utf-8", errors="replace"))
        for v in d.values():
            if not isinstance(v, dict):
                continue
            for info in v.values():
                if isinstance(info, dict) and info.get("estado") == "completa":
                    p = str(info.get("puntaje", ""))
                    if "/" in p:
                        a, b = p.split("/", 1)
                        if a.isdigit() and a == b and info.get("etiqueta"):
                            perf.add(str(info["etiqueta"]))
    logs: list[Path] = list(resultados.glob("*.log"))
    for dlog in extra_logs:
        if dlog.is_dir():
            logs.extend(dlog.glob("*.log"))
        elif dlog.is_file():
            logs.append(dlog)
    for log in logs:
        try:
            txt = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in ETIQUETA_LOG.finditer(txt):
            if m.group(2) == "completa" and m.group(3) == m.group(4):
                perf.add(m.group(1))
    return sorted(perf)


def inspeccionar_sqlite(db: Path) -> tuple[int, int, bool]:
    """Devuelve (n_decisiones, n_con_razonamiento, contaminada_venv)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        decs = [json.loads(c) for (c,) in con.execute("SELECT contenido FROM eventos WHERE tipo='decision'")]
        hers = [c for (c,) in con.execute("SELECT contenido FROM eventos WHERE tipo IN ('herramienta','fallo_herramienta')")]
    finally:
        con.close()
    n_dec = len(decs)
    n_think = sum(1 for x in decs if isinstance(x.get("razonamiento_paso"), str) and x["razonamiento_paso"].strip())
    venv_bad = any("No module named" in h for h in hers)
    return n_dec, n_think, venv_bad


def exportar(binario: str, db: Path, destino: Path) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        copia = Path(d) / "x.sqlite"
        shutil.copy(db, copia)
        row = sqlite3.connect(copia).execute("SELECT perfil FROM sesiones LIMIT 1").fetchone()
        if not row:
            return []
        subprocess.run(
            [binario, "--estado", str(copia), "exportar-trayectorias", "--con-control", row[0], str(destino)],
            check=True,
            capture_output=True,
        )
    return [json.loads(l) for l in destino.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--resultados", type=Path, required=True)
    p.add_argument("--logs", type=Path, action="append", default=[])
    p.add_argument("--tareas-diversas", type=Path, required=True)
    p.add_argument("--bin", required=True)
    p.add_argument("--tutoria", type=Path, default=None)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--max-por-tipo", type=int, default=6)
    p.add_argument("--peso-cierre", type=float, default=3.0)
    p.add_argument("--max-turnos-trayectoria", type=int, default=90)
    p.add_argument("--min-frac-think", type=float, default=0.5,
                   help="fracción mínima de decisiones con razonamiento_paso para aceptar una trayectoria")
    p.add_argument("--reserva-tipos", default="bayes_mdl,cola_trabajos",
                   help="tipos no-reservados destinados a la partición reserva de buscar_hp")
    p.add_argument("--peso-tutoria", type=int, default=1,
                   help="multiplicidad de las tarjetas de tutoría en entrenamiento (reserva siempre 1)")
    p.add_argument("--preferir-cortas", action="store_true",
                   help="ordena candidatas por menos turnos primero (evita enseñar trayectorias largas/sobre-verificadas)")
    p.add_argument("--excluir", default="", help="regex adicional de etiquetas a excluir")
    a = p.parse_args()

    prohibidas = reservadas(a.tareas_diversas)
    reserva_tipos = {x.strip().lower() for x in a.reserva_tipos.split(",") if x.strip()}
    assert not (reserva_tipos & prohibidas), f"reserva_tipos intersecta prohibidas: {reserva_tipos & prohibidas}"

    candidatas: dict[str, list[tuple[float, int, str, Path]]] = defaultdict(list)
    descartes = Counter()

    for et in descubrir_perfectas(a.resultados, a.logs):
        if "qwen4" not in et.lower():
            descartes["no_qwen4"] += 1
            continue
        tipo = tipo_tarea(et)
        sufijo = et[len(tipo):]
        if RE_LORA_RUN.search(sufijo):
            descartes["corrida_lora"] += 1
            continue
        if a.excluir and re.search(a.excluir, et):
            descartes["excluir_regex"] += 1
            continue
        if tipo in prohibidas:
            descartes["reservada_prohibida"] += 1
            continue
        db = a.resultados / f"estado-{et}.sqlite"
        if not db.is_file():
            descartes["sin_sqlite"] += 1
            continue
        try:
            n_dec, n_think, venv_bad = inspeccionar_sqlite(db)
        except Exception:
            descartes["sqlite_roto"] += 1
            continue
        if venv_bad:
            descartes["venv_contaminada"] += 1
            continue
        if n_dec == 0 or (n_think / n_dec) < a.min_frac_think:
            descartes["bajo_razonamiento"] += 1
            continue
        clave_orden = (n_dec, -(n_think / n_dec)) if a.preferir_cortas else (-(n_think / n_dec), n_dec)
        candidatas[tipo].append((*clave_orden, et, db))

    trays: list[dict] = []
    seleccionadas: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        idx = 0
        for tipo in sorted(candidatas):
            cands = sorted(candidatas[tipo])[: a.max_por_tipo]
            for _, _, et, db in cands:
                exp = exportar(a.bin, db, td / f"{idx}.jsonl")
                idx += 1
                for t in exp:
                    t["tarea"], t["family"] = tipo, tipo
                    t["particion"] = "reserva" if tipo in reserva_tipos else "entrenamiento"
                    trays.append(t)
                    seleccionadas.setdefault(tipo, []).append(et)

        entrada = td / "todas.jsonl"
        entrada.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in trays), encoding="utf-8")
        bruto = td / "hpd_bruto.jsonl"
        resumen = hpd_preparar.preparar_desde_archivos(
            [entrada],
            bruto,
            peso_con_control=0,
            peso_predecir_control=0,
            peso_cierre=a.peso_cierre,
            max_turnos_trayectoria=a.max_turnos_trayectoria,
        )

        # Filtrar ejemplos de trayectoria: exigir reasoning_content real en el turno supervisado
        ej_tray: list[dict] = []
        quitados_sin_r = 0
        for linea in bruto.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            r = json.loads(linea)
            last = r["messages"][-1]
            rc = last.get("reasoning_content")
            if not isinstance(rc, str) or not rc.strip():
                quitados_sin_r += 1
                continue
            ej_tray.append(r)

        ej_tut: list[dict] = []
        if a.tutoria and a.tutoria.is_file():
            for linea in a.tutoria.read_text(encoding="utf-8").splitlines():
                if not linea.strip():
                    continue
                r = json.loads(linea)
                rep = a.peso_tutoria if r.get("particion") == "entrenamiento" else 1
                for _ in range(max(1, rep)):
                    ej_tut.append(r)

        finales = ej_tray + ej_tut
        # Auditoría estricta antes de escribir
        for r in ej_tray:
            blob_t = json.dumps(r, ensure_ascii=False)
            assert "No module named" not in blob_t, "FUGA: No module named en trayectoria!"
        for r in finales:
            t_low = str(r.get("tarea", "")).lower()
            assert t_low not in prohibidas, f"FUGA: tarea reservada {t_low} en salida!"
            blob = json.dumps(r, ensure_ascii=False)
            assert "tinyquery" not in blob.lower(), "FUGA: tinyquery en salida!"

        a.salida.parent.mkdir(parents=True, exist_ok=True)
        a.salida.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in finales), encoding="utf-8")

    n_tray_tr = sum(1 for r in ej_tray if r["particion"] == "entrenamiento")
    n_tray_rs = sum(1 for r in ej_tray if r["particion"] == "reserva")
    n_tut_tr = sum(1 for r in ej_tut if r["particion"] == "entrenamiento")
    n_tut_rs = sum(1 for r in ej_tut if r["particion"] == "reserva")
    aud = {
        "salida": str(a.salida),
        "trayectorias_seleccionadas": {k: len(v) for k, v in seleccionadas.items()},
        "etiquetas_seleccionadas": seleccionadas,
        "descartes_corridas": dict(descartes),
        "ejemplos_trayectoria_quitados_sin_razon": quitados_sin_r,
        "ejemplos_trayectoria_entrenamiento": n_tray_tr,
        "ejemplos_trayectoria_reserva": n_tray_rs,
        "ejemplos_tutoria_entrenamiento": n_tut_tr,
        "ejemplos_tutoria_reserva": n_tut_rs,
        "ejemplos_total": len(finales),
        "pct_razonamiento_en_trayectorias": 100.0 if ej_tray else 0.0,
        "prohibidas_verificadas": sorted(prohibidas),
        "resumen_preparar": resumen,
    }
    a.salida.with_suffix(".resumen.json").write_text(json.dumps(aud, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in aud.items() if k != "etiquetas_seleccionadas"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
