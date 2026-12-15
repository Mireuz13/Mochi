"""Arma HPD v3 (2026-12-05): trayectorias con puntaje completo, agrupadas por TIPO de tarea.

- Exporta de `resultados/vivo-v5_2/estado-<etiqueta>.sqlite` las corridas cuyo log `eval-<etiqueta-corrida>.log`
  dice puntaje completo (n/n), con el binario dado (`exportar-trayectorias --con-control`).
- Suma trayectorias anteriores (`--previas`), detectando su tipo por el nombre que aparece en la SPEC.
- Pone `tarea` = tipo (kvlite, ledgerpulse, calcx, …): la reserva de `hpd_preparar` pasa a ser tipos completos, no
  corridas sueltas de un tipo que también está en entrenamiento (en v2 la reserva tenía fuga).
- Nunca incluye tareas reservadas de tareas_diversas (RESERVADA = True) ni TinyQuery.

Uso: python3 armar_hpd3.py --logs DIR_LOGS --resultados DIR --bin harness-vivo --salida hpd-v3.jsonl [--previas a.jsonl ...]
"""
from __future__ import annotations

import re as _re_tipo
import argparse
import importlib.util
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpd_preparar  # noqa: E402

TIPO_SPEC = re.compile(r"\*\*(KvLite|MdLite|LedgerPulse|SocioNet|TinyQuery)\*\*|(LedgerPulse|SocioNet)", re.I)
ETIQUETA = re.compile(r'"etiqueta": "([^"]+)", "estado": "([a-z]+)".*?"puntaje": "(\d+)/(\d+)"')


def tipo_tarea(etiqueta: str) -> str:
    """Tipo de tarea de una etiqueta `<tarea>_<modelo>-<corrida>`: todo lo anterior al modelo (las tareas pueden llevar
    '_' en el nombre, p. ej. cusum_atasco; cortar en el primer '_' dejaba pasar reservadas)."""
    return _re_tipo.split(r"_(?:qwen|gemma|minicpm|inkling|base|caveling)", etiqueta, maxsplit=1)[0].lower()


def reservadas(dir_tareas: Path) -> set[str]:
    out = set()
    for o in dir_tareas.glob("*/oraculo.py"):
        spec = importlib.util.spec_from_file_location("o", o)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        if getattr(m, "RESERVADA", False):
            out.add(o.parent.name)
    return out


def tipo_de_etiqueta(etiqueta: str) -> str:
    return tipo_tarea(etiqueta)


def tipo_de_spec(tray: dict) -> str | None:
    m = TIPO_SPEC.search(json.dumps(tray.get("messages", [])[:8], ensure_ascii=False))
    return (m.group(1) or m.group(2)).lower() if m else None


def corridas_completas(dir_logs: Path, patron: str) -> list[str]:
    out = []
    for log in sorted(dir_logs.glob(patron)):
        for linea in log.read_text(errors="replace").splitlines():
            m = ETIQUETA.search(linea)
            if m and m.group(2) == "completa" and m.group(3) == m.group(4):
                out.append(m.group(1))
    return out


def exportar(binario: str, db: Path, destino: Path) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        copia = Path(d) / "x.sqlite"
        shutil.copy(db, copia)
        perfil = sqlite3.connect(copia).execute("select perfil from sesiones limit 1").fetchone()[0]
        subprocess.run([binario, "--estado", str(copia), "exportar-trayectorias", "--con-control", perfil, str(destino)],
                       check=True, capture_output=True)
    return [json.loads(l) for l in destino.read_text().splitlines() if l.strip()]


def balancear(trays: list[dict], max_por_tipo: int) -> tuple[list[dict], int]:
    """Deja como mucho `max_por_tipo` por tipo (0 = sin tope), prefiriendo las de menos turnos del asistente."""
    if max_por_tipo <= 0:
        return trays, 0
    por: dict[str, list[dict]] = {}
    for t in trays:
        por.setdefault(t["tarea"], []).append(t)
    out = []
    for tipo in sorted(por):
        g = sorted(por[tipo], key=lambda t: sum(1 for m in t["messages"] if m.get("role") == "assistant"))
        out.extend(g[:max_por_tipo])
    return out, len(trays) - len(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--patron", default="eval-rec3-*.log")
    p.add_argument("--resultados", type=Path, required=True)
    p.add_argument("--tareas-diversas", type=Path, required=True)
    p.add_argument("--bin", required=True)
    p.add_argument("--previas", type=Path, action="append", default=[])
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--peso-cierre", type=float, default=3.0)
    p.add_argument("--max-turnos-trayectoria", type=int, default=85)
    p.add_argument("--excluir", default="",
                   help="regex de etiquetas a descartar (p. ej. corridas con el sandbox sin venv)")
    p.add_argument("--reserva-tipos", default="",
                   help="tipos (separados por coma) que van ENTEROS a la reserva; si se da, el resto va a entrenamiento")
    p.add_argument("--max-por-tipo", type=int, default=8,
                   help="como mucho N trayectorias por tipo, las más cortas (KvLite no domina; premia cerrar antes)")
    a = p.parse_args()

    prohibidas = reservadas(a.tareas_diversas) | {"tinyquery"}
    trays, origen = [], {"previas": 0, "nuevas": 0, "descartadas_reservadas": 0, "sin_tipo": 0}
    for f in a.previas:
        for l in f.read_text().splitlines():
            t = json.loads(l)
            tipo = tipo_de_spec(t)
            if tipo is None:
                origen["sin_tipo"] += 1
                continue
            if tipo in prohibidas:
                origen["descartadas_reservadas"] += 1
                continue
            t["tarea"], t["family"] = tipo, tipo
            trays.append(t)
            origen["previas"] += 1
    with tempfile.TemporaryDirectory() as d:
        for i, etiqueta in enumerate(corridas_completas(a.logs, a.patron)):
            tipo = tipo_de_etiqueta(etiqueta)
            if a.excluir and re.search(a.excluir, etiqueta):
                origen["excluidas"] = origen.get("excluidas", 0) + 1
                continue
            if tipo in prohibidas:
                origen["descartadas_reservadas"] += 1
                continue
            db = a.resultados / f"estado-{etiqueta}.sqlite"
            if not db.is_file():
                print(f"falta {db}", file=sys.stderr)
                continue
            for t in exportar(a.bin, db, Path(d) / f"{i}.jsonl"):
                t["tarea"], t["family"] = tipo, tipo
                trays.append(t)
                origen["nuevas"] += 1
        trays, origen["recortadas_por_tipo"] = balancear(trays, a.max_por_tipo)
        reserva = {x.strip() for x in a.reserva_tipos.split(",") if x.strip()}
        if reserva:   # partición explícita por tipo: hpd_preparar respeta las etiquetas ya puestas
            for t in trays:
                t["particion"] = "reserva" if t["tarea"] in reserva else "entrenamiento"
        entrada = Path(d) / "todas.jsonl"
        entrada.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in trays))
        resumen = hpd_preparar.preparar_desde_archivos(
            [entrada], a.salida, peso_con_control=0, peso_predecir_control=0,
            peso_cierre=a.peso_cierre, max_turnos_trayectoria=a.max_turnos_trayectoria)
    resumen["origen"] = origen
    tipos: dict[str, int] = {}
    for t in trays:
        tipos[t["tarea"]] = tipos.get(t["tarea"], 0) + 1
    resumen["trayectorias_por_tipo"] = tipos
    a.salida.with_suffix(".resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
