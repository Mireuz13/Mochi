"""Corre los casos de tests/casos: `python3 tests/correr.py` (todos) o `python3 tests/correr.py 05` (una etapa)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
CASOS = AQUI / "casos"
LIMITE_S = 5   # el mismo plazo por caso que usa la medida de cada turno
# El harness corta un comando a los ~120 s y, con `| tail`, sin mostrar nada: el informe tiene que llegar antes.
LIMITE_TOTAL_S = 90
# Con tantos casos colgados en una etapa se salta su resto y sigue con la siguiente: así se ven las demás etapas.
COLGADOS_POR_ETAPA = 2
# Tantos colgados seguidos, sin un caso que termine entre medio, es el intérprete colgándose con todo: se para.
COLGADOS_SEGUIDOS = 4


def esperado(fuente: str) -> dict:
    out, err, err_lineas, codigo = [], [], [], 0
    for linea in fuente.splitlines():
        if m := re.search(r"// imprime: ?(.*)$", linea):
            out.append(m.group(1))
        elif m := re.search(r"// error: (.*)$", linea):
            err.append(m.group(1))
        elif m := re.search(r"// error-línea: (\d+)", linea):
            err_lineas.append(int(m.group(1)))
        elif m := re.search(r"// código: (\d+)", linea):
            codigo = int(m.group(1))
    return {"out": out, "err": err, "err_lineas": err_lineas, "codigo": codigo}


def resumir_errores(err: list[str], raiz: Path = RAIZ) -> list[str]:
    """Las líneas de stderr para el informe, con cada traceback de Python en una sola línea: dónde se cayó en el
    intérprete y con qué excepción. Sus primeras líneas son siempre las de runpy y `__main__.py`, que no dicen nada."""
    salida, i = [], 0
    while i < len(err):
        if not err[i].startswith("Traceback (most recent call last):"):
            if err[i].strip() and not err[i].startswith(("During handling of the above", "The above exception")):
                salida.append(err[i])
            i += 1
            continue
        j, donde = i + 1, ""
        while j < len(err) and (err[j].startswith(" ") or not err[j].strip()):
            if m := re.match(r'\s*File "(.+)", line (\d+), in (.+)', err[j]):
                ruta = m.group(1)
                if not ruta.startswith("<"):
                    try:
                        ruta = str(Path(ruta).resolve().relative_to(raiz.resolve()))
                    except ValueError:
                        pass
                    donde = f"{ruta}:{m.group(2)} en {m.group(3)}"
            j += 1
        excepcion = err[j] if j < len(err) else "?"
        salida.append(f"se cayó en {donde}: {excepcion}" if donde else f"se cayó: {excepcion}")
        i = j + 1
    return salida


def correr_caso(caso: Path, raiz: Path = RAIZ, programa: Path | None = None, limite: int = LIMITE_S) -> tuple[bool, str]:
    esp = esperado(caso.read_text(encoding="utf-8"))
    try:
        r = subprocess.run([sys.executable, "-m", "pampa", str(programa or caso)], cwd=raiz, capture_output=True,
                           text=True, timeout=limite, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except subprocess.TimeoutExpired:
        return False, f"tardó más de {limite} s"
    out = r.stdout.splitlines()
    err = r.stderr.splitlines()
    vista = resumir_errores(err, raiz)
    problemas = []
    if out != esp["out"]:
        problemas.append(f"salida {out[:8]!r}, se esperaba {esp['out'][:8]!r}")
    for e in esp["err"]:
        if e not in err:
            problemas.append(f"falta en errores: {e!r}")
    for n in esp["err_lineas"]:
        if not any(x.startswith(f"[línea {n}] Error") for x in err):
            problemas.append(f"falta un error en la línea {n}")
    n_err = len(esp["err"]) + len(esp["err_lineas"])
    if n_err and len(err) != n_err:
        problemas.append(f"{len(err)} líneas de error, se esperaban {n_err}: {vista[:6]!r}")
    if not n_err and err:
        problemas.append(f"errores inesperados: {vista[:4]!r}")
    if r.returncode != esp["codigo"]:
        problemas.append(f"código {r.returncode}, se esperaba {esp['codigo']}")
    return not problemas, "; ".join(problemas)


def casos(etapa: str = "") -> list[Path]:
    dirs = sorted(d for d in CASOS.iterdir() if d.is_dir() and d.name.startswith(etapa))
    return [c for d in dirs for c in sorted(d.glob("*.pampa"))]


def main(argv: list[str]) -> int:
    etapa = argv[0] if argv else ""
    todos = casos(etapa)
    fallan = corridos = seguidos = 0
    colgados: dict[str, int] = {}
    saltados: dict[str, int] = {}
    inicio = time.monotonic()
    for c in todos:
        if time.monotonic() - inicio > LIMITE_TOTAL_S:
            print(f"Paré a los {LIMITE_TOTAL_S} s sin correr {len(todos) - corridos - sum(saltados.values())} casos: "
                  "corre una etapa, por ejemplo `python3 tests/correr.py 05`.")
            break
        e = c.parent.name
        if colgados.get(e, 0) >= COLGADOS_POR_ETAPA:
            saltados[e] = saltados.get(e, 0) + 1
            continue
        ok, motivo = correr_caso(c)
        corridos += 1
        if not ok:
            fallan += 1
            print(f"FALLA {c.relative_to(CASOS)}: {motivo}", flush=True)
        if motivo.startswith("tardó más de"):
            colgados[e] = colgados.get(e, 0) + 1
            seguidos += 1
        else:
            seguidos = 0
        if seguidos >= COLGADOS_SEGUIDOS:
            print(f"Paré: {seguidos} casos seguidos tardaron más de {LIMITE_S} s, en {len(colgados)} etapas. Parece "
                  "que el intérprete se cuelga con cualquier programa; córrelo a mano con uno chico y `timeout 10`.")
            break
    for e, n in saltados.items():
        print(f"Etapa {e}: {COLGADOS_POR_ETAPA} casos tardaron más de {LIMITE_S} s y salté los {n} que faltaban. Suele "
              f"ser un bucle que no termina en el intérprete; córrelo a mano con uno de esos casos y `timeout 10`.")
    print(f"{corridos - fallan} de {len(todos)} casos pasan" + (f" ({corridos} corridos)" if corridos < len(todos) else ""))
    return 1 if fallan or corridos < len(todos) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
