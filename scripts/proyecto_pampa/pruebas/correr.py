"""Corre los casos de tests/casos: `python3 tests/correr.py` (todos) o `python3 tests/correr.py 05` (una etapa)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
CASOS = AQUI / "casos"
LIMITE_S = 10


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


def correr_caso(caso: Path, raiz: Path = RAIZ, programa: Path | None = None, limite: int = LIMITE_S) -> tuple[bool, str]:
    esp = esperado(caso.read_text(encoding="utf-8"))
    try:
        r = subprocess.run([sys.executable, "-m", "pampa", str(programa or caso)], cwd=raiz, capture_output=True,
                           text=True, timeout=limite, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except subprocess.TimeoutExpired:
        return False, f"tardó más de {limite} s"
    out = r.stdout.splitlines()
    err = r.stderr.splitlines()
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
        problemas.append(f"{len(err)} líneas de error, se esperaban {n_err}: {err[:6]!r}")
    if not n_err and err:
        problemas.append(f"errores inesperados: {err[:4]!r}")
    if r.returncode != esp["codigo"]:
        problemas.append(f"código {r.returncode}, se esperaba {esp['codigo']}")
    return not problemas, "; ".join(problemas)


def casos(etapa: str = "") -> list[Path]:
    dirs = sorted(d for d in CASOS.iterdir() if d.is_dir() and d.name.startswith(etapa))
    return [c for d in dirs for c in sorted(d.glob("*.pampa"))]


def main(argv: list[str]) -> int:
    etapa = argv[0] if argv else ""
    todos = casos(etapa)
    fallan = 0
    for c in todos:
        ok, motivo = correr_caso(c)
        if not ok:
            fallan += 1
            print(f"FALLA {c.relative_to(CASOS)}: {motivo}")
    print(f"{len(todos) - fallan} de {len(todos)} casos pasan")
    return 1 if fallan else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
