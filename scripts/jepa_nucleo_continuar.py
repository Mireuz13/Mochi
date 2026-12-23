#!/usr/bin/env python3
"""Sigue entrenando la red de JEPA desde sus pesos actuales y comprueba si mejora antes de proponerla. Solo CPU.

Partir de cero pierde lo aprendido de bases que ya se borraron: el 2026-12-22 una red nueva quedó peor que la vigente en
tareas que ninguna había visto. Aquí se reparten los encargos en 5 partes; para cada una se entrena sin ella y se repasa
(`jepa-repasar --parte`) con el adaptador v2 aprendiendo en orden, igual que en uso. Después se entrena con todo.

    python jepa_nucleo_continuar.py --lista bases.txt --salida carpeta [--desde SEGUNDOS_UNIX]

Al final dice si conviene adoptarla. Menor pérdida no basta: el 2026-12-22 la pérdida bajaba 5 % (0,679 → 0,645) y la red
dejaba de ver los bucles, que son los que activan el freno (cobertura 12 % → 0,4 %). Ni un ancla a la red vigente ni dar
más peso a esa clase lo arregló; se conservó la vigente.

`--desde` deja fuera de la comparación (no del entrenamiento) lo que la red vigente ya vio.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
from multiprocessing import get_context
from pathlib import Path

import jepa_nucleo_entrenar as J

VIGENTE = Path(__file__).resolve().parent.parent / "assets/jepa-base"
PARTES = 5
RECETA = dict(epocas=4, lote=64, lr=3e-4, lambda_sigreg=0.25, lambda_cls=0.5, dropout=0.3, dropout_senal=0.15, ema=0.999, peso_bucle=1.8, seed=0)
# Para probar otra: JEPA_RECETA='{"ancla": 1}'.
RECETA |= json.loads(os.environ.get("JEPA_RECETA", "{}"))


def entrenar(tarea: tuple[str, str, int | None]) -> None:
    import torch

    torch.set_num_threads(1)
    entrada, salida, fuera = tarea
    tareas = [t for t in json.loads(Path(entrada).read_text()) if fuera is None or int(t["encargo"], 16) % PARTES != fuera]
    muestras = J.construir_muestras([(t["encargo"], J._secuencia(t)) for t in tareas])
    red, _ = J.entrenar_red(muestras, **RECETA, inicial=J.cargar_red(VIGENTE))
    J.exportar_red(red, muestras, Path(salida))


def repasar(lista: str, parte: int, desde: int, red: Path | None) -> subprocess.Popen:
    entorno = {k: v for k, v in os.environ.items() if k != "HARNESS_VIVO_JEPA_ONNX"}
    if red:
        entorno["HARNESS_VIVO_JEPA_ONNX"] = str(red)
    excluir = [x for t in J.TAREAS_RESERVADAS for x in ("--excluir", t)]
    return subprocess.Popen([str(J.BINARIO), "jepa-repasar", "--lista", lista, "--parte", f"{parte}/{PARTES}", "--desde", str(desde), *excluir],
                            env=entorno, stdout=subprocess.PIPE, text=True)


def juntar(partes: list[dict]) -> dict:
    """Une las partes: pérdidas por ventana y avisos por umbral."""
    n = sum(p["total"]["ventanas"] for p in partes)
    r = {k: sum(p["total"][k]["log_loss"] * p["total"]["ventanas"] for p in partes) / n for k in ("red", "v1", "v2", "climatologia")}
    avisos = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    modelos = collections.defaultdict(lambda: [0.0, 0])
    for p in partes:
        for m, t in p["por_modelo"].items():
            modelos[m][0] += t["v2"]["log_loss"] * t["ventanas"]
            modelos[m][1] += t["ventanas"]
        for clase, a in p["avisos_v2"].items():
            for u in a["umbrales"]:
                c = avisos[f"{clase} {u['umbral']}"]
                c[0] += u["avisos"]
                c[1] += u["avisos"] * (u["precision"] or 0)
                c[2] += a["base"] * p["total"]["ventanas"]
    return {"ventanas": n, **{k: round(v, 4) for k, v in r.items()},
            "v2_por_modelo": {m: [round(s / k, 4), k] for m, (s, k) in sorted(modelos.items(), key=lambda x: -x[1][1])},
            "avisos": {k: {"n": int(a), "acierta": round(b / a, 3) if a else None, "cubre": round(b / c, 3) if c else None} for k, (a, b, c) in avisos.items()}}


# Lo que el harness hace con cada pronóstico: umbral del freno y de los avisos (`src/oop/jepa.rs`).
UMBRALES_EN_USO = ("bucle_cortes 0.5", "atascado_compilacion 0.65", "paralisis_lectura 0.65")


def motivos_en_contra(vigente: dict, nueva: dict) -> list[str]:
    """Vacío si la red nueva predice mejor y ningún aviso en uso pierde más de 10 % de cobertura ni 5 puntos de acierto."""
    motivos = [] if nueva["v2"] < vigente["v2"] else [f"no predice mejor: {vigente['v2']} → {nueva['v2']}"]
    for k in UMBRALES_EN_USO:
        a, b = vigente["avisos"][k], nueva["avisos"][k]
        if (b["cubre"] or 0) < 0.9 * (a["cubre"] or 0):
            motivos.append(f"{k}: cubre {a['cubre']} → {b['cubre']}")
        if a["acierta"] and b["acierta"] and b["acierta"] < a["acierta"] - 0.05:
            motivos.append(f"{k}: acierta {a['acierta']} → {b['acierta']}")
    return motivos


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lista", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--desde", type=int, default=0)
    args = ap.parse_args()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    rutas_path = Path(args.lista)
    if rutas_path.suffix == ".jsonl":
        tareas = [json.loads(l) for l in rutas_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # La misma tarea puede aparecer repetida; conservar la más larga y filtrar reservadas por archivo.
        unicas: dict[str, dict] = {}
        for t in tareas:
            if J.es_traza_excluida(Path(t.get("archivo", ""))):
                continue
            if t["tarea"] not in unicas or len(t["rasgos"]) > len(unicas[t["tarea"]]["rasgos"]):
                unicas[t["tarea"]] = t
        exportadas = sorted(unicas.values(), key=lambda t: t["inicio"])
    else:
        rutas = [Path(x) for x in rutas_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        exportadas = J.exportar_senales([r for r in rutas if not J.es_traza_excluida(r)])
    senales = salida / "senales.json"
    senales.write_text(json.dumps(exportadas), encoding="utf-8")
    senales_jsonl = salida / "senales.jsonl"
    senales_jsonl.write_text("\n".join(json.dumps(t) for t in exportadas) + "\n", encoding="utf-8")
    with get_context("spawn").Pool(min(4, PARTES + 1)) as p:
        p.map(entrenar, [(str(senales), str(salida / f"parte{f}"), f) for f in range(PARTES)] + [(str(senales), str(salida / "red"), None)])
    informe = {}
    for nombre, red in (("vigente", lambda f: None), ("nueva", lambda f: salida / f"parte{f}")):
        procesos = [repasar(str(senales_jsonl), f, args.desde, red(f)) for f in range(PARTES)]
        informe[nombre] = juntar([json.loads(p.communicate()[0]) for p in procesos])
    (salida / "informe.json").write_text(json.dumps(informe, indent=2, ensure_ascii=False))
    for k, r in informe.items():
        print(k, {x: r[x] for x in ("ventanas", "red", "v1", "v2", "climatologia")}, r["v2_por_modelo"])
    for k in informe["nueva"]["avisos"]:
        print(f"{k:28}", *(f"{n}: {r['avisos'][k]}" for n, r in informe.items()))
    contra = motivos_en_contra(informe["vigente"], informe["nueva"])
    print("NO adoptar: " + "; ".join(contra) if contra else f"Conviene adoptar {salida / 'red'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
