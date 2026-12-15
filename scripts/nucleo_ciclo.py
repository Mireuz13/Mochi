#!/usr/bin/env python3
"""REFERENCIA en Python: el ciclo real corre en Rust dentro del worker (`nucleo::cerrar_tarea`, también
desde `harness-vivo destilar`). Se conserva para análisis offline sobre estados guardados.

Capa media del núcleo (docs/capa-aprendizaje.md): disparador y reentrenamiento de la cabeza `tope`.

Cada vez que se llama, cuenta las tareas y fallos nuevos en los estados dados. Cuando se juntan
30 fallos o 5 tareas desde el último entrenamiento (lo acordado con el usuario el 2026-12-01), entrena
una regresión logística por tope con las decisiones registradas (rasgos, tope elegido, probabilidad) y la
recompensa del paso, corrigiendo el sesgo con pesos 1/prob. Promueve el modelo nuevo solo si su valor
estimado offline (IPS) no es peor que el de la política actual. Python puro: sin numpy.

TinyQuery (tarea retenida) no cuenta ni entra al entrenamiento.

Uso: nucleo_ciclo.py --dir DIR_NUCLEO ESTADO.sqlite [...]   (modelo vigente: DIR/modelo-tope.json)
"""
import argparse
import glob
import json
import math
import shutil
import sqlite3
import time
from pathlib import Path

FALLOS, TAREAS = 30, 5
TOPES = (512, 1024, 2048)
RASGOS = ["errores_abiertos", "intentos_mismo_error", "pruebas_fallan", "cambios_sin_comprobar",
          "repeticiones_6", "cortes_6", "rechazos_cierre", "fraccion_pasos", "ultima_fallo", "nunca_comprobo"]
RETENIDAS = ("tinyquery",)


def retenida(ruta):
    return Path(ruta).stem.removeprefix("estado-").startswith(RETENIDAS)


def eventos(ruta):
    db = sqlite3.connect(f"file:{ruta}?mode=ro", uri=True)
    return [(t, c) for t, c in db.execute("SELECT tipo,contenido FROM eventos ORDER BY id")]


def contar_fallos(ev):
    n = 0
    for tipo, c in ev:
        if tipo in ("fallo_herramienta", "cierre_sin_comprobar"):
            n += 1
        elif tipo == "herramienta" and ('"repeticion"' in c or '"bucle_razonamiento"' in c):
            n += 1
    return n


def filas(ev):
    """(rasgos, tope, prob, recompensa) por cada decisión de la cabeza `tope`."""
    salida, pendiente = [], None
    for tipo, c in ev:
        try:
            v = json.loads(c)
        except json.JSONDecodeError:
            continue
        if tipo == "decision":
            n = v.get("nucleo")
            pendiente = n if isinstance(n, dict) and n.get("cabeza") == "tope" else None
            continue
        if pendiente is None or tipo not in ("herramienta", "fallo_herramienta", "cierre_sin_comprobar"):
            continue
        r = pendiente["rasgos"]
        intervenciones = v.get("intervenciones") or []
        malo = (tipo != "herramienta" or v.get("motivo") in ("repeticion_consecutiva", "respuesta_cortada")
                or "repeticion" in intervenciones or "bucle_razonamiento" in intervenciones)
        recompensa = 0.0 if malo else 1.0
        # En una comprobación, lo que cuenta es si bajaron los errores o las pruebas que fallan.
        comando = str((v.get("argumentos") or {}).get("comando", ""))
        if not malo and ("cargo " in comando or "pytest" in comando or "compilacion_auto" in intervenciones):
            salida_txt = str(v.get("salida") or "")
            errores = sum(1 for l in salida_txt.splitlines() if l.lstrip().startswith(("error[", "error:"))
                          and "could not compile" not in l and "aborting" not in l)
            recompensa = 1.0 if errores < max(r["errores_abiertos"], 1) or errores == 0 else 0.0
        salida.append(([float(r[k]) for k in RASGOS], int(pendiente["tope"]), float(pendiente["prob"]), recompensa))
        pendiente = None
    return salida


def sigmoide(z):
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def entrenar(datos, l2=0.05, pasos=400, lr=0.05):
    """Regresión logística por tope, ponderada por 1/prob (recortada a 10)."""
    pesos = {}
    for t in TOPES:
        d = [(x, r, min(1 / max(p, 1e-6), 10.0)) for x, tope, p, r in datos if tope == t]
        if len(d) < 30:
            continue
        w = [0.0] * (len(RASGOS) + 1)
        suma_w = sum(pw for _, _, pw in d)
        for _ in range(pasos):
            g = [0.0] * len(w)
            for x, r, pw in d:
                err = sigmoide(sum(a * b for a, b in zip(x, w)) + w[-1]) - r
                for i, a in enumerate(x):
                    g[i] += pw * err * a
                g[-1] += pw * err
            for i in range(len(w)):
                reg = l2 * w[i] if i < len(RASGOS) else 0.0
                w[i] -= lr * (g[i] / suma_w + reg)
        pesos[str(t)] = [round(v, 6) for v in w]
    return pesos


def elegir(pesos, x, reglas):
    if not pesos:
        return reglas
    return max(((t, sigmoide(sum(a * b for a, b in zip(x, w)) + w[-1])) for t, w in
                ((int(k), v) for k, v in pesos.items())), key=lambda p: p[1])[0]


def tope_reglas(x):
    e, intentos, fallan, rechazos = x[0], x[1], x[2], x[6]
    if e > 0 and intentos >= 2:
        return 2048
    return 1024 if e > 0 or fallan > 0 or rechazos > 0 else 512


def valor_ips(datos, politica):
    """Valor estimado de una política con datos registrados bajo otra (IPS recortado)."""
    if not datos:
        return 0.0
    return sum(r * min(1 / max(p, 1e-6), 10.0) for x, t, p, r in datos if politica(x) == t) / len(datos)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", required=True)
    a.add_argument("--forzar", action="store_true")
    a.add_argument("estados", nargs="+")
    args = a.parse_args()
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    ciclo_p = d / "ciclo.json"
    ciclo = json.loads(ciclo_p.read_text()) if ciclo_p.exists() else {"contados": [], "fallos": 0, "tareas": 0,
                                                                       "versiones": 0}
    rutas = sorted({str(Path(p).resolve()) for e in args.estados for p in glob.glob(e)})
    nuevas = [r for r in rutas if r not in ciclo["contados"] and not retenida(r)]
    for r in nuevas:
        ciclo["fallos"] += contar_fallos(eventos(r))
        ciclo["tareas"] += 1
        ciclo["contados"].append(r)
    informe = {"fallos_desde": ciclo["fallos"], "tareas_desde": ciclo["tareas"], "entrenado": False}
    if args.forzar or ciclo["fallos"] >= FALLOS or ciclo["tareas"] >= TAREAS:
        datos = [f for r in rutas if not retenida(r) for f in filas(eventos(r))]
        informe["decisiones"] = len(datos)
        informe["por_tope"] = {t: sum(1 for _, tt, _, _ in datos if tt == t) for t in TOPES}
        pesos = entrenar(datos)
        vigente = d / "modelo-tope.json"
        actual = json.loads(vigente.read_text())["pesos"] if vigente.exists() else None
        v_actual = valor_ips(datos, (lambda x: elegir(actual, x, tope_reglas(x))) if actual else tope_reglas)
        v_nuevo = valor_ips(datos, lambda x: elegir(pesos, x, tope_reglas(x)))
        informe.update({"valor_actual": round(v_actual, 4), "valor_nuevo": round(v_nuevo, 4),
                        "topes_con_modelo": sorted(pesos)})
        ciclo["versiones"] += 1
        version = f"tope-v{ciclo['versiones']}"
        modelo = {"version": version, "rasgos": RASGOS, "pesos": pesos, "exploracion": 0.2,
                  "entrenado_con": len(datos), "fecha": int(time.time())}
        candidato = d / f"modelo-{version}.json"
        candidato.write_text(json.dumps(modelo, indent=1) + "\n")
        # Resguardo: con pocos datos o sin mejora estimada, se conserva la política vigente.
        if pesos and len(datos) >= 200 and v_nuevo >= v_actual:
            shutil.copy(candidato, vigente)
            informe["promovido"] = version
        else:
            informe["promovido"] = None
        informe["entrenado"] = version
        ciclo["fallos"], ciclo["tareas"] = 0, 0
    ciclo_p.write_text(json.dumps(ciclo, indent=1) + "\n")
    print(json.dumps(informe, ensure_ascii=False))


if __name__ == "__main__":
    main()
