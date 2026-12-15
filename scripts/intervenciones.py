"""Mide si las intervenciones del harness ayudan, a partir de los estados SQLite de corridas reales.

Cada nota del harness queda registrada en `intervenciones` del evento (repeticion, llaves, constantes,
corte) y cada cierre rechazado como evento `cierre_sin_comprobar` (con `requisitos: true` si fue por la
especificación). Por intervención se reporta qué hizo el modelo en el paso siguiente y cómo terminó la
tarea, al estilo de los registros de intervención de HASP (arXiv 2605.17734): una nota que el modelo
ignora o que no cambia el desenlace es ruido, no ayuda.

Uso: python3 scripts/intervenciones.py estado-1.sqlite [estado-2.sqlite ...]
"""
import collections
import json
import sqlite3
import sys


def pasos(sql):
    filas = sql.execute(
        "SELECT id, tarea, tipo, contenido FROM eventos WHERE tipo IN "
        "('herramienta','fallo_herramienta','cierre_sin_comprobar') ORDER BY id").fetchall()
    por_tarea = collections.defaultdict(list)
    for id_, tarea, tipo, contenido in filas:
        try:
            v = json.loads(contenido)
        except json.JSONDecodeError:
            v = {}
        por_tarea[tarea].append((id_, tipo, v))
    return por_tarea


def main():
    resumen = collections.defaultdict(lambda: collections.Counter())
    for ruta in sys.argv[1:]:
        with sqlite3.connect(f"file:{ruta}?mode=ro", uri=True) as sql:
            estados = dict(sql.execute("SELECT id, estado FROM tareas"))
            for tarea, evs in pasos(sql).items():
                for k, (id_, tipo, v) in enumerate(evs):
                    nombres = list(v.get("intervenciones") or [])
                    if tipo == "cierre_sin_comprobar":
                        nombres = ["cierre_requisitos" if v.get("requisitos") else
                                   "cierre_contrato" if v.get("contrato") else
                                   "cierre_evidencia" if v.get("evidencia") else "cierre_sin_comprobar"]
                    for n in nombres:
                        c = resumen[n]
                        c["veces"] += 1
                        siguientes = [e for e in evs[k + 1:k + 5] if e[1] != "cierre_sin_comprobar"]
                        if not siguientes:
                            c["sin_paso_siguiente"] += 1
                        elif siguientes[0][2].get("huella") and siguientes[0][2].get("huella") == v.get("huella"):
                            c["repitio_la_misma_llamada"] += 1
                        else:
                            c["cambio_de_llamada"] += 1
                        if any(n in (e[2].get("intervenciones") or []) for e in siguientes):
                            c["recayo_en_4_pasos"] += 1
                        c[f"tarea_{estados.get(tarea, '?')}"] += 1
    if not resumen:
        print("Sin intervenciones registradas (¿estados anteriores al registro de intervenciones?).")
    for n, c in sorted(resumen.items()):
        detalle = ", ".join(f"{k}={v}" for k, v in sorted(c.items()) if k != "veces")
        print(f"{n:22} {c['veces']:4}  {detalle}")


if __name__ == "__main__":
    main()
