#!/usr/bin/env python3
"""Dataset inicial de la capa de aprendizaje (docs/capa-aprendizaje.md) desde estados ya guardados.

Cada fila es un paso: los rasgos del estado ANTES de decidir, lo que decidió el harness (tope de
razonamiento, intervenciones) y lo que pasó después (a nivel de paso y de tarea). Sin rutas de la máquina:
solo rasgos numéricos y nombres de herramientas.

Uso: nucleo_dataset.py SALIDA.jsonl ESTADO.sqlite [...] [--resumen resumen.json]
"""
import argparse
import json
import re
import sqlite3
from pathlib import Path

ERROR_RUST = re.compile(r"^error(\[E\d{4}\])?[:\[]", re.M)
ERROR_PY = re.compile(r"^\w*Error\b", re.M)
COMPROBACION = re.compile(r"\b(cargo (build|check|test|run|clippy)|rustc|pytest|python3? -m (py_compile|pytest|unittest))\b")


def errores(texto):
    return len(ERROR_RUST.findall(texto)) + len(ERROR_PY.findall(texto))


def es_comprobacion(nombre, args):
    return nombre == "bash" and bool(COMPROBACION.search(str(args.get("comando", ""))))


def pasos_de(ruta, puntajes):
    db = sqlite3.connect(f"file:{ruta}?mode=ro", uri=True)
    etiqueta = Path(ruta).stem.removeprefix("estado-")
    filas = []
    for (tarea, estado, paso_final, max_pasos) in db.execute("SELECT id,estado,paso,max_pasos FROM tareas"):
        eventos = [(t, json.loads(c)) for t, c in db.execute(
            "SELECT tipo,contenido FROM eventos WHERE tarea=? ORDER BY id", (tarea,)) if c.startswith("{")]
        # Estado que se va actualizando paso a paso.
        st = {"paso": 0, "desde_comprobacion": 0, "errores_abiertos": 0, "intentos_mismo_error": 0,
              "repeticiones_6": 0, "cortes_6": 0, "rechazos_cierre": 0, "cambios_sin_comprobar": 0,
              "ultima": "", "ultima_fallo": 0, "entrada_tokens": 0}
        recientes = []  # (huella, repetida, corte)
        pendiente = None
        for tipo, v in eventos:
            if tipo == "decision":
                ajuste = v.get("ajuste_modelo")
                if isinstance(ajuste, str):
                    m = re.search(r"'entrada_tokens': (\d+)", ajuste)
                    st["entrada_tokens"] = int(m.group(1)) if m else 0
                rasgos = {**st, "fraccion_pasos": round(st["paso"] / max(max_pasos, 1), 3),
                          "fraccion_ventana": round(st["entrada_tokens"] / 65536, 3)}
                pendiente = {
                    "tarea": etiqueta, "paso": st["paso"], "rasgos": rasgos,
                    "decision": {"razonamiento": v.get("razonamiento"), "tope": v.get("tope_razonamiento"),
                                 "fuente": v.get("fuente"), "contexto_items": len(v.get("ids_contexto") or []),
                                 "lecciones": len(v.get("lecciones_contexto") or []),
                                 "experiencia": len(v.get("experiencia_contexto") or [])},
                    "motor_ms": (v.get("tiempos") or {}).get("motor_ms"),
                }
                continue
            if tipo not in ("herramienta", "fallo_herramienta", "cierre_sin_comprobar") or pendiente is None:
                continue
            nombre = v.get("nombre", tipo)
            args = v.get("argumentos") or {}
            intervenciones = v.get("intervenciones") or []
            salida = str(v.get("salida") or v.get("error") or "")
            comprob = es_comprobacion(nombre, args) or "compilacion_auto" in intervenciones
            n_err = errores(salida) if comprob else None
            repetida = v.get("motivo") == "repeticion_consecutiva" or "repeticion" in intervenciones
            corte = v.get("motivo") == "respuesta_cortada"
            pendiente["accion"] = {"herramienta": nombre, "tipo": tipo, "intervenciones": intervenciones,
                                   "comprobacion": comprob, "repetida": repetida, "corte": corte}
            pendiente["resultado"] = {"errores_tras": n_err,
                                      "delta_errores": None if n_err is None else n_err - st["errores_abiertos"],
                                      "fallo": tipo != "herramienta"}
            filas.append(pendiente)
            pendiente = None
            # Actualizar el estado con lo que pasó.
            st["paso"] += 1
            st["ultima"], st["ultima_fallo"] = nombre, int(tipo != "herramienta")
            recientes = (recientes + [(v.get("huella"), repetida, corte)])[-6:]
            st["repeticiones_6"] = sum(r for _, r, _ in recientes)
            st["cortes_6"] = sum(c for _, _, c in recientes)
            if tipo == "cierre_sin_comprobar":
                st["rechazos_cierre"] += 1
            if comprob:
                st["intentos_mismo_error"] = st["intentos_mismo_error"] + 1 if n_err and n_err == st["errores_abiertos"] else 0
                st["errores_abiertos"], st["desde_comprobacion"], st["cambios_sin_comprobar"] = n_err, 0, 0
            else:
                st["desde_comprobacion"] += 1
                if nombre in ("escribir_archivo", "editar_archivo") or (nombre == "bash" and "sed -i" in str(args)):
                    st["cambios_sin_comprobar"] += 1
        # Resultado de la tarea en cada fila (para análisis; nunca como rasgo).
        for f in filas:
            if f["tarea"] == etiqueta:
                f["tarea_final"] = {"estado": estado, "pasos": paso_final, "max_pasos": max_pasos,
                                    "puntaje": puntajes.get(etiqueta)}
    return filas


def puntajes_de(resumen):
    """etiqueta → fracción del juez, desde resultados/vivo-v5_2/resumen.json."""
    salida = {}
    if not resumen or not Path(resumen).exists():
        return salida
    for clave, r in json.loads(Path(resumen).read_text()).items():
        for nombre, v in (r.items() if isinstance(r, dict) else []):
            if isinstance(v, dict) and v.get("puntaje"):
                a, _, b = str(v["puntaje"]).partition("/")
                if b:
                    salida[f"{nombre}_{clave}"] = round(int(a) / int(b), 3)
    return salida


def main():
    p = argparse.ArgumentParser()
    p.add_argument("salida")
    p.add_argument("estados", nargs="+")
    p.add_argument("--resumen")
    a = p.parse_args()
    puntajes = puntajes_de(a.resumen)
    n = 0
    with open(a.salida, "w") as f:
        for ruta in a.estados:
            for fila in pasos_de(ruta, puntajes):
                f.write(json.dumps(fila, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} pasos de {len(a.estados)} estados → {a.salida}")


if __name__ == "__main__":
    main()
