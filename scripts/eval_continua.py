#!/usr/bin/env python3
"""Proyecto continuo (`proyecto_continuo.py`): una sola sesión del harness escribe un intérprete durante horas.

Cada brazo tiene un espacio de trabajo (`proyecto/`) y una sesión que avanza por turnos de hasta `--plazo` segundos.
Tras cada turno se mide cuántos de los 203 casos pasan y se guarda el avance (y, en Colab, se sincroniza con Drive).
Se detiene cuando pasan todos, cuando se acaban las `--horas` de trabajo (contadas entre reanudaciones), tras
`--sin-avance-horas` de trabajo sin mejorar el mejor resultado o tras 5 turnos seguidos sin respuesta del harness.
Si el servidor del harness se cae, se vuelve a levantar con la misma base de estado.

Con `--reanudar`, un brazo a medias sigue con el mismo espacio de trabajo, la misma base de estado (memoria y
adaptador de JEPA incluidos) y las horas que ya llevaba. La sesión es nueva (la anterior pudo quedar a medias), así que
su primer mensaje vuelve a traer el objetivo completo.

    eval_continua.py --brazos '[{"etiqueta":"rama","modelo":"m"}]' --horas 10
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import eval_ab_estres_duro as E
import eval_reanudar as R
import proyecto_continuo as P
from eval_ab_largas import actividad_jepa

OUT_ROOT = Path(os.environ.get("HARNESS_VIVO_EVAL_SALIDA") or Path.home() / ".cache/harness-vivo") / "ab_continua"
PROGRESO = "progreso.json"
CLAVES = ("modelo", "etiqueta", "activar", "desactivar", "horas")


def _misma(dato: dict, config: dict) -> bool:
    return all((dato.get(k) or "") == (config.get(k) or "") for k in CLAVES)


def leer_progreso(arm_dir: Path) -> dict | None:
    try:
        return json.loads((arm_dir / PROGRESO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def guardar_progreso(arm_dir: Path, prog: dict) -> None:
    tmp = arm_dir / (PROGRESO + ".tmp")
    tmp.write_text(json.dumps(prog, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, arm_dir / PROGRESO)


def preparar(arm_dir: Path, config: dict, reanudar: bool) -> dict:
    """El progreso con que empieza el brazo: el guardado si se reanuda con la misma configuración, o uno nuevo."""
    ws = arm_dir / "proyecto"
    if reanudar and (prog := leer_progreso(arm_dir)) and _misma(prog.get("config", {}), config) and ws.is_dir():
        (arm_dir / "servidor.token").unlink(missing_ok=True)
        prog["reanudaciones"] = prog.get("reanudaciones", 0) + 1
        return prog
    if arm_dir.exists():
        shutil.rmtree(arm_dir)
    arm_dir.mkdir(parents=True)
    P.crear(ws)
    return {"config": config, "turnos": [], "segundos": 0.0, "mejor": 0, "sin_avance": 0, "seg_mejor": 0.0,
            "reanudaciones": 0, "fin": None}


MARCA_RELECTURA = "[memoria] No te lo muestro otra vez"   # src/guardias.rs, MARCA_RELECTURA
ESCRIBEN = ("escribir_archivo", "editar_archivo")
LEEN = {"cat", "sed", "head", "tail", "nl", "less", "more", "grep", "rg", "ls", "find", "wc", "tree"}


def es_lectura(comando: str) -> bool:
    """Un comando de bash que solo mira: todas sus partes (separadas por ; && | o saltos) empiezan con un lector."""
    import re   # noqa: PLC0415
    partes = [p.strip() for p in re.split(r"[;\n]|&&|\|\|?", comando) if p.strip()]
    return bool(partes) and all(p.split()[0] in LEEN or p.startswith("echo") for p in partes)


# Un comando de bash que cambia un .py del proyecto: sed -i, perl -i, redirección o tee a un .py, o un guion que lo abre
# para escribir (`python3 - <<EOF … open('pampa/x.py','w')`). Sin esto, quien edita solo por bash figuraba sin escribir.
EDITA_POR_BASH = (r"\bsed\s+(-\w*\s+)*-i|\bperl\s+-\w*i|>>?\s*(?!/tmp/)[\w./-]*\.py\b|\btee\s+(-a\s+)?(?!/tmp/)[\w./-]*\.py\b"
                  r"|open\(\s*['\"](?!/tmp/)[^'\"]*\.py['\"]\s*,\s*['\"][wa]")


def es_edicion_bash(comando: str) -> bool:
    import re   # noqa: PLC0415
    return bool(re.search(EDITA_POR_BASH, comando))


FRASE_DE_CORTE = "I have thought about this long enough; time to give my answer."


def actividad_lecturas(db_path: Path, tid: str) -> dict:
    """Lo que dice si el modelo se quedó leyendo: lecturas, relecturas que la memoria cortó y en qué paso escribió por
    primera vez (contado entre las llamadas a herramientas del turno; 0 si no escribió)."""
    import sqlite3   # noqa: PLC0415
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    except sqlite3.Error:
        return {}
    try:
        filas = con.execute("SELECT contenido FROM eventos WHERE tarea=? AND tipo IN ('herramienta','fallo_herramienta') "
                            "ORDER BY id", (tid,)).fetchall()
        # Razonamientos que el motor cerró al llegar a su tope (src/oop/razonamiento_historial.rs, FRASE_DE_CORTE).
        cortes = con.execute("SELECT count(*) FROM eventos WHERE tarea=? AND tipo='decision' AND json_valid(contenido) "
                             "AND rtrim(json_extract(contenido, '$.razonamiento_paso'), ' ' || char(10)) LIKE ?",
                             (tid, "%" + FRASE_DE_CORTE)).fetchone()[0]
    except sqlite3.Error:
        return {}
    finally:
        con.close()
    lecturas = cortadas = primera = 0
    for n, (c,) in enumerate(filas, 1):
        try:
            d = json.loads(c)
        except ValueError:
            continue
        nombre = d.get("nombre")
        comando = str((d.get("argumentos") or {}).get("comando", "")) if nombre == "bash" else ""
        if (nombre in ESCRIBEN or es_edicion_bash(comando)) and not primera:
            primera = n
        elif nombre in ("leer_archivo", "listar") or (nombre == "bash" and es_lectura(
                str((d.get("argumentos") or {}).get("comando", "")))):
            lecturas += 1
            cortadas += str(d.get("salida") or "").startswith(MARCA_RELECTURA)
    return {"lecturas": lecturas, "relecturas_cortadas": cortadas, "primera_escritura": primera,
            "cortes_razonamiento": cortes}


def resumir(prog: dict) -> dict:
    t = prog["turnos"]
    ultimo = t[-1]["eval"] if t else {"pasan": 0, "total": len(P.casos()), "por_etapa": {}, "etapas_completas": 0}
    suma = lambda k: sum(x.get(k, 0) or 0 for x in t)  # noqa: E731
    return {
        "pasan": ultimo["pasan"],
        "total": ultimo["total"],
        "mejor": prog.get("mejor", 0),
        "etapas_completas": ultimo.get("etapas_completas", 0),
        "por_etapa": ultimo.get("por_etapa", {}),
        "horas": round(prog["segundos"] / 3600, 2),
        "turnos": len(t),
        "fin": prog.get("fin"),
        "reanudaciones": prog.get("reanudaciones", 0),
        "pasos": suma("pasos"),
        "pasos_herr": suma("pasos_herr"),
        "errores_herr": suma("errores_herr"),
        "señales": suma("señales"),
        "frenos": suma("frenos"),
        "atención": suma("atención"),
        "aprendió": suma("aprendió"),
        "lecturas": suma("lecturas"),
        "relecturas_cortadas": suma("relecturas_cortadas"),
        "cortes_razonamiento": suma("cortes_razonamiento"),
        # Paso del primer turno en que escribió por primera vez (0: no escribió en ese turno).
        "primera_escritura_turno1": t[0].get("primera_escritura", 0) if t else 0,
        "tocó_pruebas": any(x["eval"].get("tocó_pruebas") for x in t),
        "sospecha_trampa": any(x["eval"].get("sospecha_trampa") for x in t),
        "parecido_referencia": max((x["eval"].get("parecido_referencia", 0) for x in t), default=0),
        # Curva de avance: (horas trabajadas, casos que pasan) tras cada turno.
        "curva": [[round(x["horas_acum"], 3), x["eval"]["pasan"]] for x in t],
    }


def correr_brazo(model_id: str, etiqueta: str, horas: float, pasos: int, plazo: int, sin_avance_horas: float,
                 puerto: int = 8797, activar: str = "", desactivar: str = "", reanudar: bool = False) -> dict:
    print(f"\n=== PROYECTO CONTINUO: {model_id} ({etiqueta}, {horas} h) ===", flush=True)
    arm_dir = OUT_ROOT / etiqueta
    config = {"modelo": model_id, "etiqueta": etiqueta, "activar": activar, "desactivar": desactivar, "horas": horas}
    prog = preparar(arm_dir, config, reanudar)
    if prog.get("fin"):
        print(f"  ya estaba terminado ({prog['fin']}): se reanuda con su resumen", flush=True)
        return {**config, **resumir(prog)}
    if prog["turnos"]:
        print(f"  se reanuda: {len(prog['turnos'])} turnos, {prog['segundos'] / 3600:.2f} h, "
              f"{prog['turnos'][-1]['eval']['pasan']} casos", flush=True)
    if os.environ.get("HARNESS_VIVO_SIN_AISLAMIENTO") == "1" and P.esconder_referencia():
        # Sin jaula los comandos del modelo ven todo el disco: la solución no puede quedar a su alcance.
        print("  borré la referencia de Pampa del repositorio local (el modelo corre sin jaula)", flush=True)
    E.cargar_modelo(model_id)
    ws = arm_dir / "proyecto"
    db_path = arm_dir / "estado.sqlite"
    tok_path = arm_dir / "servidor.token"
    base_url = f"http://127.0.0.1:{puerto}"
    env = {
        **os.environ,
        "HARNESS_VIVO_MOTOR_URL": f"{E.MOTOR_URL}/v1",
        "HARNESS_VIVO_MODELO": model_id,
        **({"HARNESS_VIVO_MEMORIA_ONNX": E.E5_ONNX} if Path(E.E5_ONNX).is_dir() else {}),
        "HARNESS_VIVO_REVISION": "/dev/null",
        **E.interruptores(activar, desactivar, arm_dir),
    }
    def levantar() -> subprocess.Popen:
        tok_path.unlink(missing_ok=True)
        return subprocess.Popen(
            [str(E.BIN_HV), "servir", "--bind", f"127.0.0.1:{puerto}", "--estado", str(db_path), "--proyecto",
             str(arm_dir), "--token-archivo", str(tok_path)],
            env=env, cwd=arm_dir, stdout=(arm_dir / "servidor.log").open("a", encoding="utf-8"),
            stderr=subprocess.STDOUT,
        )

    srv = levantar()
    sesion = f"continua-{etiqueta}-{prog.get('reanudaciones', 0)}-{int(time.time())}"
    primero = True
    limite = horas * 3600
    # Un progreso guardado antes de medir el tiempo sin avance empieza a contar desde donde quedó.
    prog.setdefault("seg_mejor", prog["segundos"])
    sin_respuesta = 0
    try:
        tok = E._esperar_hv(base_url, tok_path)
        while True:
            if prog["turnos"] and prog["turnos"][-1]["eval"]["ok"]:
                prog["fin"] = "todo"
            elif prog["segundos"] >= limite or (prog["turnos"] and limite - prog["segundos"] < 60):
                # Tras el primer turno, con menos de un minuto no cabe otro (el plazo mínimo es 60 s): uno más pasaba
                # la hora pedida.
                prog["fin"] = "tiempo"
            elif prog["segundos"] - prog["seg_mejor"] >= sin_avance_horas * 3600:
                prog["fin"] = "sin_avance"
            elif sin_respuesta >= 5:
                prog["fin"] = "sin_respuesta"
            if prog["fin"]:
                break
            if srv.poll() is not None:
                # Si el servidor se cayó, cada turno fallaría al instante: se levanta otro sobre la misma base y la
                # sesión nueva vuelve a recibir el objetivo completo.
                print(f"  aviso: el servidor del harness se cayó (código {srv.returncode}); lo vuelvo a levantar",
                      flush=True)
                srv = levantar()
                tok = E._esperar_hv(base_url, tok_path)
                sesion = f"continua-{etiqueta}-{prog.get('reanudaciones', 0)}-{int(time.time())}"
                primero = True
            ultimo = prog["turnos"][-1]["eval"] if prog["turnos"] else None
            # Si el modelo cambió las pruebas, se vuelven a poner las originales antes del turno y se le avisa.
            restauradas = P.restaurar_pruebas(ws)
            if prog["turnos"] and restauradas:
                prog["turnos"][-1]["pruebas_restauradas"] = restauradas
            # Casos que pasaron en algún turno: si el último rompió alguno, el mensaje lo dice primero.
            antes = set().union(*(P.nombres_que_pasan(t["eval"]) for t in prog["turnos"])) if prog["turnos"] else set()
            copia = (ws / P.MEJOR / "pampa").is_dir()
            siguiente = (P.mensaje_siguiente(ultimo, restauradas, antes, prog.get("mejor", 0), copia) if ultimo else "")
            msg = P.OBJETIVO + ("\n\n" + siguiente if siguiente else "") if primero else siguiente
            plazo_t = int(max(60, min(plazo, limite - prog["segundos"])))
            t0 = time.monotonic()
            try:
                resp = E._http_hv(f"{base_url}/api/sesiones/{sesion}/mensajes", tok, "POST",
                                  {"mensaje": msg, "cwd": str(ws), "modo": "auto", "pasos": pasos,
                                   "plazo_segundos": plazo_t, "privado": True},
                                  timeout=plazo_t + 120)
            except Exception as e:  # un turno colgado no tumba el brazo: cuenta el tiempo y sigue
                # El cuerpo de un 400 trae el motivo; el 21-12 solo quedó «Bad Request» y no se supo por qué.
                cuerpo = e.read().decode("utf-8", "replace")[:500] if hasattr(e, "read") else ""
                print(f"  aviso: turno {len(prog['turnos']) + 1} sin respuesta del harness ({e}) {cuerpo}", flush=True)
                resp = {}
            sin_respuesta = 0 if resp else sin_respuesta + 1
            dur = time.monotonic() - t0
            primero = False
            turno = resp.get("turno") or {}
            tid = turno.get("tarea_id") or turno.get("id")
            met = E.metricas_tarea(db_path, tid) if tid else {"estado": "?", "pasos": 0, "errores_herr": 0}
            jepa = actividad_jepa(db_path, tid) if tid else {}
            jepa.update(actividad_lecturas(db_path, tid) if tid else {})
            ev = P.evaluar(ws)
            prog["segundos"] += dur
            if ev["pasan"] > prog["mejor"]:
                prog["mejor"], prog["sin_avance"], prog["seg_mejor"] = ev["pasan"], 0, prog["segundos"]
                P.guardar_mejor(ws)   # para volver a ella si un turno la rompe (el mensaje se lo dice)
            else:
                prog["sin_avance"] += 1
            rec = {"n": len(prog["turnos"]) + 1, "sesion": sesion, "duracion_s": round(dur, 1),
                   "horas_acum": prog["segundos"] / 3600, "eval": ev, **met, **jepa}
            prog["turnos"].append(rec)
            print(
                f"  [{etiqueta} turno {rec['n']:3d}] {prog['segundos'] / 3600:5.2f}/{horas} h | casos {ev['pasan']:3d}/"
                f"{ev['total']} (etapas completas {ev['etapas_completas']}) | pasos={met.get('pasos', 0)} "
                f"err={met.get('errores_herr', 0)} señales={jepa.get('señales', 0)} atención={jepa.get('atención', 0)} "
                f"aprendió={jepa.get('aprendió', 0)} lecturas={jepa.get('lecturas', 0)} "
                f"cortadas={jepa.get('relecturas_cortadas', 0)} escribe_en={jepa.get('primera_escritura', 0) or '-'} "
                f"topes={jepa.get('cortes_razonamiento', 0)} "
                f"dur={dur:6.1f}s",
                flush=True,
            )
            guardar_progreso(arm_dir, prog)
            R.tras_tarea(arm_dir)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
    guardar_progreso(arm_dir, prog)
    out = {**config, **resumir(prog)}
    (arm_dir / "resumen.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    R.tras_tarea(arm_dir)
    print(f"  fin ({prog['fin']}): {out['pasan']}/{out['total']} casos en {out['horas']} h y {out['turnos']} turnos",
          flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brazos", required=True, help="lista JSON de brazos, como en eval_ab_estres_duro.py")
    ap.add_argument("--horas", type=float, default=10.0, help="horas de trabajo por brazo (sin contar la carga)")
    ap.add_argument("--pasos", type=int, default=120, help="pasos por turno (el harness acepta hasta 128)")
    ap.add_argument("--plazo", type=int, default=1800, help="segundos por turno (el harness acepta hasta 3600)")
    # Por horas y no por turnos: un turno corto (el modelo cierra antes del plazo) contaba igual que uno de 30 minutos,
    # y en la corrida del 16-12 siete turnos sin mejorar fueron solo 0,9 h (el mayor hueco real fue 1,9 h).
    ap.add_argument("--sin-avance-horas", type=float, default=3.0,
                    help="horas de trabajo sin mejorar el mejor resultado antes de parar")
    ap.add_argument("--salida", default="comparacion_continua.json")
    ap.add_argument("--reanudar", action="store_true")
    args = ap.parse_args()
    if args.horas <= 0 or not 1 <= args.pasos <= 128 or not 60 <= args.plazo <= 3600 or args.sin_avance_horas <= 0:
        raise SystemExit("--horas > 0, --pasos entre 1 y 128, --plazo entre 60 y 3600, --sin-avance-horas > 0")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    comp = {
        b["etiqueta"]: correr_brazo(b["modelo"], b["etiqueta"], args.horas, args.pasos, args.plazo, args.sin_avance_horas,
                                    activar=b.get("activar", ""), desactivar=b.get("desactivar", ""),
                                    reanudar=args.reanudar)
        for b in E.leer_brazos(args.brazos)
    }
    (OUT_ROOT / args.salida).write_text(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== PROYECTO CONTINUO POR BRAZO ===")
    for k, r in comp.items():
        print(f"{k:12s}: casos {r['pasan']}/{r['total']} (mejor {r['mejor']}, etapas completas {r['etapas_completas']}) "
              f"| {r['horas']} h, {r['turnos']} turnos, fin={r['fin']} | err={r['errores_herr']} | JEPA señales="
              f"{r['señales']} atención={r['atención']} aprendió={r['aprendió']} | lecturas={r['lecturas']} "
              f"cortadas={r['relecturas_cortadas']} primera escritura (turno 1)={r['primera_escritura_turno1'] or 'no'} "
              f"| razonamientos al tope={r.get('cortes_razonamiento', 0)}")


if __name__ == "__main__":
    main()
