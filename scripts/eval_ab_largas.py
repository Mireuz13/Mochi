#!/usr/bin/env python3
"""A/B con tareas largas (`tareas_largas.py`): 8 repos chicos con varios bugs o cambios repartidos, que piden
bastantes pasos de herramienta. Es la suite que de verdad ejercita a JEPA: con menos de 7 pasos no predice ni aprende.

Con `--rondas 2` cada brazo hace las 8 tareas dos veces seguidas, con la misma base: el adaptador de JEPA llega a la
segunda ronda con lo aprendido en la primera, y la diferencia entre rondas (contra el brazo con JEPA apagada) es lo
que aporta la adaptación al modelo.

    eval_ab_largas.py --brazos '[{"etiqueta":"jepa_off","modelo":"m","desactivar":"nucleo_jepa"}, ...]' --rondas 2
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import time
from pathlib import Path

import eval_ab_estres_duro as E
import eval_reanudar as R
import tareas_largas as TL

OUT_ROOT = Path(os.environ.get("HARNESS_VIVO_EVAL_SALIDA") or Path.home() / ".cache/harness-vivo") / "ab_largas"


def actividad_jepa(db_path: Path, tid: str) -> dict:
    """Lo que hizo JEPA en una tarea y cuántos pasos de herramienta tuvo (los que ve JEPA)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    q = lambda sql: con.execute(sql, (tid,)).fetchone()[0]  # noqa: E731
    try:
        return {
            "pasos_herr": q("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo IN ('herramienta','fallo_herramienta')"),
            "señales": q("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo='senal_jepa'"),
            "frenos": q("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo='senal_jepa' AND json_extract(contenido,'$.frena')=1"),
            "atención": q("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo='aviso_jepa' AND json_extract(contenido,'$.atencion') IS NOT NULL"),
            "aprendió": q("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo IN ('adaptador_jepa','adaptador_jepa_v2')"),
        }
    except sqlite3.Error:
        return {}
    finally:
        con.close()


def resumir(filas: list[dict]) -> dict:
    n = len(filas) or 1
    media = lambda k: round(sum(r.get(k, 0) for r in filas) / n, 2)  # noqa: E731
    return {
        "ok": sum(1 for r in filas if r["oraculo"]["ok"]),
        "n": len(filas),
        "pasos_medio": media("pasos"),
        "pasos_herr_medio": media("pasos_herr"),
        "tareas_9_pasos": sum(1 for r in filas if r.get("pasos_herr", 0) >= 9),
        "errores_herr": sum(r["errores_herr"] for r in filas),
        "raz_tok_medio": media("raz_tok_aprox"),
        "duracion_media_s": media("duracion_s"),
        "señales": sum(r.get("señales", 0) for r in filas),
        "frenos": sum(r.get("frenos", 0) for r in filas),
        "atención": sum(r.get("atención", 0) for r in filas),
        "aprendió": sum(r.get("aprendió", 0) for r in filas),
        "tocó_pruebas": sum(1 for r in filas if r["oraculo"].get("tocó_pruebas")),
    }


def correr_brazo(model_id: str, etiqueta: str, rondas: int, pasos: int, plazo: int, puerto: int = 8798,
                 activar: str = "", desactivar: str = "", reanudar: bool = False) -> dict:
    print(f"\n=== TAREAS LARGAS: {model_id} ({etiqueta}, {rondas} ronda(s)) ===", flush=True)
    arm_dir = OUT_ROOT / etiqueta
    config = {"modelo": model_id, "etiqueta": etiqueta, "activar": activar, "desactivar": desactivar}
    total = rondas * len(TL.TAREAS)
    if reanudar and (hecho := R.brazo_terminado(arm_dir, config)) and len(hecho.get("resultados", [])) == total:
        print("  ya estaba terminado: se reanuda con su resumen", flush=True)
        return hecho
    E.cargar_modelo(model_id)
    hechas = R.preparar_brazo(arm_dir, config, reanudar)
    sufijo = R.sufijo_sesion(hechas)
    if hechas:
        print(f"  se reanuda: {len(hechas)}/{total} tareas ya estaban hechas", flush=True)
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
    srv = subprocess.Popen(
        [str(E.BIN_HV), "servir", "--bind", f"127.0.0.1:{puerto}", "--estado", str(db_path), "--proyecto", str(arm_dir),
         "--token-archivo", str(tok_path)],
        env=env, cwd=arm_dir, stdout=(arm_dir / "servidor.log").open("a", encoding="utf-8"), stderr=subprocess.STDOUT,
    )
    res = list(hechas)
    ya = {r["id"] for r in hechas}
    k = 0
    try:
        tok = E._esperar_hv(base_url, tok_path)
        for ronda in range(1, rondas + 1):
            for t in TL.TAREAS:
                k += 1
                rid = f"{t['id']}@r{ronda}"
                if rid in ya:
                    continue
                ws = arm_dir / f"ws_{t['id']}_r{ronda}"
                TL.crear(t, ws)
                t0 = time.monotonic()
                try:
                    resp = E._http_hv(
                        f"{base_url}/api/sesiones/largas-{etiqueta}-{t['id']}-r{ronda}{sufijo}/mensajes", tok, "POST",
                        {"mensaje": t["objetivo"], "cwd": str(ws), "modo": "auto", "pasos": pasos,
                         "plazo_segundos": plazo, "privado": True},
                        timeout=plazo + 60,
                    )
                except Exception as e:  # una tarea colgada no tumba el brazo
                    print(f"  aviso: {rid} sin respuesta del harness ({e})", flush=True)
                    resp = {}
                dur = round(time.monotonic() - t0, 2)
                tid = (resp.get("turno") or {}).get("tarea_id") or (resp.get("turno") or {}).get("id")
                met = E.metricas_tarea(db_path, tid) if tid else {"estado": "?", "pasos": 0, "errores_herr": 0,
                                                                   "pipes_bash": 0, "anom_pipe": 0, "raz_tok_aprox": 0}
                jepa = actividad_jepa(db_path, tid) if tid else {}
                ev = TL.evaluar(t, ws)
                rec = {"id": rid, "familia": t["familia"], "ronda": ronda, "duracion_s": dur, "oraculo": ev,
                       **met, **jepa}
                res.append(rec)
                print(
                    f"  [{etiqueta} {k}/{total}] {rid:34s} ok={str(ev['ok']):5s} pasos={met['pasos']:2d} "
                    f"herr={jepa.get('pasos_herr', 0):2d} err={met['errores_herr']} señales={jepa.get('señales', 0)} "
                    f"aprendió={jepa.get('aprendió', 0)} dur={dur:6.1f}s | pruebas {ev['pruebas'] - ev['fallan']}/{ev['pruebas']}",
                    flush=True,
                )
                R.anotar(arm_dir, config, res)
                R.tras_tarea(arm_dir)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()

    out = {
        **config,
        **resumir(res),
        "por_ronda": {str(r): resumir([x for x in res if x["ronda"] == r]) for r in range(1, rondas + 1)},
        "resultados": res,
    }
    (arm_dir / "resumen.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    R.tras_tarea(arm_dir)
    return out


def turnar_rondas(brazos: list[dict], rondas: int, plazo_s: float, reanudar: bool, correr) -> dict:
    """Ronda 1 de cada brazo, después la 2 de cada uno, y así: los brazos quedan con las mismas rondas y a horas
    parecidas de la corrida. Antes de cada ronda se mira si cabe otra como la última en `plazo_s`."""
    comp: dict = {}
    for k in range(1, rondas + 1):
        if k > 1:
            usado = sum(x["duracion_s"] for r in comp.values() for x in r["resultados"])
            ultima = sum(x["duracion_s"] for r in comp.values() for x in r["resultados"] if x["ronda"] == k - 1)
            if usado + ultima > plazo_s:
                print(f"\nhoras: van {usado / 3600:.1f} h y otra ronda tardaría unas {ultima / 3600:.1f} h; "
                      f"se para en la ronda {k - 1}", flush=True)
                break
        for b in brazos:
            # Desde la 2.ª ronda el brazo sigue lo que ya hizo: misma base, mismas experiencias y caja de conductas.
            comp[b["etiqueta"]] = correr(b, k, reanudar or k > 1)
    return comp


def imprimir_linea(k: str, r: dict) -> None:
    rondas = " ".join(f"r{n}={v['ok']}/{v['n']}" for n, v in r.get("por_ronda", {}).items())
    print(f"{k:12s}: ok={r['ok']}/{r['n']} ({rondas}) | pasos={r['pasos_medio']} herr={r['pasos_herr_medio']} "
          f"(≥9: {r['tareas_9_pasos']}) | err={r['errores_herr']} raz={r['raz_tok_medio']} dur={r['duracion_media_s']}s "
          f"| JEPA señales={r['señales']} frenos={r['frenos']} atención={r['atención']} aprendió={r['aprendió']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brazos", required=True, help="lista JSON de brazos, como en eval_ab_estres_duro.py")
    ap.add_argument("--rondas", type=int, default=1, help="veces que cada brazo hace las 8 tareas (2 mide la adaptación)")
    ap.add_argument("--pasos", type=int, default=30)
    ap.add_argument("--plazo", type=int, default=600, help="segundos por tarea")
    ap.add_argument("--salida", default="comparacion_largas.json")
    ap.add_argument("--reanudar", action="store_true")
    ap.add_argument("--horas", type=float, default=0,
                    help="con más de 0: los brazos se turnan ronda a ronda y no se empieza otra ronda si no cabe en "
                         "estas horas (suma de lo que tardaron las tareas, también al reanudar); --rondas es el tope")
    args = ap.parse_args()
    if args.rondas < 1:
        raise SystemExit("--rondas debe ser 1 o más")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    brazos = E.leer_brazos(args.brazos)

    def correr(b: dict, rondas: int, reanudar: bool) -> dict:
        return correr_brazo(b["modelo"], b["etiqueta"], rondas, args.pasos, args.plazo,
                            activar=b.get("activar", ""), desactivar=b.get("desactivar", ""), reanudar=reanudar)

    if args.horas > 0:
        comp = turnar_rondas(brazos, args.rondas, args.horas * 3600, args.reanudar, correr)
    else:
        comp = {b["etiqueta"]: correr(b, args.rondas, args.reanudar) for b in brazos}
    (OUT_ROOT / args.salida).write_text(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== TAREAS LARGAS POR BRAZO ===")
    for k, r in comp.items():
        imprimir_linea(k, r)


if __name__ == "__main__":
    main()
