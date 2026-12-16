"""Reanudar una suite de evaluación por tareas (lo usan eval_ab_estres_duro.py y eval_ab_hpd7_vs_hpd8.py).

Cada brazo deja en su carpeta `progreso.json` con las tareas terminadas. Con `--reanudar`, un brazo que ya tiene
`resumen.json` con la misma configuración no se vuelve a correr, y uno a medias sigue desde la primera tarea que no
terminó: se conserva su base de estado (el adaptador de JEPA sigue aprendiendo donde iba) y se rehacen sus espacios de
trabajo. Sin `--reanudar` todo funciona como antes: el brazo empieza de cero.

Tras cada tarea, si `HARNESS_VIVO_EVAL_TRAS_TAREA` trae un comando, se ejecuta con la carpeta del brazo como último
argumento y se espera a que termine (el cuaderno de Colab lo usa para guardar en Drive entre tareas).
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

PROGRESO = "progreso.json"
CLAVES = ("modelo", "etiqueta", "activar", "desactivar")


def _misma_config(dato: dict, config: dict) -> bool:
    return all((dato.get(k) or "") == (config.get(k) or "") for k in CLAVES)


def brazo_terminado(arm_dir: Path, config: dict) -> dict | None:
    """El resumen de un brazo ya completo con esta configuración, o None."""
    try:
        resumen = json.loads((arm_dir / "resumen.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return resumen if _misma_config(resumen, config) else None


def preparar_brazo(arm_dir: Path, config: dict, reanudar: bool) -> list[dict]:
    """Deja lista la carpeta del brazo y devuelve las tareas ya terminadas (vacía si empieza de cero)."""
    if reanudar:
        try:
            prog = json.loads((arm_dir / PROGRESO).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prog = None
        if prog and _misma_config(prog.get("config", {}), config) and prog.get("hechas"):
            # Los espacios de trabajo se rehacen todos (el de la tarea que se cortó quedó a medias); la base y los
            # logs se quedan. El token viejo sobraría: el servidor nuevo escribe otro.
            for ws in arm_dir.glob("ws_*"):
                shutil.rmtree(ws)
            (arm_dir / "servidor.token").unlink(missing_ok=True)
            (arm_dir / "resumen.json").unlink(missing_ok=True)
            return list(prog["hechas"])
    if arm_dir.exists():
        shutil.rmtree(arm_dir)
    arm_dir.mkdir(parents=True)
    return []


def anotar(arm_dir: Path, config: dict, hechas: list[dict]) -> None:
    tmp = arm_dir / (PROGRESO + ".tmp")
    tmp.write_text(json.dumps({"config": config, "hechas": hechas}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, arm_dir / PROGRESO)


def sufijo_sesion(hechas_al_empezar: list[dict]) -> str:
    """Al reanudar, la tarea que se cortó pudo dejar su sesión a medias en la base: la nueva va con otro id."""
    return f"-r{int(time.time())}" if hechas_al_empezar else ""


def tras_tarea(arm_dir: Path) -> None:
    cmd = os.environ.get("HARNESS_VIVO_EVAL_TRAS_TAREA", "").strip()
    if not cmd:
        return
    r = subprocess.run([*shlex.split(cmd), str(arm_dir)])
    if r.returncode:
        print(f"aviso: el comando tras la tarea terminó con código {r.returncode}", flush=True)
