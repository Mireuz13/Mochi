#!/usr/bin/env python3
"""La corrida larga del cuaderno de Colab, en segundo plano y por partes.

El cuaderno la lanza (`lanzar`) y la mira (`estado`). Corre en su propia sesión, así que sigue aunque se cierre la
pestaña, se interrumpa la celda o se reinicie el kernel, mientras el entorno de Colab siga vivo. Si el entorno se
pierde, la siguiente corrida con los mismos ajustes y el mismo commit sigue desde la última tarea guardada en Drive.

Dónde queda cada cosa:
  /content/corrida/estado.json      pasos, avance y errores (lo lee `estado`)
  /content/corrida/corrida.log      lo que va haciendo; cada paso tiene además su propio log
  /content/resultados/<sello>/      resultados de la corrida; se copian a Drive, a CARPETA_DRIVE_RESULTADOS/<sello>/

Drive: sin Bubblewrap el modelo corre sin jaula, así que Drive solo se monta mientras no corre nada: tras cada tarea la
corrida se pausa entera, monta Drive, copia lo nuevo, lo desmonta y sigue. El primer montaje lo hace el cuaderno,
porque pide permiso en el navegador; los siguientes usan ese mismo permiso. Si no se puede montar desde aquí, lo
dice `estado` y la celda de estado del cuaderno guarda por su cuenta.

Subcomandos: lanzar, estado, pausar, reanudar, guardar, tablas, detener; `correr` y `sincronizar` los usa la corrida.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import glob
import io
import json
import os
import shutil
import signal
import sqlite3
import socket
import subprocess
import sys
import tarfile
import time
import traceback

CONTENT = os.environ.get("CORRIDA_CONTENT", "/content")
DIR = os.path.join(CONTENT, "corrida")
ESTADO = os.path.join(DIR, "estado.json")
CANDADO = os.path.join(DIR, "candado")
CANDADO_DRIVE = os.path.join(DIR, "candado-drive")
PAUSA = os.path.join(DIR, "pausa.json")              # la puso el cuaderno (`pausar`)
PAUSA_DRIVE = os.path.join(DIR, "pausa-drive.json")  # la puso la corrida misma, mientras guarda en Drive
DRIVE_INFO = os.path.join(DIR, "drive.json")
LOG = os.path.join(DIR, "corrida.log")
RESULTADOS = os.path.join(CONTENT, "resultados")
PUNTO_DRIVE = os.path.join(CONTENT, "drive")
# Solo para probar fuera de Colab: una carpeta que hace de Drive; "montar" la enlaza en PUNTO_DRIVE.
DRIVE_FALSO = os.environ.get("CORRIDA_DRIVE_FALSO", "")
HOME = os.path.expanduser("~")
BASE_EVAL = os.path.join(HOME, ".cache", "harness-vivo")
SUBS_EVAL = ("ab_estres_duro", "ab_hpd7_vs_hpd8", "ab_largas", "ab_continua")
ESTE = os.environ.get("CORRIDA_SCRIPT") or os.path.abspath(__file__)   # otro solo en las pruebas

AJUSTES = {
    "mochi": os.path.join(HOME, "mochi"),
    "url_mochi": "https://github.com/Mireuz13/Mochi.git",
    "rama_mochi": "main",
    "rama_base": "main",
    "comparar_con_main": True,
    "suites_main": ["estres", "largas"],
    "drive_modelos": os.path.join(PUNTO_DRIVE, "MyDrive", "modelos"),
    "drive_resultados": os.path.join(PUNTO_DRIVE, "MyDrive", "harness-vivo-colab"),
    "modelo_a": "qwen4-hpd7",
    "modelo_b": "qwen4-hpd8-auto",
    "tabla_ngram_drive": "",
    "permitir_sin_aislamiento": True,
    "correr_ab_pareado": True,
    "correr_estres_duro": True,
    "correr_tests_rust": True,
    "correr_tests_python": True,
    "correr_ab_jepa": True,
    "modelo_jepa": "qwen4-hpd8-auto",
    "suites_jepa": ["largas", "estres"],
    "rondas_largas": 2,      # 2: la segunda ronda llega con lo que JEPA aprendió en la primera
    "pasos_largas": 30,
    "plazo_largas_s": 600,
    "horas_largas": 0,       # >0: en el A/B de JEPA los brazos se turnan ronda a ronda hasta estas horas (rondas_largas es el tope)
    "brazos_jepa": {},
    # Proyecto continuo: una sola sesión escribe un intérprete durante horas (scripts/eval_continua.py).
    "correr_continua": False,
    "horas_continua": 10,         # horas de trabajo por brazo, sin contar la preparación
    "pasos_continua": 120,        # pasos por turno (el harness acepta hasta 128)
    "plazo_continua_s": 1800,     # segundos por turno; tras cada turno se guarda en Drive
    "sin_avance_horas_continua": 3,  # horas de trabajo sin pasar más casos antes de parar
    "brazos_continua": {"rama": {}},
    "correr_repaso_jepa": True,
    "drive_trazas": "",
    "drive_e5": "",
    "carga_timeout_s": 900,
    "polystrata_url": "https://github.com/VecSzn/PolyStrata.git",
    "polystrata_commit": "533952f73f10e72040943b133f86e590b7c633dc",
    "guardar_en_drive": True,
    "guardar_cada_min": 0,      # 0 = tras cada tarea
    "reanudar": True,
    "apt": True,
    "guiones": {"estres": "scripts/eval_ab_estres_duro.py", "pareado": "scripts/eval_ab_hpd7_vs_hpd8.py",
                "largas": "scripts/eval_ab_largas.py", "continua": "scripts/eval_continua.py"},
}
# Lo que tiene que coincidir para seguir una corrida anterior en vez de empezar otra.
CLAVES_REANUDAR = ("rama_mochi", "rama_base", "comparar_con_main", "suites_main", "modelo_a", "modelo_b",
                   "correr_ab_pareado", "correr_estres_duro", "correr_ab_jepa", "modelo_jepa", "suites_jepa",
                   "brazos_jepa", "drive_e5", "rondas_largas", "pasos_largas", "plazo_largas_s", "horas_largas", "correr_continua",
                   "horas_continua", "pasos_continua", "plazo_continua_s", "sin_avance_horas_continua", "brazos_continua")

SUITES = ("ab_pareado", "estres_duro", "jepa_largas", "jepa_estres", "jepa_pareado", "main_estres", "rama_estres",
          "main_largas", "rama_largas", "main_pareado", "rama_pareado", "continua")
PASOS = ("sistema", "compilar", "compilar_main", "pruebas", "modelos", "polystrata", "servidor", *SUITES,
         "tablas", "repaso_jepa", "empaquetar")
NOMBRES = {
    "sistema": "Paquetes y prueba de Bubblewrap",
    "compilar": "Compilar harness-vivo",
    "compilar_main": "Compilar harness-vivo de main",
    "pruebas": "Pruebas de Rust y Python",
    "modelos": "Copiar los modelos de Drive al disco",
    "polystrata": "Compilar PolyStrata y registrar los modelos",
    "servidor": "Levantar el servidor de PolyStrata",
    "ab_pareado": "A/B entre modelos, 16 tareas",
    "estres_duro": "A/B entre modelos, estrés",
    "jepa_largas": "A/B de JEPA, tareas largas",
    "jepa_estres": "A/B de JEPA, estrés",
    "jepa_pareado": "A/B de JEPA, 16 tareas",
    "main_estres": "Harness de main, estrés",
    "rama_estres": "Harness de la rama, estrés",
    "main_largas": "Harness de main, tareas largas",
    "rama_largas": "Harness de la rama, tareas largas",
    "main_pareado": "Harness de main, 16 tareas",
    "rama_pareado": "Harness de la rama, 16 tareas",
    "continua": "Proyecto continuo (intérprete de Pampa)",
    "tablas": "Tablas",
    "repaso_jepa": "Repaso de JEPA",
    "empaquetar": "Juntar los resultados",
}
LOGS_CONTENT = ("cargo_test.log", "python_test.log", "polystrata-server.log", *(f"{s}.log" for s in SUITES))
TABLAS = ("tabla_brazos.csv", "tabla_repaso_jepa.csv", "jepa_repaso.json")
ARCHIVOS_COMP = ("comparacion_estres.json", "comparacion.json", "comparacion_jepa.json", "comparacion_main.json",
                 "comparacion_rama.json", "comparacion_continua.json")
SUITE_DE = {"ab_estres_duro": "estrés", "ab_hpd7_vs_hpd8": "pareado", "ab_largas": "largas", "ab_continua": "continuo"}


class Fallo(Exception):
    """Un paso falló; si el paso es crítico la corrida se detiene."""


class Saltar(Exception):
    """El paso no aplica con estos ajustes."""


class Abortar(Exception):
    """Algo que no deja seguir con seguridad (Drive montado mientras corre el modelo sin jaula)."""


class Detenida(BaseException):
    """La detuvo `detener` (SIGTERM)."""


# ---------------------------------------------------------------- utilidades

def ahora() -> float:
    return time.time()


def leer_json(ruta, defecto=None):
    try:
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return defecto


def escribir_json(ruta, dato) -> None:
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = f"{ruta}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dato, f, ensure_ascii=False, indent=1)
    os.replace(tmp, ruta)


def sh(cmd, log, cwd=None, env=None, check=True):
    """Corre `cmd` (lista, o texto para la shell) agregando su salida a `log`."""
    shell = isinstance(cmd, str)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {cmd if shell else ' '.join(map(str, cmd))}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=cwd, env=env, shell=shell, stdout=f, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL)
    if check and r.returncode:
        raise Fallo(f"terminó con código {r.returncode}; la salida está en {log}")
    return r.returncode


def cola(ruta, n=3, ancho=220) -> list[str]:
    try:
        with open(ruta, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            lineas = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    lineas = [l.rstrip() for l in lineas if l.strip()]
    return [l[:ancho] for l in lineas[-n:]]


def duracion(s) -> str:
    s = int(max(0, s))
    if s < 90:
        return f"{s} s"
    m = s // 60
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def git_sha(repo, corto=False) -> str:
    r = subprocess.run(["git", "-C", repo, "rev-parse", *(["--short"] if corto else []), "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def equipo() -> str:
    """La GPU (nombre y memoria) y la RAM del entorno, para saber después en qué máquina corrió."""
    partes = []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        partes += [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        with open("/proc/meminfo") as f:
            kb = int(f.readline().split()[1])
        partes.append(f"RAM {kb / 2**20:.0f} GiB")
    except (OSError, ValueError, IndexError):
        pass
    return " · ".join(partes) or "desconocido"


def sha_remoto(url, rama) -> str:
    r = subprocess.run(["git", "ls-remote", url, f"refs/heads/{rama}"], capture_output=True, text=True, timeout=60)
    return r.stdout.split()[0] if r.returncode == 0 and r.stdout.strip() else ""


def tomar_candado(ruta=CANDADO, esperar=False):
    os.makedirs(DIR, exist_ok=True)
    f = open(ruta, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if esperar else fcntl.LOCK_NB))
    except BlockingIOError:
        f.close()
        return None
    return f


def corrida_activa() -> bool:
    if not os.path.isdir(DIR):
        return False
    f = tomar_candado()
    if f is None:
        return True
    f.close()
    return False


# ---------------------------------------------------------------- procesos

def descendientes(raiz: int) -> list[int]:
    hijos: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        hijos.setdefault(ppid, []).append(int(d))
    fuera, pila = [], [raiz]
    while pila:
        for h in hijos.get(pila.pop(), []):
            fuera.append(h)
            pila.append(h)
    return fuera


def vivo(pid) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, TypeError):
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def pausar_arbol(raiz: int) -> list[int]:
    """Detiene (SIGSTOP) todo lo que cuelga de la corrida, salvo este proceso y lo que él lance después."""
    pausados: list[int] = []
    yo = os.getpid()
    for _ in range(5):
        fuera = {yo} if yo == raiz else {yo, *descendientes(yo)}
        nuevos = [p for p in descendientes(raiz) if p not in fuera and p not in pausados]
        if not nuevos:
            break
        for p in nuevos:
            try:
                os.kill(p, signal.SIGSTOP)
                pausados.append(p)
            except ProcessLookupError:
                pass
    return pausados


def seguir_pids(pids) -> None:
    for p in pids:
        try:
            os.kill(p, signal.SIGCONT)
        except ProcessLookupError:
            pass


def terminar_arbol(raiz: int, incluir_raiz=False) -> None:
    pids = descendientes(raiz) + ([raiz] if incluir_raiz else [])
    seguir_pids(pids)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in pids:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        limite = ahora() + 8
        while ahora() < limite and any(vivo(p) for p in pids):
            time.sleep(0.2)


# ---------------------------------------------------------------- Drive

def puerto_libre(desde=8090, hasta=8199) -> int:
    """Un puerto que nadie escucha en ninguna dirección (en Colab el 8080 ya lo ocupa otro servicio)."""
    for p in range(desde, hasta + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", p))
                return p
            except OSError:
                continue
    raise Fallo(f"no encontré un puerto libre entre {desde} y {hasta}")


def drive_montado() -> bool:
    if DRIVE_FALSO:
        return os.path.islink(PUNTO_DRIVE)
    try:
        salida = subprocess.run(["/bin/mount"], capture_output=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        salida = b""
    return b"type fuse.drive" in salida or os.path.ismount(PUNTO_DRIVE)


def montar_drive() -> None:
    if DRIVE_FALSO:
        if not os.path.islink(PUNTO_DRIVE):
            if os.path.isdir(PUNTO_DRIVE) and not os.listdir(PUNTO_DRIVE):
                os.rmdir(PUNTO_DRIVE)
            os.symlink(DRIVE_FALSO, PUNTO_DRIVE)
        return
    from google.colab import _message, drive   # noqa: PLC0415  (solo existe en Colab)
    # El permiso lo dio el cuaderno al montar Drive la primera vez; aquí no hay navegador al que pedírselo.
    _message.blocking_request = lambda *a, **k: None
    with contextlib.redirect_stdout(io.StringIO()):   # «Mounted at …» llenaba los registros de las suites
        drive.mount(PUNTO_DRIVE, timeout_ms=60000)
    if not drive_montado():
        raise Fallo("Drive no quedó montado")


def desmontar_drive() -> None:
    if DRIVE_FALSO:
        if os.path.islink(PUNTO_DRIVE):
            os.unlink(PUNTO_DRIVE)
        return
    try:
        from google.colab import drive   # noqa: PLC0415
        drive.flush_and_unmount()
    except Exception as ex:   # noqa: BLE001
        print("flush_and_unmount:", ex, flush=True)
    for cmd in (["fusermount", "-u", PUNTO_DRIVE], ["umount", PUNTO_DRIVE], ["umount", "-l", PUNTO_DRIVE]):
        if not drive_montado():
            break
        subprocess.run(cmd, capture_output=True)
    if drive_montado():
        raise Abortar("Drive sigue montado y no lo pude desmontar")


def copiar_si_cambio(src, dst) -> bool:
    try:
        a = os.stat(src)
        b = os.stat(dst)
        if a.st_size == b.st_size and int(a.st_mtime) <= int(b.st_mtime):
            return False
    except FileNotFoundError:
        pass
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return True


def copiar_arbol(src, dst) -> int:
    n = 0
    for raiz, _dirs, archivos in os.walk(src):
        for a in archivos:
            origen = os.path.join(raiz, a)
            n += copiar_si_cambio(origen, os.path.join(dst, os.path.relpath(origen, src)))
    return n


def copiar_base(src, dst) -> None:
    """Copia coherente de una base SQLite aunque tenga WAL."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    origen = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
    try:
        destino = sqlite3.connect(tmp)
        origen.backup(destino)
        destino.close()
    finally:
        origen.close()
    os.replace(tmp, dst)


# ---------------------------------------------------------------- resultados locales

def sello_de(e) -> str:
    return e["sello"]


def carpeta_local(e) -> str:
    return os.path.join(RESULTADOS, sello_de(e))


def carpeta_drive(e) -> str:
    return os.path.join(e["ajustes"]["drive_resultados"], sello_de(e))


def actualizar_local(e, final=False) -> str:
    """Pone al día /content/resultados/<sello>: lo que sirve para reanudar y para leer los resultados."""
    dest = carpeta_local(e)
    os.makedirs(dest, exist_ok=True)
    estado_actual = leer_json(ESTADO) or e
    escribir_json(os.path.join(dest, "estado.json"), estado_actual)
    escribir_json(os.path.join(dest, "version.json"), {
        "sello": sello_de(e), "commits": e.get("commits", {}), "rama": e["ajustes"]["rama_mochi"],
        "base": e["ajustes"]["rama_base"], "sin_aislamiento": e.get("sin_aislamiento"),
        "modelos": e.get("modelos", []), "final": final})
    for sub in SUBS_EVAL:
        d = os.path.join(BASE_EVAL, sub)
        if not os.path.isdir(d):
            continue
        for raiz, dirs, archivos in os.walk(d):
            # Los espacios de trabajo ws_* se rehacen; el del proyecto continuo (proyecto/) se guarda, sin cachés.
            dirs[:] = [x for x in dirs if not x.startswith("ws_") and x not in ("__pycache__", ".venv", "venv", "node_modules")]
            for a in archivos:
                if a.endswith((".token", "-wal", "-shm", ".tmp")):
                    continue
                origen = os.path.join(raiz, a)
                rel = os.path.relpath(origen, BASE_EVAL)
                if a.endswith(".sqlite"):
                    copiar_base(origen, os.path.join(dest, "eval", rel))
                else:
                    copiar_si_cambio(origen, os.path.join(dest, "eval", rel))
        if final:
            with tarfile.open(os.path.join(dest, f"{sub}.tar.gz"), "w:gz") as t:
                t.add(d, arcname=sub)
    for nombre in os.listdir(CONTENT):
        ruta = os.path.join(CONTENT, nombre)
        if os.path.isfile(ruta) and (nombre in LOGS_CONTENT or (nombre.startswith("setup-") and nombre.endswith(".log"))):
            copiar_si_cambio(ruta, os.path.join(dest, "logs", "content", nombre))
        if os.path.isfile(ruta) and nombre in TABLAS:
            copiar_si_cambio(ruta, os.path.join(dest, nombre))
    for ruta in glob.glob(os.path.join(DIR, "*.log")):
        copiar_si_cambio(ruta, os.path.join(dest, "logs", "corrida", os.path.basename(ruta)))
    return dest


def restaurar(desde) -> None:
    """Trae de una carpeta de resultados (Drive o local) lo necesario para seguir: bases, avances y logs."""
    ev = os.path.join(desde, "eval")
    if os.path.isdir(ev):
        copiar_arbol(ev, BASE_EVAL)
    lc = os.path.join(desde, "logs", "content")
    if os.path.isdir(lc):
        copiar_arbol(lc, CONTENT)
    lr = os.path.join(desde, "logs", "corrida")
    if os.path.isdir(lr):
        for ruta in glob.glob(os.path.join(lr, "*.log")):
            if os.path.basename(ruta) != "corrida.log":
                shutil.copy2(ruta, os.path.join(DIR, os.path.basename(ruta)))


# ---------------------------------------------------------------- guardar en Drive

def sincronizar(motivo: str, forzar=False) -> str:
    """Guarda en Drive lo nuevo. Sin jaula, pausa la corrida entera mientras Drive está montado."""
    e = leer_json(ESTADO)
    if not e or not e["ajustes"].get("guardar_en_drive", True):
        return "apagado"
    info = leer_json(DRIVE_INFO, {})
    cada = e["ajustes"].get("guardar_cada_min", 0)
    if not forzar and motivo == "tarea" and cada and ahora() - info.get("ok_en", 0) < cada * 60:
        return "pronto"
    if not forzar and info.get("fallos_seguidos", 0) >= 2:
        # Montar Drive desde aquí no funcionó dos veces seguidas: no sigo pausando cada tarea para nada.
        return "falló: desde segundo plano no pude montar Drive; guarda la celda de estado"
    candado = tomar_candado(CANDADO_DRIVE, esperar=True)
    if leer_json(PAUSA):
        candado.close()
        return "en pausa por el cuaderno: guarda él"
    t0 = ahora()
    sin = bool(e.get("sin_aislamiento"))
    ya_montado = drive_montado()
    pausados: list[int] = []
    resultado, error = "ok", None
    try:
        if sin and not ya_montado and vivo(e.get("pid")):
            pausados = pausar_arbol(e["pid"])
            escribir_json(PAUSA_DRIVE, {"pids": pausados, "desde": t0})
        try:
            if not ya_montado:
                montar_drive()
            dest = actualizar_local(e, final=(motivo == "fin"))
            n = copiar_arbol(dest, carpeta_drive(e))
            resultado = f"ok, {n} archivos"
        except Exception as ex:   # noqa: BLE001
            resultado, error = "falló", f"{type(ex).__name__}: {ex}"[-500:]
        finally:
            if sin and not ya_montado:
                try:
                    desmontar_drive()
                except Abortar as ex:
                    # No sigo con Drive montado y el modelo sin jaula: se detiene la corrida.
                    escribir_json(DRIVE_INFO, {**info, "error": str(ex), "en": ahora(), "abortada": True})
                    terminar_arbol(e["pid"], incluir_raiz=False)
                    os.kill(e["pid"], signal.SIGTERM)
                    raise
    finally:
        seguir_pids(pausados)
        if pausados:
            try:
                os.remove(PAUSA_DRIVE)
            except FileNotFoundError:
                pass
        candado.close()
    info.update({"motivo": motivo, "en": ahora(), "segundos": round(ahora() - t0, 1), "resultado": resultado,
                 "error": error, "veces": info.get("veces", 0) + 1})
    if error is None:
        info["ok_en"] = ahora()
        info["fallos_seguidos"] = 0
    else:
        info["fallos_seguidos"] = info.get("fallos_seguidos", 0) + 1
    escribir_json(DRIVE_INFO, info)
    return resultado if error is None else f"falló: {error}"


# ---------------------------------------------------------------- la corrida

class Corrida:
    def __init__(self, aj: dict, previa: dict | None, desde: str | None):
        self.aj = aj
        self.mochi = aj["mochi"]
        self.sin = False
        self.presentes: list[str] = []
        self.configs: dict[str, str] = {}
        self.bin_hv = self.bin_main = None
        self.servidor = None
        self.puerto = 8080   # el de PolyStrata; servidor_levantar elige uno libre
        self.features = ["--no-default-features"]
        self.e5 = os.path.join(HOME, ".cache", "harness-vivo", "e5-small-761b726")
        self.trazas = os.path.join(CONTENT, "trazas_drive")
        self.reanudando = previa is not None
        commits = {"rama": git_sha(self.mochi)}
        self.e = {
            "inicio": ahora(), "pid": os.getpid(), "ajustes": aj, "commits": commits, "equipo": equipo(),
            "sello": previa["sello"] if previa else time.strftime("%Y%m%d-%H%M%S") + "-" + commits["rama"][:7],
            "pasos": {n: {"estado": "pendiente"} for n in PASOS}, "orden": list(PASOS),
            "fin": None, "resultado": None, "error": None,
            "reanuda": ({"inicio_original": (previa.get("reanuda") or {}).get("inicio_original", previa["inicio"]),
                         "veces": (previa.get("reanuda") or {}).get("veces", 0) + 1, "desde": desde} if previa else None),
        }
        if previa:
            for n in ("pruebas", *SUITES):
                p = previa["pasos"].get(n, {})
                if p.get("estado") == "hecho":
                    self.e["pasos"][n] = {**p, "previo": True}
            self.e["commits"].update({k: v for k, v in previa.get("commits", {}).items() if k != "rama"})
        self.guardar()

    # -- estado
    def guardar(self):
        escribir_json(ESTADO, self.e)

    def nota(self, texto):
        self.e["pasos"][self.actual]["nota"] = texto
        self.guardar()
        print(f"   {texto}", flush=True)

    def log(self, nombre):
        ruta = os.path.join(DIR, f"{nombre}.log")
        self.e["pasos"][self.actual]["log"] = ruta
        return ruta

    def paso(self, nombre, fn, critico=False):
        p = self.e["pasos"][nombre]
        if p.get("previo"):
            print(f"== {nombre}: ya estaba hecho", flush=True)
            return
        self.actual = nombre
        p.clear()
        p.update(estado="corriendo", inicio=ahora())
        self.guardar()
        print(f"\n== {nombre} ({NOMBRES[nombre]})", flush=True)
        try:
            nota = fn()
            p.update(estado="hecho", fin=ahora())
            if nota:
                p["nota"] = nota
        except Saltar as s:
            p.update(estado="saltado", fin=ahora(), nota=str(s))
        except Detenida:
            p.update(estado="detenido", fin=ahora())
            raise
        except Exception as ex:   # noqa: BLE001
            traceback.print_exc()
            p.update(estado="falló", fin=ahora(), error=f"{type(ex).__name__}: {ex}"[-800:])
            if critico or isinstance(ex, Abortar):
                raise
        finally:
            self.guardar()
            if p["estado"] in ("hecho", "falló") and (nombre in SUITES or nombre in ("pruebas", "tablas", "repaso_jepa")):
                print("   Drive:", sincronizar("paso"), flush=True)

    # -- pasos
    def sistema(self):
        log = self.log("sistema")
        if self.aj["apt"]:
            # libsqlite3-dev: rusqlite enlaza la SQLite del sistema (-lsqlite3); sin ella el enlazado falla.
            sh("apt-get -qq update && apt-get -qq install -y bubblewrap sqlite3 libsqlite3-dev cmake ninja-build git-lfs", log)
        r = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-all",
                            "--die-with-parent", "true"], capture_output=True, text=True)
        self.sin = r.returncode != 0
        self.e["sin_aislamiento"] = self.sin
        if self.sin and not self.aj["permitir_sin_aislamiento"]:
            raise Fallo("Bubblewrap no corre y PERMITIR_SIN_AISLAMIENTO está en False")
        return "sin jaula: Drive se desmonta antes de las tareas" if self.sin else "Bubblewrap funciona"

    def compilar(self):
        log = self.log("compilar")
        cargo_bin = os.path.join(HOME, ".cargo", "bin")
        if not os.path.exists(os.path.join(cargo_bin, "cargo")):
            sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", log)
        os.environ["PATH"] = cargo_bin + ":" + os.environ["PATH"]
        self.features = [] if self.aj["drive_e5"] else ["--no-default-features"]
        sh(["cargo", "build", "--release", "--locked", *self.features], log, cwd=self.mochi)
        self.bin_hv = os.path.join(self.mochi, "target", "release", "harness-vivo")
        version = subprocess.run([self.bin_hv, "--version"], capture_output=True, text=True).stdout.strip()
        # El harness de main no conoce HARNESS_VIVO_SIN_AISLAMIENTO: le doy un `bwrap` que llama al lanzador sin
        # jaula de esta rama, con las mismas opciones. Solo va en el PATH de las tareas de main.
        self.bwrap_sin_jaula = os.path.join(CONTENT, "bwrap-sin-jaula")
        os.makedirs(self.bwrap_sin_jaula, exist_ok=True)
        ruta = os.path.join(self.bwrap_sin_jaula, "bwrap")
        with open(ruta, "w") as f:
            f.write(f'#!/bin/sh\nexec "{self.bin_hv}" __sin-aislamiento "$@"\n')
        os.chmod(ruta, 0o755)
        return f"{version} ({self.e['commits']['rama'][:7]})"

    def compilar_main(self):
        aj = self.aj
        if not aj["comparar_con_main"]:
            raise Saltar("apagado en Ajustes")
        log = self.log("compilar_main")
        dest = f"{self.mochi}-{aj['rama_base']}"
        if not os.path.isdir(dest):
            sh(["git", "clone", "--depth", "1", "--branch", aj["rama_base"], aj["url_mochi"], dest], log)
        else:
            sh(["git", "-C", dest, "fetch", "--depth", "1", "origin", aj["rama_base"]], log)
            sh(["git", "-C", dest, "checkout", "-B", aj["rama_base"], "FETCH_HEAD"], log)
        sha = git_sha(dest)
        previo = self.e["commits"].get("base")
        if previo and previo != sha:
            raise Fallo(f"{aj['rama_base']} cambió desde la corrida que se reanuda ({previo[:7]} → {sha[:7]})")
        self.e["commits"]["base"] = sha
        sh(["cargo", "build", "--release", "--locked", *self.features], log, cwd=dest)
        self.bin_main = os.path.join(dest, "target", "release", "harness-vivo")
        return sha[:7]

    def pruebas(self):
        notas = []
        if self.aj["correr_tests_rust"]:
            import re   # noqa: PLC0415
            log = os.path.join(CONTENT, "cargo_test.log")
            self.e["pasos"]["pruebas"]["log"] = log
            with open(log, "w", encoding="utf-8") as f:
                subprocess.run(["cargo", "test", "--release", "--locked", *self.features, "--no-fail-fast"],
                               cwd=self.mochi, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            texto = open(log, encoding="utf-8", errors="replace").read()
            pasan = sum(int(n) for n in re.findall(r"test result: \w+\. (\d+) passed", texto))
            fallan = sum(int(n) for n in re.findall(r"(\d+) failed", texto))
            notas.append(f"Rust {pasan} pasan, {fallan} fallan")
        if self.aj["correr_tests_python"]:
            log = os.path.join(CONTENT, "python_test.log")
            pruebas = ["test_hpd", "test_colab_entrenar", "test_jepa_nucleo", "test_ab_secuencial",
                       "test_latent_harness", "test_eval_reanudar", "test_tareas_largas", "test_proyecto_continuo"]
            with open(log, "w", encoding="utf-8") as f:
                subprocess.run([sys.executable, "-m", "unittest", *pruebas], cwd=os.path.join(self.mochi, "scripts"),
                               stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            notas.append("Python: " + (cola(log, 1) or ["sin salida"])[0])
        if not notas:
            raise Saltar("apagadas en Ajustes")
        return "; ".join(notas)

    def _archivos_drive(self, mid):
        d = os.path.join(self.aj["drive_modelos"], mid)
        if not os.path.isdir(d):
            return None
        s1 = sorted(glob.glob(os.path.join(d, "*-00001-of-00002.gguf")))
        s2 = sorted(glob.glob(os.path.join(d, "*-00002-of-00002.gguf")))
        if not s1:
            s1 = [p for p in sorted(glob.glob(os.path.join(d, "*.gguf")))
                  if "-of-0000" not in p and not os.path.basename(p).startswith("mmproj")]
        if len(s1) > 1 or len(s2) > 1:
            raise Fallo(f"{d} tiene más de un modelo: deja uno por carpeta")
        return (s1[0], s2[0] if s2 else None) if s1 else None

    def modelos(self):
        import re   # noqa: PLC0415
        aj = self.aj
        local = os.path.join(CONTENT, "modelos")
        os.makedirs(local, exist_ok=True)
        ids = list(dict.fromkeys(m for m in (aj["modelo_a"], aj["modelo_b"]) if m))
        hay_drive = os.path.isdir(aj["drive_modelos"])
        if not hay_drive:
            # Drive no está montado: sirven las copias que ya estén en el disco (misma máquina, otra corrida).
            for mid in ids:
                d = os.path.join(local, mid)
                if glob.glob(os.path.join(d, "*-00001-of-00002.gguf")) and glob.glob(os.path.join(d, "*-00002-of-00002.gguf")):
                    self.presentes.append(mid)
            if not self.presentes:
                raise Fallo("Drive no está montado y no hay modelos copiados: corre la celda «Montar Google Drive» y vuelve a lanzar")
            self.e["modelos"] = self.presentes
            return f"Drive no estaba montado; uso las copias del disco: {', '.join(self.presentes)}"
        en_drive = {m: self._archivos_drive(m) for m in ids}
        self.presentes = [m for m, a in en_drive.items() if a]
        if not self.presentes:
            raise Fallo(f"No encontré ningún modelo en {aj['drive_modelos']}: revisa la carpeta y los ids")
        self.e["modelos"] = self.presentes
        parte = re.compile(r"-\d{5}-of-\d{5}\.gguf$")
        tabla_local = os.path.join(local, "Qwen4-35B-A3B-ngram-Q8_0.gguf")
        if any(en_drive[m][1] is None for m in self.presentes) and not os.path.isfile(tabla_local):
            if aj["tabla_ngram_drive"]:
                self.nota("copiando la tabla n-gram desde Drive...")
                shutil.copyfile(aj["tabla_ngram_drive"], tabla_local)
            else:
                self.nota("bajando la tabla n-gram Q8_0 (21,8 GB) de Hugging Face...")
                log = self.log("modelos")
                sh([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_transfer"], log)
                codigo = (
                    "import os, shutil; os.environ['HF_HUB_ENABLE_HF_TRANSFER']='1'\n"
                    "from huggingface_hub import hf_hub_download\n"
                    "p = hf_hub_download('ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf',"
                    " revision='5ad37d0645bfce69cab202c1077fad1243e25bed', local_dir=%r)\n"
                    "shutil.move(p, %r)\n" % (local + "/_hf", tabla_local))
                sh([sys.executable, "-c", codigo], log)
            if os.path.getsize(tabla_local) != 21760487616:
                raise Fallo("la tabla n-gram no tiene el tamaño esperado")
        for mid in self.presentes:
            src1, src2 = en_drive[mid]
            d = os.path.join(local, mid)
            os.makedirs(d, exist_ok=True)
            raiz = parte.sub("", os.path.basename(src1)).removesuffix(".gguf")   # nombre con su cuantización
            s1 = os.path.join(d, f"{raiz}-00001-of-00002.gguf")
            s2 = os.path.join(d, f"{raiz}-00002-of-00002.gguf")
            # Copias viejas con el id por nombre: se renombran; cualquier otro .gguf sale (setup.sh se niega si ve
            # partes de dos modelos).
            for n, nuevo in ((1, s1), (2, s2)):
                viejo = os.path.join(d, f"{mid}-0000{n}-of-00002.gguf")
                if viejo != nuevo and os.path.exists(viejo) and not os.path.exists(nuevo):
                    os.rename(viejo, nuevo)
            for sobra in glob.glob(os.path.join(d, "*.gguf")):
                if sobra not in (s1, s2):
                    os.remove(sobra)
            if not os.path.isfile(s1) or os.path.getsize(s1) != os.path.getsize(src1):
                self.nota(f"copiando {os.path.basename(src1)} ({os.path.getsize(src1) / 1e9:.1f} GB)...")
                shutil.copyfile(src1, s1)
            if not os.path.exists(s2):
                if src2:
                    self.nota(f"copiando {os.path.basename(src2)} ({os.path.getsize(src2) / 1e9:.1f} GB)...")
                    shutil.copyfile(src2, s2)
                else:
                    os.link(tabla_local, s2)
        if aj["drive_e5"] and not os.path.isdir(self.e5):
            shutil.copytree(aj["drive_e5"], self.e5)
        if aj["drive_trazas"] and not os.path.isdir(self.trazas):
            shutil.copytree(aj["drive_trazas"], self.trazas)
        if self.sin:
            desmontar_drive()
            return f"{', '.join(self.presentes)} en el disco; Drive desmontado"
        return f"{', '.join(self.presentes)} en el disco"

    def polystrata(self):
        aj = self.aj
        log = self.log("polystrata")
        self.poly = poly = os.path.join(CONTENT, "polystrata")
        if not os.path.isdir(poly):
            sh(["git", "clone", aj["polystrata_url"], poly], log)
            if aj["polystrata_commit"]:
                sh(["git", "-C", poly, "checkout", "-q", aj["polystrata_commit"]], log)
        self.nota("Python de PolyStrata: " + preparar_venv_polystrata(poly, log))
        for i, mid in enumerate(self.presentes):
            self.nota(f"setup.sh de {mid} (compila con CUDA la primera vez)...")
            setup_polystrata(poly, mid, ["--setup"] if i else [])
        for cfg_path in glob.glob(os.path.join(poly, "terminal", "strata-*.json")):
            if cfg_path.endswith(".shared-settings.json"):
                continue
            cfg = leer_json(cfg_path, {})
            txt = json.dumps(cfg.get("args", []))
            for mid in self.presentes:
                if f"{CONTENT}/modelos/{mid}/" in txt:
                    cfg["model_name"] = mid
                    escribir_json(cfg_path, cfg)
                    self.configs[mid] = cfg_path
        falta = set(self.presentes) - set(self.configs)
        if falta:
            raise Fallo(f"faltan configuraciones de PolyStrata para {', '.join(sorted(falta))}")
        return ", ".join(sorted(self.configs))

    def servidor_levantar(self):
        import urllib.request   # noqa: PLC0415
        viejo = leer_json(os.path.join(DIR, "servidor.json"), {}).get("pid")
        if viejo and vivo(viejo):
            try:
                if "server.py" in open(f"/proc/{viejo}/cmdline").read():
                    terminar_arbol(viejo, incluir_raiz=True)
            except OSError:
                pass
        mid = self.aj["modelo_jepa"] if self.aj["modelo_jepa"] in self.configs else self.presentes[0]
        log = os.path.join(CONTENT, "polystrata-server.log")
        self.e["pasos"]["servidor"]["log"] = log
        self.puerto = puerto_libre()
        self.e["puerto_servidor"] = self.puerto
        self.guardar()
        self.servidor = subprocess.Popen(
            [os.path.join(self.poly, "terminal", ".venv", "bin", "python"), os.path.join(self.poly, "terminal", "serve", "server.py"),
             "--engine", "strata", "--config", self.configs[mid], "--port", str(self.puerto)],
            cwd=os.path.join(self.poly, "terminal"), stdout=open(log, "a"), stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL)
        escribir_json(os.path.join(DIR, "servidor.json"), {"pid": self.servidor.pid})
        t0 = ahora()
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.puerto}/health", timeout=10) as r:
                    h = json.loads(r.read())
                if self.servidor.poll() is None:
                    break
            except Exception:   # noqa: BLE001
                pass
            if self.servidor.poll() is not None:
                raise Fallo(f"el servidor se cayó (puerto {self.puerto}): " + " | ".join(cola(log, 3, 200)))
            if ahora() - t0 > 600:
                raise Fallo("el servidor no respondió en 10 minutos")
            time.sleep(5)
        self.entorno_suites()
        return f"modelo cargado: {h.get('model', h)}"

    def entorno_suites(self):
        os.environ.update({
            "HARNESS_VIVO_BIN": self.bin_hv,
            "HARNESS_VIVO_EVAL_MOTOR": f"http://127.0.0.1:{self.puerto}",
            "HARNESS_VIVO_EVAL_SALIDA": BASE_EVAL,
            "HARNESS_VIVO_EVAL_CARGA_S": str(self.aj["carga_timeout_s"]),
            "HARNESS_VIVO_EVAL_TRAS_TAREA": f"{sys.executable} {ESTE} sincronizar --motivo tarea",
        })
        if self.sin:
            os.environ["HARNESS_VIVO_SIN_AISLAMIENTO"] = "1"
        if self.aj["drive_e5"]:
            os.environ["HARNESS_VIVO_MEMORIA_ONNX"] = self.e5

    def apagar_servidor(self):
        if self.servidor and self.servidor.poll() is None:
            terminar_arbol(self.servidor.pid, incluir_raiz=True)

    def suite(self, nombre):
        aj = self.aj
        guion = aj["guiones"]
        env = None
        if nombre == "continua":
            if not aj["correr_continua"] or not aj["brazos_continua"]:
                raise Saltar("apagado en Ajustes")
            if aj["modelo_jepa"] not in self.presentes:
                raise Fallo(f"MODELO_JEPA ({aj['modelo_jepa']}) no está en Drive")
            brazos = json.dumps([{"etiqueta": k, "modelo": aj["modelo_jepa"], **v}
                                 for k, v in aj["brazos_continua"].items()])
            args = [guion["continua"], "--brazos", brazos, "--horas", str(aj["horas_continua"]),
                    "--pasos", str(aj["pasos_continua"]), "--plazo", str(aj["plazo_continua_s"]),
                    "--sin-avance-horas", str(aj["sin_avance_horas_continua"]), "--salida", "comparacion_continua.json"]
        elif nombre in ("ab_pareado", "estres_duro"):
            if not aj["correr_ab_pareado" if nombre == "ab_pareado" else "correr_estres_duro"]:
                raise Saltar("apagado en Ajustes")
            los_dos = aj["modelo_a"] in self.presentes and aj["modelo_b"] in self.presentes and aj["modelo_a"] != aj["modelo_b"]
            if not los_dos:
                raise Saltar(f"solo está {', '.join(self.presentes)}")
            args = [guion["pareado" if nombre == "ab_pareado" else "estres"], "--modelo-a", aj["modelo_a"],
                    "--modelo-b", aj["modelo_b"]]
        elif nombre.startswith("jepa_"):
            suite = nombre.split("_", 1)[1]
            if not aj["correr_ab_jepa"] or suite not in aj["suites_jepa"]:
                raise Saltar("apagado en Ajustes")
            if aj["modelo_jepa"] not in self.presentes:
                raise Fallo(f"MODELO_JEPA ({aj['modelo_jepa']}) no está en Drive")
            brazos = json.dumps([{"etiqueta": k, "modelo": aj["modelo_jepa"], **v} for k, v in aj["brazos_jepa"].items()])
            args = [guion[suite], "--brazos", brazos, "--salida", "comparacion_jepa.json"]
        else:
            quien, suite = nombre.split("_", 1)
            if not aj["comparar_con_main"] or suite not in aj["suites_main"]:
                raise Saltar("apagado en Ajustes")
            if not self.bin_main:
                raise Saltar(f"no hay harness de {aj['rama_base']} (mira el paso de compilarlo)")
            m = aj["modelo_jepa"] if aj["modelo_jepa"] in self.presentes else self.presentes[0]
            if quien == "main":
                env = {"HARNESS_VIVO_BIN": self.bin_main}
                if self.sin:
                    env["PATH"] = self.bwrap_sin_jaula + ":" + os.environ["PATH"]
            args = [guion[suite], "--brazos", json.dumps([{"etiqueta": quien, "modelo": m}]),
                    "--salida", f"comparacion_{quien}.json"]
        if nombre.endswith("_largas"):
            args += ["--rondas", str(aj["rondas_largas"]), "--pasos", str(aj["pasos_largas"]),
                     "--plazo", str(aj["plazo_largas_s"])]
            if nombre == "jepa_largas" and float(aj.get("horas_largas") or 0) > 0:
                args += ["--horas", str(aj["horas_largas"])]
        if self.sin and drive_montado():
            desmontar_drive()   # Abortar si no se puede: con el modelo sin jaula Drive no puede estar montado
        if self.reanudando:
            args.append("--reanudar")
        log = os.path.join(CONTENT, f"{nombre}.log")
        self.e["pasos"][nombre]["log"] = log
        self.guardar()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args[:1])}"
                    f"{' (reanudada)' if self.reanudando else ''}\n")
            f.flush()
            p = subprocess.Popen([sys.executable, *args], cwd=self.mochi, stdout=f, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env={**os.environ, **(env or {})})
            codigo = p.wait()
        if codigo:
            raise Fallo(f"la suite terminó con código {codigo}; mira {log}")
        return (cola(log, 1) or [""])[0]

    def tablas(self):
        n = escribir_tabla_brazos(self.e)
        if not n:
            raise Saltar("no hay resultados de suites")
        return f"{n} filas en tabla_brazos.csv"

    def repaso_jepa(self):
        if not self.aj["correr_repaso_jepa"]:
            raise Saltar("apagado en Ajustes")
        bases = sorted(b for b in glob.glob(os.path.join(BASE_EVAL, "ab_*", "*", "estado.sqlite"))
                       if os.path.basename(os.path.dirname(b)) != "main")   # el repaso mide la JEPA de esta rama
        if self.aj["drive_trazas"]:
            bases += sorted(glob.glob(os.path.join(self.trazas, "**", "*.sqlite"), recursive=True))
        if not bases:
            raise Saltar("no hay bases que repasar")
        lista = os.path.join(CONTENT, "jepa_bases.txt")
        with open(lista, "w") as f:
            f.write("\n".join(bases) + "\n")
        r = subprocess.run([self.bin_hv, "jepa-repasar", "--lista", lista], capture_output=True, text=True)
        if r.returncode:
            raise Fallo(r.stderr.strip()[-600:])
        repaso = json.loads(r.stdout)
        escribir_json(os.path.join(CONTENT, "jepa_repaso.json"), repaso)
        filas = []
        for nombre, bloque in [("TOTAL", repaso["total"]), *repaso["por_modelo"].items()]:
            for version in ("red", "v1", "v2"):
                filas.append({"modelo": nombre, "tareas": bloque["tareas"], "ventanas": bloque["ventanas"],
                              "predicción": version, **bloque[version]})
        escribir_csv(os.path.join(CONTENT, "tabla_repaso_jepa.csv"), filas)
        return f"{len(bases)} bases"

    def empaquetar(self):
        dest = actualizar_local(self.e, final=True)
        return dest


def escribir_csv(ruta, filas) -> None:
    columnas = list(dict.fromkeys(k for f in filas for k in f))
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def actividad_jepa(db) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    q = lambda sql: con.execute(sql).fetchone()[0]   # noqa: E731
    try:
        return {
            "tareas": q("SELECT COUNT(*) FROM tareas"),
            "señales": q("SELECT COUNT(*) FROM eventos WHERE tipo='senal_jepa'"),
            "frenos": q("SELECT COUNT(*) FROM eventos WHERE tipo='senal_jepa' AND json_extract(contenido,'$.frena')=1"),
            "atención": q("SELECT COUNT(*) FROM eventos WHERE tipo='aviso_jepa' AND json_extract(contenido,'$.atencion') IS NOT NULL"),
            "aprendió_v1": q("SELECT COUNT(*) FROM eventos WHERE tipo='adaptador_jepa'"),
            "aprendió_v2": q("SELECT COUNT(*) FROM eventos WHERE tipo='adaptador_jepa_v2'"),
        }
    except sqlite3.Error:
        return {}
    finally:
        con.close()


def escribir_tabla_brazos(e) -> int:
    """tabla_brazos.csv con lo que haya hasta ahora: sirve también a mitad de corrida."""
    base = e["ajustes"]["rama_base"]
    commits = e.get("commits", {})
    filas = {}
    for sub in SUBS_EVAL:
        for archivo in ARCHIVOS_COMP:
            datos = leer_json(os.path.join(BASE_EVAL, sub, archivo))
            if not datos:
                continue
            for etiqueta, r in datos.items():
                fila = {
                    "suite": SUITE_DE[sub],
                    "brazo": etiqueta,
                    "harness": f"{base} {commits.get('base', '')[:7]}" if etiqueta == "main" else f"rama {commits.get('rama', '')[:7]}",
                    "modelo": r["modelo"],
                }
                if sub == "ab_continua":
                    fila.update({"ok": f"{r['pasan']}/{r['total']}", "errores_herr": r["errores_herr"],
                                 "horas": r["horas"], "turnos": r["turnos"], "etapas_completas": r["etapas_completas"],
                                 "fin": r["fin"], "tocó_pruebas": r["tocó_pruebas"],
                                 "parecido_referencia": r.get("parecido_referencia", 0),
                                 # Lo que dice si se quedó leyendo (scripts/eval_continua.py, actividad_lecturas).
                                 "lecturas": r.get("lecturas", ""),
                                 "relecturas_cortadas": r.get("relecturas_cortadas", ""),
                                 "primera_escritura_turno1": r.get("primera_escritura_turno1", ""),
                                 "razonamientos_al_tope": r.get("cortes_razonamiento", "")})
                elif sub == "ab_largas":
                    fila.update({"ok": f"{r['ok']}/{r['n']}", "errores_herr": r["errores_herr"],
                                 "raz_tok": r["raz_tok_medio"], "dur_s": r["duracion_media_s"],
                                 **{f"ok_ronda{k}": f"{v['ok']}/{v['n']}" for k, v in r.get("por_ronda", {}).items()},
                                 "pasos_herr": r["pasos_herr_medio"], "tareas_9_pasos": r["tareas_9_pasos"],
                                 "tocó_pruebas": r["tocó_pruebas"]})
                elif sub == "ab_estres_duro":
                    fila.update({"ok": f"{r['ok_total']}/8", "errores_herr": r["errores_herr_total"],
                                 "raz_tok": r["raz_tok_medio"], "dur_s": r["duracion_media_s"]})
                else:
                    fila.update({"ok": f"{r['oraculo_ok_total']}/{r['n_total']}", "errores_herr": r["errores_herr_total"],
                                 "raz_tok": r["raz_tokens_medio"], "dur_s": r["duracion_media_s"]})
                db = os.path.join(BASE_EVAL, sub, etiqueta, "estado.sqlite")
                if os.path.isfile(db):
                    fila.update(actividad_jepa(db))
                filas[(fila["suite"], etiqueta)] = fila
    if filas:
        escribir_csv(os.path.join(CONTENT, "tabla_brazos.csv"), list(filas.values()))
    return len(filas)


# ---------------------------------------------------------------- PolyStrata

def _pip_ok(py) -> bool:
    return subprocess.run([py, "-m", "pip", "--version"], capture_output=True).returncode == 0


def preparar_venv_polystrata(poly, log, candidatos=None) -> str:
    # setup.sh busca un `python3` con venv y ensurepip; en Colab el primero del PATH no lo tiene. Si ya hay un
    # terminal/.venv con pip, setup.sh lo usa tal cual: lo dejo hecho con un Python que sí sirve.
    venv = os.path.join(poly, "terminal", ".venv")
    if os.path.isfile(f"{venv}/bin/python") and _pip_ok(f"{venv}/bin/python"):
        return "ya estaba"
    candidatos = candidatos or ["/usr/bin/python3.12", "/usr/bin/python3", "/usr/local/bin/python3",
                                sys.executable, shutil.which("python3")]
    for intento in (1, 2):
        for py in dict.fromkeys(c for c in candidatos if c and os.path.isfile(c)):
            apto = subprocess.run([py, "-c", "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)"],
                                  capture_output=True).returncode == 0
            if not apto:
                continue
            shutil.rmtree(venv, ignore_errors=True)
            if subprocess.run([py, "-m", "venv", venv], capture_output=True).returncode == 0 and _pip_ok(f"{venv}/bin/python"):
                return py
        if intento == 1:
            for paquete in ("python3-venv", "python3.12-venv", "python3-pip"):
                subprocess.run(["apt-get", "-qq", "install", "-y", paquete], capture_output=True)
    shutil.rmtree(venv, ignore_errors=True)   # último recurso: virtualenv trae su propio pip
    sh([sys.executable, "-m", "pip", "install", "-q", "virtualenv"], log)
    sh([sys.executable, "-m", "virtualenv", "-q", venv], log)
    if not _pip_ok(f"{venv}/bin/python"):
        raise Fallo(f"no pude crear {venv} con pip")
    return "virtualenv"


def setup_polystrata(poly, mid, extra) -> None:
    # Sin --family: con --custom-gguf la elige setup por la cabecera del GGUF y se detiene si uno da otra.
    cmd = ["./setup.sh", "--custom-gguf", f"{CONTENT}/modelos/{mid}", "--build", "--vision", "no", "--yes",
           "--no-start", *extra]
    log = os.path.join(CONTENT, f"setup-{mid}.log")
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        codigo = subprocess.run(cmd, cwd=poly, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env={**os.environ, "NO_COLOR": "1"}).returncode
    if codigo:
        lineas = open(log, encoding="utf-8", errors="replace").read().splitlines()
        clave = [l for l in lineas if any(k in l.lower() for k in ("error", "fail", "cannot", "could not", "not found", "traceback", "[x]"))]
        raise Fallo(f"setup.sh falló para {mid} (código {codigo}). " + " | ".join(clave[-6:]) + f" — log completo en {log}")


# ---------------------------------------------------------------- reanudar

def compatible(previa, aj, sha_rama) -> str | None:
    """None si se puede seguir la corrida `previa`; si no, por qué."""
    if previa.get("resultado") == "ok":
        return "terminó"
    if previa.get("commits", {}).get("rama") != sha_rama:
        return "el commit de la rama cambió"
    distintos = [k for k in CLAVES_REANUDAR if previa.get("ajustes", {}).get(k) != aj.get(k)]
    if distintos:
        return "cambiaron los ajustes: " + ", ".join(distintos)
    return None


def buscar_previa(aj) -> tuple[dict | None, str | None, str]:
    """La corrida a seguir: la de este mismo entorno si quedó a medias, o la última sin terminar en Drive."""
    if not aj.get("reanudar", True):
        return None, None, "REANUDAR está en False"
    sha = git_sha(aj["mochi"])
    local = leer_json(ESTADO)
    if local:
        motivo = compatible(local, aj, sha)
        if motivo is None:
            return local, "este entorno", ""
    candidatas = []
    for ruta in glob.glob(os.path.join(aj["drive_resultados"], "*", "estado.json")):
        e = leer_json(ruta)
        if e and "sello" in e:
            candidatas.append((e.get("inicio", 0), e, os.path.dirname(ruta)))
    if not candidatas:
        return None, None, "no hay corridas anteriores en Drive" if os.path.isdir(aj["drive_resultados"]) else "Drive no está montado"
    _, e, carpeta = max(candidatas, key=lambda c: c[0])
    motivo = compatible(e, aj, sha)
    if motivo:
        return None, None, f"la última corrida en Drive ({e['sello']}) no se sigue: {motivo}"
    return e, carpeta, ""


# ---------------------------------------------------------------- subcomandos

def correr(ajustes_ruta, fd_candado=None) -> int:
    if fd_candado is not None:
        candado = os.fdopen(fd_candado, "a+")
    else:
        candado = tomar_candado()
        if candado is None:
            print("Ya hay una corrida activa.")
            return 1
    try:
        import ctypes   # noqa: PLC0415
        ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)   # PR_SET_CHILD_SUBREAPER: los procesos huérfanos quedan colgando de aquí
    except (OSError, AttributeError):
        pass
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def _detener(*_):
        raise Detenida()
    signal.signal(signal.SIGTERM, _detener)

    aj = {**AJUSTES, **(leer_json(ajustes_ruta) or {})}
    previa, desde, por_que = buscar_previa(aj)
    if previa and desde != "este entorno":
        print(f"Sigo la corrida {previa['sello']} desde Drive", flush=True)
        for sub in SUBS_EVAL:   # lo que haya de otra corrida en este disco no se mezcla
            shutil.rmtree(os.path.join(BASE_EVAL, sub), ignore_errors=True)
        restaurar(desde)
    elif previa:
        print(f"Sigo la corrida {previa['sello']} de este entorno", flush=True)
    else:
        print(f"Corrida nueva ({por_que})", flush=True)
        for sub in SUBS_EVAL:   # lo que quedó de otra corrida no se mezcla con esta
            shutil.rmtree(os.path.join(BASE_EVAL, sub), ignore_errors=True)
        for nombre in (*LOGS_CONTENT, *TABLAS):
            try:
                os.remove(os.path.join(CONTENT, nombre))
            except FileNotFoundError:
                pass
    for f in (DRIVE_INFO, PAUSA, PAUSA_DRIVE):
        try:
            os.remove(f)
        except FileNotFoundError:
            pass
    c = Corrida(aj, previa, desde)
    try:
        c.paso("sistema", c.sistema, critico=True)
        c.paso("compilar", c.compilar, critico=True)
        c.paso("compilar_main", c.compilar_main)
        c.paso("pruebas", c.pruebas)
        c.paso("modelos", c.modelos, critico=True)
        c.paso("polystrata", c.polystrata, critico=True)
        c.paso("servidor", c.servidor_levantar, critico=True)
        for nombre in SUITES:
            c.paso(nombre, lambda n=nombre: c.suite(n))
        c.apagar_servidor()
        c.paso("tablas", c.tablas)
        c.paso("repaso_jepa", c.repaso_jepa)
        c.e["resultado"] = "ok"
    except Detenida:
        c.e["resultado"] = "detenida"
    except Exception as ex:   # noqa: BLE001
        c.e["resultado"] = "falló"
        c.e["error"] = f"{getattr(c, 'actual', '?')}: {type(ex).__name__}: {ex}"[-800:]
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        c.apagar_servidor()
        terminar_arbol(os.getpid())
        c.e["fin"] = ahora()
        c.guardar()
        try:
            c.paso("empaquetar", c.empaquetar)
        except BaseException:   # noqa: BLE001
            traceback.print_exc()
        c.e["fin"] = ahora()
        c.guardar()
        print("Drive:", sincronizar("fin", forzar=True), flush=True)
        print(f"Fin: {c.e['resultado']}", flush=True)
        candado.close()
    return 0 if c.e["resultado"] == "ok" else 1


# ---------------------------------------------------------------- plan

# Lo que decide qué corre y cuánto. Se compara con el cuaderno del repositorio: en Colab, los Ajustes salen del cuaderno
# que está abierto, que puede ser una copia vieja aunque `colab_corrida.py` venga recién bajado de la rama (19-12: el
# cuaderno armado para Pampa estaba en GitHub y corrieron casi 3 h de tareas largas con los ajustes de antes).
CLAVES_PLAN = ("correr_continua", "horas_continua", "brazos_continua", "correr_ab_jepa", "suites_jepa", "brazos_jepa",
               "rondas_largas", "horas_largas", "correr_ab_pareado", "correr_estres_duro", "comparar_con_main")
VARIABLES_PLAN = ("SOLO_CONTINUA", "SOLO_LARGAS", "HORAS_CONTINUA", "HORAS_LARGAS", "RONDAS_LARGAS", "BRAZOS_CONTINUA",
                  "BRAZOS_JEPA")
CUADERNO = os.path.join("notebooks", "colab_l4_eval_ab.ipynb")


def ajustes_del_cuaderno(mochi: str) -> tuple[dict, dict]:
    """Los ajustes que da el cuaderno de la rama tal como está en el repositorio: corre su celda de Ajustes y la parte
    de la celda de lanzar que arma AJUSTES_CORRIDA, sin Colab. Devuelve esos ajustes y las variables de la celda."""
    with open(os.path.join(mochi, CUADERNO), encoding="utf-8") as f:
        nb = json.load(f)
    celdas = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    ajustes = next(c for c in celdas if "SOLO_CONTINUA =" in c)
    lanzar_celda = next(c for c in celdas if "AJUSTES_CORRIDA = {" in c)
    ns: dict = {"MOCHI": mochi}
    exec(ajustes, ns)   # noqa: S102 — es el cuaderno de la propia rama
    exec(lanzar_celda[:lanzar_celda.index('os.makedirs("/content/corrida"')], ns)   # noqa: S102
    return ns["AJUSTES_CORRIDA"], {k: ns.get(k) for k in VARIABLES_PLAN}


def plan_distinto(aj: dict) -> list[str]:
    """Las claves del plan en que los ajustes recibidos no son los del cuaderno de la rama."""
    repo, _ = ajustes_del_cuaderno(aj["mochi"])
    return [k for k in CLAVES_PLAN if json.dumps(aj.get(k), sort_keys=True) != json.dumps(repo.get(k), sort_keys=True)]


def describir_plan(aj: dict) -> str:
    """El plan en una línea, para verlo antes de que pase una hora."""
    partes = []
    if aj.get("correr_continua"):
        partes.append(f"proyecto Pampa, {aj['horas_continua']:g} h por brazo ({', '.join(aj['brazos_continua'])})")
    if aj.get("correr_ab_jepa"):
        partes.append(f"A/B de JEPA ({', '.join(aj['suites_jepa'])}; {', '.join(aj['brazos_jepa'])}), hasta "
                      f"{aj['rondas_largas']} rondas o {aj['horas_largas']:g} h de tareas largas")
    if aj.get("correr_ab_pareado") or aj.get("correr_estres_duro"):
        partes.append("A/B entre modelos")
    if aj.get("comparar_con_main"):
        partes.append(f"rama contra {aj['rama_base']}")
    return "Plan: " + ("; ".join(partes) if partes else "nada (todo apagado en Ajustes)") + "."


def lanzar(ajustes_ruta) -> int:
    candado = tomar_candado()
    if candado is None:
        print("Ya hay una corrida activa: no lanzo otra.\n")
        print(resumen())
        return 0
    aj = leer_json(ajustes_ruta) or {}
    if os.environ.get("MOCHI_PLAN_PROPIO") != "1":
        try:
            distinto = plan_distinto(aj)
            _, variables = ajustes_del_cuaderno(aj["mochi"])
        except Exception as ex:   # noqa: BLE001 — sin el cuaderno de la rama no hay con qué comparar
            distinto = []
            print(f"(No pude comparar con el cuaderno de la rama: {type(ex).__name__}: {ex})")
        if distinto:
            candado.close()
            print("No lancé nada: el cuaderno abierto tiene otro plan que el de la rama "
                  f"«{aj.get('rama_mochi')}» (difieren: {', '.join(distinto)}).\n"
                  f"Abierto:  {describir_plan(aj)}\n"
                  "Ábrelo de nuevo desde GitHub, o deja en Ajustes:\n"
                  + "\n".join(f"  {k} = {v!r}" for k, v in variables.items()) + "\n"
                  "y vuelve a correr las celdas. Para correr igual el plan del cuaderno abierto, agrega antes una celda "
                  "con: %env MOCHI_PLAN_PROPIO=1")
            return 1
    print(describir_plan(aj))
    if os.path.isfile(LOG):
        os.replace(LOG, os.path.join(DIR, "corrida-anterior.log"))
    with open(LOG, "w") as log:
        p = subprocess.Popen([sys.executable, "-u", ESTE, "correr", "--ajustes", ajustes_ruta,
                              "--candado-fd", str(candado.fileno())],
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=CONTENT,
                             start_new_session=True, pass_fds=(candado.fileno(),))
    candado.close()   # el candado sigue tomado por la corrida
    limite = ahora() + 20
    while ahora() < limite:
        e = leer_json(ESTADO)
        if e and e.get("pid") == p.pid:
            break
        if p.poll() is not None:
            print("La corrida no arrancó:\n" + "\n".join(cola(LOG, 20)))
            return 1
        time.sleep(0.3)
    if (e := leer_json(ESTADO)) and e.get("pid") == p.pid:
        print("Corrida lanzada en segundo plano. Ya puedes salir de la pestaña; para ver el avance, corre la celda de estado.")
    else:   # sigue trayendo de Drive lo guardado: estado.json aparece cuando termina
        print("Corrida lanzada en segundo plano: todavía trae de Drive lo guardado para seguir (puede tardar unos minutos)."
              " Ya puedes salir de la pestaña; la celda de estado la muestra apenas empiece.")
    if (e := leer_json(ESTADO)) and e.get("reanuda"):
        print(f"Sigue la corrida {e['sello']}: lo ya hecho no se repite.")
    return 0


def brazos_de(e, nombre) -> tuple[str, int, list[str]] | None:
    """Carpeta, tareas por brazo y brazos de una suite según los ajustes; None si no va a correr."""
    aj, est = e["ajustes"], e["pasos"][nombre].get("estado")
    if est == "saltado" or nombre == "continua":   # el proyecto continuo se mide en horas: ver avance_continua
        return None
    modelos = e.get("modelos")   # None hasta copiar los modelos: se cuenta como si estuvieran
    raiz = {"estres": ("ab_estres_duro", 8), "pareado": ("ab_hpd7_vs_hpd8", 16),
            "largas": ("ab_largas", 8 * int(aj.get("rondas_largas") or 1))}
    if nombre in ("ab_pareado", "estres_duro"):
        if not aj["correr_ab_pareado" if nombre == "ab_pareado" else "correr_estres_duro"]:
            return None
        if aj["modelo_a"] == aj["modelo_b"] or (modelos is not None and not {aj["modelo_a"], aj["modelo_b"]} <= set(modelos)):
            return None
        sub, n = raiz["pareado" if nombre == "ab_pareado" else "estres"]
        return sub, n, ["hpd7", "hpd8_auto"]
    quien, suite = nombre.split("_", 1)
    sub, n = raiz[suite]
    if quien == "jepa":
        if not aj["correr_ab_jepa"] or suite not in aj["suites_jepa"]:
            return None
        return sub, n, list(aj["brazos_jepa"])
    if not aj["comparar_con_main"] or suite not in aj["suites_main"]:
        return None
    if e["pasos"]["compilar_main"].get("estado") in ("falló", "saltado"):
        return None
    return sub, n, [quien]


def avance_continua(e) -> dict | None:
    """Horas trabajadas y casos que pasan en el proyecto continuo, por brazo (de su progreso.json)."""
    aj = e["ajustes"]
    if not aj.get("correr_continua") or e["pasos"].get("continua", {}).get("estado") == "saltado":
        return None
    horas = float(aj.get("horas_continua") or 0)
    brazos, actual = [], None
    for b in aj.get("brazos_continua") or {}:
        prog = leer_json(os.path.join(BASE_EVAL, "ab_continua", b, "progreso.json"), {}) or {}
        turnos = prog.get("turnos") or []
        ult = turnos[-1]["eval"] if turnos else {}
        h = min(horas, (prog.get("segundos") or 0) / 3600)
        if prog.get("fin"):
            h = horas
        fila = {"brazo": b, "horas": round(h, 2), "horas_reales": round((prog.get("segundos") or 0) / 3600, 2),
                "turno": len(turnos), "pasan": ult.get("pasan", 0),
                "total": ult.get("total", 203), "etapas": ult.get("etapas_completas", 0), "fin": prog.get("fin")}
        brazos.append(fila)
        if actual is None and not prog.get("fin") and e["pasos"]["continua"].get("estado") == "corriendo":
            actual = fila
    hechas = sum(f["horas"] for f in brazos)
    total = horas * len(brazos)
    return {"brazos": brazos, "actual": actual, "horas_hechas": round(hechas, 2), "horas_total": total,
            "falta_s": round((total - hechas) * 3600) if total else 0}


def progreso(e) -> dict:
    """Tareas hechas de las previstas, a partir de progreso.json de cada brazo (lo que escriben las suites)."""
    hechas = total = 0
    duraciones: list[float] = []
    actual = None
    for nombre in SUITES:
        plan = brazos_de(e, nombre)
        if not plan:
            continue
        sub, n, brazos = plan
        est = e["pasos"][nombre].get("estado")
        h_paso = 0
        for b in brazos:
            prog = leer_json(os.path.join(BASE_EVAL, sub, b, "progreso.json"), {}) or {}
            lista = prog.get("hechas") or []
            h_paso += min(len(lista), n)
            duraciones += [r["duracion_s"] for r in lista if isinstance(r.get("duracion_s"), (int, float))]
            if est == "corriendo" and actual is None and len(lista) < n:
                actual = {"paso": NOMBRES[nombre], "brazo": b, "tarea": len(lista) + 1, "de": n}
        hechas += h_paso
        total += h_paso if est == "falló" else n * len(brazos)
    media = sum(duraciones) / len(duraciones) if duraciones else None
    falta = total - hechas
    falta_s = round(falta * media) if media else None
    cont = avance_continua(e)
    pct = round(100 * hechas / total, 1) if total else 0.0
    if cont and cont["horas_total"]:
        # Con el proyecto continuo, el porcentaje pesa por tiempo: sus horas contra el tiempo estimado de las tareas.
        t_tareas = (media or 0) * total
        t_hecho = (media or 0) * hechas + cont["horas_hechas"] * 3600
        pct = round(100 * t_hecho / (t_tareas + cont["horas_total"] * 3600), 1)
        falta_s = (falta_s or 0) + cont["falta_s"]
        if actual is None and cont["actual"]:
            a = cont["actual"]
            actual = {"paso": NOMBRES["continua"], "brazo": a["brazo"], "turno": a["turno"] + 1,
                      "horas": a["horas"], "de_horas": cont["horas_total"] / max(1, len(cont["brazos"])),
                      "pasan": a["pasan"], "total_casos": a["total"]}
    return {"hechas": hechas, "total": total, "pct": pct,
            "media_s": round(media, 1) if media else None, "falta_s": falta_s,
            "actual": actual, "continua": cont}


def estado_vivo() -> str:
    """Lo que muestra la celda de estado en vivo: cabecera, avance, paso actual, últimas líneas del log y Drive."""
    e = leer_json(ESTADO)
    texto = resumen()
    activa = corrida_activa()
    if not e:   # arrancando (sigue esperando) o sin corrida
        return json.dumps({"hay": False, "activa": activa, "texto": texto})
    t = ahora()
    corriendo = [n for n in e["orden"] if e["pasos"][n].get("estado") == "corriendo"]
    paso = corriendo[0] if corriendo and activa else None
    n_pasos = sum(1 for n in e["orden"] if e["pasos"][n].get("estado") != "saltado")
    hechos = sum(1 for n in e["orden"] if e["pasos"][n].get("estado") in ("hecho", "falló"))
    lp = e["pasos"][paso].get("log") if paso else None
    lineas = texto.splitlines()
    return json.dumps({
        "hay": True, "activa": activa, "cab": lineas[0], "texto": texto,
        "transcurrido": duracion(t - e["inicio"]) if activa else None,
        "paso": NOMBRES[paso] if paso else None,
        "paso_dur": duracion(t - e["pasos"][paso]["inicio"]) if paso and e["pasos"][paso].get("inicio") else None,
        "pasos_hechos": hechos, "pasos_total": n_pasos,
        "progreso": progreso(e), "cola": cola(lp, 3, 160) if lp else [],
        "drive": next((l for l in lineas if l.startswith("Drive:")), ""),
    }, ensure_ascii=False)


def resumen(como_json=False):
    e = leer_json(ESTADO)
    activa = corrida_activa()
    pausa = leer_json(PAUSA) or leer_json(PAUSA_DRIVE)
    info = leer_json(DRIVE_INFO, {})
    if como_json:
        return json.dumps({
            "hay": bool(e), "activa": activa, "pausada": bool(leer_json(PAUSA)), "sin_aislamiento": bool(e and e.get("sin_aislamiento")),
            "drive_resultados": e["ajustes"]["drive_resultados"] if e else AJUSTES["drive_resultados"],
            "pasado_modelos": bool(e and e["pasos"]["modelos"].get("estado") == "hecho"),
            "resultado": e.get("resultado") if e else None,
            "guardado_final": bool(e and e.get("fin") and info.get("ok_en", 0) >= e["fin"]),
            "drive_falla": bool(info.get("error")), "sello": e.get("sello") if e else None,
        })
    if not e:
        if activa:   # el proceso tiene el candado pero aún no escribe su estado: trae lo guardado en Drive
            return ("La corrida está arrancando: trae de Drive lo guardado para seguir (puede tardar unos minutos). "
                    "Esta celda la muestra apenas empiece.")
        return "Todavía no hay corrida en este entorno: lánzala con la celda «Lanzar la corrida»."
    t = ahora()
    lineas = []
    if activa:
        cab = f"La corrida sigue en marcha: lleva {duracion(t - e['inicio'])}."
        if pausa:
            cab += f" Está en pausa desde hace {duracion(t - pausa['desde'])} mientras se guarda en Drive."
            if leer_json(PAUSA):
                cab += " La pausó el cuaderno: si quedó así, corre `reanudar` (la celda de estado lo hace)."
    elif e.get("resultado") == "ok":
        cab = f"La corrida terminó bien en {duracion(e['fin'] - e['inicio'])}."
    elif e.get("resultado") == "detenida":
        cab = "La corrida se detuvo porque se pidió."
    elif e.get("resultado") == "falló":
        cab = f"La corrida se detuvo por un error en «{e.get('error', '?')[:300]}»."
    else:
        corriendo = [n for n in e["orden"] if e["pasos"][n].get("estado") == "corriendo"]
        cab = (f"La corrida se cortó sin terminar{' en «' + NOMBRES[corriendo[0]] + '»' if corriendo else ''}: su proceso ya"
               " no existe. Vuelve a lanzarla y sigue desde lo último guardado.")
    lineas.append(cab)
    if e.get("equipo"):
        lineas.append(f"Equipo: {e['equipo']}.")
    if e.get("reanuda"):
        lineas.append(f"Es la continuación número {e['reanuda']['veces']} de la corrida {e['sello']}.")
    lineas.append("")
    marcas = {"hecho": "✓", "corriendo": "✱", "falló": "✗", "saltado": "–", "pendiente": "○", "detenido": "■"}
    for n in e["orden"]:
        p = e["pasos"][n]
        est = p.get("estado", "pendiente")
        if est == "corriendo" and not activa:
            est = "detenido"
        dur = ""
        if p.get("inicio"):
            dur = f" ({duracion((p.get('fin') or t) - p['inicio'])})"
        nota = p.get("nota") or p.get("error") or ""
        if p.get("previo"):
            nota = (nota + " " if nota else "") + "[de antes]"
        lineas.append(f"{marcas.get(est, '?')} {NOMBRES[n]}{dur}{': ' + nota[:300] if nota else ''}")
        if est == "corriendo" and p.get("log"):
            for l in cola(p["log"], 3):
                lineas.append(f"      {l}")
        if est == "falló" and p.get("log"):
            lineas.append(f"      log: {p['log']}")
    lineas.append("")
    if info:
        cuando = f"hace {duracion(t - info['en'])}" if info.get("en") else ""
        if info.get("error"):
            lineas.append(f"Drive: el último guardado falló ({cuando}): {info['error'][:300]}")
            if info.get("ok_en"):
                lineas.append(f"       el último que funcionó fue hace {duracion(t - info['ok_en'])}.")
            lineas.append("       La celda de estado puede guardar con RESCATAR_AHORA = True.")
        else:
            lineas.append(f"Drive: último guardado {cuando} ({info.get('resultado')}, tardó {info.get('segundos')} s); "
                          f"{info.get('veces', 0)} guardados en esta corrida.")
    lineas.append(f"Resultados: {carpeta_local(e)} → {carpeta_drive(e)}")
    return "\n".join(lineas)


def pausar_cmd() -> int:
    e = leer_json(ESTADO)
    if not e or not corrida_activa():
        print("No hay corrida activa.")
        return 0
    if leer_json(PAUSA):
        print("Ya estaba en pausa.")
        return 0
    candado = tomar_candado(CANDADO_DRIVE, esperar=True)   # si la corrida está guardando en Drive, espero a que acabe
    try:
        pids = pausar_arbol(e["pid"])
        os.kill(e["pid"], signal.SIGSTOP)
        escribir_json(PAUSA, {"pids": [e["pid"], *pids], "desde": ahora()})
    finally:
        candado.close()
    print(f"Corrida en pausa ({len(pids) + 1} procesos).")
    return 0


def reanudar_cmd() -> int:
    e = leer_json(ESTADO)
    pausa = leer_json(PAUSA)
    if not pausa:
        print("La corrida no estaba en pausa.")
        return 0
    if e and e.get("sin_aislamiento") and e["pasos"]["modelos"].get("estado") == "hecho" and drive_montado():
        print("No la reanudo: Drive sigue montado y el modelo corre sin jaula. Desmonta Drive y vuelve a correr la celda.")
        return 1
    seguir_pids(pausa["pids"])
    os.remove(PAUSA)
    print("Corrida reanudada.")
    return 0


def guardar_cmd() -> int:
    """Lo usa la celda de estado cuando ella montó Drive: con la corrida en pausa o ya terminada."""
    e = leer_json(ESTADO)
    if not e:
        print("No hay corrida que guardar.")
        return 0
    activa = corrida_activa()
    if activa and e.get("sin_aislamiento") and e["pasos"]["modelos"].get("estado") == "hecho" and not leer_json(PAUSA):
        print("No guardo con la corrida andando y Drive montado: primero `pausar`.")
        return 1
    if not os.path.isdir(os.path.dirname(e["ajustes"]["drive_resultados"])):
        print("Drive no está montado.")
        return 1
    dest = actualizar_local(e, final=not activa)
    n = copiar_arbol(dest, carpeta_drive(e))
    info = leer_json(DRIVE_INFO, {})
    info.update({"motivo": "cuaderno", "en": ahora(), "ok_en": ahora(), "resultado": f"ok, {n} archivos",
                 "error": None, "veces": info.get("veces", 0) + 1, "fallos_seguidos": 0})
    escribir_json(DRIVE_INFO, info)
    print(f"Guardado en Drive: {carpeta_drive(e)} ({n} archivos nuevos o cambiados).")
    return 0


def detener_cmd() -> int:
    e = leer_json(ESTADO)
    if not e or not corrida_activa():
        print("No hay corrida activa.")
        return 0
    pausa = leer_json(PAUSA)
    if pausa:
        seguir_pids(pausa["pids"])
        os.remove(PAUSA)
    os.kill(e["pid"], signal.SIGTERM)
    limite = ahora() + 60
    while ahora() < limite and corrida_activa():
        time.sleep(0.5)
    print("Corrida detenida." if not corrida_activa() else "Pedí detenerla; todavía está cerrando.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("lanzar", "correr"):
        s = sub.add_parser(n)
        s.add_argument("--ajustes", required=True)
        if n == "correr":
            s.add_argument("--candado-fd", type=int)
    s = sub.add_parser("estado")
    s.add_argument("--json", action="store_true")
    s.add_argument("--vivo", action="store_true")
    s = sub.add_parser("sincronizar")
    s.add_argument("--motivo", default="tarea")
    s.add_argument("carpeta", nargs="?")   # la carpeta del brazo que pasa la suite; no hace falta
    for n in ("pausar", "reanudar", "guardar", "detener", "tablas"):
        sub.add_parser(n)
    a = ap.parse_args()
    if a.cmd == "lanzar":
        return lanzar(a.ajustes)
    if a.cmd == "correr":
        return correr(a.ajustes, a.candado_fd)
    if a.cmd == "estado":
        print(estado_vivo() if a.vivo else resumen(a.json))
        return 0
    if a.cmd == "sincronizar":
        r = sincronizar(a.motivo)
        if r.startswith("falló"):
            print("Drive:", r, flush=True)
        return 0
    if a.cmd == "tablas":
        e = leer_json(ESTADO)
        print(f"{escribir_tabla_brazos(e) if e else 0} filas en {CONTENT}/tabla_brazos.csv")
        return 0
    return {"pausar": pausar_cmd, "reanudar": reanudar_cmd, "guardar": guardar_cmd, "detener": detener_cmd}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
