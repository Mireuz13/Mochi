"""Repite sin GPU el bucle de lecturas que tuvo Qwen en el turno 1 del proyecto Pampa (brazo «mundo», 2026-12-17)
y compara qué le devuelve cada harness.

El motor falso (motor_falso.py) responde, en orden, las 61 llamadas grabadas en bucle_pampa_turno1.json, sin mirar
lo que el harness le contesta. Así los dos brazos reciben exactamente las mismas llamadas, y lo único que cambia es
lo que el harness le habría puesto delante al modelo. Mide cuántas lecturas reemplazó la memoria de relecturas
(guardias.rs, GuardiaRelectura) y cuántos bytes de salida de lecturas recibió el modelo.

No mide si un modelo real deja de leer y escribe código: un motor que repite un guion no reacciona a nada.

Uso, desde scripts/:  python3 repeticion/repetir_bucle.py
Necesita el binario compilado (HARNESS_VIVO_BIN, o target/debug/harness-vivo) y bubblewrap en el PATH.
"""
import json, os, socket, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
SCRIPTS = AQUI.parent
MARCA = "[memoria] No te lo muestro otra vez"
BRAZOS = [("rama", ""), ("mundo", "mundo_jepa,conductas_vivas,experiencia")]


def puerto_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def medir(db):
    con = sqlite3.connect(db)
    lecturas = cortadas = bytes_lect = 0
    primera = None
    for n, (c,) in enumerate(con.execute(
            "select contenido from eventos where tipo in ('herramienta','fallo_herramienta') order by id"), 1):
        d = json.loads(c)
        if d.get("nombre") not in ("bash", "leer_archivo"):
            continue
        s = d.get("salida") or d.get("error") or ""
        lecturas += 1
        bytes_lect += len(s.encode())
        if s.startswith(MARCA):
            cortadas += 1
            primera = primera or n
    return {"lecturas": lecturas, "cortadas": cortadas, "primera_cortada_en_paso": primera, "bytes_lecturas": bytes_lect}


def main():
    binario = os.environ.get("HARNESS_VIVO_BIN") or str(SCRIPTS.parent / "target/debug/harness-vivo")
    # Fuera de /tmp: con el proyecto bajo /tmp el harness no avanza dentro de la jaula.
    base = Path.home() / ".cache/harness-vivo"
    base.mkdir(parents=True, exist_ok=True)
    salida = Path(tempfile.mkdtemp(prefix="repeticion_", dir=base))
    res = {}
    for etiqueta, activar in BRAZOS:
        puerto = puerto_libre()
        motor = subprocess.Popen([sys.executable, str(AQUI / "motor_falso.py"), str(puerto),
                                  str(AQUI / "bucle_pampa_turno1.json")])
        time.sleep(1)
        try:
            env = dict(os.environ, HARNESS_VIVO_BIN=binario, HARNESS_VIVO_EVAL_MOTOR=f"http://127.0.0.1:{puerto}",
                       HARNESS_VIVO_EVAL_SALIDA=str(salida))
            brazos = json.dumps([{"modelo": "falso", "etiqueta": etiqueta, "activar": activar}])
            subprocess.run([sys.executable, "eval_continua.py", "--brazos", brazos, "--horas", "0.005", "--pasos", "70",
                            "--plazo", "900", "--salida", f"comp_{etiqueta}.json"],
                           cwd=SCRIPTS, env=env, check=True, timeout=900, stdout=subprocess.DEVNULL)
        finally:
            motor.kill()
        res[etiqueta] = medir(salida / "ab_continua" / etiqueta / "estado.sqlite")
        print(f"{etiqueta:6}: {res[etiqueta]}")
    return res


if __name__ == "__main__":
    main()
