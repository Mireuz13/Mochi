"""Repite sin GPU el bucle de lecturas que tuvo Qwen en el turno 1 del proyecto Pampa (brazo «mundo», 2026-12-17)
y compara qué le devuelve cada harness.

El motor falso (motor_falso.py) responde, en orden, las 61 llamadas grabadas en bucle_pampa_turno1.json, sin mirar
lo que el harness le contesta. Así los dos brazos reciben exactamente las mismas llamadas, y lo único que cambia es
lo que el harness le habría puesto delante al modelo. Mide cuántas lecturas reemplazó la memoria de relecturas
(guardias.rs, GuardiaRelectura), cuántos bytes de salida de lecturas recibió el modelo y, paso a paso, qué parte de
los casos de Pampa tenía delante (lo que quedaba en su ventana de 32.768 tokens, la de la corrida grabada).

No mide si un modelo real deja de leer y escribe código: un motor que repite un guion no reacciona a nada.

Uso, desde scripts/:  python3 repeticion/repetir_bucle.py [traza.json] [activar de «mundo»]
Trazas: bucle_pampa_turno1.json (17-12, el bucle de lecturas), pampa_mundo_19dic_turno1.json (19-12, «mundo» con la
copia de lecturas: 13 casos contra 103 de «rama») y pampa_rama_19dic_turno1.json (19-12, «rama», con su razonamiento).
Para comparar con la copia, el segundo argumento puede ser
mundo_jepa,conductas_vivas,experiencia,jepa_adaptador_v2,jepa_aprende_en_tarea,copia_lecturas.
Necesita el binario compilado (HARNESS_VIVO_BIN, o target/debug/harness-vivo) y bubblewrap en el PATH.
"""
import json, os, socket, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
SCRIPTS = AQUI.parent
MARCA = "[memoria] No te lo muestro otra vez"
TRAZA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else AQUI / "bucle_pampa_turno1.json"
# Un solo turno: el guion corto cabe en el mínimo de 60 s; el de 113 llamadas corre pruebas de verdad y tarda más.
HORAS = "0.005" if TRAZA.name == "bucle_pampa_turno1.json" else "0.06"
BRAZOS = [("rama", ""), ("mundo", sys.argv[2] if len(sys.argv) > 2 else "mundo_jepa,conductas_vivas,experiencia,jepa_adaptador_v2,jepa_aprende_en_tarea")]


def puerto_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def lineas(textos):
    return {l.strip() for t in textos for l in t.splitlines() if len(l.strip()) >= 4}


CASOS = lineas(p.read_text(encoding="utf-8") for p in (SCRIPTS / "proyecto_pampa/casos").glob("*/*.pampa"))


def casos_a_la_vista(registro):
    """Parte de las líneas de los casos que estaba en el pedido al modelo, en promedio sobre los pasos."""
    partes = []
    for fila in registro.read_text(encoding="utf-8").splitlines():
        texto = "\n".join(m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
                          for m in json.loads(fila)["mensajes"])
        # leer_archivo numera las líneas («   12\t...»): se compara sin el número.
        vistas = {l.split("\t", 1)[1].strip() if "\t" in l and l.split("\t", 1)[0].strip().isdigit() else l.strip()
                  for l in texto.splitlines()}
        partes.append(len(CASOS & vistas) / len(CASOS))
    return round(sum(partes) / len(partes), 2) if partes else 0.0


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
        registro = salida / f"pedidos_{etiqueta}.jsonl"
        motor = subprocess.Popen([sys.executable, str(AQUI / "motor_falso.py"), str(puerto),
                                  str(TRAZA)], env=dict(os.environ, MOTOR_REGISTRO=str(registro)))
        time.sleep(1)
        try:
            env = dict(os.environ, HARNESS_VIVO_BIN=binario, HARNESS_VIVO_EVAL_MOTOR=f"http://127.0.0.1:{puerto}",
                       HARNESS_VIVO_EVAL_SALIDA=str(salida))
            brazos = json.dumps([{"modelo": "falso", "etiqueta": etiqueta, "activar": activar}])
            subprocess.run([sys.executable, "eval_continua.py", "--brazos", brazos, "--horas", HORAS, "--pasos", "125",
                            "--plazo", "900", "--salida", f"comp_{etiqueta}.json"],
                           cwd=SCRIPTS, env=env, check=True, timeout=900, stdout=subprocess.DEVNULL)
        finally:
            motor.kill()
        res[etiqueta] = medir(salida / "ab_continua" / etiqueta / "estado.sqlite")
        res[etiqueta]["casos_a_la_vista"] = casos_a_la_vista(registro)
        print(f"{etiqueta:6}: {res[etiqueta]}")
    return res


if __name__ == "__main__":
    main()
