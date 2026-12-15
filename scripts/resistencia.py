#!/usr/bin/env python3
"""Ejercicio de durabilidad con datos sintéticos y reloj real."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic, sleep, time

MEDICION = '''from datetime import datetime, timezone
from pathlib import Path
import json

archivo = Path("contador")
n = int(archivo.read_text()) + 1 if archivo.exists() else 1
temporal = Path("contador.nuevo")
temporal.write_text(str(n))
temporal.replace(archivo)
print(json.dumps({"ronda": n, "desde": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
'''


def huella(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exigir(condicion: bool, mensaje: str) -> None:
    if not condicion:
        raise RuntimeError(mensaje)


class Ensayo:
    def __init__(self, salida: Path, binario: Path, rondas: int, intervalo: int, arrancar_caida: bool):
        self.salida = salida.resolve()
        self.salida.mkdir(mode=0o700, parents=True)
        self.proyecto = self.salida / "proyecto"
        self.proyecto.mkdir(mode=0o700)
        self.db = self.salida / "estado.sqlite"
        self.proceso: subprocess.Popen | None = None
        self.rondas = rondas
        self.intervalo = intervalo
        self.arrancar_caida = arrancar_caida
        self.caida_iniciada = threading.Event()
        self.caida_continuar = threading.Event()
        self.inicio = monotonic()
        self.binario = self.salida / "harness-vivo"
        shutil.copy2(binario, self.binario)
        (self.proyecto / "medicion.py").write_text(MEDICION, encoding="utf-8")
        self.entorno = {k: v for k, v in os.environ.items() if not k.startswith("HARNESS_VIVO_")}
        self.log_worker = (self.salida / "worker.log").open("ab")

    def nota(self, evento: str, **datos) -> None:
        item = {"fecha": datetime.now(timezone.utc).isoformat(), "evento": evento, **datos}
        with (self.salida / "eventos.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(item, ensure_ascii=False), file=f, flush=True)
            os.fsync(f.fileno())
        print(json.dumps(item, ensure_ascii=False), flush=True)

    def archivo(self, nombre: str, datos: dict) -> None:
        tmp = self.salida / f"{nombre}.nuevo"
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.salida / nombre)

    def orden(self, *args: str):
        r = subprocess.run(
            [str(self.binario), "--estado", str(self.db), *args],
            check=True, text=True, capture_output=True, timeout=25, env=self.entorno,
        )
        return json.loads(r.stdout) if r.stdout else None

    def arrancar(self) -> None:
        self.proceso = subprocess.Popen(
            [str(self.binario), "--estado", str(self.db), "worker", "--vigilar", "--plazo-segundos", "12"],
            env=self.entorno, cwd=self.salida, stdout=self.log_worker, stderr=self.log_worker,
        )
        self.nota("worker_en_marcha", pid=self.proceso.pid)

    def interrumpir(self, fase: str) -> None:
        exigir(self.proceso is not None and self.proceso.poll() is None, "el worker de la prueba terminó")
        pid = self.proceso.pid
        self.proceso.kill()
        exigir(self.proceso.wait(timeout=10) == -9, "el worker no terminó con la señal esperada")
        self.nota("worker_interrumpido", fase=fase, pid=pid)
        self.proceso = None

    def responder(self, prompt: str) -> dict:
        if self.arrancar_caida and not self.caida_iniciada.is_set():
            self.caida_iniciada.set()
            exigir(self.caida_continuar.wait(timeout=20), "la caída de prueba no fue confirmada")
        m = re.search(r"\nPaso (\d+) de ", prompt)
        exigir(m is not None, "falta el paso persistido")
        paso = int(m.group(1))
        if paso == 1 and "Verificación anterior" not in prompt:
            return {"accion": "finalizar", "respuesta": "Cierre prematuro de prueba"}
        if paso % 2 == 1:
            ronda = (paso + 1) // 2
            if ronda > 1:
                exigir(f"RONDA-COMPLETA-{ronda - 1}" in prompt, "falta el hito de la ronda anterior")
            return {"accion": "herramienta", "nombre": "comando.medir", "argumentos": {}}
        ronda = paso // 2
        exigir(f'"ronda": {ronda}' in prompt or f'"ronda":{ronda}' in prompt
               or f'\\"ronda\\": {ronda}' in prompt, f"falta evidencia de la medición {ronda}")
        if ronda == self.rondas:
            return {"accion": "finalizar", "respuesta": "RESISTENCIA-COMPLETA"}
        return {"accion": "continuar", "hito": f"RONDA-COMPLETA-{ronda}",
                "esperar_segundos": self.intervalo}

    def servir(self):
        ensayo = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                try:
                    exigir(self.path == "/v1/chat/completions", "ruta inválida")
                    n = int(self.headers["Content-Length"])
                    exigir(0 < n < 262_144, "solicitud fuera de tamaño")
                    pedido = json.loads(self.rfile.read(n))
                    exigir(pedido.get("model") == "resistencia-fixture", "modelo incorrecto")
                    decision = ensayo.responder(pedido["messages"][-1]["content"])
                    salida = {"choices": [{"message": {"content": json.dumps(decision)}}]}
                    codigo = 200
                except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
                    ensayo.nota("fallo_modelo_sintetico", detalle=str(error))
                    salida, codigo = {"error": str(error)}, 400
                data = json.dumps(salida).encode()
                try:
                    self.send_response(codigo)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        servidor = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=servidor.serve_forever, daemon=True).start()
        return servidor

    def tomar_estado(self, tarea: str) -> tuple[dict, list[dict]]:
        with sqlite3.connect(self.db.as_uri() + "?mode=ro", uri=True, timeout=5) as c:
            c.row_factory = sqlite3.Row
            c.execute("BEGIN")
            estado = c.execute(
                "SELECT estado,paso,disponible,lease,efecto,resultado FROM tareas WHERE id=?", (tarea,),
            ).fetchone()
            eventos = c.execute(
                "SELECT id,tipo,contenido,fecha FROM eventos WHERE tarea=? ORDER BY id", (tarea,),
            ).fetchall()
            return dict(estado), [dict(e) for e in eventos]

    def ejecutar(self) -> None:
        servidor = self.servir()
        try:
            puerto = servidor.server_address[1]
            self.orden("iniciar", "resistencia", "--proyecto", str(self.proyecto),
                       "--motor", json.dumps({"tipo": "local", "url": f"http://127.0.0.1:{puerto}/v1",
                                             "modelo": "resistencia-fixture"}), "--bash")
            self.orden("herramienta", "resistencia", "medir", "python3 medicion.py",
                       "--descripcion", "Medición reproducible del ensayo")
            self.orden("hecho", "vincular", "resistencia", "ronda", "medir", "--asunto",
                       "Número de ronda medida", "--valor-json", "/ronda", "--desde-json", "/desde")
            sesion = self.orden("sesion", "resistencia")["id"]
            tarea = self.orden(
                "encolar", sesion, "Mide cada ronda del ensayo y conserva el último hito antes de esperar.",
                "--pasos", str(self.rondas * 2 + 3), "--horas", str(max(1, (self.rondas - 1) * self.intervalo // 3600 + 2)),
                "--requiere-herramienta", "comando.medir", "--requiere-observacion", "ronda",
                "--aprender-de-errores",
            )["id"]
            self.archivo("manifest.json", {"tarea": tarea, "sesion": sesion, "rondas": self.rondas,
                         "intervalo_segundos": self.intervalo, "espera_minima": (self.rondas - 1) * self.intervalo,
                         "binario_sha256": huella(self.binario), "inicio_unix": time()})
            self.arrancar()
            if self.arrancar_caida:
                exigir(self.caida_iniciada.wait(timeout=18), "el worker no llegó al turno interrumpido")
                estado, _ = self.tomar_estado(tarea)
                exigir(estado["estado"] == "activa" and estado["efecto"] == 0, "la caída necesita una reserva sin efectos")
                self.interrumpir("respuesta_del_modelo")
                self.caida_continuar.set()
                self.arrancar()

            reiniciados = set()
            limite = monotonic() + (self.rondas - 1) * self.intervalo + 360
            while monotonic() < limite:
                exigir(self.proceso is not None and self.proceso.poll() is None, "el worker terminó antes de completar el ensayo")
                estado, eventos = self.tomar_estado(tarea)
                if estado["estado"] in ("completa", "fallida", "cancelada", "pausada"):
                    break
                nuevos = [e for e in eventos if e["tipo"] == "hito" and e["id"] not in reiniciados]
                if nuevos:
                    hito = nuevos[-1]
                    # La pausa programada está guardada en SQLite antes de matar el worker.
                    exigir(estado["estado"] == "en_cola", "el nuevo hito no dejó la tarea en espera")
                    exigir(estado["disponible"] >= hito["fecha"] + self.intervalo, "temporizador mal persistido")
                    reiniciados.add(hito["id"])
                    self.nota("hito_persistido", paso=estado["paso"], hito=hito["id"],
                              siguiente_unix=estado["disponible"])
                    self.interrumpir("entre_mediciones")
                    self.arrancar()
                sleep(0.25 if self.intervalo < 20 else 1)
            else:
                raise RuntimeError("se agotó el tiempo del ensayo")

            exigir(estado["estado"] == "completa" and estado["resultado"] == "RESISTENCIA-COMPLETA", str(estado))
            exigir(len(reiniciados) == self.rondas - 1, "faltaron reinicios durante las esperas")
            exigir(sum(e["tipo"] == "fallo_verificacion" for e in eventos) == 1, "faltó el rechazo del cierre prematuro")
            if self.arrancar_caida:
                exigir(any(e["tipo"] == "recuperacion" for e in eventos), "faltó recuperar la reserva interrumpida")
            cronologia = self.orden("hecho", "cronologia", sesion, "ronda", "--limite", str(self.rondas))
            exigir([int(h["valor"]) for h in cronologia] == list(range(self.rondas, 0, -1)), "historial de rondas incompleto")
            exigir(int((self.proyecto / "contador").read_text()) == self.rondas, "el comando se ejecutó más de una vez")
            exigir(self.orden("aprendizaje", "resistencia")["correcciones_verificadas"] == 1,
                   "faltó la corrección verificable del paso rechazado")
            duracion = monotonic() - self.inicio
            exigir(duracion >= (self.rondas - 1) * (self.intervalo - 1), "el reloj del ensayo no cubrió los intervalos")
            self.archivo("resultado.json", {"estado": "completa", "duracion_real_segundos": round(duracion, 2),
                         "reinicios_entre_mediciones": len(reiniciados), "rondas": self.rondas,
                         "recuperaciones": sum(e["tipo"] == "recuperacion" for e in eventos)})
            self.nota("ensayo_completo", segundos=round(duracion, 2))
        finally:
            if self.proceso is not None and self.proceso.poll() is None:
                self.proceso.terminate()
                try:
                    self.proceso.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.proceso.kill()
                    self.proceso.wait(timeout=8)
            servidor.shutdown()
            servidor.server_close()
            self.log_worker.close()


def main() -> None:
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binario", type=Path, required=True)
    cli.add_argument("--salida", type=Path, required=True)
    cli.add_argument("--rondas", type=int, default=5)
    cli.add_argument("--intervalo-segundos", type=int, default=43_215)
    cli.add_argument("--sin-caida-inicial", action="store_true")
    args = cli.parse_args()
    exigir(2 <= args.rondas <= 20 and 3 <= args.intervalo_segundos <= 7 * 86400, "parámetros de ensayo inválidos")
    exigir((args.rondas - 1) * args.intervalo_segundos < 30 * 86400, "ensayo excede la vida máxima de una tarea")
    raiz = args.salida.resolve()
    exigir(raiz.is_relative_to(Path.home().resolve()), "el proyecto del ensayo debe quedar bajo HOME para Bubblewrap")
    ensayo = Ensayo(raiz, args.binario, args.rondas, args.intervalo_segundos, not args.sin_caida_inicial)
    try:
        ensayo.ejecutar()
    except Exception as error:
        ensayo.nota("ensayo_fallido", detalle=str(error))
        raise


if __name__ == "__main__":
    main()
