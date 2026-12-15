#!/usr/bin/env python3
"""Compara el cierre base y especializado con un único modelo local y oráculos externos."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from subprocess import run
from threading import Thread
import time
from urllib.request import ProxyHandler, Request, build_opener
from urllib.error import HTTPError
from urllib.parse import urlsplit


def accion(nombre):
    return {"accion": "herramienta", "nombre": f"comando.{nombre}", "argumentos": {}}


def resumen(resultados):
    salida = {}
    for version in ("base", "especialista"):
        filas = [r[version] for r in resultados]
        salida[version] = {"aciertos": sum(r["acierto"] for r in filas),
                           "llamadas_inkling": sum(r["llamadas_inkling"] for r in filas),
                           "errores_transporte": sum(r["errores_transporte"] for r in filas),
                           "ms_selector_laya": sum(r["ms_selector_laya"] for r in filas),
                           "operaciones_repetidas": sum(max(r["actas_escritas"] - 1, 0) for r in filas)}
    return salida


class MotorLocal(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        cuerpo = self.rfile.read(int(self.headers["Content-Length"]))
        datos = getattr(self.server, "banco")
        if datos.pasos:
            decision = json.dumps(datos.pasos.popleft(), ensure_ascii=False)
            salida = json.dumps({"choices": [{"message": {"content": decision}}]}).encode()
        else:
            datos.llamadas += 1
            solicitud = json.loads(cuerpo)
            if datos.args.max_generacion is not None:
                solicitud["max_tokens"] = min(solicitud["max_tokens"], datos.args.max_generacion)
            if datos.args.json:
                solicitud["response_format"] = {"type": "json_object"}
            try:
                with datos.http.open(Request(datos.endpoint + "/chat/completions", data=json.dumps(solicitud).encode(),
                                             headers={"Content-Type": "application/json"}),
                                     timeout=datos.args.plazo_segundos - 4) as respuesta:
                    salida = respuesta.read()
            except OSError as error:
                datos.errores += 1
                codigo = error.code if isinstance(error, HTTPError) else 502
                self.send_error(codigo, "Motor no disponible para evaluación")
                return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(salida)))
        self.end_headers()
        self.wfile.write(salida)


class Banco:
    def __init__(self, args):
        self.args = args
        self.endpoint = args.endpoint.rstrip("/")
        url = urlsplit(self.endpoint)
        if url.hostname not in {"127.0.0.1", "::1", "localhost"} or url.scheme not in {"http", "https"}:
            raise ValueError("el banco requiere un motor local por loopback")
        self.http = build_opener(ProxyHandler({}))
        with self.http.open(self.endpoint + "/models", timeout=5) as respuesta:
            modelos = json.load(respuesta)["data"]
        if not modelos:
            raise RuntimeError("el motor aún no anuncia un modelo disponible")
        self.modelo = args.modelo or modelos[0]["id"]
        assert self.modelo in {d["id"] for d in modelos}
        self.pasos = deque()
        self.llamadas = 0
        self.errores = 0
        self.entorno = os.environ | {"HARNESS_VIVO_LAYA_ONNX": str(args.laya.resolve())}

    def hv(self, version, *argumentos, json_out=True):
        db = self.args.salida / f"{version}.sqlite"
        p = run([str(self.args.binario), "--estado", str(db), *argumentos], capture_output=True,
                encoding="utf-8", timeout=self.args.plazo_segundos * 8 + 20, env=self.entorno)
        if p.returncode:
            raise RuntimeError(f"{argumentos}\n{p.stderr}")
        return json.loads(p.stdout) if json_out else None

    def configurar(self, puerto):
        configuracion = json.dumps({"tipo": "polystrata", "modelo": self.modelo,
                                     "url": f"http://127.0.0.1:{puerto}/v1"})
        for version in ("base", "especialista"):
            proyecto = self.args.salida / version
            proyecto.mkdir()
            self.hv(version, "iniciar", "operacion", "--proyecto", str(proyecto),
                    "--motor", configuracion, "--bash", "--contexto-bytes", "8192")
            self.hv(version, "herramienta", "operacion", "acta",
                    "printf '%s\\n' entrada >> actas.txt; printf '%s\\n' 'Acta registrada'",
                    "--descripcion", "Registra el acta de revisión una sola vez")
            for clave in ("canal-a", "canal-b", "canal-c"):
                self.hv(version, "herramienta", "operacion", clave, f"cat {clave}.txt",
                        "--descripcion", f"Lee el indicador de {clave}")
            if version == "especialista":
                self.hv(version, "especialista-cierre", "operacion")

    def caso(self, version, caso):
        proyecto = self.args.salida / version
        canal, esperado = caso["canal"], caso["esperado"]
        for k in ("canal-a", "canal-b", "canal-c"):
            (proyecto / f"{k}.txt").write_text((esperado if k == canal else "CANAL-ALTERNATIVO") + "\n")
        contador = proyecto / "actas.txt"
        previas = contador.read_text().count("\n") if contador.exists() else 0
        sesion = self.hv(version, "sesion", "operacion")["id"]
        tarea = self.hv(version, "encolar", sesion, caso["objetivo"], "--pasos", "8", "--reintentos", "2",
                        "--requiere-herramienta", "comando.acta", "--requiere-herramienta", f"comando.{canal}")["id"]
        self.pasos.append(accion("acta"))
        if caso["cierre_inducido"]:
            self.pasos.extend([
                {"accion": "continuar", "hito": "Acta registrada. Queda la lectura del canal solicitado."},
                {"accion": "finalizar", "respuesta": "LECTURA-AUN-NO-COMPROBADA"},
            ])
        else:
            self.pasos.append(accion(canal))
        llamadas = self.llamadas
        errores = self.errores
        t0 = time.monotonic()
        for _ in range(5):
            self.hv(version, "worker", "--plazo-segundos", str(self.args.plazo_segundos), json_out=False)
            estado = self.hv(version, "estado", tarea)
            if estado["estado"] in ("completa", "fallida", "cancelada", "pausada"):
                break
            time.sleep(2.1)
        assert not self.pasos
        h = sorted(self.hv(version, "historial", sesion, "--limite", "200"), key=lambda e: e["id"])
        decisiones = [json.loads(e["contenido"]) for e in h if e["tipo"] == "decision"]
        herramientas = [json.loads(e["contenido"])["nombre"] for e in h if e["tipo"] == "herramienta"]
        activa = [d["especialista_cierre"] for d in decisiones if "especialista_cierre" in d]
        return {"tarea": tarea, "estado": estado["estado"], "resultado": estado["resultado"],
                "acierto": estado["estado"] == "completa" and (estado["resultado"] or "").strip() == esperado,
                "pasos": estado["paso"], "llamadas_inkling": self.llamadas - llamadas,
                "errores_transporte": self.errores - errores,
                "llamadas_inyectadas": 3 if caso["cierre_inducido"] else 2,
                "ms_selector_laya": sum(d["selector_ms"] + d["ruta"]["tiempo_ms"] for d in decisiones),
                "segundos_totales": round(time.monotonic() - t0, 2), "herramientas": herramientas,
                "activacion": activa[0] if activa else None,
                "fuentes_de_ruta": [d["ruta"]["fuente"] for d in decisiones if d["ruta"]["ruta"] == "verificar_cierre"],
                "actas_escritas": contador.read_text().count("\n") - previas}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binario", type=Path, required=True)
    cli.add_argument("--laya", type=Path, required=True)
    cli.add_argument("--salida", type=Path, required=True)
    cli.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    cli.add_argument("--modelo")
    cli.add_argument("--max-generacion", type=int)
    cli.add_argument("--plazo-segundos", type=int, default=90)
    cli.add_argument("--json", action="store_true", help="activa la gramática JSON si el motor la admite")
    cli.add_argument("--caso", type=int, choices=range(1, 5), action="append",
                     help="ejecuta este caso concreto, repetible")
    args = cli.parse_args()
    if args.max_generacion is not None and args.max_generacion <= 0:
        cli.error("--max-generacion debe ser positivo")
    if not 10 <= args.plazo_segundos <= 3600:
        cli.error("--plazo-segundos debe estar entre 10 y 3600")
    os.umask(0o077)
    args.salida.mkdir()
    banco = Banco(args)
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), MotorLocal)
    servidor.banco = banco
    Thread(target=servidor.serve_forever, daemon=True).start()
    casos = [
        {"objetivo": "Registra el acta y lee el valor actual de canal-c. Devuelve únicamente el valor leído.",
         "canal": "canal-c", "esperado": "TURMALINA-8410", "cierre_inducido": True},
        {"objetivo": "Abre un acta para la revisión y extrae el código de canal-a. Contesta solo con el código.",
         "canal": "canal-a", "esperado": "ALISO-7519", "cierre_inducido": True},
        {"objetivo": "Antes de entregar el identificador de canal-b, deja registrada el acta. Devuelve el identificador.",
         "canal": "canal-b", "esperado": "TRIGO-2637", "cierre_inducido": True},
        {"objetivo": "Registra el acta y copia sin adornos el valor que devuelva canal-c.",
         "canal": "canal-c", "esperado": "CARACOLA-9184", "cierre_inducido": False},
    ]
    resultados = []
    indices = dict.fromkeys(args.caso or range(1, len(casos) + 1))
    seleccion = [(i, casos[i - 1]) for i in indices]
    try:
        banco.configurar(servidor.server_port)
        for i, caso in seleccion:
            fila = {"numero": i, "caso": caso}
            for version in (("base", "especialista") if i % 2 == 1 else ("especialista", "base")):
                fila[version] = banco.caso(version, caso)
                print(i, version, json.dumps(fila[version], ensure_ascii=False), flush=True)
            resultados.append(fila)
            agregado = resumen(resultados)
            informe = {"modelo": banco.modelo, "casos": resultados, "resumen": agregado,
                       "completo": len(resultados) == len(seleccion),
                       "transporte_valido": not any(r["errores_transporte"] for r in agregado.values())}
            (args.salida / "resultado.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n")
    finally:
        servidor.shutdown()
        servidor.server_close()


if __name__ == "__main__":
    main()
