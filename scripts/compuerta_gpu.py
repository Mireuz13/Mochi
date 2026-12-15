#!/usr/bin/env python3
"""Compuerta de entrada a GPU del Nivel 3 (meta-harness, 2026-12-06).

Ningún experimento usa la RTX 3060 sin pasar estas comprobaciones deterministas (las fallas de §13.11 fueron
justamente saltarse alguna):
  1. pruebas: `cargo test` completo en verde y la prueba de regresión nombrada existe y pasa
     (que falle SIN el parche se comprueba al escribirla; aquí se exige que exista y esté en la batería).
  2. binario: el binario que usará el experimento es más nuevo que todo `src/` (se compiló después del último cambio).
  3. fusión: si el modelo de la config trae `<shard>.lora.json`, los offsets de los tensores de expertos coinciden
     con la base (el pack los guarda absolutos).
  4. arranque: el servidor levanta con esa config y responde un pedido corto (se niega si hay una evaluación
     corriendo: no comparte la GPU).
Uso: compuerta_gpu.py --config CFG.json --binario target-ab2/release/harness-vivo --prueba NOMBRE [--sin-arranque]
Sale con código 0 solo si todo pasa.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HV = Path.home() / "ai/herramientas/harness-vivo"
ENGINE = Path.home() / "ai/terceros/PolyStrata"
VENV_GGUF = Path.home() / "ai/herramientas/venv-lora-qwen4/bin/python"
PUERTO = 28091  # distinto del de las evaluaciones (28081)


def paso(nombre, ok, detalle=""):
    print(f"[{'PASA' if ok else 'NO PASA'}] {nombre}{': ' + detalle if detalle else ''}", flush=True)
    return ok


def bateria():
    r = subprocess.run(["nice", "-n", "19", "cargo", "test", "--release", "--target-dir", "target-det", "-j", "2"],
                       cwd=HV, capture_output=True, text=True)
    lineas = [l for l in r.stdout.splitlines() if l.startswith("test result:")]
    fallidas = sorted({l.split()[1] for l in r.stdout.splitlines() if l.startswith("test ") and l.endswith("FAILED")})
    rojo = r.returncode != 0 or any("FAILED" in l for l in lineas)
    return rojo, lineas, fallidas, r.stderr[-400:]


def pruebas(prueba: str) -> bool:
    rojo, lineas, fallidas, err = bateria()
    if rojo:
        # Una falla que pasa al reintentar se reporta como intermitente (no se esconde); dos fallas cierran.
        rojo2, lineas2, fallidas2, err2 = bateria()
        if not rojo2:
            print(f"[AVISO] pruebas intermitentes (fallaron una vez y pasaron al reintentar): {fallidas}", flush=True)
            rojo, lineas = False, lineas2
        else:
            fallidas, err = fallidas2, err2
    detalle = f"{len(lineas)} grupos" + (f" con fallas: {fallidas or err}" if rojo else " en verde")
    ok1 = paso("batería completa", not rojo, detalle)
    r2 = subprocess.run(["nice", "-n", "19", "cargo", "test", "--release", "--target-dir", "target-det", "-j", "2",
                         prueba], cwd=HV, capture_output=True, text=True)
    pasaron = sum(int(l.split("ok. ")[1].split(" passed")[0]) for l in r2.stdout.splitlines()
                  if l.startswith("test result: ok."))
    ok2 = paso(f"prueba de regresión '{prueba}'", r2.returncode == 0 and pasaron >= 1, f"{pasaron} pasaron")
    return ok1 and ok2


def binario(ruta: Path) -> bool:
    if not ruta.is_file():
        return paso("binario", False, f"no existe {ruta}")
    mas_nuevo = max(p.stat().st_mtime for p in (HV / "src").rglob("*.rs"))
    return paso("binario más nuevo que src/", ruta.stat().st_mtime >= mas_nuevo,
                time.strftime("%H:%M:%S", time.localtime(ruta.stat().st_mtime)))


def fusion(cfg: dict) -> bool:
    args = cfg.get("args", [])
    if "--native" not in args:
        return paso("fusión", True, "sin --native")
    shard = Path(args[args.index("--native") + 1])
    marca = shard.with_name(shard.name + ".lora.json")
    if not marca.exists():
        return paso("fusión", True, "modelo base (sin marca .lora.json)")
    base = json.loads(marca.read_text())["base"]
    codigo = (
        "import sys; sys.path.insert(0, %r)\n"
        "from gguf import GGUFReader\n"
        "o = lambda p: {t.name: int(t.data_offset) for t in GGUFReader(p).tensors if '_exps' in t.name}\n"
        "a, b = o(%r), o(%r)\n"
        "d = [n for n in a if b.get(n) != a[n]]\n"
        "print(len(a), len(d))\n" % (str(Path.home() / "ai/src/llama.cpp-flint/gguf-py"), base, str(shard)))
    r = subprocess.run([str(VENV_GGUF), "-c", codigo], capture_output=True, text=True)
    try:
        total, distintos = map(int, r.stdout.split())
    except ValueError:
        return paso("fusión: offsets de expertos", False, r.stderr.strip()[-300:])
    return paso("fusión: offsets de expertos", total > 0 and distintos == 0, f"{total - distintos}/{total} iguales a la base")


def arranque(cfg_path: Path) -> bool:
    if subprocess.run(["pgrep", "-f", "^python3 evaluar_vivo.py"], capture_output=True).returncode == 0:
        return paso("arranque del servidor", False, "hay una evaluación corriendo: no comparto la GPU")
    cfg = json.loads(cfg_path.read_text())
    cfg["port"] = PUERTO
    tmp = Path("/tmp") / f"compuerta-{os.getpid()}"
    tmp.mkdir(exist_ok=True)
    cfg["log"] = str(tmp / "motor.log")
    (tmp / "cfg.json").write_text(json.dumps(cfg))
    log = open(tmp / "servidor.log", "w")
    proc = subprocess.Popen([str(ENGINE / ".venv/bin/python"), "serve/server.py", "--engine", "strata", "--config",
                             str(tmp / "cfg.json"), "--port", str(PUERTO)], cwd=ENGINE, stdout=log, stderr=log)
    try:
        t0 = time.time()
        while time.time() - t0 < 900:
            if proc.poll() is not None:
                cola = (tmp / "motor.log").read_text(errors="replace")[-600:] if (tmp / "motor.log").exists() else ""
                return paso("arranque del servidor", False, f"salió con código {proc.returncode}: {cola}")
            try:
                m = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PUERTO}/v1/models", timeout=5))
                if m.get("data"):
                    break
            except Exception:
                pass
            time.sleep(5)
        else:
            return paso("arranque del servidor", False, "no levantó en 15 min")
        cuerpo = json.dumps({"model": m["data"][0]["id"], "max_tokens": 64, "temperature": 0,
                             "messages": [{"role": "user", "content": "Responde solo: OK"}],
                             "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PUERTO}/v1/chat/completions", cuerpo,
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        texto = (r["choices"][0]["message"].get("content") or "").strip()
        return paso("arranque del servidor y pedido corto", bool(texto), f"{time.time() - t0:.0f} s, respuesta {texto[:40]!r}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--binario", type=Path, required=True)
    ap.add_argument("--prueba", required=True, help="nombre de la prueba de regresión del cambio")
    ap.add_argument("--sin-arranque", action="store_true", help="salta el paso 4 (p. ej. con la GPU ocupada)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    ok = binario(a.binario if a.binario.is_absolute() else HV / a.binario)
    ok = fusion(cfg) and ok
    ok = pruebas(a.prueba) and ok
    if not a.sin_arranque:
        ok = arranque(a.config) and ok
    print("COMPUERTA:", "ABIERTA" if ok else "CERRADA")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
