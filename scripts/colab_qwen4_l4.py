#!/usr/bin/env python3
"""Orquestador seguro de Colab L4 (`colab` o `colab2`) para entrenar el LoRA de Qwen4-35B-A3B.

Reglas estrictas implementadas:
  - Soporta `--cuenta colab` o `--cuenta colab2` (sin mezclar llaves ni sesiones).
  - Verifica con `nvidia-smi` que la VM asignada sea L4.
  - Sube bundle `.tgz` autocontenido (`datos.jsonl`, `chat_template.jinja`, `entrenar_qwen4_l4.py`).
  - Lanza desacoplado (`nohup setsid`), vigila con latido cada 2-4 min verificando progreso real en el log
    (si no hay bytes nuevos en 25 min, aborta y apaga la VM).
  - Descarga `adaptador.tar.gz` y `resumen_entrenamiento.json`.
  - En `finally`, SIEMPRE ejecuta `stop` sobre la sesión y verifica `usage` en AMBAS cuentas (`0.00/hr`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

HOME = Path.home()
SCRIPTS_DIR = Path(__file__).resolve().parent
CHAT_TEMPLATE_DEFECTO = HOME / "ai/terceros/PolyStrata/qwen4-35b-port/pack40-gsq-iq3s-hpd7/tokenizer/chat_template.jinja"
WORK_REMOTO = "/content/qwen4-lora-l4"


def _limpiar_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def _cli(cuenta: str, *args: str, timeout: int = 180) -> str:
    env = {
        **os.environ,
        "REQUEST_TIMEOUT": "60",
        "COLAB_CLI_REQUEST_TIMEOUT": "60",
        "NO_COLOR": "1",
    }
    r = subprocess.run([cuenta, *args], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env, timeout=timeout)
    out = _limpiar_ansi((r.stdout or "") + (r.stderr or ""))
    if r.returncode != 0:
        raise RuntimeError(f"{cuenta} {' '.join(args[:3])} falló ({r.returncode}): {out[-1500:]}")
    return out


def _sesiones(cuenta: str) -> dict[str, str]:
    txt = _cli(cuenta, "sessions", timeout=60)
    res: dict[str, str] = {}
    for l in txt.splitlines():
        m = re.match(r"^\[([^\]]+)\].*\| Hardware: ([^|]+)\|", l)
        if m:
            res[m[1]] = m[2].strip()
    return res


def _verificar_usage_cero() -> dict[str, str]:
    out = {}
    for c in ("colab", "colab2"):
        try:
            u = _cli(c, "usage", timeout=45)
            lines = [l.strip() for l in u.splitlines() if any(k in l for k in ("Current balance", "Usage rate", "Active assignments"))]
            out[c] = " | ".join(lines)
        except Exception as exc:
            out[c] = f"error: {exc}"
    return out


def _exec_py(cuenta: str, sesion: str, codigo: str, timeout: int = 180) -> str:
    with tempfile.TemporaryDirectory(prefix="colab-q4-") as tmp:
        p = Path(tmp) / "run.py"
        p.write_text(codigo, encoding="utf-8")
        return _cli(cuenta, "exec", "-s", sesion, "-f", str(p), "--timeout", str(max(60, timeout - 30)), timeout=timeout)


def _empaquetar(datos: Path, chat_tpl: Path, tgz: Path) -> dict[str, Any]:
    assert datos.is_file(), f"Falta dataset: {datos}"
    assert chat_tpl.is_file(), f"Falta chat_template: {chat_tpl}"
    ent = SCRIPTS_DIR / "entrenar_qwen4_l4.py"
    assert ent.is_file(), f"Falta entrenador: {ent}"
    n_train = n_val = 0
    for l in datos.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        if d.get("particion", "entrenamiento") == "reserva":
            n_val += 1
        else:
            n_train += 1
    assert n_train > 0, "Dataset sin ejemplos de entrenamiento"
    tgz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "w:gz") as tar:
        tar.add(datos, arcname="datos.jsonl")
        tar.add(chat_tpl, arcname="chat_template.jinja")
        tar.add(ent, arcname="entrenar_qwen4_l4.py")
    return {"tgz": str(tgz), "bytes": tgz.stat().st_size, "train": n_train, "reserva": n_val}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Orquestador seguro Colab L4 para Qwen4-35B-A3B LoRA")
    ap.add_argument("--cuenta", choices=("colab", "colab2"), default="colab2")
    ap.add_argument("--sesion", default="qwen4-l4-auto")
    ap.add_argument("--datos", type=Path, required=True)
    ap.add_argument("--chat-template", type=Path, default=CHAT_TEMPLATE_DEFECTO)
    ap.add_argument("--destino", type=Path, required=True, help="Carpeta local donde guardar el adaptador descargado")
    ap.add_argument("--pasos", type=int, default=40)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-tok", type=int, default=3072)
    ap.add_argument("--max-sup", type=int, default=1536)
    ap.add_argument("--solo-sonda", action="store_true")
    ap.add_argument("--plan", action="store_true", help="Solo valida dataset y saldo sin abrir VM (0 unidades)")
    ap.add_argument("--latido-s", type=int, default=90)
    ap.add_argument("--max-sin-avance-s", type=int, default=1500)
    args = ap.parse_args(argv)

    args.destino.mkdir(parents=True, exist_ok=True)
    tgz = args.destino / "bundle_qwen4_l4.tgz"
    info_bundle = _empaquetar(args.datos, args.chat_template, tgz)
    saldos = _verificar_usage_cero()

    plan = {
        "cuenta": args.cuenta,
        "sesion": args.sesion,
        "bundle": info_bundle,
        "pasos": 3 if args.solo_sonda else args.pasos,
        "grad_accum": 2 if args.solo_sonda else args.grad_accum,
        "r": args.r,
        "alpha": args.alpha,
        "lr": args.lr,
        "max_tok": args.max_tok,
        "saldos_actuales": saldos,
    }
    if args.plan:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    print("== INICIANDO COLAB L4:", json.dumps(plan, ensure_ascii=False), flush=True)
    vm_abierta = False
    try:
        activas = _sesiones(args.cuenta)
        if args.sesion not in activas:
            for intento_vm in range(1, 4):
                print(f"== Creando sesión L4 '{args.sesion}' en {args.cuenta} (intento {intento_vm}/3)...", flush=True)
                try:
                    _cli(args.cuenta, "new", "--gpu", "L4", "-s", args.sesion, timeout=240)
                    vm_abierta = True
                    break
                except RuntimeError as exc:
                    if "Service Unavailable" in str(exc) and intento_vm < 3:
                        print("== Colab 503 Service Unavailable; reintentando en 45s...", flush=True)
                        time.sleep(45)
                        continue
                    raise
        else:
            print(f"== Reutilizando sesión existente '{args.sesion}' ({activas[args.sesion]})", flush=True)
            vm_abierta = True

        # 1) Verificar GPU L4, RAM y disco.
        sonda_hw = _exec_py(
            args.cuenta,
            args.sesion,
            """import json, os, shutil, subprocess
r = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
gpu = [x.strip() for x in r.stdout.splitlines() if x.strip()]
assert gpu and 'L4' in gpu[0], f'No es L4: {gpu}'
mem_gb = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1)
disk_gb = round(shutil.disk_usage('/content').free / 1e9, 1)
print('HW_OK=' + json.dumps({'gpu': gpu, 'ram_gb': mem_gb, 'disk_free_gb': disk_gb}))
""",
            timeout=120,
        )
        print(sonda_hw.strip(), flush=True)

        # 2) Subir bundle y extraer.
        _cli(args.cuenta, "upload", "-s", args.sesion, str(tgz), "/content/bundle_qwen4.tgz", timeout=180)
        print("== Bundle subido; preparando entorno Unsloth + lanzando entrenamiento desacoplado...", flush=True)

        flag_sonda = "--solo-sonda" if args.solo_sonda else ""
        lanzador = f"""import os, subprocess, tarfile, pathlib
work = pathlib.Path({WORK_REMOTO!r})
work.mkdir(parents=True, exist_ok=True)
for old in ('exit.code', 'adaptador.tar.gz'):
    if (work / old).exists():
        (work / old).unlink()
with tarfile.open('/content/bundle_qwen4.tgz', 'r:gz') as tf:
    tf.extractall(work)
script = work / 'run_all.sh'
script.write_text('''#!/usr/bin/env bash
set -euo pipefail
echo $$ > {WORK_REMOTO}/train.pid
trap 'rc=$?; echo $rc > {WORK_REMOTO}/exit.code; exit $rc' EXIT
cd {WORK_REMOTO}
echo "=== [1/3] Instalando dependencias Unsloth + transformers>=5.26.0 ==="
pip install --progress-bar off -U unsloth bitsandbytes peft accelerate hf_transfer sentencepiece protobuf
pip install --progress-bar off -U "transformers>=5.26.0"
python3 -c "import unsloth, transformers, peft, bitsandbytes; print('DEPS_OK', transformers.__version__, peft.__version__)"
echo "=== [2/3] Entrenando Qwen4-35B-A3B LoRA en L4 ==="
python3 -u entrenar_qwen4_l4.py \\
  --datos {WORK_REMOTO}/datos.jsonl \\
  --chat-template {WORK_REMOTO}/chat_template.jinja \\
  --salida {WORK_REMOTO}/salida \\
  --pasos {args.pasos} --grad-accum {args.grad_accum} \\
  --r {args.r} --alpha {args.alpha} --lr {args.lr} --max-tok {args.max_tok} --max-sup {args.max_sup} {flag_sonda}
echo "=== [3/3] Empaquetando adaptador ==="
tar -czf {WORK_REMOTO}/adaptador.tar.gz -C {WORK_REMOTO}/salida adaptador resumen_entrenamiento.json
echo "ALL_DONE_OK"
''', encoding='utf-8')
script.chmod(0o755)
logf = open(work / 'train.log', 'w')
p = subprocess.Popen(['bash', str(script)], stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
(work / 'train.pid').write_text(str(p.pid))
print(f'LAUNCHED_PID={{p.pid}}')
"""
        print(_exec_py(args.cuenta, args.sesion, lanzador, timeout=180).strip(), flush=True)

        # 3) Latido periódico con detección de progreso real y salida limpia.
        ultimo_bytes = -1
        ultimo_avance_ts = time.time()
        termino_ok = False
        while True:
            time.sleep(args.latido_s)
            try:
                obs = _exec_py(
                    args.cuenta,
                    args.sesion,
                    f"""import json, os, pathlib
w = pathlib.Path({WORK_REMOTO!r})
pid = int((w / 'train.pid').read_text().strip()) if (w / 'train.pid').is_file() else 0
exit_code = (w / 'exit.code').read_text().strip() if (w / 'exit.code').is_file() else None
vivo = False
if pid > 0 and exit_code is None:
    try:
        st = pathlib.Path(f'/proc/{{pid}}/stat').read_text()
        estado_proc = st.rsplit(')', 1)[1].split()[0]
        vivo = estado_proc != 'Z'
    except OSError:
        vivo = False
logp = w / 'train.log'
tam = logp.stat().st_size if logp.is_file() else 0
cola = logp.read_text(encoding='utf-8', errors='replace')[-1500:] if logp.is_file() else ''
print('OBS=' + json.dumps({{'vivo': vivo, 'exit_code': exit_code, 'tam': tam, 'done': (w / 'adaptador.tar.gz').is_file(), 'cola': cola}}))
""",
                    timeout=120,
                )
            except Exception as exc:
                print(f"[latido] aviso transitorio: {exc}", flush=True)
                if time.time() - ultimo_avance_ts > args.max_sin_avance_s:
                    raise RuntimeError("Sin comunicación ni avance en Colab durante demasiado tiempo") from exc
                continue

            estado = None
            for l in reversed(obs.splitlines()):
                if l.startswith("OBS="):
                    estado = json.loads(l.split("=", 1)[1])
                    break
            if not estado:
                continue
            tam = int(estado["tam"])
            if tam > ultimo_bytes:
                ultimo_bytes = tam
                ultimo_avance_ts = time.time()
            ult_linea = [x for x in estado["cola"].splitlines() if x.strip()][-3:]
            print(f"[latido] vivo={estado['vivo']} log={tam}B done={estado['done']} | {' // '.join(ult_linea)}", flush=True)
            if estado["done"]:
                termino_ok = True
                break
            if not estado["vivo"]:
                raise RuntimeError("El proceso de entrenamiento terminó sin generar adaptador.tar.gz:\n" + estado["cola"])
            if time.time() - ultimo_avance_ts > args.max_sin_avance_s:
                raise RuntimeError(f"Sin avance en train.log por >{args.max_sin_avance_s}s; deteniendo L4 para no quemar unidades.")

        if termino_ok:
            local_tar = args.destino / "adaptador.tar.gz"
            local_log = args.destino / "train.log"
            _cli(args.cuenta, "download", "-s", args.sesion, f"{WORK_REMOTO}/adaptador.tar.gz", str(local_tar), timeout=240)
            try:
                _cli(args.cuenta, "download", "-s", args.sesion, f"{WORK_REMOTO}/train.log", str(local_log), timeout=120)
            except Exception:
                pass
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(args.destino)
            print("== DESCARGA Y EXTRACCION OK en", args.destino, flush=True)
    finally:
        if vm_abierta:
            try:
                print(f"== Apagando sesión Colab '{args.sesion}' en {args.cuenta}...", flush=True)
                _cli(args.cuenta, "stop", "-s", args.sesion, timeout=90)
            except Exception as exc:
                print(f"ADVERTENCIA al apagar sesión: {exc}", file=sys.stderr)
        final_saldos = _verificar_usage_cero()
        print("== VERIFICACION FINAL COLAB USAGE:", json.dumps(final_saldos, ensure_ascii=False), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
