#!/usr/bin/env python3
"""Orquestador automático de Google Colab L4 para `harness-vivo` (LoRA HPD 3 vistas y Latent Harness `.slh`).

Se apoya directamente en el flujo ya configurado en el equipo:
  - `~/ai/herramientas/colab/scripts/l4.py` (lock anti-duplicados, verificación `nvidia-smi` L4 y liberación).
  - CLI `colab` (`google-colab-cli`: `exec`, `upload`, `download`) siempre con `-s <sesion>`.
  - Stack fijado de Unsloth/Transformers/TRL probado para `inkling2_loop` (Caveling / Inkling 2 Mini).

Subcomandos:
  - `plan`: muestra el plan exacto y valida el dataset local sin crear ni tocar VMs (0 unidades).
  - `estado`: consulta saldo y sesiones activas de Colab vía `l4.py estado` (solo lectura).
  - `empaquetar`: valida el JSONL HPD y arma el `.tgz` autocontenido para subir a Colab.
  - `lanzar`: asegura la L4 (`l4.py iniciar`), aprovisiona dependencias idempotentemente, sube el `.tgz`
    y arranca el entrenamiento desacoplado (`hpd_lora.py` o `latent_harness_entrenar.py`) en `/content/harness-vivo-colab`.
  - `observar`: inspecciona sin bloquear el kernel el estado real (`prep_ok`, PID vivo, pérdida por vista, artefactos).
  - `descargar`: baja `<etiqueta>.tar.gz` (o `<etiqueta>.slh`) y opcionalmente exporta/fusiona GGUF y detiene la VM.
  - `detener`: libera la sesión L4 (`l4.py detener`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import hpd_lora

L4_HELPER_DEFECTO = Path.home() / "ai/herramientas/colab/scripts/l4.py"
WORK_REMOTO = "/content/harness-vivo-colab"
MODELO_BASE_DEFECTO = "unsloth/Inkling-2-Mini-unsloth-bnb-4bit"
REVISION_DEFECTO = "22035f8bf3fd71a588d78591f8b3ec45c0994524"

RE_IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

PIP_BASE = [
    "transformers==5.24.0",
    "trl==1.15.0",
    "datasets>=4.7,<5",
    "sentencepiece",
    "protobuf",
    "jinja2",
    "bitsandbytes",
    "accelerate",
    "peft",
    "torchao>=0.16.0",
    "cut_cross_entropy",
]
PIP_UNSLOTH = [
    "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@8420b55e8fd611b7567c4df0aa3c7ddb46b8ee25",
    "unsloth @ git+https://github.com/unslothai/unsloth@d95940f23800a488b0ac46b6c1d7e44a5810b190",
]


class ErrorColabPipeline(RuntimeError):
    pass


def validar_identificador(valor: str, campo: str) -> str:
    if not RE_IDENT.fullmatch(valor) or ".." in valor:
        raise ErrorColabPipeline(f"{campo} inválido ({valor!r}): usa [A-Za-z0-9_.-] sin '..'")
    return valor


def _limpiar_ansi(texto: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", texto)


def _correr_cmd(argv: list[str], *, timeout: int = 180) -> str:
    env = {
        **os.environ,
        "REQUEST_TIMEOUT": "60",
        "COLAB_CLI_REQUEST_TIMEOUT": "60",
        "NO_COLOR": "1",
    }
    try:
        r = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ErrorColabPipeline(
            f"Plazo agotado ({timeout}s) ejecutando {' '.join(argv[:3])}. "
            "Consulta `colab sessions` / `observar` antes de reintentar."
        ) from exc
    salida = _limpiar_ansi((r.stdout or "") + (r.stderr or ""))
    if r.returncode != 0:
        raise ErrorColabPipeline(salida.strip()[-3000:] or f"comando terminó con código {r.returncode}")
    return salida


def _extraer_marcador_json(salida: str, prefijo: str) -> dict[str, Any]:
    """Algunas versiones de `colab exec` devuelven 0 aunque Python falle; exige marcador explícito."""
    for linea in reversed(salida.splitlines()):
        s = linea.strip()
        if s.startswith(prefijo):
            return json.loads(s.split("=", 1)[1])
    raise ErrorColabPipeline(f"La ejecución remota no devolvió el marcador {prefijo}:\n{salida[-3000:]}")


def empaquetar_bundle(datos_hpd: Path, salida_tgz: Path) -> dict[str, Any]:
    """Valida el dataset HPD y crea un `.tgz` autocontenido con datos + entrenadores."""
    _, _, resumen = hpd_lora.cargar_dataset_hpd(datos_hpd)
    archivos = [
        (datos_hpd, "datos_hpd.jsonl"),
        (SCRIPTS_DIR / "hpd_lora.py", "hpd_lora.py"),
        (SCRIPTS_DIR / "latent_harness_entrenar.py", "latent_harness_entrenar.py"),
    ]
    for src, _ in archivos:
        if not src.is_file():
            raise ErrorColabPipeline(f"Falta archivo requerido para el bundle: {src}")

    salida_tgz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(salida_tgz, "w:gz") as tar:
        for src, arcname in archivos:
            tar.add(src, arcname=arcname)
    return {
        "bundle": str(salida_tgz),
        "bytes": salida_tgz.stat().st_size,
        "archivos": [arc for _, arc in archivos],
        "dataset": resumen,
    }


def generar_script_aprovisionamiento(work_dir: str = WORK_REMOTO) -> str:
    """Script idempotente que instala el stack Unsloth/Transformers/TRL fijado para Colab L4."""
    return f"""import json, os, subprocess, sys
from pathlib import Path

work = Path({work_dir!r})
work.mkdir(parents=True, exist_ok=True)
prep_log = work / "preparacion.log"
pid_file = work / "provision.pid"

# Reutiliza aprovisionamiento ya completado en esta misma VM (propio o de inkling-brevedad).
ya_listo = (
    (prep_log.exists() and "PREPARACION_OK" in prep_log.read_text(errors="replace"))
    or (Path("/content/inkling-brevedad/preparacion.log").exists()
        and "PREPARACION_OK" in Path("/content/inkling-brevedad/preparacion.log").read_text(errors="replace"))
)
if ya_listo:
    if not prep_log.exists() or "PREPARACION_OK" not in prep_log.read_text(errors="replace"):
        prep_log.write_text("PREPARACION_OK (reutilizada)\\n", encoding="utf-8")
    print("COLAB_PROV_OK=" + json.dumps({{"estado": "ya_listo"}}), flush=True)
else:
    vivo = pid_file.exists() and Path("/proc/" + pid_file.read_text().strip()).exists()
    if not vivo:
        cmd1 = ["timeout", "38m", sys.executable, "-m", "pip", "install", *{PIP_BASE!r}]
        cmd2 = [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", *{PIP_UNSLOTH!r}]
        stage = (
            "import subprocess,sys; "
            f"subprocess.run({{cmd1!r}}, check=True); "
            f"subprocess.run({{cmd2!r}}, check=True); "
            "print('PREPARACION_OK', flush=True)"
        )
        env = {{**os.environ, "PIP_PROGRESS_BAR": "off", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}}
        with prep_log.open("ab", buffering=0) as log:
            p = subprocess.Popen([sys.executable, "-u", "-c", stage], cwd=work, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True, env=env)
            pid_file.write_text(str(p.pid), encoding="utf-8")
        print("COLAB_PROV_OK=" + json.dumps({{"estado": "lanzada", "pid": p.pid}}), flush=True)
    else:
        print("COLAB_PROV_OK=" + json.dumps({{"estado": "en_curso", "pid": int(pid_file.read_text().strip())}}), flush=True)
"""


def construir_args_remotos(args: argparse.Namespace) -> tuple[str, list[str], str]:
    """Devuelve `(script_remoto, argv_entrenamiento, artefacto_esperado)` según modo `hpd` o `latent`."""
    etiqueta = validar_identificador(args.etiqueta, "etiqueta")
    if args.modo == "hpd":
        salida_dir = f"adapter-{etiqueta}"
        argv = [
            "entrenar",
            "--datos", "datos_hpd.jsonl",
            "--salida", salida_dir,
            "--modelo-base", args.modelo_base,
            "--backend", args.backend,
            "--steps", str(args.steps),
            "--lr", str(args.lr),
            "--rank", str(args.rank),
            "--lora-alpha", str(args.lora_alpha),
            "--dropout", str(args.dropout),
            "--max-length", str(args.max_length),
            "--grad-accum", str(args.grad_accum),
            "--scheduler", args.scheduler,
            "--eval-steps", str(args.eval_steps),
        ]
        if args.revision:
            argv += ["--revision", args.revision]
        if args.solo_nucleo:
            argv.append("--solo-nucleo")
        if args.trust_remote_code:
            argv.append("--trust-remote-code")
        if getattr(args, "usar_jepa", False):
            argv.append("--usar-jepa")
            peso_jepa = getattr(args, "peso_jepa", None)
            if peso_jepa is not None:
                argv += ["--peso-jepa", str(peso_jepa)]
        return "hpd_lora.py", argv, f"{salida_dir}.tar.gz"

    salida_slh = f"{etiqueta}.slh"
    argv = [
        "entrenar",
        "--datos", "datos_hpd.jsonl",
        "--salida-slh", salida_slh,
        "--modelo-base", args.modelo_base,
        "--rank", str(args.rank),
        "--fase", args.fase,
        "--steps", str(args.steps),
        "--lr", str(args.lr),
        "--max-length", str(args.max_length),
    ]
    if args.visitas_logicas:
        argv += ["--visitas-logicas", str(args.visitas_logicas)]
    if args.trust_remote_code:
        argv.append("--trust-remote-code")
    return "latent_harness_entrenar.py", argv, salida_slh


def generar_script_lanzador(
    *,
    etiqueta: str,
    bundle_remoto: str,
    script_entrenador: str,
    train_args: list[str],
    timeout_min: int = 130,
    work_dir: str = WORK_REMOTO,
) -> str:
    """Genera el script que se envía con `colab exec -f` para desempaquetar y lanzar en segundo plano."""
    pid_name = f"training-{etiqueta}.pid"
    log_name = f"entrenamiento-{etiqueta}.log"
    return f"""import json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

work = Path({work_dir!r})
work.mkdir(parents=True, exist_ok=True)
bundle = Path({bundle_remoto!r})
if not bundle.is_file():
    raise FileNotFoundError(f"No existe el bundle subido: {{bundle}}")

gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
    check=True, capture_output=True, text=True,
).stdout.strip()
disco_gib = round(shutil.disk_usage(work).free / 1024**3, 1)

# Extracción segura (solo nombres esperados sin traversal).
permitidos = {{"datos_hpd.jsonl", "hpd_lora.py", "latent_harness_entrenar.py"}}
with tarfile.open(bundle, "r:gz") as tar:
    for name in permitidos:
        member = tar.getmember(name)
        with tar.extractfile(member) as src, (work / name).open("wb") as dst:
            shutil.copyfileobj(src, dst)

runner = '''import pathlib, subprocess, sys, time
prep = pathlib.Path("preparacion.log")
for _ in range(360):
    if prep.exists() and "PREPARACION_OK" in prep.read_text(errors="replace"):
        break
    pid_file = pathlib.Path("provision.pid")
    if pid_file.exists() and not pathlib.Path("/proc/" + pid_file.read_text().strip()).exists():
        raise RuntimeError("Falló el aprovisionamiento remoto; revisa preparacion.log")
    time.sleep(5)
else:
    raise TimeoutError("El aprovisionamiento remoto no terminó a tiempo.")
subprocess.run([sys.executable, "-u", {script_entrenador!r}, *{train_args!r}], check=True)
'''

pid_path = work / {pid_name!r}
log_path = work / {log_name!r}
vivo = pid_path.exists() and Path("/proc/" + pid_path.read_text().strip()).exists()
if not vivo:
    pid_path.unlink(missing_ok=True)
    log_path.unlink(missing_ok=True)
    env = {{
        **os.environ,
        "HF_HOME": str(work / "hf"),
        "WANDB_DISABLED": "true",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }}
    with log_path.open("ab", buffering=0) as log:
        p = subprocess.Popen(
            ["timeout", "{int(timeout_min)}m", sys.executable, "-u", "-c", runner],
            cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        pid_path.write_text(str(p.pid), encoding="utf-8")
    estado = "lanzado"
    pid = p.pid
else:
    estado = "ya_en_curso"
    pid = int(pid_path.read_text().strip())

print("COLAB_JOB_LANZADO=" + json.dumps({{
    "estado": estado,
    "pid": pid,
    "gpu": gpu,
    "disco_gib": disco_gib,
    "log": str(log_path),
}}, ensure_ascii=False), flush=True)
"""


def generar_script_observador(etiqueta: str, work_dir: str = WORK_REMOTO) -> str:
    """Genera una sonda rápida (no bloqueante) que informa progreso, pérdidas y artefactos listos."""
    return f"""import json, re
from pathlib import Path

work = Path({work_dir!r})
etiqueta = {etiqueta!r}
prep_log = work / "preparacion.log"
prep_pid = work / "provision.pid"
train_log = work / f"entrenamiento-{{etiqueta}}.log"
train_pid = work / f"training-{{etiqueta}}.pid"

prep_ok = prep_log.exists() and "PREPARACION_OK" in prep_log.read_text(errors="replace")
prep_vivo = prep_pid.exists() and Path("/proc/" + prep_pid.read_text().strip()).exists()
train_vivo = train_pid.exists() and Path("/proc/" + train_pid.read_text().strip()).exists()

texto = train_log.read_text(errors="replace") if train_log.exists() else ""
terminado = ("ENTRENAMIENTO_HPD_OK" in texto) or ("LATENT_HARNESS_OK" in texto)
hitos = [
    ln.strip()
    for ln in texto.splitlines()
    if any(k in ln for k in (
        "DATASET_HPD", "LATENT_DATASET", "MEJOR_HPD_GUARDADO", "ENTRENAMIENTO_HPD_OK",
        "LATENT_HARNESS_OK", "paso=", "Error", "Exception", "Traceback"
    ))
][-12:]
ultimas = [ln.strip() for ln in texto.splitlines() if ln.strip()][-6:]

artefactos = {{}}
for candidato in (f"adapter-{{etiqueta}}.tar.gz", f"{{etiqueta}}.slh", f"adapter-{{etiqueta}}/hpd_metrics.json"):
    p = work / candidato
    if p.is_file():
        artefactos[candidato] = p.stat().st_size

print("COLAB_JOB_ESTADO=" + json.dumps({{
    "etiqueta": etiqueta,
    "prep_ok": prep_ok,
    "prep_vivo": prep_vivo,
    "entrenamiento_vivo": train_vivo,
    "terminado": terminado,
    "hitos": hitos,
    "ultimas_lineas": ultimas,
    "artefactos": artefactos,
}}, ensure_ascii=False), flush=True)
"""


def _ejecutar_script_remoto(sesion: str, codigo: str, marcador: str, *, timeout_exec: int = 120) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="colab-hpd-") as tmp:
        p = Path(tmp) / "remoto.py"
        p.write_text(codigo, encoding="utf-8")
        salida = _correr_cmd(
            ["colab", "exec", "-s", sesion, "-f", str(p), "--timeout", str(timeout_exec)],
            timeout=timeout_exec + 60,
        )
    return _extraer_marcador_json(salida, marcador)


def _llamar_l4_helper(helper: Path, accion: str, sesion: str | None = None, *, timeout: int = 240) -> str:
    if not helper.is_file():
        raise ErrorColabPipeline(f"No se encontró el helper L4 en {helper}")
    cmd = [sys.executable, str(helper), accion]
    if sesion:
        cmd += ["-s", sesion]
    return _correr_cmd(cmd, timeout=timeout)


def _cmd_plan(args: argparse.Namespace) -> None:
    _, _, resumen = hpd_lora.cargar_dataset_hpd(args.datos)
    script_ent, train_args, artefacto = construir_args_remotos(args)
    plan = {
        "modo": args.modo,
        "sesion": validar_identificador(args.sesion, "sesion"),
        "etiqueta": validar_identificador(args.etiqueta, "etiqueta"),
        "l4_helper": str(args.l4_helper),
        "colab_en_path": bool(shutil.which("colab")),
        "dataset": resumen,
        "pasos": [
            f"1. python3 {args.l4_helper} iniciar -s {args.sesion}",
            f"2. colab exec -s {args.sesion} (aprovisionamiento idempotente Unsloth/Transformers/TRL)",
            f"3. colab upload -s {args.sesion} <bundle.tgz> {WORK_REMOTO}/entrada-{args.etiqueta}.tgz",
            f"4. colab exec -s {args.sesion} (desempaquetar y lanzar desacoplado `{script_ent}`)",
            f"5. observar: python3 {Path(__file__).name} observar -s {args.sesion} --etiqueta {args.etiqueta}",
            f"6. descargar: python3 {Path(__file__).name} descargar -s {args.sesion} --etiqueta {args.etiqueta} --destino <dir>  (artefacto: {artefacto})",
        ],
        "comando_entrenamiento": [script_ent, *train_args],
        "nota": "Este comando solo valida y muestra el plan; no crea VMs ni consume unidades de Colab.",
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False))


def _cmd_lanzar(args: argparse.Namespace) -> None:
    sesion = validar_identificador(args.sesion, "sesion")
    etiqueta = validar_identificador(args.etiqueta, "etiqueta")
    if not shutil.which("colab"):
        raise ErrorColabPipeline("No se encontró `colab` en PATH.")

    script_ent, train_args, artefacto = construir_args_remotos(args)

    with tempfile.TemporaryDirectory(prefix="colab-bundle-") as tmp:
        bundle_local = Path(tmp) / f"entrada-{etiqueta}.tgz"
        info_bundle = empaquetar_bundle(args.datos, bundle_local)
        print("BUNDLE_LISTO", json.dumps(info_bundle, ensure_ascii=False), flush=True)

        # 1. Reutiliza o inicia L4 verificada con lock.
        out_l4 = _llamar_l4_helper(args.l4_helper, "iniciar", sesion, timeout=300)
        print(out_l4.strip(), flush=True)
        try:
            _lanzar_en_sesion(args, sesion, etiqueta, bundle_local, script_ent, train_args, artefacto)
        except BaseException:
            # Regla del usuario: una L4 nunca queda prendida si el lanzamiento falla (se perdieron 8 u así).
            print("LANZAMIENTO_FALLIDO: detengo la L4", flush=True)
            _detener_y_verificar(args.l4_helper, sesion)
            raise


def _detener_y_verificar(helper: Path, sesion: str) -> str:
    """Detiene la L4 y verifica con `colab usage` que no quede nada consumiendo unidades."""
    salida = _llamar_l4_helper(helper, "detener", sesion, timeout=90).strip()
    try:
        uso = subprocess.run(["colab", "usage"], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001 - se informa y se sigue
        uso = f"no pude consultar colab usage: {e}"
    print("COLAB_USAGE", uso, flush=True)
    return salida + "\n" + uso


def _lanzar_en_sesion(args, sesion, etiqueta, bundle_local, script_ent, train_args, artefacto) -> None:

    # 2. Lanza aprovisionamiento idempotente (no bloqueante).
    prov = _ejecutar_script_remoto(sesion, generar_script_aprovisionamiento(), "COLAB_PROV_OK=", timeout_exec=90)
    print("PROVISION", json.dumps(prov, ensure_ascii=False), flush=True)

    # 3. Sube el bundle autocontenido a /content/harness-vivo-colab/.
    bundle_remoto = f"{WORK_REMOTO}/entrada-{etiqueta}.tgz"
    _correr_cmd(["colab", "upload", "-s", sesion, str(bundle_local), bundle_remoto], timeout=240)
    print(f"UPLOAD_OK {bundle_remoto}", flush=True)

    # 4. Lanza el entrenamiento desacoplado en segundo plano.
    script_lanz = generar_script_lanzador(
        etiqueta=etiqueta,
        bundle_remoto=bundle_remoto,
        script_entrenador=script_ent,
        train_args=train_args,
        timeout_min=args.timeout_min,
    )
    res = _ejecutar_script_remoto(sesion, script_lanz, "COLAB_JOB_LANZADO=", timeout_exec=120)
    print(
        "COLAB_PIPELINE_LANZADO",
        json.dumps({**res, "sesion": sesion, "etiqueta": etiqueta, "artefacto_esperado": artefacto}, ensure_ascii=False),
        flush=True,
    )


def _cmd_observar(args: argparse.Namespace) -> None:
    sesion = validar_identificador(args.sesion, "sesion")
    etiqueta = validar_identificador(args.etiqueta, "etiqueta")
    estado = _ejecutar_script_remoto(sesion, generar_script_observador(etiqueta), "COLAB_JOB_ESTADO=", timeout_exec=60)
    print(json.dumps(estado, indent=2, ensure_ascii=False))


def _cmd_descargar(args: argparse.Namespace) -> None:
    sesion = validar_identificador(args.sesion, "sesion")
    etiqueta = validar_identificador(args.etiqueta, "etiqueta")
    estado = _ejecutar_script_remoto(sesion, generar_script_observador(etiqueta), "COLAB_JOB_ESTADO=", timeout_exec=60)
    if not estado.get("terminado") and not args.forzar:
        raise ErrorColabPipeline(
            f"El entrenamiento '{etiqueta}' aún no marca fin (vivo={estado.get('entrenamiento_vivo')}). "
            "Usa --forzar solo si quieres bajar el mejor checkpoint parcial."
        )

    args.destino.mkdir(parents=True, exist_ok=True)
    descargados: list[str] = []
    artefactos = estado.get("artefactos") or {}
    if not artefactos:
        raise ErrorColabPipeline(f"No hay artefactos listos en {WORK_REMOTO} para '{etiqueta}'.")

    for rel in artefactos:
        remoto = f"{WORK_REMOTO}/{rel}"
        local = args.destino / Path(rel).name
        _correr_cmd(["colab", "download", "-s", sesion, remoto, str(local)], timeout=300)
        descargados.append(str(local))

    log_remoto = f"{WORK_REMOTO}/entrenamiento-{etiqueta}.log"
    log_local = args.destino / f"entrenamiento-{etiqueta}.log"
    try:
        _correr_cmd(["colab", "download", "-s", sesion, log_remoto, str(log_local)], timeout=120)
        descargados.append(str(log_local))
    except ErrorColabPipeline:
        pass

    post: dict[str, Any] = {}
    tar_local = args.destino / f"adapter-{etiqueta}.tar.gz"
    if args.exportar_gguf and tar_local.is_file():
        unpack_dir = args.destino / f"adapter-{etiqueta}"
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, "r:gz") as tar:
            tar.extractall(unpack_dir, filter="data")
        gguf_out = args.destino / f"adapter-{etiqueta}.gguf"
        post["exportar_gguf"] = hpd_lora.exportar_adaptador_gguf(
            unpack_dir, gguf_out, solo_nucleo=args.solo_nucleo
        )
        if args.fusionar_base is not None:
            fusionado = args.destino / f"Caveling-2-Mini-{etiqueta}.gguf"
            post["fusionar_gguf"] = hpd_lora.fusionar_adaptador_gguf(
                args.fusionar_base, gguf_out, fusionado, solo_nucleo=args.solo_nucleo
            )

    # Regla del usuario: apagar siempre al terminar y verificar con `colab usage` (salvo --mantener-instancia).
    if not args.mantener_instancia:
        post["detener"] = _detener_y_verificar(args.l4_helper, sesion)

    print(json.dumps({"descargados": descargados, "post": post}, indent=2, ensure_ascii=False))


def _agregar_args_entrenamiento(p: argparse.ArgumentParser) -> None:
    p.add_argument("--modo", choices=("hpd", "latent"), default="hpd", help="LoRA HPD 3 vistas o Latent Harness .slh")
    p.add_argument("--datos", type=Path, required=True, help="JSONL generado por hpd_preparar.py")
    p.add_argument("--etiqueta", default="caveling-hpd", help="Nombre del experimento/artefacto")
    p.add_argument("-s", "--sesion", default="caveling-l4", help="Nombre de sesión en Colab CLI")
    p.add_argument("--modelo-base", default=MODELO_BASE_DEFECTO)
    p.add_argument("--revision", default=REVISION_DEFECTO)
    p.add_argument("--backend", choices=("unsloth", "peft"), default="unsloth")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--scheduler", default="cosine")
    p.add_argument("--eval-steps", type=int, default=16)
    p.add_argument("--solo-nucleo", action="store_true", help="Capas 6..17 (núcleo en bucle 3x)")
    p.add_argument("--usar-jepa", action="store_true", help="Activa pérdida auxiliar LLM-JEPA (solo modo hpd)")
    p.add_argument("--peso-jepa", type=float, default=0.2, help="Peso objetivo de la pérdida LLM-JEPA (solo modo hpd)")
    p.add_argument("--fase", choices=("generation", "prompt", "both"), default="generation", help="Solo modo latent")
    p.add_argument("--visitas-logicas", type=int, default=48, help="Solo modo latent (48 para Caveling/Inkling 2 Mini)")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--timeout-min", type=int, default=130)
    p.add_argument("--l4-helper", type=Path, default=L4_HELPER_DEFECTO)


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatización de Colab L4 para HPD LoRA y Latent Harness.")
    sub = parser.add_subparsers(dest="accion", required=True)

    p_plan = sub.add_parser("plan", help="Valida el dataset y muestra el plan sin asignar GPU.")
    _agregar_args_entrenamiento(p_plan)

    p_est = sub.add_parser("estado", help="Consulta saldo y sesiones activas de Colab (solo lectura).")
    p_est.add_argument("--l4-helper", type=Path, default=L4_HELPER_DEFECTO)

    p_emp = sub.add_parser("empaquetar", help="Arma el .tgz autocontenido localmente.")
    p_emp.add_argument("--datos", type=Path, required=True)
    p_emp.add_argument("--salida", type=Path, required=True)

    p_lan = sub.add_parser("lanzar", help="Asigna/reutiliza L4, aprovisiona, sube .tgz y lanza el entrenamiento.")
    _agregar_args_entrenamiento(p_lan)

    p_obs = sub.add_parser("observar", help="Consulta progreso, pérdidas y artefactos en Colab sin bloquear.")
    p_obs.add_argument("-s", "--sesion", default="caveling-l4")
    p_obs.add_argument("--etiqueta", default="caveling-hpd")

    p_des = sub.add_parser("descargar", help="Descarga artefactos y opcionalmente exporta/fusiona GGUF y detiene la VM.")
    p_des.add_argument("-s", "--sesion", default="caveling-l4")
    p_des.add_argument("--etiqueta", default="caveling-hpd")
    p_des.add_argument("--destino", type=Path, required=True)
    p_des.add_argument("--forzar", action="store_true")
    p_des.add_argument("--exportar-gguf", action="store_true")
    p_des.add_argument("--solo-nucleo", action="store_true")
    p_des.add_argument("--fusionar-base", type=Path, default=None, help="GGUF base (p. ej. Caveling-2-Mini-Q4_K_M.gguf)")
    p_des.add_argument("--mantener-instancia", action="store_true",
                       help="no apagar la L4 al descargar (por omisión se apaga y se verifica con colab usage)")
    p_des.add_argument("--l4-helper", type=Path, default=L4_HELPER_DEFECTO)

    p_det = sub.add_parser("detener", help="Detiene y libera la sesión Colab L4.")
    p_det.add_argument("-s", "--sesion", default="caveling-l4")
    p_det.add_argument("--l4-helper", type=Path, default=L4_HELPER_DEFECTO)

    args = parser.parse_args()
    if args.accion == "plan":
        _cmd_plan(args)
    elif args.accion == "estado":
        print(_llamar_l4_helper(args.l4_helper, "estado", timeout=90), end="")
    elif args.accion == "empaquetar":
        print(json.dumps(empaquetar_bundle(args.datos, args.salida), indent=2, ensure_ascii=False))
    elif args.accion == "lanzar":
        _cmd_lanzar(args)
    elif args.accion == "observar":
        _cmd_observar(args)
    elif args.accion == "descargar":
        _cmd_descargar(args)
    elif args.accion == "detener":
        print(_llamar_l4_helper(args.l4_helper, "detener", validar_identificador(args.sesion, "sesion"), timeout=90), end="")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ErrorColabPipeline, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
