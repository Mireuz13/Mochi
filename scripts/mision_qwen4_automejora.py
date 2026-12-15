#!/usr/bin/env python3
"""Misiones autónomas de Qwen4 sobre harness-vivo (sin modelo frontera):

  1. `mini_harness`: Qwen4 diseña, implementa y verifica un mini-harness OOP completo en Python
     (Meta-Caja de herramientas + Meta-Caja de conductas + detector de bugs silenciosos + puntuador RL).
  2. `caza_bugs`: Qwen4 audita copias reales de los módulos de `harness-vivo` (`diagnostico.rs`,
     `oop/conductas.rs`, `footguns.rs`, `revisores.rs`, `cosechar_lora.py`) buscando bugs silenciosos
     reales y escribiendo pruebas/reporte estructurado en `hallazgos_bugs.md` + `test_repro.py`.
  3. `auto_lora_colab`: Qwen4 inspecciona `receta_entrenamiento_auto.json` + `hpd-v8-auto.jsonl`,
     valida el plan con `colab_qwen4_l4.py --plan` y ejecuta (si `--ejecutar-colab`) su propio
     entrenamiento LoRA en Colab L4 (`colab2` o `colab`) verificando apagado limpio (`0.00/hr`).

Uso:
  python3 scripts/mision_qwen4_automejora.py --misiones mini_harness caza_bugs
  python3 scripts/mision_qwen4_automejora.py --misiones auto_lora_colab --cuenta colab2 --ejecutar-colab
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HOME = Path.home()
REPO = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO / "target/release/harness-vivo"
DEFAULT_OUT = HOME / ".cache/harness-vivo/misiones_qwen4"
DEFAULT_E5 = HOME / ".cache/harness-vivo/e5-small-761b726"
DEFAULT_MODELO = "qwen4-35b-a3b-gsq-iq3xxs-abl-hpd7"
DEFAULT_MOTOR_URL = "http://127.0.0.1:8080/v1"


def _http_json(url: str, token: str, metodo: str = "GET", cuerpo: dict[str, Any] | None = None, timeout: int = 420) -> dict[str, Any]:
    data = json.dumps(cuerpo).encode("utf-8") if cuerpo is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=metodo,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _esperar(base_url: str, tok_path: Path) -> str:
    lim = time.time() + 30
    while time.time() < lim:
        if tok_path.is_file():
            tok = tok_path.read_text(encoding="utf-8").strip()
            if tok:
                try:
                    if _http_json(f"{base_url}/health", tok, timeout=3).get("estado") == "ok":
                        return tok
                except Exception:
                    pass
        time.sleep(0.3)
    raise RuntimeError(f"servidor no levantó en {base_url}")


def _preparar_mini_harness(ws: Path) -> str:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "SPEC.md").write_text(
        """# Mini-Harness OOP Completo (`mini_harness_oop.py`)

Implementa un mini-harness OOP en `mini_harness_oop.py` y su suite exhaustiva `test_mini_harness.py` (mínimo 8 tests con `unittest`):
1. **Meta-Caja de Herramientas:** `ToolFilter` (ABC) -> `AliasFilter`, `TypeCoercionFilter`; `ToolBox` con `.register()`, `.call()`, `.subbox(readonly=True)`.
2. **Detector de Bugs Silenciosos:** `SilentGreenDetector.inspect(cmd, exit_code, stdout) -> list[str]` detectando:
   - `pipe_masked` (`|` sin `pipefail` y sin `||`)
   - `zero_tests` (`Ran 0 tests` o `collected 0 items`)
   - `exception_on_zero` (`Traceback` o `AssertionError` cuando `exit_code == 0`)
3. **Meta-Caja de Conductas:** `Behavior(id, skills: dict[str, float], user_edited=False)` y `BehaviorBox` con `.observe(task_id, key, fixed)` exigiendo `>= 2` tareas distintas para marcar patrón estable, `.edit_skill()` y `.merge()` preservando ediciones manuales.
4. **Puntuador de Política RL + GRPO + DPO:** `PolicyRLScorer.score(completed, tool_errors, silent_bugs) -> float` en `[-1, 1]`, `grpo_advantages(scores)` y `build_dpo_pairs(items, min_margin=0.4)`.

Verifica corriendo `python3 -m unittest test_mini_harness.py -v` (sin pipes) y asegúrate de que todos pasen.
""",
        encoding="utf-8",
    )
    return "Lee SPEC.md, implementa `mini_harness_oop.py` y `test_mini_harness.py` cumpliendo todos los requisitos OOP, y verifica con `python3 -m unittest test_mini_harness.py -v`."


def _preparar_caza_bugs(ws: Path) -> str:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    copiar = [
        ("src/diagnostico.rs", "audit/diagnostico.rs"),
        ("src/footguns.rs", "audit/footguns.rs"),
        ("src/oop/conductas.rs", "audit/conductas.rs"),
        ("src/revisores.rs", "audit/revisores.rs"),
        ("scripts/cosechar_lora.py", "audit/cosechar_lora.py"),
    ]
    for src_rel, dst_rel in copiar:
        src = REPO / src_rel
        dst = ws / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_file():
            shutil.copy2(src, dst)
    return (
        "Eres el auditor autónomo de `harness-vivo`. En `audit/` tienes copias reales de `diagnostico.rs`, "
        "`footguns.rs`, `conductas.rs`, `revisores.rs` y `cosechar_lora.py`. "
        "Busca **bugs silenciosos reales** (casos borde donde una comprobación, filtro, privacidad, alias, "
        "cosecha RL o detector de falsos verdes pueda fallar en silencio o dar falsos positivos/negativos). "
        "Escribe:\n"
        "1) `hallazgos_bugs.md` listando cada bug silencioso con archivo, línea exacta, mecanismo del fallo y parche mínimo propuesto.\n"
        "2) `test_repro_cosecha.py` con pruebas `unittest` ejecutables sobre `audit/cosechar_lora.py` que demuestren casos borde reales.\n"
        "Corre `python3 -m unittest test_repro_cosecha.py -v` antes de cerrar."
    )


def _preparar_auto_lora(ws: Path, cuenta: str, dataset: Path, destino_lora: Path, ejecutar: bool, pasos: int) -> str:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    # Copiar scripts, receta y dataset en el workspace aislado para que Qwen4 los audite realmente.
    shutil.copy2(REPO / "scripts/colab_qwen4_l4.py", ws / "colab_qwen4_l4.py")
    shutil.copy2(REPO / "scripts/entrenar_qwen4_l4.py", ws / "entrenar_qwen4_l4.py")
    if dataset.is_file():
        shutil.copy2(dataset, ws / "hpd-v8-auto.jsonl")
    receta = HOME / ".local/share/harness-vivo/entrenamiento/receta_entrenamiento_auto.json"
    if receta.is_file():
        shutil.copy2(receta, ws / "receta_entrenamiento_auto.json")
    (ws / "INSTRUCCIONES_LORA.md").write_text(
        f"""# Misión: Auto-Entrenamiento LoRA de Qwen4 en Colab L4

Eres Qwen4-35B-A3B planificando y auditando el entrenamiento de tu propio LoRA (`hpd-v8-auto`) en Google Colab L4.
En esta carpeta tienes:
- `hpd-v8-auto.jsonl`: dataset candidato
- `receta_entrenamiento_auto.json`: receta generada por la Meta-Caja de Conductas
- `entrenar_qwen4_l4.py` y `colab_qwen4_l4.py`: entrenador y orquestador de Colab L4

Tareas obligatorias (en sandbox sin red):
1. Corre un script Python breve (sin pipes) sobre `hpd-v8-auto.jsonl` para verificar:
   - Total de ejemplos, partición `entrenamiento` vs `reserva`, cuántos tienen `reasoning_content` real.
   - 0 menciones a `clinica-psicoterapia`, `agenda-terapia`, `bonos-fonasa`, `tinyquery` ni `| tail` sin `pipefail` en el turno objetivo.
2. Inspecciona `entrenar_qwen4_l4.py` y `receta_entrenamiento_auto.json` confirmando:
   - Modelo base `danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit-fp8ngram` con `offload_layers="auto"`.
   - Target modules densos (`q_proj, k_proj, v_proj, o_proj, in_proj_qkv, out_proj`) compatibles con `fusionar_lora_v3.py`.
   - Apagado automático y verificación de `usage == 0.00/hr` en `colab` y `colab2`.
3. Escribe `plan_lora_qwen4.json` (JSON válido) con los campos:
   `cuenta` (`"{cuenta}"`), `pasos` (`{pasos}`), `grad_accum` (`4`), `r` (`16`), `alpha` (`32`), `lr` (`0.0001`),
   `max_tok` (`3072`), `max_sup` (`1536`), `auditoria_ok` (`true`), `dataset_stats` (dict con los conteos reales) y
   `justificacion` (resumen técnico de qué conductas corrige este LoRA).
""",
        encoding="utf-8",
    )
    return "Lee `INSTRUCCIONES_LORA.md`, audita `hpd-v8-auto.jsonl`, `receta_entrenamiento_auto.json` y `entrenar_qwen4_l4.py` con Python sin pipes, y escribe `plan_lora_qwen4.json` validado."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Misiones autónomas de Qwen4 sobre harness-vivo")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--puerto", type=int, default=8797)
    ap.add_argument("--misiones", nargs="+", default=["mini_harness", "caza_bugs"], choices=("mini_harness", "caza_bugs", "auto_lora_colab"))
    ap.add_argument("--cuenta", choices=("colab", "colab2"), default="colab2")
    ap.add_argument("--dataset", type=Path, default=HOME / ".cache/harness-vivo/hpd/hpd-v8-auto.jsonl")
    ap.add_argument("--destino-lora", type=Path, default=HOME / "ai/terceros/PolyStrata-data/models/qwen4-35b-lora/adaptador-hpd-v8-auto")
    ap.add_argument("--pasos-lora", type=int, default=30)
    ap.add_argument("--ejecutar-colab", action="store_true")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    db_path = args.out / "estado.sqlite"
    tok_path = args.out / "servidor.token"
    srv_log = args.out / "servidor.log"
    ws_root = args.out / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "HARNESS_VIVO_MOTOR_URL": DEFAULT_MOTOR_URL,
        "HARNESS_VIVO_MODELO": DEFAULT_MODELO,
        "HARNESS_VIVO_MEMORIA_ONNX": str(DEFAULT_E5),
        "HARNESS_VIVO_REVISION": "/dev/null",
        "HARNESS_VIVO_DESACTIVAR": "revision",
    }
    base_url = f"http://127.0.0.1:{args.puerto}"
    srv = subprocess.Popen(
        [
            str(args.bin),
            "servir",
            "--bind",
            f"127.0.0.1:{args.puerto}",
            "--estado",
            str(db_path),
            "--proyecto",
            str(ws_root),
            "--token-archivo",
            str(tok_path),
        ],
        env=env,
        cwd=args.out,
        stdout=srv_log.open("a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    resultados: dict[str, Any] = {}
    try:
        tok = _esperar(base_url, tok_path)
        for m in args.misiones:
            ws = ws_root / m
            if m == "mini_harness":
                prompt = _preparar_mini_harness(ws)
                pasos_max = 24
                timeout_s = 420
            elif m == "caza_bugs":
                prompt = _preparar_caza_bugs(ws)
                pasos_max = 28
                timeout_s = 480
            else:
                prompt = _preparar_auto_lora(ws, args.cuenta, args.dataset, args.destino_lora, args.ejecutar_colab, args.pasos_lora)
                pasos_max = 20
                timeout_s = 3600 if args.ejecutar_colab else 300

            t0 = time.time()
            print(f"\n=== MISION QWEN4: {m} ===", flush=True)
            resp = _http_json(
                f"{base_url}/api/sesiones/mision-{m}/mensajes",
                tok,
                "POST",
                {
                    "mensaje": prompt,
                    "cwd": str(ws),
                    "modo": "auto",
                    "pasos": pasos_max,
                    "plazo_segundos": timeout_s,
                    "privado": True,
                },
                timeout=timeout_s + 60,
            )
            dur = round(time.time() - t0, 1)
            verif: dict[str, Any] = {}
            if m == "mini_harness" and (ws / "test_mini_harness.py").is_file():
                r = subprocess.run(["python3", "-m", "unittest", "test_mini_harness.py", "-v"], cwd=ws, capture_output=True, text=True, timeout=30)
                verif = {"returncode": r.returncode, "out": (r.stdout + "\n" + r.stderr)[-800:]}
            elif m == "caza_bugs":
                verif = {
                    "hallazgos_md_bytes": (ws / "hallazgos_bugs.md").stat().st_size if (ws / "hallazgos_bugs.md").is_file() else 0,
                    "test_repro_exists": (ws / "test_repro_cosecha.py").is_file(),
                }
                if verif["test_repro_exists"]:
                    r = subprocess.run(["python3", "-m", "unittest", "test_repro_cosecha.py", "-v"], cwd=ws, capture_output=True, text=True, timeout=30)
                    verif["unittest_rc"] = r.returncode
                    verif["unittest_out"] = (r.stdout + "\n" + r.stderr)[-800:]
            resultados[m] = {
                "duracion_s": dur,
                "turno": resp.get("turno"),
                "workspace": str(ws),
                "verificacion": verif,
            }
            print(f"=== FIN {m} en {dur}s | estado={(resp.get('turno') or {}).get('estado')} ===", flush=True)
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()

    out_json = args.out / "resumen_misiones.json"
    out_json.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resultados, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
