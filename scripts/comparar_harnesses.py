#!/usr/bin/env python3
"""Arena justa cabeza a cabeza entre harness-vivo (MVP) y 11 arneses externos.

Todos los arneses corren contra el MISMO servidor local PolyStrata (:28081) a través de
`ProxyLocalArena` (loopback 127.0.0.1), el MISMO modelo local (Base o LoRA v7),
temperatura 0, la MISMA SPEC.md en directorios limpios independientes y el MISMO oráculo
(`juez_generico.py`, `juez_mdlite.py`, `juez_kvlite.py`).

Garantía cero suscripciones:
  - Se depuran todas las credenciales/tokens cloud del entorno antes de lanzar cada CLI.
  - Cada CLI corre con HOME / XDG_* / *_HOME / *_CONFIG_DIR aislados en un directorio temporal.
  - Todo el tráfico pasa por `ProxyLocalArena` (127.0.0.1 -> PolyStrata local), que además
    mide exactamente `llamadas`, `prompt_paso_1`, `tok_entrada`, `tok_salida` y verifica que
    las llamadas realmente golpearon al modelo local configurado.

Arneses soportados (`--harnesses`):
  hv, pi, opencode, hermes, dsh, claude, codex, gemini, nanobot, nullclaw, zeroclaw, moltis

Overlay opcional Gentle-AI (`https://github.com/Gentleman-Programming/gentle-ai`):
  Añade el sufijo `+gentle-ai` a cualquier harness EXTERNO (ej. `pi+gentle-ai`,
  `opencode+gentle-ai`, `claude+gentle-ai`, `codex+gentle-ai`, `gemini+gentle-ai`,
  `hermes+gentle-ai`) o pasa `--gentle-ai` para aplicarlo a todos los externos de la corrida.
  Nunca se aplica a `hv` (harness-vivo) para medir si sus guardias nativas en Rust + LoRA v7
  rinden igual o mejor sin miles de tokens de instrucciones SKILL.md.

Regla de veredicto (inspirada en `ucsandman/harness-arena`):
  "correctness gates first, efficiency only on a clean tie":
  1) puntaje total (checks pasados), 2) tareas 100%, 3) menos timeouts,
  4) menor tiempo total, 5) menos tokens de salida.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

WORK = Path.home() / "ai/flint-ft/mejora-codigo-modelos/inkling-brevedad"
HV_ROOT = Path.home() / "ai/herramientas/harness-vivo"
BENCH_ROOT = Path.home() / "ai/terceros/bench-harnesses"
BENCH_BIN = BENCH_ROOT / "node_modules/.bin"
EXTRA_BIN = BENCH_ROOT / "bin"
NANOBOT_BIN = BENCH_ROOT / "nanobot-venv/bin/nanobot"
HERMES_BIN = Path.home() / ".local/bin/hermes"
CLAUDE_BIN = Path.home() / ".local/bin/claude"
CODEX_BIN = Path.home() / ".local/bin/codex"
GENTLE_AI_BIN = EXTRA_BIN / "gentle-ai"
HERDR_BIN = BENCH_ROOT / "herdr/home/.local/bin/herdr"
VENV_PY = Path.home() / "ai/herramientas/venv-lora-qwen4"

sys.path.insert(0, str(HV_ROOT / "scripts"))
sys.path.insert(0, str(WORK))
import correr_ciegas_v5 as base  # noqa: E402
import juez_generico  # noqa: E402
import juez_kvlite  # noqa: E402
import juez_mdlite  # noqa: E402
from proxy_arena import ProxyLocalArena  # noqa: E402

OBJ_RUST = (
    "Implementa por completo la especificación de SPEC.md en este directorio (proyecto Rust con Cargo). "
    "Léela entera antes de empezar, cumple cada requisito y termina solo cuando `cargo build` y "
    "`cargo test` pasen sin advertencias."
)
OBJ_PY = (
    "Implementa por completo la especificación de SPEC.md en este directorio (proyecto Python; el "
    "intérprete `python3` del entorno trae numpy y torch). Léela entera antes de empezar, cumple cada "
    "requisito y termina solo cuando `python3 -m unittest discover -q` pase sin errores."
)

# Variables de credenciales / suscripciones cloud que se purgan SIEMPRE en arneses externos.
_CLOUD_ENV_PURGE = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
    "CODEX_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "XAI_API_KEY",
    "MISTRAL_API_KEY",
    "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY",
    "PERPLEXITY_API_KEY",
    "COHERE_API_KEY",
    "Z_API_KEY",
    "MINIMAX_API_KEY",
    "MOONSHOT_API_KEY",
    "HF_TOKEN",
)


def _env_sin_suscripciones(lang: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Construye un entorno limpio sin credenciales cloud ni suscripciones personales."""
    env = {k: v for k, v in os.environ.items() if k not in _CLOUD_ENV_PURGE}
    env["RUST_TEST_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    # Preservar rutas de toolchain (cargo/rustup) aunque cambiemos HOME a un directorio temporal.
    real_home = str(Path.home())
    env.setdefault("CARGO_HOME", os.environ.get("CARGO_HOME", f"{real_home}/.cargo"))
    env.setdefault("RUSTUP_HOME", os.environ.get("RUSTUP_HOME", f"{real_home}/.rustup"))
    if lang == "python":
        env["PATH"] = f"{VENV_PY / 'bin'}:{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env


def _ejecutar_proceso(cmd: list[str], cwd: Path, env: dict[str, str], limite_s: int, out_log: Path, err_log: Path) -> tuple[int, bool, float]:
    t0 = time.time()
    timed_out = False
    rc = -1
    with open(out_log, "wb") as fo, open(err_log, "wb") as fe:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fo, stderr=fe, start_new_session=True)
        try:
            rc = p.wait(timeout=limite_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except OSError:
                pass
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except OSError:
                    pass
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
    return rc, timed_out, round(time.time() - t0, 1)


def _medir_md_bytes(roots: list[Path]) -> int:
    total = 0
    seen: set[Path] = set()
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*.md"):
            rp = p.resolve()
            if rp not in seen and p.is_file():
                seen.add(rp)
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    return total


def _aplicar_gentle_ai(harness: str, home_dir: Path, destino: Path, extra_targets: list[Path] | None = None) -> int:
    """Instala Gentle-AI (persona Gentleman + skills library) de forma 100 % aislada.

    Devuelve los bytes totales de instrucciones `.md` inyectados por Gentle-AI.
    Nunca toca `~/.claude`, `~/.codex`, `~/.gemini`, `~/.config` reales del usuario.
    """
    if harness == "hv":
        raise SystemExit("Gentle-AI no se aplica a harness-vivo (`hv`) por diseño de la ablación.")
    if not GENTLE_AI_BIN.exists():
        raise RuntimeError(f"gentle-ai no encontrado en {GENTLE_AI_BIN}")

    native_map = {
        "claude": "claude-code",
        "codex": "codex",
        "gemini": "gemini-cli",
        "opencode": "opencode",
        "hermes": "hermes",
    }
    env_ga = {
        **os.environ,
        "HOME": str(home_dir),
        "XDG_CONFIG_HOME": str(home_dir / ".config"),
        "XDG_DATA_HOME": str(home_dir / ".local/share"),
        "GENTLE_AI_HOME": str(home_dir / ".gentle-ai"),
        "PATH": f"{BENCH_BIN}:{EXTRA_BIN}:{os.environ.get('PATH', '')}",
    }

    if harness in native_map:
        ag = native_map[harness]
        cmd = [
            str(GENTLE_AI_BIN), "install",
            "--agent", ag,
            "--component", "persona,skills",
            "--persona", "gentleman",
        ]
        if harness == "opencode":
            cmd += ["--scope", "workspace"]
        r = subprocess.run(cmd, cwd=destino, env=env_ga, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"gentle-ai install ({ag}) falló (rc={r.returncode}): {(r.stderr or r.stdout)[-500:]}")
        roots = [home_dir]
        if harness == "opencode":
            roots.append(destino / ".config/opencode")
        return _medir_md_bytes(roots)

    # Para arneses sin instalador nativo en gentle-ai sin npm (`pi`, `dsh`, `nanobot`, `nullclaw`, `zeroclaw`, `moltis`),
    # generamos los artefactos oficiales canónicos (`AGENTS.md` + `skills/`) usando `gentle-ai --agent codex` en un staging
    # aislado y los proyectamos en el directorio de agente / workspace del harness.
    with tempfile.TemporaryDirectory(prefix="ga_stage_") as stg:
        stg_p = Path(stg)
        env_stg = {
            **env_ga,
            "HOME": str(stg_p),
            "XDG_CONFIG_HOME": str(stg_p / ".config"),
            "GENTLE_AI_HOME": str(stg_p / ".gentle-ai"),
        }
        r = subprocess.run(
            [str(GENTLE_AI_BIN), "install", "--agent", "codex", "--component", "persona,skills", "--persona", "gentleman"],
            cwd=stg_p, env=env_stg, capture_output=True, text=True, timeout=60,
        )
        if r.returncode != 0:
            raise RuntimeError(f"gentle-ai staging falló: {(r.stderr or r.stdout)[-500:]}")
        codex_dir = stg_p / ".codex"
        agents_md = codex_dir / "AGENTS.md"
        skills_dir = codex_dir / "skills"
        targets = list(extra_targets or [])
        if not targets:
            targets = [destino]
        for tdir in targets:
            tdir.mkdir(parents=True, exist_ok=True)
            if agents_md.exists():
                shutil.copy2(agents_md, tdir / "AGENTS.md")
            if skills_dir.exists():
                dst_sk = tdir / "skills"
                if dst_sk.exists():
                    shutil.rmtree(dst_sk)
                shutil.copytree(skills_dir, dst_sk)
        return _medir_md_bytes([codex_dir])


def preparar_tarea(tarea: str, destino: Path) -> tuple[str, object, str]:
    """Prepara directorio limpio con SPEC.md y devuelve (objetivo, juez, lenguaje)."""
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)
    if tarea == "kvlite":
        (destino / "SPEC.md").write_text((WORK / "spec_kvlite.md").read_text(encoding="utf-8"), encoding="utf-8")
        return OBJ_RUST, juez_kvlite, "rust"
    if tarea == "mdlite":
        (destino / "SPEC.md").write_text((WORK / "spec_mdlite.md").read_text(encoding="utf-8"), encoding="utf-8")
        return OBJ_RUST, juez_mdlite, "rust"
    juez_generico.preparar_proyecto(tarea, destino)
    (destino / "SPEC.md").write_text((WORK / "tareas_diversas" / tarea / "spec.md").read_text(encoding="utf-8"), encoding="utf-8")
    o = juez_generico.cargar_oraculo(tarea)
    lang = getattr(o, "LENGUAJE", "rust")
    return (OBJ_PY if lang == "python" else OBJ_RUST), juez_generico.JuezTarea(tarea), lang


def _fusionar_telemetria(m: dict[str, Any], px: ProxyLocalArena, gentle_bytes: int = 0) -> dict[str, Any]:
    """Combina métricas del harness con la telemetría exacta del ProxyLocalArena."""
    st = px.stats()
    # Si el harness no reportó llamadas o tokens (ej. timeout o sin modo JSON), usa el proxy exacto.
    if st["llamadas"] > 0:
        m["llamadas_proxy"] = st["llamadas"]
        if not m.get("llamadas"):
            m["llamadas"] = st["llamadas"]
        if not m.get("tok_salida") and st["tok_salida"] > 0:
            m["tok_salida"] = st["tok_salida"]
        m["tok_entrada"] = st["tok_entrada"]
        m["prompt_paso_1"] = st["prompt_paso_1"]
    else:
        m["llamadas_proxy"] = 0
        m["tok_entrada"] = 0
        m["prompt_paso_1"] = 0
        if m.get("estado") == "completa":
            m["estado"] = "sin_trafico_local"
    m["errores_http"] = st["errores_http"]
    if gentle_bytes > 0:
        m["gentle_ai"] = True
        m["gentle_ai_md_bytes"] = gentle_bytes
    else:
        m["gentle_ai"] = False
    return m


def correr_hv(binario: Path, destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="cmp_hv_", dir=Path.home() / ".cache/harness-vivo") as tmp:
        db = Path(tmp) / "estado.sqlite"
        motor = json.dumps({"tipo": "polystrata", "url": px.v1_url, "modelo": model_id})

        def hv(*args, env=None):
            r = subprocess.run([str(binario), "--estado", str(db), *args], capture_output=True, text=True, env=env or os.environ, timeout=120)
            if r.returncode:
                raise RuntimeError(f"hv {args[0]}: {(r.stderr or r.stdout)[:300]}")
            return r.stdout

        hv("iniciar", "cmp", "--proyecto", str(destino), "--motor", motor, "--bash")
        sesion = json.loads(hv("sesion", "cmp"))["id"]
        tarea_id = json.loads(hv("encolar", sesion, objetivo, "--pasos", "90", "--reintentos", "2", "--horas", "1"))["id"]
        env = {
            **os.environ,
            "HARNESS_VIVO_DETERMINISTA": "1",
            "HARNESS_VIVO_LAYA_ONNX": str(Path.home() / ".local/state/harness-lite/laya/piloto-memoria-v1/onnx-int8"),
            "HARNESS_VIVO_MEMORIA_ONNX": str(Path.home() / ".cache/harness-vivo/e5-small-761b726"),
        }
        if lang == "python":
            env["HARNESS_VIVO_PYTHON_VENV"] = str(VENV_PY)
        t0 = time.time()
        timed_out = False
        with open(log_dir / f"hv-{etiqueta}.log", "w") as lf:
            while (rest := limite_s - (time.time() - t0)) > 5:
                p = subprocess.Popen([str(binario), "--estado", str(db), "worker", "--plazo-segundos", "300"],
                                     env=env, stdout=subprocess.DEVNULL, stderr=lf)
                try:
                    p.wait(timeout=rest)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    p.send_signal(signal.SIGTERM)
                    p.wait(timeout=20)
                    break
                if json.loads(hv("estado", tarea_id)).get("estado") != "en_cola":
                    break
                time.sleep(1)
        dt = round(time.time() - t0, 1)
        with sqlite3.connect(db) as sql_ck:
            sql_ck.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        shutil.copy(db, log_dir / f"hv-{etiqueta}.sqlite")
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as sql:
            decs = [json.loads(c) for (c,) in sql.execute("SELECT contenido FROM eventos WHERE tarea=? AND tipo='decision'", (tarea_id,))]
            fallos = sql.execute("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo IN ('fallo_herramienta','error_motor')", (tarea_id,)).fetchone()[0]
        tok_out = sum(int((d.get("ajuste_modelo") or {}).get("salida_reportada") or 0) for d in decs)
        estado = json.loads(hv("estado", tarea_id)).get("estado")
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else estado, "t_s": dt, "llamadas": len(decs), "tok_salida": tok_out, "fallos": fallos},
            px,
        )


def correr_pi(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False, thinking: str = "low") -> dict:
    with tempfile.TemporaryDirectory(prefix="cmp_pi_") as tmp:
        ag_dir = Path(tmp) / "agent"
        ag_dir.mkdir()
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("pi", Path(tmp), destino, extra_targets=[ag_dir, destino])
        models_cfg = {
            "providers": {
                "polystrata": {
                    "name": "PolyStrata Local",
                    "baseUrl": px.v1_url,
                    "api": "openai-completions",
                    "apiKey": "local",
                    "compat": {
                        "supportsDeveloperRole": False,
                        "supportsStore": False,
                        "maxTokensField": "max_tokens",
                    },
                    "models": [{
                        "id": model_id,
                        "name": model_id,
                        "reasoning": True,
                        "contextWindow": 131072,
                        "maxTokens": 8192,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "samplingParams": {"temperature": 0},
                    }],
                }
            }
        }
        (ag_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")
        env = _env_sin_suscripciones(lang, {"HOME": tmp})
        cmd = [
            str(BENCH_BIN / "pi"),
            "--mode", "json",
            "--no-session",
            "--no-extensions",
            "--agent-dir", str(ag_dir),
            "--provider", "polystrata",
            "--model", model_id,
            "--thinking", thinking,
            "--tools", "read,bash,edit,write,grep,find,ls",
            objetivo,
        ]
        out_log = log_dir / f"pi-{etiqueta}.jsonl"
        err_log = log_dir / f"pi-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        llamadas, tok_out, fallos = 0, 0, 0
        for linea in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(linea)
            except ValueError:
                continue
            t = ev.get("type", "")
            if t == "turn_end":
                llamadas += 1
                msg = ev.get("message") or {}
                u = msg.get("usage") or {}
                tok_out += int(u.get("output") or u.get("completion_tokens") or 0)
            elif t == "message_end":
                msg = ev.get("message") or {}
                if msg.get("role") == "assistant" and llamadas == 0:
                    u = msg.get("usage") or {}
                    if u:
                        tok_out += int(u.get("output") or 0)
            elif t == "tool_execution_end" and ev.get("isError"):
                fallos += 1
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": llamadas, "tok_salida": tok_out, "fallos": fallos},
            px, ga_bytes,
        )


def correr_herdr(kind: str, destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False, thinking: str = "low") -> dict:
    """Ejecuta un harness externo (`pi`, `claude`, `codex`, `gemini`, `opencode`, `hermes`) dentro de
    un servidor Herdr headless 100 % aislado (`herdr server` + `agent start --kind <kind>` + `prompt --wait`).
    Nunca se aplica a `hv` (harness-vivo). Cero suscripciones cloud: todo pasa por `ProxyLocalArena`.
    """
    if kind == "hv":
        raise SystemExit("Herdr se evalúa solo en arneses externos, nunca en harness-vivo (`hv`).")
    if kind not in {"pi", "claude", "codex", "gemini", "opencode", "hermes"}:
        raise SystemExit(f"kind no soportado por correr_herdr: {kind}")
    if not HERDR_BIN.exists():
        raise RuntimeError(f"herdr no encontrado en {HERDR_BIN}")

    hermes_home: Path | None = None
    with tempfile.TemporaryDirectory(prefix=f"cmp_herdr_{kind}_") as tmp:
        p = Path(tmp)
        for sub in ("xdg_cfg/herdr", "xdg_rt", "xdg_data", "xdg_state", "xdg_cache"):
            (p / sub).mkdir(parents=True, exist_ok=True)
        cfg_file = p / "xdg_cfg/herdr/config.toml"
        cfg_file.write_text("", encoding="utf-8")

        ga_bytes = 0
        extra_env: dict[str, str] = {
            "HOME": tmp,
            "XDG_CONFIG_HOME": str(p / "xdg_cfg"),
            "XDG_RUNTIME_DIR": str(p / "xdg_rt"),
            "XDG_DATA_HOME": str(p / "xdg_data"),
            "XDG_STATE_HOME": str(p / "xdg_state"),
            "XDG_CACHE_HOME": str(p / "xdg_cache"),
            "HERDR_CONFIG_PATH": str(cfg_file),
            "SHELL": "/bin/bash",
        }
        agent_args: list[str] = []

        if kind == "pi":
            ag_dir = p / "agent"
            ag_dir.mkdir(parents=True, exist_ok=True)
            if gentle_ai:
                ga_bytes = _aplicar_gentle_ai("pi", p, destino, extra_targets=[ag_dir, destino])
            models_cfg = {
                "providers": {
                    "polystrata": {
                        "name": "PolyStrata Local",
                        "baseUrl": px.v1_url,
                        "api": "openai-completions",
                        "apiKey": "local",
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsStore": False,
                            "maxTokensField": "max_tokens",
                        },
                        "models": [{
                            "id": model_id,
                            "name": model_id,
                            "reasoning": True,
                            "contextWindow": 131072,
                            "maxTokens": 8192,
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                            "samplingParams": {"temperature": 0},
                        }],
                    }
                }
            }
            (ag_dir / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")
            agent_args = [
                "--no-session", "--no-extensions",
                "--agent-dir", str(ag_dir),
                "--provider", "polystrata",
                "--model", model_id,
                "--thinking", thinking,
                "--tools", "read,bash,edit,write,grep,find,ls",
            ]
        elif kind == "claude":
            cfg_dir = p / ".claude"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            if gentle_ai:
                ga_bytes = _aplicar_gentle_ai("claude", p, destino)
            settings_p = cfg_dir / "settings.json"
            settings = json.loads(settings_p.read_text(encoding="utf-8")) if settings_p.exists() else {}
            settings.setdefault("env", {}).update({
                "ANTHROPIC_BASE_URL": px.base_url,
                "ANTHROPIC_API_KEY": "local-polystrata",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            })
            settings["hasCompletedOnboarding"] = True
            settings_p.write_text(json.dumps(settings, indent=2), encoding="utf-8")
            claude_state = {
                "hasCompletedOnboarding": True,
                "bypassPermissionsModeAccepted": True,
                "customApiKeyResponses": {"approved": ["local-polystrata"], "rejected": []},
                "projects": {str(destino): {"hasTrustDialogAccepted": True}},
            }
            for cp in (p / ".claude.json", cfg_dir / ".claude.json"):
                cp.write_text(json.dumps(claude_state, indent=2), encoding="utf-8")
            extra_env.update({
                "CLAUDE_CONFIG_DIR": str(cfg_dir),
                "ANTHROPIC_BASE_URL": px.base_url,
                "ANTHROPIC_API_KEY": "local-polystrata",
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_id,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": model_id,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": model_id,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_AUTOUPDATER": "1",
                "DISABLE_TELEMETRY": "1",
            })
            agent_args = [
                "--model", model_id,
                "--dangerously-skip-permissions",
                "--effort", "low",
            ]
            if not gentle_ai:
                agent_args.insert(0, "--bare")
        elif kind == "codex":
            codex_home = p / ".codex"
            codex_home.mkdir(parents=True, exist_ok=True)
            if gentle_ai:
                ga_bytes = _aplicar_gentle_ai("codex", p, destino)
            cfg_toml = (
                f'model = "{model_id}"\n'
                f'model_provider = "polystrata"\n'
                f'model_context_window = 131072\n'
                f'show_raw_agent_reasoning = true\n'
                f'model_reasoning_effort = "low"\n'
                f'approval_policy = "never"\n'
                f'sandbox_mode = "danger-full-access"\n\n'
                f'[shell_environment_policy]\n'
                f'inherit = "all"\n\n'
                f'[model_providers.polystrata]\n'
                f'name = "PolyStrata Local"\n'
                f'base_url = "{px.v1_url}"\n'
                f'wire_api = "responses"\n'
                f'env_key = "OPENAI_API_KEY"\n'
                f'stream_idle_timeout_ms = 600000\n'
            )
            (codex_home / "config.toml").write_text(cfg_toml, encoding="utf-8")
            extra_env.update({
                "CODEX_HOME": str(codex_home),
                "OPENAI_API_KEY": "local-polystrata",
            })
            agent_args = [
                "--dangerously-bypass-approvals-and-sandbox",
                "-C", str(destino),
                "-m", model_id,
            ]
        elif kind == "gemini":
            gem_dir = p / ".gemini"
            gem_dir.mkdir(parents=True, exist_ok=True)
            if gentle_ai:
                ga_bytes = _aplicar_gentle_ai("gemini", p, destino)
            settings_p = gem_dir / "settings.json"
            settings = json.loads(settings_p.read_text(encoding="utf-8")) if settings_p.exists() else {}
            settings["selectedAuthType"] = "gemini-api-key"
            settings["security"] = {"auth": {"selectedType": "gemini-api-key"}, "folderTrust": {"enabled": False}}
            settings["telemetry"] = {"enabled": False}
            settings["general"] = {"disableAutoUpdate": True, "enablePromptCompletion": False}
            settings_p.write_text(json.dumps(settings, indent=2), encoding="utf-8")
            extra_env.update({
                "GEMINI_CLI_HOME": str(p),
                "GOOGLE_GEMINI_BASE_URL": px.base_url,
                "GEMINI_API_KEY": "local-polystrata",
                "NO_BROWSER": "1",
            })
            agent_args = ["-m", "gemini-2.5-pro", "--yolo"]
        elif kind == "opencode":
            if gentle_ai:
                ga_bytes = _aplicar_gentle_ai("opencode", p, destino)
            cfg_p = p / "opencode.json"
            cfg_obj = {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "polystrata": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "PolyStrata Local",
                        "options": {"baseURL": px.v1_url, "apiKey": "local"},
                        "models": {
                            model_id: {
                                "name": model_id,
                                "limit": {"context": 131072, "output": 8192},
                                "options": {"temperature": 0},
                            }
                        },
                    }
                },
                "model": f"polystrata/{model_id}",
                "permission": "allow",
            }
            cfg_p.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
            extra_env["OPENCODE_CONFIG"] = str(cfg_p)
            agent_args = ["--model", f"polystrata/{model_id}"]
        elif kind == "hermes":
            hermes_home = Path.home() / ".cache/harness-vivo/hermes-bench-home"
            hermes_home.mkdir(parents=True, exist_ok=True)
            _detener_gateway_hermes(hermes_home)
            for sub in ("sessions", "memories", "skills", "logs", "checkpoints", "state"):
                sp = hermes_home / sub
                if sp.exists():
                    shutil.rmtree(sp, ignore_errors=True)
            for dbp in hermes_home.glob("state.db*"):
                dbp.unlink(missing_ok=True)
            (hermes_home / "SOUL.md").unlink(missing_ok=True)
            extra_env.update({
                "HERMES_HOME": str(hermes_home),
                "OPENAI_API_KEY": "local",
                "OPENAI_BASE_URL": px.v1_url,
            })
            agent_args = [
                "chat",
                "--provider", "custom",
                "--base-url", px.v1_url,
                "--api-key", "local",
                "-m", model_id,
                "--reasoning", "low",
                "--toolsets", "terminal,file",
                "--yolo",
                "--ignore-user-config",
                "--in", str(destino),
                "--max-turns", "90",
            ]
            if not gentle_ai:
                agent_args.append("--ignore-rules")

        env = _env_sin_suscripciones(lang, extra_env)
        local_bin = str(Path.home() / ".local/bin")
        env["PATH"] = f"{BENCH_BIN}:{local_bin}:{env.get('PATH', '')}"
        sess = f"arena-{kind}-{os.getpid()}-{int(time.time() * 1000) % 100000}"
        out_log = log_dir / f"herdr-{kind}-{etiqueta}.log"
        err_log = log_dir / f"herdr-{kind}-{etiqueta}.err"
        t0 = time.time()
        timed_out = False
        estado = "rc=1"
        fallos = 0
        log_lines: list[str] = []

        with open(err_log, "wb") as fe:
            srv = subprocess.Popen(
                [str(HERDR_BIN), "--session", sess, "server"],
                cwd=destino, env=env, stdout=fe, stderr=fe, start_new_session=True,
            )
            try:
                ready = False
                for _ in range(50):
                    r = subprocess.run(
                        [str(HERDR_BIN), "--session", sess, "workspace", "list"],
                        env=env, capture_output=True, text=True, timeout=5,
                    )
                    if r.returncode == 0:
                        ready = True
                        break
                    time.sleep(0.2)
                if not ready:
                    estado = "herdr_server_fail"
                else:
                    wc = subprocess.run(
                        [str(HERDR_BIN), "--session", sess, "workspace", "create",
                         "--cwd", str(destino), "--label", "arena"],
                        env=env, capture_output=True, text=True, timeout=15,
                    )
                    log_lines.append(f"ws_create rc={wc.returncode}: {wc.stdout.strip()} {wc.stderr.strip()}")
                    if wc.returncode != 0:
                        estado = f"herdr_ws_rc={wc.returncode}"
                    else:
                        pane_id = json.loads(wc.stdout)["result"]["root_pane"]["pane_id"]
                        time.sleep(0.8)
                        start_cmd = [
                            str(HERDR_BIN), "--session", sess, "agent", "start", "p1",
                            "--kind", kind, "--pane", pane_id, "--timeout", "30000",
                        ]
                        if agent_args:
                            start_cmd += ["--"] + agent_args
                        st = subprocess.run(start_cmd, env=env, capture_output=True, text=True, timeout=45)
                        log_lines.append(f"agent_start rc={st.returncode}: {st.stdout.strip()} {st.stderr.strip()}")
                        if st.returncode != 0:
                            estado = f"herdr_start_rc={st.returncode}"
                            try:
                                prd = subprocess.run(
                                    [str(HERDR_BIN), "--session", sess, "pane", "read", pane_id, "--lines", "40"],
                                    env=env, capture_output=True, text=True, timeout=8,
                                )
                                log_lines.append("--- PANE READ (start fail) ---\n" + prd.stdout)
                            except Exception:
                                pass
                        else:
                            rem_s = max(5.0, limite_s - (time.time() - t0))
                            rem_ms = int(rem_s * 1000)
                            try:
                                pr = subprocess.run(
                                    [
                                        str(HERDR_BIN), "--session", sess, "agent", "prompt", "p1",
                                        objetivo, "--wait", "--timeout", str(rem_ms),
                                    ],
                                    env=env, capture_output=True, text=True, timeout=rem_s + 15,
                                )
                                log_lines.append(f"agent_prompt rc={pr.returncode}: {pr.stdout.strip()} {pr.stderr.strip()}")
                                if pr.returncode == 0:
                                    estado = "completa"
                                elif "timeout" in (pr.stdout + pr.stderr).lower():
                                    timed_out = True
                                    estado = "timeout"
                                else:
                                    estado = f"rc={pr.returncode}"
                                    fallos += 1
                            except subprocess.TimeoutExpired:
                                timed_out = True
                                estado = "timeout"
                            try:
                                rd = subprocess.run(
                                    [str(HERDR_BIN), "--session", sess, "agent", "read", "p1",
                                     "--source", "recent", "--lines", "200"],
                                    env=env, capture_output=True, text=True, timeout=10,
                                )
                                log_lines.append("--- AGENT READ ---\n" + rd.stdout)
                            except Exception:
                                pass
            finally:
                try:
                    subprocess.run(
                        [str(HERDR_BIN), "--session", sess, "server", "stop"],
                        env=env, capture_output=True, text=True, timeout=8,
                    )
                except Exception:
                    pass
                try:
                    os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
                except OSError:
                    pass
                try:
                    srv.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(srv.pid), signal.SIGKILL)
                    except OSError:
                        pass
                    try:
                        srv.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
                if hermes_home is not None:
                    _detener_gateway_hermes(hermes_home)
        out_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        dt = round(time.time() - t0, 1)
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else estado, "t_s": dt, "llamadas": 0, "tok_salida": 0, "fallos": fallos},
            px, ga_bytes,
        )


def correr_dsh(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="cmp_dsh_") as dsh_home:
        dsh_p = Path(dsh_home)
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("dsh", dsh_p, destino, extra_targets=[destino])
        patch_p = dsh_p / "polystrata.yml"
        patch_p.write_text(
            f"- id: llm-pi-ai\n"
            f"  config:\n"
            f"    providers:\n"
            f"      polystrata:\n"
            f"        apiKeyEnv: POLYSTRATA_API_KEY\n"
            f"        api: openai-completions\n"
            f"        baseURL: {px.v1_url}\n"
            f"        models:\n"
            f"          - id: {model_id}\n"
            f"            contextWindow: 131072\n"
            f"            maxTokens: 8192\n"
            f"            compat:\n"
            f"              supportsDeveloperRole: false\n"
            f"              maxTokensField: max_tokens\n"
            f"- id: agent-default-model\n"
            f"  config:\n"
            f"    provider: polystrata\n"
            f"    model: {model_id}\n"
            f"- id: session-title-llm\n"
            f"  disabled: true\n",
            encoding="utf-8",
        )
        env = _env_sin_suscripciones(lang, {"DSH_HOME": dsh_home, "HOME": dsh_home, "POLYSTRATA_API_KEY": "local"})
        cmd = [
            str(BENCH_BIN / "dsh"),
            "--profile", "headless",
            "--patch", str(patch_p),
            "--json",
            "--permission-mode", "workspace-write",
            "--approval-policy", "never",
            objetivo,
        ]
        out_log = log_dir / f"dsh-{etiqueta}.jsonl"
        err_log = log_dir / f"dsh-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        llamadas, tok_out, fallos = 0, 0, 0
        for linea in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(linea)
            except ValueError:
                continue
            t = ev.get("type", "")
            if t == "status" and ev.get("phase") == "step_end":
                llamadas += 1
                u = ev.get("usage") or {}
                tok_out += int(u.get("outputTokens") or 0)
            elif t == "tool_result" and ev.get("status") == "error":
                fallos += 1
            elif t == "error":
                fallos += 1
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": llamadas, "tok_salida": tok_out, "fallos": fallos},
            px, ga_bytes,
        )


def _detener_gateway_hermes(hermes_home: Path) -> None:
    pid_file = hermes_home / "gateway.pid"
    pid = None
    if pid_file.exists():
        try:
            pid = int(json.loads(pid_file.read_text(encoding="utf-8")).get("pid") or 0)
        except Exception:
            pid = None
        subprocess.run(
            [str(HERMES_BIN), "gateway", "stop"],
            env={**os.environ, "HERMES_HOME": str(hermes_home)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    if pid and pid > 1:
        for i in range(40):
            try:
                os.kill(pid, 0)
            except (ProcessLookupError, PermissionError):
                break
            if i == 15:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            elif i == 30:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.25)
    for stale in ("gateway.pid", "gateway.sock", "gateway.lock"):
        (hermes_home / stale).unlink(missing_ok=True)


def correr_hermes(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    hermes_home = Path.home() / ".cache/harness-vivo/hermes-bench-home"
    hermes_home.mkdir(parents=True, exist_ok=True)
    _detener_gateway_hermes(hermes_home)
    for sub in ("sessions", "memories", "skills", "logs", "checkpoints", "state"):
        sp = hermes_home / sub
        if sp.exists():
            shutil.rmtree(sp, ignore_errors=True)
    for dbp in hermes_home.glob("state.db*"):
        dbp.unlink(missing_ok=True)
    (hermes_home / "SOUL.md").unlink(missing_ok=True)

    ga_bytes = 0
    if gentle_ai:
        with tempfile.TemporaryDirectory(prefix="ga_hermes_") as ga_tmp:
            ga_p = Path(ga_tmp)
            ga_bytes = _aplicar_gentle_ai("hermes", ga_p, destino)
            src_h = ga_p / ".hermes"
            if (src_h / "SOUL.md").exists():
                shutil.copy2(src_h / "SOUL.md", hermes_home / "SOUL.md")
            if (src_h / "skills").exists():
                shutil.copytree(src_h / "skills", hermes_home / "skills", dirs_exist_ok=True)

    env = _env_sin_suscripciones(lang, {
        "HERMES_HOME": str(hermes_home),
        "OPENAI_API_KEY": "local",
        "OPENAI_BASE_URL": px.v1_url,
    })
    cmd = [
        str(HERMES_BIN),
        "chat",
        "--provider", "custom",
        "--base-url", px.v1_url,
        "--api-key", "local",
        "-m", model_id,
        "--reasoning", "low",
        "--toolsets", "terminal,file",
        "--format", "stream-json",
        "--oneshot",
        "--yolo",
        "--ignore-user-config",
        "--in", str(destino),
        "--max-turns", "90",
        "-q", objetivo,
    ]
    if not gentle_ai:
        cmd.insert(-2, "--ignore-rules")
    out_log = log_dir / f"hermes-{etiqueta}.jsonl"
    err_log = log_dir / f"hermes-{etiqueta}.err"
    try:
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
    finally:
        _detener_gateway_hermes(hermes_home)
    tool_uses, tok_out, fallos, exit_ev = 0, 0, 0, None
    for linea in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(linea)
        except ValueError:
            continue
        t = ev.get("type", "")
        if t == "tool_use":
            tool_uses += 1
        elif t == "tool_result" and ev.get("is_error"):
            fallos += 1
        elif t == "result":
            exit_ev = ev
            toks = ev.get("tokens") or {}
            tok_out = int(toks.get("output") or 0)
            if ev.get("error"):
                fallos += 1
    llamadas = tool_uses + (1 if exit_ev is not None else 0)
    estado = "timeout" if timed_out else ("completa" if rc == 0 and (not exit_ev or exit_ev.get("exit_code", 0) == 0) else f"rc={rc}")
    return _fusionar_telemetria(
        {"estado": estado, "t_s": dt, "llamadas": llamadas, "tok_salida": tok_out, "fallos": fallos},
        px, ga_bytes,
    )


def correr_opencode(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="cmp_oc_") as oc_tmp:
        tmp_p = Path(oc_tmp)
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("opencode", tmp_p, destino)
            # gentle-ai --scope workspace deja AGENTS.md/skills en destino/.config/opencode,
            # pero su opencode.json en XDG_CONFIG_HOME referencia `{file:./AGENTS.md}` relativo.
            ws_oc = destino / ".config/opencode"
            xdg_oc = tmp_p / ".config/opencode"
            xdg_oc.mkdir(parents=True, exist_ok=True)
            if (ws_oc / "AGENTS.md").exists() and not (xdg_oc / "AGENTS.md").exists():
                shutil.copy2(ws_oc / "AGENTS.md", xdg_oc / "AGENTS.md")
            if (ws_oc / "skills").exists() and not (xdg_oc / "skills").exists():
                shutil.copytree(ws_oc / "skills", xdg_oc / "skills")
        cfg_p = tmp_p / "opencode.json"
        cfg_obj = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "polystrata": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "PolyStrata Local",
                    "options": {"baseURL": px.v1_url, "apiKey": "local"},
                    "models": {
                        model_id: {
                            "name": model_id,
                            "limit": {"context": 131072, "output": 8192},
                            "options": {"temperature": 0},
                        }
                    },
                }
            },
            "model": f"polystrata/{model_id}",
            "permission": "allow",
        }
        cfg_p.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
        env = _env_sin_suscripciones(lang, {
            "HOME": str(tmp_p),
            "OPENCODE_CONFIG": str(cfg_p),
            "XDG_CONFIG_HOME": str(tmp_p / ".config"),
            "XDG_DATA_HOME": str(tmp_p / "data"),
            "XDG_CACHE_HOME": str(tmp_p / "cache"),
            "XDG_STATE_HOME": str(tmp_p / "state"),
        })
        cmd = [
            str(BENCH_BIN / "opencode"),
            "run",
            "--auto",
            "--format", "json",
            "--model", f"polystrata/{model_id}",
            "--dir", str(destino),
            objetivo,
        ]
        if not gentle_ai:
            cmd.insert(2, "--pure")
        out_log = log_dir / f"opencode-{etiqueta}.jsonl"
        err_log = log_dir / f"opencode-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        llamadas, tok_out, fallos = 0, 0, 0
        for linea in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(linea)
            except ValueError:
                continue
            t = ev.get("type", "")
            part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
            if t == "step_finish":
                llamadas += 1
                toks = part.get("tokens") or ev.get("tokens") or {}
                tok_out += int(toks.get("output") or 0) + int(toks.get("reasoning") or 0)
            elif t == "tool_use":
                st = (part.get("state") or {}) if isinstance(part.get("state"), dict) else {}
                if st.get("status") == "error":
                    fallos += 1
            elif t == "error":
                fallos += 1
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": llamadas, "tok_salida": tok_out, "fallos": fallos},
            px, ga_bytes,
        )


def correr_claude(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    """Claude Code apuntando estrictamente a PolyStrata (/v1/messages) vía proxy local. Cero suscripción."""
    with tempfile.TemporaryDirectory(prefix="cmp_claude_") as tmp:
        tmp_p = Path(tmp)
        cfg_dir = tmp_p / ".claude"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("claude", tmp_p, destino)
        # Asegura que settings.json mantenga el endpoint local y desactive telemetría/actualizaciones.
        settings_p = cfg_dir / "settings.json"
        try:
            settings = json.loads(settings_p.read_text(encoding="utf-8")) if settings_p.exists() else {}
        except Exception:
            settings = {}
        settings.setdefault("env", {}).update({
            "ANTHROPIC_BASE_URL": px.base_url,
            "ANTHROPIC_API_KEY": "local-polystrata",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        })
        settings["hasCompletedOnboarding"] = True
        settings_p.write_text(json.dumps(settings, indent=2), encoding="utf-8")

        env = _env_sin_suscripciones(lang, {
            "HOME": str(tmp_p),
            "XDG_CONFIG_HOME": str(tmp_p / ".config"),
            "CLAUDE_CONFIG_DIR": str(cfg_dir),
            "ANTHROPIC_BASE_URL": px.base_url,
            "ANTHROPIC_API_KEY": "local-polystrata",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_id,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model_id,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model_id,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
        })
        cmd = [
            str(CLAUDE_BIN),
            "-p",
            "--model", model_id,
            "--output-format", "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
            "--no-session-persistence",
            "--effort", "low",
        ]
        if not gentle_ai:
            cmd.insert(1, "--bare")
        cmd.append(objetivo)
        out_log = log_dir / f"claude-{etiqueta}.jsonl"
        err_log = log_dir / f"claude-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        llamadas, tok_out, fallos = 0, 0, 0
        for linea in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(linea)
            except ValueError:
                continue
            t = ev.get("type", "")
            if t == "assistant":
                llamadas += 1
                u = (ev.get("message") or {}).get("usage") or {}
                tok_out += int(u.get("output_tokens") or 0)
            elif t == "user":
                for blk in (ev.get("message") or {}).get("content") or []:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result" and blk.get("is_error"):
                        fallos += 1
            elif t == "result" and ev.get("is_error"):
                fallos += 1
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": llamadas, "tok_salida": tok_out, "fallos": fallos},
            px, ga_bytes,
        )


def correr_codex(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    """Codex CLI apuntando estrictamente a PolyStrata (/v1/responses) vía proxy local. Cero suscripción."""
    with tempfile.TemporaryDirectory(prefix="cmp_codex_") as tmp:
        tmp_p = Path(tmp)
        codex_home = tmp_p / ".codex"
        codex_home.mkdir(parents=True, exist_ok=True)
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("codex", tmp_p, destino)
        cfg_toml = (
            f'model = "{model_id}"\n'
            f'model_provider = "polystrata"\n'
            f'model_context_window = 131072\n'
            f'show_raw_agent_reasoning = true\n'
            f'model_reasoning_effort = "low"\n'
            f'approval_policy = "never"\n'
            f'sandbox_mode = "danger-full-access"\n\n'
            f'[shell_environment_policy]\n'
            f'inherit = "all"\n\n'
            f'[model_providers.polystrata]\n'
            f'name = "PolyStrata Local"\n'
            f'base_url = "{px.v1_url}"\n'
            f'wire_api = "responses"\n'
            f'env_key = "OPENAI_API_KEY"\n'
            f'stream_idle_timeout_ms = 600000\n'
        )
        (codex_home / "config.toml").write_text(cfg_toml, encoding="utf-8")
        env = _env_sin_suscripciones(lang, {
            "HOME": str(tmp_p),
            "CODEX_HOME": str(codex_home),
            "OPENAI_API_KEY": "local-polystrata",
        })
        cmd = [
            str(CODEX_BIN),
            "exec",
            "--json",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "-C", str(destino),
            "-m", model_id,
            objetivo,
        ]
        out_log = log_dir / f"codex-{etiqueta}.jsonl"
        err_log = log_dir / f"codex-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        llamadas, tok_out, fallos = 0, 0, 0
        for linea in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(linea)
            except ValueError:
                continue
            t = ev.get("type", "")
            if t == "turn.completed":
                llamadas += 1
                u = ev.get("usage") or {}
                tok_out += int(u.get("output_tokens") or 0)
            elif t == "item.completed":
                it = ev.get("item") or {}
                if it.get("type") == "command_execution" and int(it.get("exit_code") or 0) != 0:
                    fallos += 1
            elif t in ("error", "turn.failed"):
                fallos += 1
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": llamadas, "tok_salida": tok_out, "fallos": fallos},
            px, ga_bytes,
        )


def correr_gemini(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    """Gemini CLI oficial hablando con PolyStrata vía puente local Gemini↔OpenAI. Cero suscripción Google."""
    with tempfile.TemporaryDirectory(prefix="cmp_gemini_") as tmp:
        tmp_p = Path(tmp)
        gem_dir = tmp_p / ".gemini"
        gem_dir.mkdir(parents=True, exist_ok=True)
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("gemini", tmp_p, destino)
        # Configura auth estrictamente por API key local (sin OAuth ni Vertex) y sin telemetría.
        settings_p = gem_dir / "settings.json"
        try:
            settings = json.loads(settings_p.read_text(encoding="utf-8")) if settings_p.exists() else {}
        except Exception:
            settings = {}
        settings["selectedAuthType"] = "gemini-api-key"
        settings["security"] = {"auth": {"selectedType": "gemini-api-key"}}
        settings["telemetry"] = {"enabled": False}
        settings["general"] = {"disableAutoUpdate": True, "enablePromptCompletion": False}
        settings_p.write_text(json.dumps(settings, indent=2), encoding="utf-8")

        env = _env_sin_suscripciones(lang, {
            "HOME": str(tmp_p),
            "XDG_CONFIG_HOME": str(tmp_p / ".config"),
            "GEMINI_CLI_HOME": str(tmp_p),
            "GOOGLE_GEMINI_BASE_URL": px.base_url,
            "GEMINI_API_KEY": "local-polystrata",
            "NO_BROWSER": "1",
        })
        # Usa un nombre de modelo que Gemini CLI acepta en su router interno; ProxyLocalArena siempre reescribe a `model_id`.
        cmd = [
            str(BENCH_BIN / "gemini"),
            "-p", objetivo,
            "-m", "gemini-2.5-pro",
            "--yolo",
            "--skip-trust",
            "-o", "stream-json",
        ]
        out_log = log_dir / f"gemini-{etiqueta}.jsonl"
        err_log = log_dir / f"gemini-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        llamadas, tok_out, fallos = 0, 0, 0
        for linea in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(linea)
            except ValueError:
                continue
            t = ev.get("type", "")
            if t == "tool_result" and ev.get("status") == "error":
                fallos += 1
            elif t == "error":
                fallos += 1
            elif t == "result":
                st = ev.get("stats") or {}
                tok_out = int(st.get("output_tokens") or 0)
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": llamadas, "tok_salida": tok_out, "fallos": fallos},
            px, ga_bytes,
        )


def correr_nanobot(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    """HKUDS/nanobot (Python) apuntando a PolyStrata local vía providers.custom."""
    with tempfile.TemporaryDirectory(prefix="cmp_nanobot_") as tmp:
        tmp_p = Path(tmp)
        env = _env_sin_suscripciones(lang, {"HOME": str(tmp_p)})
        subprocess.run([str(NANOBOT_BIN), "--home", str(tmp_p), "onboard"], env=env, capture_output=True, text=True, timeout=30, check=False)
        cfg_p = tmp_p / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        ag = cfg.setdefault("agents", {}).setdefault("defaults", {})
        ag.update({
            "workspace": str(destino),
            "model": model_id,
            "provider": "custom",
            "maxTokens": 8192,
            "contextWindowTokens": 131072,
            "temperature": 0.0,
            "maxToolIterations": 90,
            "langfuseEnabled": False,
            "dream": {"enabled": False, "intervalH": 24, "modelOverride": None},
        })
        provs = cfg.setdefault("providers", {})
        provs["custom"] = {"apiKey": "local", "apiBase": px.v1_url, "useProxy": False}
        tools = cfg.setdefault("tools", {})
        tools.setdefault("web", {})["enable"] = False
        tools.setdefault("exec", {})["enable"] = True
        if lang == "python":
            tools["exec"]["pathPrepend"] = str(VENV_PY / "bin")
        tools.setdefault("file", {})["enable"] = True
        cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("nanobot", tmp_p, destino, extra_targets=[destino, tmp_p / "workspace"])

        cmd = [
            str(NANOBOT_BIN),
            "--home", str(tmp_p),
            "agent",
            "-c", str(cfg_p),
            "-w", str(destino),
            "--no-tui",
            "--no-markdown",
            "--no-logs",
            "-m", objetivo,
        ]
        out_log = log_dir / f"nanobot-{etiqueta}.out"
        err_log = log_dir / f"nanobot-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": 0, "tok_salida": 0, "fallos": 0},
            px, ga_bytes,
        )


def correr_nullclaw(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    """nullclaw (Zig) apuntando a PolyStrata local vía custom:<url>."""
    with tempfile.TemporaryDirectory(prefix="cmp_nullclaw_") as tmp:
        tmp_p = Path(tmp)
        env = _env_sin_suscripciones(lang, {"HOME": str(tmp_p)})
        prov = f"custom:{px.v1_url}"
        subprocess.run(
            [str(EXTRA_BIN / "nullclaw"), "onboard", "--api-key", "local", "--provider", prov, "--model", model_id],
            env=env, capture_output=True, text=True, timeout=30, check=True,
        )
        cfg_p = tmp_p / ".nullclaw/config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["default_temperature"] = 0.0
        auto = cfg.setdefault("autonomy", {})
        auto["level"] = "full"
        auto["workspace_only"] = True
        auto["max_actions_per_hour"] = 2000
        auto["require_approval_for_medium_risk"] = False
        auto["block_high_risk_commands"] = False
        auto["block_medium_risk_commands"] = False
        auto["allowed_commands"] = ["*"]
        cfg.setdefault("agent", {})["max_tool_iterations"] = 90
        cfg.setdefault("agent", {})["message_timeout_secs"] = limite_s
        cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("nullclaw", tmp_p, destino, extra_targets=[destino, tmp_p / ".nullclaw/workspace"])

        cmd = [
            str(EXTRA_BIN / "nullclaw"),
            "agent", "invoke",
            "--message", objetivo,
            "--workspace", str(destino),
            "--json",
        ]
        out_log = log_dir / f"nullclaw-{etiqueta}.json"
        err_log = log_dir / f"nullclaw-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": 0, "tok_salida": 0, "fallos": 0},
            px, ga_bytes,
        )


def correr_zeroclaw(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    """zeroclaw (Rust) apuntando a PolyStrata local vía providers.models.custom.local."""
    with tempfile.TemporaryDirectory(prefix="cmp_zeroclaw_") as tmp:
        tmp_p = Path(tmp)
        zc_dir = tmp_p / "zc"
        zc_dir.mkdir()
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("zeroclaw", tmp_p, destino, extra_targets=[destino])
        toml_txt = (
            f'schema_version = 4\n\n'
            f'[secrets]\n'
            f'encrypt = false\n\n'
            f'[providers.models.custom.local]\n'
            f'uri = "{px.v1_url}"\n'
            f'api_key = "local"\n'
            f'model = "{model_id}"\n'
            f'temperature = 0.0\n'
            f'context_window = 131072\n'
            f'max_tokens = 8192\n'
            f'timeout_secs = {max(120, limite_s)}\n\n'
            f'[risk_profiles.bench]\n'
            f'level = "full"\n'
            f'workspace_only = true\n'
            f'sandbox_enabled = false\n'
            f'require_approval_for_medium_risk = false\n'
            f'block_high_risk_commands = false\n'
            f'allowed_commands = ["*"]\n'
            f'shell_env_passthrough = ["PATH", "CARGO_HOME", "RUSTUP_HOME", "RUST_TEST_THREADS", "PYTHONHASHSEED", "VIRTUAL_ENV"]\n\n'
            f'[agents.bench]\n'
            f'enabled = true\n'
            f'model_provider = "custom.local"\n'
            f'risk_profile = "bench"\n\n'
            f'[agents.bench.workspace]\n'
            f'path = "{destino}"\n'
        )
        (zc_dir / "config.toml").write_text(toml_txt, encoding="utf-8")
        env = _env_sin_suscripciones(lang, {"HOME": str(tmp_p)})
        cmd = [
            str(EXTRA_BIN / "zeroclaw"),
            "agent",
            "--config-dir", str(zc_dir),
            "-a", "bench",
            "-m", objetivo,
        ]
        out_log = log_dir / f"zeroclaw-{etiqueta}.out"
        err_log = log_dir / f"zeroclaw-{etiqueta}.err"
        rc, timed_out, dt = _ejecutar_proceso(cmd, destino, env, limite_s, out_log, err_log)
        return _fusionar_telemetria(
            {"estado": "timeout" if timed_out else ("completa" if rc == 0 else f"rc={rc}"),
             "t_s": dt, "llamadas": 0, "tok_salida": 0, "fallos": 0},
            px, ga_bytes,
        )


def correr_moltis(destino: Path, objetivo: str, lang: str, px: ProxyLocalArena, model_id: str, limite_s: int, log_dir: Path, etiqueta: str, gentle_ai: bool = False) -> dict:
    """moltis (Rust) apuntando a PolyStrata local vía providers.openai y protocolo ACP sobre stdio."""
    import selectors

    with tempfile.TemporaryDirectory(prefix="cmp_moltis_") as tmp:
        tmp_p = Path(tmp)
        cfg_dir = tmp_p / "cfg"
        data_dir = tmp_p / "data"
        cfg_dir.mkdir()
        data_dir.mkdir(mode=0o700)
        ga_bytes = 0
        if gentle_ai:
            ga_bytes = _aplicar_gentle_ai("moltis", tmp_p, destino, extra_targets=[destino, data_dir])
        toml_txt = (
            f'[providers]\n'
            f'offered = ["openai"]\n\n'
            f'[providers.openai]\n'
            f'api_key = "${{OPENAI_API_KEY}}"\n'
            f'base_url = "{px.v1_url}"\n'
            f'models = ["{model_id}"]\n'
            f'fetch_models = false\n\n'
            f'[tools.fs]\n'
            f'workspace_root = "{destino}"\n\n'
            f'[tools.exec]\n'
            f'approval_mode = "never"\n\n'
            f'[tools.exec.sandbox]\n'
            f'mode = "off"\n'
        )
        (cfg_dir / "moltis.toml").write_text(toml_txt, encoding="utf-8")
        env = _env_sin_suscripciones(lang, {
            "HOME": str(tmp_p),
            "OPENAI_API_KEY": "local-polystrata",
            "MOLTIS_CONFIG_DIR": str(cfg_dir),
            "MOLTIS_DATA_DIR": str(data_dir),
        })
        cmd = [
            str(EXTRA_BIN / "moltis"),
            "acp",
            "--config-dir", str(cfg_dir),
            "--data-dir", str(data_dir),
            "--no-open-browser",
        ]
        out_log = log_dir / f"moltis-{etiqueta}.jsonl"
        err_log = log_dir / f"moltis-{etiqueta}.err"
        t0 = time.time()
        timed_out = False
        estado = "rc=1"
        fallos = 0
        with open(out_log, "w", encoding="utf-8") as fo, open(err_log, "wb") as fe:
            p = subprocess.Popen(
                cmd, cwd=destino, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=fe,
                text=True, bufsize=1, start_new_session=True,
            )
            assert p.stdin is not None and p.stdout is not None
            sel = selectors.DefaultSelector()
            sel.register(p.stdout, selectors.EVENT_READ)

            def enviar(obj: dict[str, Any]) -> None:
                p.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
                p.stdin.flush()

            def leer_hasta(req_id: int, deadline: float) -> dict[str, Any] | None:
                nonlocal timed_out, fallos
                while True:
                    rem = deadline - time.time()
                    if rem <= 0:
                        timed_out = True
                        return None
                    evts = sel.select(timeout=min(1.0, rem))
                    if not evts:
                        if p.poll() is not None:
                            return None
                        continue
                    line = p.stdout.readline()
                    if not line:
                        return None
                    fo.write(line)
                    fo.flush()
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    # Auto-aprueba cualquier solicitud de permiso ACP si el agente pregunta.
                    if msg.get("method") == "session/request_permission" and msg.get("id") is not None:
                        opts = (msg.get("params") or {}).get("options") or []
                        opt_id = opts[0].get("optionId", "allow_once") if opts else "allow_once"
                        enviar({"jsonrpc": "2.0", "id": msg["id"], "result": {"outcome": {"outcome": "selected", "optionId": opt_id}}})
                        continue
                    if msg.get("id") == req_id:
                        if msg.get("error"):
                            fallos += 1
                        return msg

            try:
                deadline = t0 + limite_s
                enviar({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1, "clientCapabilities": {}}})
                r1 = leer_hasta(1, deadline)
                if r1 and not r1.get("error"):
                    enviar({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(destino), "mcpServers": []}})
                    r2 = leer_hasta(2, deadline)
                    sid = ((r2 or {}).get("result") or {}).get("sessionId")
                    if sid:
                        enviar({
                            "jsonrpc": "2.0", "id": 3, "method": "session/prompt",
                            "params": {"sessionId": sid, "prompt": [{"type": "text", "text": objetivo}]},
                        })
                        r3 = leer_hasta(3, deadline)
                        if r3 and not r3.get("error"):
                            estado = "completa"
                        elif timed_out:
                            estado = "timeout"
                        else:
                            estado = "error_acp"
                    elif timed_out:
                        estado = "timeout"
            finally:
                sel.close()
                try:
                    p.stdin.close()
                except Exception:
                    pass
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except OSError:
                    pass
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except OSError:
                        pass
        dt = round(time.time() - t0, 1)
        if timed_out:
            estado = "timeout"
        return _fusionar_telemetria(
            {"estado": estado, "t_s": dt, "llamadas": 0, "tok_salida": 0, "fallos": fallos},
            px, ga_bytes,
        )


def _parse_puntaje(s: str | None) -> tuple[int, int]:
    if not s or "/" not in str(s):
        return 0, 0
    a, b = str(s).split("/", 1)
    try:
        return int(a), int(b)
    except ValueError:
        return 0, 0


def veredicto_arena(resultados: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ordena los arneses bajo la regla Harness Arena: corrección primero, eficiencia solo en empate."""
    grupos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in resultados:
        grupos[r["harness"]].append(r)

    tabla: list[dict[str, Any]] = []
    for h, filas in grupos.items():
        ok = sum(_parse_puntaje(f.get("puntaje"))[0] for f in filas)
        tot = sum(_parse_puntaje(f.get("puntaje"))[1] for f in filas)
        perfectas = sum(1 for f in filas if _parse_puntaje(f.get("puntaje"))[0] == _parse_puntaje(f.get("puntaje"))[1] > 0)
        timeouts = sum(1 for f in filas if f.get("estado") == "timeout")
        t_total = round(sum(float(f.get("t_s") or 0) for f in filas), 1)
        tok_out = sum(int(f.get("tok_salida") or 0) for f in filas)
        p1_vals = [int(f.get("prompt_paso_1") or 0) for f in filas if int(f.get("prompt_paso_1") or 0) > 0]
        p1_med = round(sum(p1_vals) / len(p1_vals)) if p1_vals else 0
        tabla.append({
            "harness": h,
            "checks_ok": ok,
            "checks_total": tot,
            "pct": round(100.0 * ok / tot, 1) if tot else 0.0,
            "perfectas": perfectas,
            "tareas": len(filas),
            "timeouts": timeouts,
            "t_total_s": t_total,
            "tok_salida": tok_out,
            "prompt_paso_1_prom": p1_med,
        })

    # Regla Arena: correctness gates first (-checks_ok, -perfectas, +timeouts), efficiency on clean tie (+t_total, +tok_out).
    tabla.sort(key=lambda r: (-r["checks_ok"], -r["perfectas"], r["timeouts"], r["t_total_s"], r["tok_salida"]))
    for idx, row in enumerate(tabla, 1):
        row["rango"] = idx
    return tabla


def _parse_harness_spec(spec: str, global_gentle: bool) -> tuple[str, bool, str]:
    s = spec.strip()
    if s.endswith("+gentle-ai"):
        base_h = s[: -len("+gentle-ai")]
        if base_h == "hv":
            raise SystemExit("No se permite `hv+gentle-ai`: Gentle-AI se evalúa solo en arneses externos.")
        return base_h, True, s
    if global_gentle and s != "hv":
        return s, True, f"{s}+gentle-ai"
    return s, False, s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", type=Path, required=True)
    p.add_argument("--binario", type=Path, default=HV_ROOT / "target/release/harness-vivo")
    p.add_argument("--tareas", default="romanos,acortador,mini_harness,autograd_mini,gqa_rope_kv")
    p.add_argument("--harnesses", default="hv,pi,opencode")
    p.add_argument("--gentle-ai", action="store_true", help="Aplica overlay Gentle-AI a todos los arneses externos (nunca a hv).")
    p.add_argument("--etiqueta", required=True)
    p.add_argument("--limite-s", type=int, default=600)
    p.add_argument("--reanudar", action="store_true", help="Salta pares (tarea, harness) ya presentes en resumen.json.")
    p.add_argument("--salida", type=Path, default=WORK / "resultados/comparativa-harnesses")
    a = p.parse_args()

    out_dir = a.salida / a.etiqueta
    out_dir.mkdir(parents=True, exist_ok=True)
    resumen_p = out_dir / "resumen.json"
    resultados: list[dict[str, Any]] = []
    hechos: set[tuple[str, str]] = set()
    if a.reanudar and resumen_p.exists():
        try:
            resultados = json.loads(resumen_p.read_text(encoding="utf-8"))
            hechos = {(r["tarea"], r["harness"]) for r in resultados if isinstance(r, dict)}
            print(f"== Reanudando {a.etiqueta}: {len(hechos)} corridas ya completadas ==", flush=True)
        except Exception:
            resultados, hechos = [], set()

    cfg = json.loads(a.cfg.read_text(encoding="utf-8"))
    cfg["port"] = base.ENGINE_PORT
    cfg["log"] = str(out_dir / "motor.log")
    # Opciones recomendadas por PolyStrata para Claude Code (/v1/messages) sin afectar OpenAI chat/completions:
    cfg.setdefault("fit_max_tokens", True)
    cfg.setdefault("anthropic_thinking", "on_request")
    cfg_path = out_dir / "motor.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    harness_specs = [_parse_harness_spec(x, a.gentle_ai) for x in a.harnesses.split(",") if x.strip()]

    with ExitStack() as stack:
        motor = base.open_service(
            stack,
            ["nice", "-n", "10", str(base.ENGINE / ".venv/bin/python"), "serve/server.py",
             "--engine", "strata", "--config", str(cfg_path), "--port", str(base.ENGINE_PORT)],
            out_dir / "servidor.log",
            cwd=base.ENGINE,
            env={**os.environ, "STRATA_INK_PREFILL_GQA": "4"},
        )
        base.wait_ready(motor, base.TEMP_ENGINE, "/v1/models", lambda v: bool(v.get("data")), tries=300)
        model_id = base.api(base.TEMP_ENGINE, "/v1/models")["data"][0]["id"]
        print(f"== Servidor listo en {base.TEMP_ENGINE}/v1 modelo={model_id}", flush=True)

        for tarea in [t.strip() for t in a.tareas.split(",") if t.strip()]:
            for base_h, usar_ga, label_h in harness_specs:
                if (tarea, label_h) in hechos:
                    continue
                safe_h = label_h.replace("+", "_")
                et = f"{tarea}_{safe_h}_{a.etiqueta}"
                dest = out_dir / "proyectos" / et
                objetivo, juez, lang = preparar_tarea(tarea, dest)
                trace_p = out_dir / f"proxy-{et}.jsonl"
                with ProxyLocalArena(base.TEMP_ENGINE, model_id, trace_path=trace_p) as px:
                    if base_h == "hv":
                        m = correr_hv(a.binario, dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et)
                    elif base_h == "pi":
                        m = correr_pi(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga, thinking="low")
                    elif base_h == "pi-xhigh":
                        m = correr_pi(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga, thinking="xhigh")
                    elif base_h.startswith("herdr-"):
                        m = correr_herdr(base_h.removeprefix("herdr-"), dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga, thinking="low")
                    elif base_h == "dsh":
                        m = correr_dsh(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "hermes":
                        m = correr_hermes(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "opencode":
                        m = correr_opencode(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "claude":
                        m = correr_claude(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "codex":
                        m = correr_codex(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "gemini":
                        m = correr_gemini(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "nanobot":
                        m = correr_nanobot(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "nullclaw":
                        m = correr_nullclaw(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "zeroclaw":
                        m = correr_zeroclaw(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    elif base_h == "moltis":
                        m = correr_moltis(dest, objetivo, lang, px, model_id, a.limite_s, out_dir, et, gentle_ai=usar_ga)
                    else:
                        raise SystemExit(f"harness desconocido: {base_h}")
                ver = juez.eval_project(et, dest)
                fila = {"tarea": tarea, "harness": label_h, "modelo": model_id, **m,
                        "puntaje": ver.get("score"), "checks": ver.get("checks")}
                resultados.append(fila)
                print(json.dumps(fila, ensure_ascii=False), flush=True)
                (out_dir / "resumen.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ranking = veredicto_arena(resultados)
    (out_dir / "leaderboard.json").write_text(json.dumps(ranking, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("== LEADERBOARD ARENA (correctness first, efficiency on tie) ==", flush=True)
    for row in ranking:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"FIN_COMPARATIVA {a.etiqueta}", flush=True)


if __name__ == "__main__":
    main()
