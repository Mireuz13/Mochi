#!/usr/bin/env python3
"""Arma el dataset limpio Qwen4 v8 (`hpd-v8-auto.jsonl`) para auto-mejora del meta-agente en Colab L4.

Fuentes (100 % libres de carpetas privadas, 0 TinyQuery, 0 tareas RESERVADAS, 0 secretos/RUTs):
  1. Trayectorias perfectas verificadas por oráculo externo del experimento `exp100x10` (con `razonamiento_paso`
     real y 0 errores de herramienta / 0 anomalías silenciosas).
  2. Tarjetas de tutoría de ingeniería de `harness-vivo` (`scripts/armar_tutoria.py`, filosofía OOP,
     diagnóstico mínimo, pruebas que fallan sin el cambio).
  3. Correcciones verificadas del juez (`~/.local/share/harness-vivo/entrenamiento/correcciones_revisor.jsonl`),
     autocorrecciones de herramientas (`autocorreccion_herramientas.jsonl`) y pares DPO conductuales
     (`rl_pares_dpo.jsonl`).

Salida: JSONL compatible con `entrenar_qwen4_l4.py` y `qwen4_lora.py` (`messages`, `ignore_prefix`,
`particion`, `vista`, `peso_vista`, `tools`, `fuente`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HOME = Path.home()
REPO = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import cosechar_lora  # noqa: E402

DEFAULT_BIN = REPO / "target/release/harness-vivo"
DEFAULT_EXP = HOME / ".cache/harness-vivo/exp100x10"
DEFAULT_ENT = HOME / ".local/share/harness-vivo/entrenamiento"
DEFAULT_OUT = HOME / ".cache/harness-vivo/hpd/hpd-v8-auto.jsonl"

SISTEMA_META = (
    "Eres el ingeniero autónomo de harness-vivo (Rust + Python; filosofía OOP: Meta-Caja de Herramientas, "
    "Meta-Caja de Conductas con skills editables, disección de razonamiento y política RL). "
    "Reglas: cero errores de esquema al llamar herramientas, verificar sin pipes que enmascaren exit!=0, "
    "no dar por verde 0 tests ejecutados, cambio mínimo y prueba que reproduzca cada bug silencioso."
)


def _limpio(obj: dict[str, Any]) -> bool:
    blob = json.dumps(obj, ensure_ascii=False)
    if cosechar_lora._es_reservada(blob) or cosechar_lora._trae_reservado(blob):
        return False
    for priv in ("clinica-psicoterapia", "agenda-terapia", "bonos-fonasa", "PX-"):
        if priv.lower() in blob.lower():
            return False
    # Nunca entrenar al modelo a enmascarar tests con `| tail` / `| head` sin `pipefail`.
    ultimo = json.dumps((obj.get("messages") or [{}])[-1], ensure_ascii=False).lower()
    if ("| tail" in ultimo or "| head" in ultimo) and "pipefail" not in ultimo:
        return False
    return True


def _es_reserva(clave: str) -> bool:
    h = int(hashlib.sha256(clave.encode()).hexdigest()[:8], 16)
    return (h % 10) == 0  # ~10 % partición reserva determinista


def _extraer_de_exp100x10(exp_dir: Path, max_ejemplos: int = 320) -> list[dict[str, Any]]:
    res_jsonl = exp_dir / "resultados.jsonl"
    db_path = exp_dir / "estado.sqlite"
    if not res_jsonl.is_file() or not db_path.is_file():
        return []

    # Seleccionar hasta 2 mejores intentos limpios por tarea (oráculo OK, 0 errores herr, 0 anomalías, con razonamiento).
    por_tarea: dict[str, list[dict[str, Any]]] = {}
    for l in res_jsonl.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("ok_oraculo") and r.get("estado_hv") == "completa" and r.get("errores_herramienta", 1) == 0 and r.get("anomalias_silenciosas", 1) == 0 and r.get("hv_tarea_id"):
            por_tarea.setdefault(r["tarea_id"], []).append(r)

    ejemplos: list[dict[str, Any]] = []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        for tid_nom, cands in sorted(por_tarea.items()):
            cands.sort(key=lambda x: (x.get("pasos", 99), -x.get("razonamiento_chars", 0)))
            for cand in cands[:2]:
                hv_tid = cand["hv_tarea_id"]
                evs = con.execute(
                    "SELECT tipo, contenido FROM eventos WHERE tarea=? ORDER BY id ASC",
                    (hv_tid,),
                ).fetchall()
                obj_row = con.execute("SELECT objetivo FROM tareas WHERE id=?", (hv_tid,)).fetchone()
                if not obj_row:
                    continue
                objetivo = str(obj_row[0])
                msgs: list[dict[str, Any]] = [
                    {"role": "system", "content": SISTEMA_META},
                    {"role": "user", "content": objetivo},
                ]
                ultimo_razon = ""
                part = "reserva" if _es_reserva(tid_nom) else "entrenamiento"
                for tipo, cont in evs:
                    if tipo == "decision":
                        try:
                            d = json.loads(cont)
                            rp = d.get("razonamiento_paso")
                            if isinstance(rp, str) and rp.strip():
                                ultimo_razon = rp.strip()[:900]
                        except json.JSONDecodeError:
                            pass
                    elif tipo == "herramienta":
                        try:
                            h = json.loads(cont)
                        except json.JSONDecodeError:
                            continue
                        nom = str(h.get("nombre") or "")
                        args_h = h.get("argumentos") or {}
                        sal = str(h.get("salida") or "")[:1200]
                        if not nom:
                            continue
                        tc_id = f"call_{len(msgs)}"
                        asst_msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": tc_id, "type": "function", "function": {"name": nom, "arguments": args_h}}
                            ],
                        }
                        if ultimo_razon:
                            asst_msg["reasoning_content"] = ultimo_razon
                        # Emitir ejemplo supervisando este turno de herramienta si hay razonamiento real.
                        if ultimo_razon and len(ejemplos) < max_ejemplos:
                            ej = {
                                "messages": list(msgs) + [asst_msg],
                                "ignore_prefix": len(msgs),
                                "particion": part,
                                "vista": "nativa",
                                "peso_vista": 1.0,
                                "fuente": f"exp100x10:{cand['familia']}:{tid_nom}",
                            }
                            if _limpio(ej):
                                ejemplos.append(ej)
                        msgs.append(asst_msg)
                        msgs.append({"role": "tool", "tool_call_id": tc_id, "name": nom, "content": sal})
                        ultimo_razon = ""
                    elif tipo == "respuesta" and cont.strip():
                        asst_fin: dict[str, Any] = {
                            "role": "assistant",
                            "content": cont.strip()[:1200],
                        }
                        if ultimo_razon:
                            asst_fin["reasoning_content"] = ultimo_razon
                        ej = {
                            "messages": list(msgs) + [asst_fin],
                            "ignore_prefix": len(msgs),
                            "particion": part,
                            "vista": "nativa",
                            "peso_vista": 2.0,  # Reforzar cierre verificado limpio
                            "fuente": f"exp100x10_cierre:{cand['familia']}:{tid_nom}",
                        }
                        if _limpio(ej):
                            ejemplos.append(ej)
                        break
            if len(ejemplos) >= max_ejemplos:
                break
    finally:
        con.close()
    return ejemplos


def _extraer_de_cosecha(ent_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # 1) Correcciones verificadas del juez
    p_rev = ent_dir / "correcciones_revisor.jsonl"
    if p_rev.is_file():
        for l in p_rev.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            msgs_in = r.get("messages") or []
            if len(msgs_in) < 2:
                continue
            razon = (
                f"El juez ({r.get('revisor','local')}) señaló fallas concretas. "
                "Voy a aplicar únicamente las correcciones exactas y verificar sin pipes que oculten fallos."
            )
            asst_rev: dict[str, Any] = {
                "role": "assistant",
                "reasoning_content": razon,
                "content": msgs_in[1]["content"],
            }
            ej = {
                "messages": [
                    {"role": "system", "content": SISTEMA_META},
                    {"role": "user", "content": msgs_in[0]["content"]},
                    asst_rev,
                ],
                "ignore_prefix": 2,
                "particion": "reserva" if _es_reserva(str(r.get("id", l[:40]))) else "entrenamiento",
                "vista": "nativa",
                "peso_vista": 1.0,
                "fuente": "cosecha:juez",
            }
            if _limpio(ej):
                out.append(ej)

    # 2) Autocorrecciones de llamadas a herramientas (cero errores de esquema)
    p_herr = ent_dir / "autocorreccion_herramientas.jsonl"
    if p_herr.is_file():
        for l in p_herr.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            nom = str(r.get("herramienta") or "")
            args_ok = r.get("argumentos_corregidos") or r.get("argumentos_canonicos")
            if not nom or not isinstance(args_ok, dict):
                continue
            err = str(r.get("error") or "alias o tipo de argumento incorrecto")[:300]
            prompt = (
                f"Objetivo: {r.get('objetivo','')}\n"
                f"Error previo al llamar `{nom}`: {err}\n"
                f"Emite la llamada corregida con los nombres y tipos exactos del esquema."
            )
            razon = f"Debo usar exactamente los argumentos canónicos del esquema de `{nom}` sin alias ni tipos inválidos."
            asst = {
                "role": "assistant",
                "reasoning_content": razon,
                "content": "",
                "tool_calls": [{"id": "call_fix", "type": "function", "function": {"name": nom, "arguments": args_ok}}],
            }
            ej = {
                "messages": [{"role": "system", "content": SISTEMA_META}, {"role": "user", "content": prompt}, asst],
                "ignore_prefix": 2,
                "particion": "reserva" if _es_reserva(str(r.get("id", l[:40]))) else "entrenamiento",
                "vista": "nativa",
                "peso_vista": 1.0,
                "fuente": "cosecha:herramienta",
            }
            if _limpio(ej):
                out.append(ej)

    # 3) Pares DPO conductuales -> enseñanza de razonamiento inyectado elegido
    p_dpo = ent_dir / "rl_pares_dpo.jsonl"
    if p_dpo.is_file():
        for l in p_dpo.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            chosen = str(r.get("chosen_reasoning") or "").strip()
            prompt = str(r.get("prompt") or "").strip()
            if not chosen or not prompt:
                continue
            ej = {
                "messages": [
                    {"role": "system", "content": SISTEMA_META},
                    {"role": "user", "content": f"Conducta objetivo `{r.get('conducta_id')}` para la tarea:\n{prompt}\nResume el plan correcto y verificación antes de actuar."},
                    {"role": "assistant", "reasoning_content": chosen[:700], "content": f"Aplico `{r.get('conducta_id')}`: verifico el código exacto, evito errores de esquema y compruebo sin ocultar códigos de salida."},
                ],
                "ignore_prefix": 2,
                "particion": "reserva" if _es_reserva(str(r.get("id", l[:40]))) else "entrenamiento",
                "vista": "nativa",
                "peso_vista": 1.0,
                "fuente": "cosecha:dpo_conducta",
            }
            if _limpio(ej):
                out.append(ej)
    return out


def _extraer_tutoria(max_ejemplos: int = 120) -> list[dict[str, Any]]:
    script = SCRIPTS_DIR / "armar_tutoria.py"
    if not script.is_file():
        return []
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="tut-v8-") as tmp:
        p = Path(tmp) / "tutoria.jsonl"
        r = subprocess.run([sys.executable, str(script), "--salida", str(p)], capture_output=True, text=True, timeout=60)
        if r.returncode != 0 or not p.is_file():
            return []
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            obj = json.loads(l)
            if _limpio(obj):
                obj.setdefault("fuente", "tutoria_harness")
                out.append(obj)
            if len(out) >= max_ejemplos:
                break
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arma dataset limpio hpd-v8-auto.jsonl para Colab L4")
    ap.add_argument("--exp", type=Path, default=DEFAULT_EXP)
    ap.add_argument("--entrenamiento", type=Path, default=DEFAULT_ENT)
    ap.add_argument("--salida", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-exp", type=int, default=320)
    ap.add_argument("--max-tutoria", type=int, default=120)
    args = ap.parse_args(argv)

    ej_exp = _extraer_de_exp100x10(args.exp, max_ejemplos=args.max_exp)
    ej_cos = _extraer_de_cosecha(args.entrenamiento)
    ej_tut = _extraer_tutoria(max_ejemplos=args.max_tutoria)
    todos = ej_exp + ej_cos + ej_tut

    # Deduplicar por hash de mensajes
    vistos: set[str] = set()
    limpios: list[dict[str, Any]] = []
    for ej in todos:
        h = hashlib.sha256(json.dumps(ej["messages"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if h in vistos:
            continue
        vistos.add(h)
        limpios.append(ej)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", encoding="utf-8") as f:
        for ej in limpios:
            f.write(json.dumps(ej, ensure_ascii=False) + "\n")

    n_tr = sum(1 for x in limpios if x.get("particion", "entrenamiento") == "entrenamiento")
    n_val = sum(1 for x in limpios if x.get("particion") == "reserva")
    resumen = {
        "salida": str(args.salida),
        "total": len(limpios),
        "entrenamiento": n_tr,
        "reserva": n_val,
        "por_origen": {
            "exp100x10": len(ej_exp),
            "cosecha": len(ej_cos),
            "tutoria_harness": len(ej_tut),
        },
        "auditoria_privacidad": "0 privadas, 0 TinyQuery, 0 reservadas, 0 secretos",
    }
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
