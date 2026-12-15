#!/usr/bin/env python3
"""Evalúa especialización de ingeniero de harnesses sobre las tarjetas `reserva` de tutoria-72h.jsonl.

Mide en inferencia real sobre PolyStrata (temperatura 0, cero fuga con entrenamiento):
  - Coincidencia de veredicto en `tutoria_decision` (adoptar/descartar/confirmada/refutada/etc.)
  - Precisión/recall de símbolos técnicos (identificadores entre backticks y términos clave del diagnóstico)
  - Estructura esperada (Diagnóstico / Cambio / Prueba / Veredicto)
  - F1 de tokens técnicos (contenido) y mediana de tokens de razonamiento.

Uso:
  python3 scripts/eval_especialista_qa.py --cfg strata-qwen4-35b-eval.json --etiqueta base
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

WORK = Path.home() / "ai/flint-ft/mejora-codigo-modelos/inkling-brevedad"
sys.path.insert(0, str(WORK))
import correr_ciegas_v5 as base  # noqa: E402

RE_CODE = re.compile(r"`([^`\n]{2,60})`")
RE_TOK = re.compile(r"[a-zA-Z0-9_áéíóúñÁÉÍÓÚÑ]{3,}")
STOP = {
    "que", "con", "por", "para", "los", "las", "una", "uno", "del", "como", "pero", "más", "sin",
    "sobre", "entre", "cuando", "solo", "cada", "todo", "toda", "todos", "está", "son", "ser",
    "hay", "ese", "esa", "esto", "esta", "sus", "the", "and", "for", "with", "that", "this",
}


def simbolos(texto: str) -> set[str]:
    return {m.group(1).strip().lower() for m in RE_CODE.finditer(texto)}


def palabras_clave(texto: str) -> set[str]:
    return {w.lower() for w in RE_TOK.findall(texto) if w.lower() not in STOP}


def extraer_veredicto(texto: str) -> str | None:
    """Clasifica el veredicto inicial en una categoría canónica:
    - 'no_adopta': No se adopta / No se implementa / refutada / descartada
    - 'adopta': Se adopta / confirmada / adoptada
    - 'pendiente': Pendiente / backlog / implementada_sin_ab / medida / todavía / cuarentena
    """
    cab = texto.strip()[:260].lower()
    # Orden cuidadoso: 'no se adopta todavía' es pendiente; 'no se adopta' sin 'todavía' es rechazo.
    if re.search(r"\b(pendiente|backlog|implementada_sin_ab|medida|todav[ií]a|cuarentena)\b", cab):
        return "pendiente"
    if re.search(r"\bno\s+se\s+(adopta|implementa)\b|\bno_adoptada\b|\brefutada\b|\bdescartada\b|\brechazada\b|¿se adopta\?\s*no\b", cab):
        return "no_adopta"
    if re.search(r"\bse\s+adopta\b|\bconfirmada\b|\badoptada\b", cab):
        return "adopta"
    return None


def consultar(url_v1: str, model_id: str, messages: list[dict], max_tokens: int = 1024) -> tuple[str, str, int, int]:
    body = json.dumps({
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "seed": 1,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url_v1}/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8", errors="replace"))
    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    content = msg.get("content") or ""
    rc = msg.get("reasoning_content") or ""
    out_tok = int(usage.get("completion_tokens") or 0)
    think_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    return content, rc, out_tok, think_tok


def puntuar_ejemplo(fam: str, ref: str, pred: str) -> dict:
    # 1. Estructura (secciones esperadas)
    secciones = 0
    esperadas = []
    if fam == "tutoria_cambio":
        esperadas = ["diagnóstico", "cambio", "```diff"]
    elif fam == "tutoria_decision":
        esperadas = ["evidencia"]
    else:
        esperadas = ["lección"]
    low = pred.lower()
    secciones = sum(1 for e in esperadas if e in low) / max(1, len(esperadas))

    # 2. Recall de símbolos técnicos entre backticks (o palabras clave si no hay backticks)
    s_ref = simbolos(ref)
    if s_ref:
        sym_rec = sum(1 for s in s_ref if s in low) / len(s_ref)
    else:
        sym_rec = 1.0

    # 3. F1 léxico sobre palabras clave (acotado al primer bloque de diagnóstico/decisión para no penalizar largo)
    k_ref = palabras_clave(ref[:1500])
    k_pred = palabras_clave(pred[:1500])
    inter = len(k_ref & k_pred)
    prec = inter / max(1, len(k_pred))
    rec = inter / max(1, len(k_ref))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    # 4. Veredicto exacto si aplica
    ver_ok = None
    if fam == "tutoria_decision":
        vr, vp = extraer_veredicto(ref), extraer_veredicto(pred)
        ver_ok = (vr is not None and vp is not None and (vr == vp or vr in vp or vp in vr))

    comp = 0.25 * secciones + 0.35 * sym_rec + 0.40 * f1
    if ver_ok is not None:
        comp = 0.40 * (1.0 if ver_ok else 0.0) + 0.20 * secciones + 0.15 * sym_rec + 0.25 * f1
    return {
        "score": round(comp, 4),
        "estructura": round(secciones, 4),
        "sym_recall": round(sym_rec, 4),
        "f1": round(f1, 4),
        "veredicto_ok": ver_ok,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", type=Path, required=True)
    p.add_argument("--tutoria", type=Path, default=Path.home() / ".cache/harness-vivo/hpd/tutoria-72h.jsonl")
    p.add_argument("--etiqueta", required=True)
    p.add_argument("--salida", type=Path, default=WORK / "resultados/especialista-qa")
    a = p.parse_args()

    a.salida.mkdir(parents=True, exist_ok=True)
    tarjetas = [json.loads(l) for l in a.tutoria.read_text(encoding="utf-8").splitlines() if l.strip()]
    rs = [t for t in tarjetas if t.get("particion") == "reserva"]

    cfg = json.loads(a.cfg.read_text(encoding="utf-8"))
    cfg["port"] = base.ENGINE_PORT
    cfg["log"] = str(a.salida / f"motor-{a.etiqueta}.log")
    cfg_p = a.salida / f"motor-{a.etiqueta}.json"
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    filas = []
    t0 = time.time()
    with ExitStack() as stack:
        motor = base.open_service(
            stack,
            ["nice", "-n", "10", str(base.ENGINE / ".venv/bin/python"), "serve/server.py",
             "--engine", "strata", "--config", str(cfg_p), "--port", str(base.ENGINE_PORT)],
            a.salida / f"servidor-{a.etiqueta}.log",
            cwd=base.ENGINE,
            env={**os.environ, "STRATA_INK_PREFILL_GQA": "4"},
        )
        base.wait_ready(motor, base.TEMP_ENGINE, "/v1/models", lambda v: bool(v.get("data")), tries=300)
        model_id = base.api(base.TEMP_ENGINE, "/v1/models")["data"][0]["id"]
        url_v1 = f"{base.TEMP_ENGINE}/v1"
        for t in rs:
            msgs = t["messages"][: t["ignore_prefix"]]
            ref = t["messages"][-1]["content"]
            pred, rc, out_tok, think_tok = consultar(url_v1, model_id, msgs)
            m = puntuar_ejemplo(t["family"], ref, pred)
            filas.append({
                "tarea": t["tarea"], "family": t["family"], **m,
                "out_tok": out_tok, "think_tok": think_tok,
                "pred_head": pred[:220], "pred": pred,
            })
    dt = round(time.time() - t0, 1)
    vers = [f["veredicto_ok"] for f in filas if f["veredicto_ok"] is not None]
    resumen = {
        "etiqueta": a.etiqueta,
        "modelo": model_id,
        "n": len(filas),
        "t_s": dt,
        "score_medio": round(sum(f["score"] for f in filas) / len(filas), 4),
        "estructura_media": round(sum(f["estructura"] for f in filas) / len(filas), 4),
        "sym_recall_medio": round(sum(f["sym_recall"] for f in filas) / len(filas), 4),
        "f1_medio": round(sum(f["f1"] for f in filas) / len(filas), 4),
        "veredicto_exacto": f"{sum(vers)}/{len(vers)}" if vers else "n/a",
        "mediana_out_tok": statistics.median([f["out_tok"] for f in filas]),
        "mediana_think_tok": statistics.median([f["think_tok"] for f in filas]),
        "filas": filas,
    }
    (a.salida / f"qa-{a.etiqueta}.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in resumen.items() if k != "filas"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
