#!/usr/bin/env python3
"""Entrenador LoRA de Qwen4-35B-A3B en Google Colab L4 (24 GB VRAM + ~53 GB RAM).

Usa el checkpoint pre-cuantizado de Unsloth `danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit-fp8ngram`
(expertos MoE NF4 + tabla n-gram PLE FP8 + proyecciones densas bf16) con `offload_layers="auto"`,
entrenando LoRA exclusivamente en proyecciones densas de atención (`q_proj,k_proj,v_proj,o_proj,
in_proj_qkv,out_proj`) para compatibilidad directa con `convert_lora_to_gguf.py` y `fusionar_lora_v3.py`.

Conserva las reglas verificadas de `qwen4_lora.py`:
  - Pérdida solo sobre el último turno del asistente (`ignore_prefix`).
  - Tokens estructurales de tool-call (`<tool_call>`, `<function=...>`, `<parameter=...>`) ×2.5.
  - Enmascara `</think>` vacío (`peso=0`, `label=-100`) y pondera `<think>` real con `lambda_think=0.30`.
  - Mide pérdida de reserva (partición `reserva`) antes y después del entrenamiento.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODELO_DEFECTO = "danielhanchen/Qwen4-35B-A3B-unsloth-bnb-4bit-fp8ngram"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"]
MU_ESTRUCT = 2.5
RE_ESTRUCT = re.compile(r"</?tool_call>|<function=[^>]*>|</function>|<parameter=[^>]*>|</parameter>")


def _normalizar(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                f = dict(tc.get("function") or {})
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                    except ValueError:
                        f["arguments"] = {"_texto": f["arguments"]}
                tc["function"] = f
                tcs.append(tc)
            m["tool_calls"] = tcs
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def _fin_think_vacio(resp: str) -> int:
    m = re.match(r"\s*(<think>\s*)?</think>\s*", resp)
    return m.end() if m else 0


def _fin_think(resp: str) -> int:
    i = resp.find("</think>")
    if i < 0 or "<tool_call>" in resp[:i] or "<function=" in resp[:i]:
        return 0
    return i + len("</think>")


def _lr_paso(paso: int, total: int, lr: float, warmup_frac: float = 0.1, min_lr_ratio: float = 0.1) -> float:
    warm = max(1, round(total * warmup_frac)) if warmup_frac > 0 else 0
    if warm > 0 and paso < warm:
        return lr * (paso + 1) / warm
    denom = max(1, (total - 1) - max(0, warm - 1))
    prog = min(1.0, max(0.0, (paso - max(0, warm - 1)) / denom))
    c = 0.5 * (1.0 + math.cos(math.pi * prog))
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * c)


def _cargar_ejemplos(
    tok: Any,
    ruta: Path,
    particion: str,
    max_tok: int,
    max_sup: int,
) -> tuple[list[tuple[list[int], list[int], list[float], list[bool]]], dict[str, int]]:
    out = []
    est = {"leidos": 0, "aceptados": 0, "recortados": 0, "descartados": 0}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        r = json.loads(linea)
        if r.get("particion", "entrenamiento") != particion:
            continue
        est["leidos"] += 1
        msgs = _normalizar(r["messages"])
        k = int(r.get("ignore_prefix", max(1, len(msgs) - 1)))
        tools = r.get("tools")
        try:
            t_pre = tok.apply_chat_template(msgs[:k], tools=tools, tokenize=False, add_generation_prompt=True)
            t_full = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
        except Exception:
            est["descartados"] += 1
            continue
        if not t_full.startswith(t_pre):
            est["descartados"] += 1
            continue
        pre = tok(t_pre, add_special_tokens=False)["input_ids"]
        resp = t_full[len(t_pre) :]
        enc = tok(resp, add_special_tokens=False, return_offsets_mapping=True)
        ids_resp = enc["input_ids"]
        offs = enc["offset_mapping"]
        if not ids_resp or len(ids_resp) > max_sup:
            est["descartados"] += 1
            continue
        spans = [m.span() for m in RE_ESTRUCT.finditer(resp)]
        mu = [MU_ESTRUCT if any(a < e and b > s0 for s0, e in spans) else 1.0 for a, b in offs]
        cierre_vacio = _fin_think_vacio(resp)
        mu = [0.0 if b <= cierre_vacio else w for (a, b), w in zip(offs, mu)]
        fin_r = 0 if cierre_vacio else _fin_think(resp)
        thk_r = [b <= fin_r for (a, b) in offs]
        lab_r = [-100 if b <= cierre_vacio else tid for (a, b), tid in zip(offs, ids_resp)]
        if sum(1 for x in lab_r if x != -100) == 0:
            est["descartados"] += 1
            continue

        if len(pre) + len(ids_resp) > max_tok:
            est["recortados"] += 1
            presup = max_tok - len(ids_resp)
            if presup < 64:
                est["descartados"] += 1
                continue
            # Conservar sistema+objetivo inicial (hasta 512 tok) + cola reciente del prefijo.
            head = pre[: min(512, presup // 2)]
            tail = pre[-(presup - len(head)) :] if presup > len(head) else []
            pre = head + tail

        full = pre + ids_resp
        lab = [-100] * len(pre) + lab_r
        pes = [0.0] * len(pre) + mu
        thk = [False] * len(pre) + thk_r
        rep = max(1, min(3, round(float(r.get("peso_vista", 1.0)))))
        for _ in range(rep):
            out.append((full, lab, pes, thk))
        est["aceptados"] += 1
    return out, est


def _evaluar(model: Any, ejemplos: list[Any], lambda_think: float, maximo: int = 40) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    model.eval()
    acc_loss = 0.0
    acc_w = 0.0
    thk_loss = 0.0
    thk_w = 0.0
    n = 0
    with torch.no_grad():
        for ids, lab, pes, thk in ejemplos[:maximo]:
            n_sup = len(ids) - next(j for j, x in enumerate(lab) if x != -100)
            x = torch.tensor([ids], device="cuda")
            logits = model(input_ids=x, logits_to_keep=n_sup + 1).logits[0, :-1].float()
            y = torch.tensor(lab[-n_sup:], device="cuda")
            ce = F.cross_entropy(logits, y, reduction="none", ignore_index=-100).tolist()
            for c, w, t in zip(ce, pes[-n_sup:], thk[-n_sup:]):
                if w <= 0:
                    continue
                if t:
                    thk_loss += c * w
                    thk_w += w
                else:
                    acc_loss += c * w
                    acc_w += w
            n += 1
    model.train()
    return {
        "n": n,
        "loss_acciones": round(acc_loss / acc_w, 4) if acc_w > 0 else float("nan"),
        "loss_razonamiento": round(thk_loss / thk_w, 4) if thk_w > 0 else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Entrena LoRA Qwen4-35B-A3B en Colab L4 vía Unsloth")
    ap.add_argument("--modelo", default=MODELO_DEFECTO)
    ap.add_argument("--datos", type=Path, required=True)
    ap.add_argument("--chat-template", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--pasos", type=int, default=60)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda-think", type=float, default=0.30)
    ap.add_argument("--max-tok", type=int, default=2560)
    ap.add_argument("--max-sup", type=int, default=768)
    ap.add_argument("--solo-sonda", action="store_true", help="Corre 3 pasos para verificar memoria/velocidad en L4")
    args = ap.parse_args()

    if args.solo_sonda:
        args.pasos = 3
        args.grad_accum = 2

    args.salida.mkdir(parents=True, exist_ok=True)
    t_inicio = time.time()

    # Importar unsloth ANTES de torch/transformers para activar sus parches de MoE 4-bit.
    from unsloth import FastLanguageModel  # type: ignore
    import torch
    import torch.nn.functional as F

    print(f"== Cargando {args.modelo} con Unsloth offload_layers='auto' (max_seq_length={args.max_tok})", flush=True)
    t0 = time.time()
    model, proc_o_tok = FastLanguageModel.from_pretrained(
        args.modelo,
        max_seq_length=args.max_tok,
        load_in_4bit=True,
        offload_layers="auto",
    )
    tok = getattr(proc_o_tok, "tokenizer", proc_o_tok)
    if args.chat_template.is_file():
        tok.chat_template = args.chat_template.read_text(encoding="utf-8")
    carga_s = round(time.time() - t0, 1)
    print(f"== Modelo cargado en {carga_s}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    # Descubrir qué target_modules existen realmente en el lenguaje (por si difieren entre revisiones).
    presentes = set()
    for nom, _ in model.named_modules():
        if "visual" in nom or "vision" in nom:
            continue
        ultimo = nom.rsplit(".", 1)[-1]
        if ultimo in TARGET_MODULES:
            presentes.add(ultimo)
    targets = [m for m in TARGET_MODULES if m in presentes] or ["q_proj", "k_proj", "v_proj", "o_proj"]
    print(f"== Target modules LoRA: {targets} (r={args.r}, alpha={args.alpha})", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules=targets,
        use_gradient_checkpointing="unsloth",
        random_state=7,
    )
    model.print_trainable_parameters()

    tr, est_tr = _cargar_ejemplos(tok, args.datos, "entrenamiento", args.max_tok, args.max_sup)
    val, est_val = _cargar_ejemplos(tok, args.datos, "reserva", args.max_tok, args.max_sup)
    print(f"== Dataset cargado: train={len(tr)} ({est_tr}) | reserva={len(val)} ({est_val})", flush=True)
    if not tr:
        raise RuntimeError("Dataset de entrenamiento vacío tras tokenizar")

    eval_antes = _evaluar(model, val, args.lambda_think) if val else {}
    print(f"== Reserva ANTES: {eval_antes}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb  # type: ignore

        opt = bnb.optim.PagedAdamW8bit(params, lr=args.lr, weight_decay=0.01)
        opt_nombre = "PagedAdamW8bit"
    except Exception:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        opt_nombre = "AdamW"
    print(f"== Optimizador: {opt_nombre} | pasos={args.pasos} grad_accum={args.grad_accum}", flush=True)

    model.train()
    orden = list(tr)
    random.Random(7).shuffle(orden)
    cursor = 0
    hist: list[float] = []
    t_ent = time.time()

    for paso in range(args.pasos):
        lr_i = _lr_paso(paso, args.pasos, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr_i
        opt.zero_grad(set_to_none=True)
        loss_p = 0.0
        micro_ok = 0
        for _ in range(args.grad_accum):
            if cursor >= len(orden):
                random.Random(7 + paso).shuffle(orden)
                cursor = 0
            ids, lab, pes, thk = orden[cursor]
            cursor += 1
            pes_eff = [w * (args.lambda_think if t else 1.0) for w, t in zip(pes, thk)]
            n_sup = len(ids) - next(j for j, x in enumerate(lab) if x != -100)
            try:
                x = torch.tensor([ids], device="cuda")
                logits = model(input_ids=x, logits_to_keep=n_sup + 1).logits[0, :-1].float()
                y = torch.tensor(lab[-n_sup:], device="cuda")
                w = torch.tensor(pes_eff[-n_sup:], device="cuda")
                ce = F.cross_entropy(logits, y, reduction="none", ignore_index=-100)
                loss = (ce * w).sum() / w.sum().clamp(min=1e-6)
                (loss / args.grad_accum).backward()
                loss_p += float(loss.detach())
                micro_ok += 1
                del x, logits, y, w, ce, loss
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  [aviso] OOM puntual omitido en len={len(ids)} n_sup={n_sup}", flush=True)
                continue
        if micro_ok == 0:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        loss_p /= micro_ok
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if torch.cuda.memory_allocated() > 17 * 2**30:
            torch.cuda.empty_cache()
        hist.append(loss_p)
        if (paso + 1) % 5 == 0 or paso == 0 or paso == args.pasos - 1:
            vram = torch.cuda.max_memory_allocated() / 2**30
            s_paso = (time.time() - t_ent) / (paso + 1)
            print(
                f"PASO {paso + 1}/{args.pasos} lr={lr_i:.2e} loss={loss_p:.4f} "
                f"s_paso={s_paso:.1f} vram_max={vram:.2f}GiB",
                flush=True,
            )

    eval_despues = _evaluar(model, val, args.lambda_think) if val else {}
    print(f"== Reserva DESPUES: {eval_despues}", flush=True)

    adapt_dir = args.salida / "adaptador"
    adapt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapt_dir))

    resumen = {
        "ok": True,
        "modelo": args.modelo,
        "targets": targets,
        "r": args.r,
        "alpha": args.alpha,
        "pasos": args.pasos,
        "grad_accum": args.grad_accum,
        "ejemplos_train": len(tr),
        "ejemplos_reserva": len(val),
        "carga_s": carga_s,
        "entreno_s": round(time.time() - t_ent, 1),
        "total_s": round(time.time() - t_inicio, 1),
        "vram_max_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "loss_inicio": round(sum(hist[:3]) / min(3, len(hist)), 4),
        "loss_fin": round(sum(hist[-3:]) / min(3, len(hist)), 4),
        "eval_antes": eval_antes,
        "eval_despues": eval_despues,
        "adaptador_dir": str(adapt_dir),
    }
    (args.salida / "resumen_entrenamiento.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("ENTRENAMIENTO_FIN=" + json.dumps(resumen, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
