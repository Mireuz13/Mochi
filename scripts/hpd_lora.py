#!/usr/bin/env python3
"""Pipeline completo de entrenamiento LoRA HPD (3 vistas) para Caveling 2 Mini en GPU L4 (24 GB).

Subcomandos:
  - `entrenar`: entrena un adaptador QLoRA/LoRA con pérdida ponderada por vista HPD
    (`nativa`, `con_control`, `predecir_control`), evaluación separada por vista sobre la
    partición `reserva` sin fugas y selección del mejor checkpoint por `eval_loss_nativa`.
    Soporta `--solo-validar` en CPU para auditar el dataset antes de gastar GPU.
  - `exportar-gguf`: convierte `adapter_model.safetensors` a un adaptador GGUF nativo
    `inkling2_loop` (24 capas o `--solo-nucleo` capas 6..17).
  - `fusionar-gguf`: fusiona el adaptador GGUF directamente sobre `Caveling-2-Mini-Q4_K_M.gguf`
    conservando exactamente los tipos cuantizados y el resto de los bytes.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    import torch as _torch_mod
    import torch.nn as _nn_mod
except ImportError:  # Permite importar el módulo y validar/exportar sin PyTorch instalado.
    _torch_mod = None
    _nn_mod = None

VISTAS_HPD = ("nativa", "con_control", "predecir_control")

NOMBRES_ATENCION_INKLING = {
    "q_proj.linear": "attn_q",
    "k_proj.linear": "attn_k",
    "v_proj.linear": "attn_v",
    "o_proj.linear": "attn_output",
    "o_proj.gate_proj": "attn_gate",
}

RE_CLAVE_LORA = re.compile(
    r"(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.(\d+)\.self_attn\.(.+)\.lora_([AB])\.weight"
)


def cargar_dataset_hpd(ruta: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Lee el JSONL generado por `hpd_preparar.py` y valida integridad y cero fuga por tarea."""
    filas = [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not filas:
        raise ValueError(f"Dataset HPD vacío: {ruta}")

    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    por_vista: dict[str, int] = {v: 0 for v in VISTAS_HPD}
    tareas_train: set[str] = set()
    tareas_eval: set[str] = set()

    for idx, fila in enumerate(filas):
        vista = fila.get("vista")
        if vista not in VISTAS_HPD:
            raise ValueError(f"Fila {idx}: vista inválida {vista!r}; esperadas {VISTAS_HPD}")
        peso = float(fila.get("peso_vista", 1.0))
        if not math.isfinite(peso) or peso <= 0.0:
            raise ValueError(f"Fila {idx}: peso_vista inválido {peso!r}")
        if not fila.get("messages"):
            raise ValueError(f"Fila {idx}: messages vacío")
        part = fila.get("particion", "entrenamiento")
        tarea = str(fila.get("tarea") or f"anon-{idx}")
        por_vista[vista] += 1
        if part == "reserva":
            eval_.append(fila)
            tareas_eval.add(tarea)
        else:
            train.append(fila)
            tareas_train.add(tarea)

    fuga = tareas_train & tareas_eval
    if fuga:
        raise ValueError(f"Fuga entre entrenamiento y reserva en {len(fuga)} tarea(s): {sorted(fuga)[:3]}")

    resumen = {
        "filas_total": len(filas),
        "train": len(train),
        "eval": len(eval_),
        "tareas_train": len(tareas_train),
        "tareas_eval": len(tareas_eval),
        "por_vista": por_vista,
    }
    return train, eval_, resumen


def tokenizar_ejemplo_hpd(
    fila: dict[str, Any],
    tokenizer: Any,
    max_length: int,
) -> dict[str, Any] | None:
    """Tokeniza un ejemplo HPD aplicando máscara assistant-only y `ignore_prefix`."""
    effort = str(fila.get("effort", "high"))
    tools = fila.get("tools") or None
    messages = fila["messages"]
    ignore_prefix = fila.get("ignore_prefix")

    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
        "return_dict": True,
    }
    if tools:
        kwargs["tools"] = tools

    # Intenta la plantilla nativa de Inkling/Caveling con `return_assistant_tokens_mask` y `reasoning_effort`.
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            return_assistant_tokens_mask=True,
            reasoning_effort=effort,
            **kwargs,
        )
        ids = list(encoded["input_ids"])
        mask = list(encoded["assistant_masks"])
        usa_reasoning_effort = True
    except TypeError:
        # Respaldo para tokenizadores genéricos sin `reasoning_effort` o sin `return_assistant_tokens_mask`.
        usa_reasoning_effort = False
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
        ids = list(encoded["input_ids"] if isinstance(encoded, dict) else encoded)
        if ignore_prefix is None:
            ignore_prefix = max(0, len(messages) - 1)
        mask = [1] * len(ids)

    if ignore_prefix is not None and ignore_prefix > 0:
        pref_kwargs = dict(kwargs)
        if usa_reasoning_effort:
            pref_kwargs["reasoning_effort"] = effort
        pref = tokenizer.apply_chat_template(messages[:ignore_prefix], **pref_kwargs)
        pref_ids = list(pref["input_ids"] if isinstance(pref, dict) else pref)
        if ids[:len(pref_ids)] != pref_ids:
            # Si el template agrega encabezados del turno siguiente, intenta con add_generation_prompt=True.
            pref_kwargs["add_generation_prompt"] = True
            pref = tokenizer.apply_chat_template(messages[:ignore_prefix], **pref_kwargs)
            pref_ids = list(pref["input_ids"] if isinstance(pref, dict) else pref)
            if ids[:len(pref_ids)] != pref_ids:
                raise ValueError("El prefijo excluido (ignore_prefix) no alineó con la conversación.")
        mask = [0] * len(pref_ids) + mask[len(pref_ids):]

    if not ids or len(ids) != len(mask) or len(ids) > max_length:
        return None
    if all(m == 1 for m in mask) or not any(m == 1 for m in mask):
        return None

    labels = [tok if active else -100 for tok, active in zip(ids, mask, strict=True)]
    par_id = fila.get("par_id")
    if not par_id and fila.get("tarea") is not None and fila.get("paso") is not None:
        par_id = f"{fila['tarea']}:{fila['paso']}"
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": labels,
        "sample_weight": float(fila.get("peso_vista", 1.0)),
        "vista": str(fila["vista"]),
        "par_id": str(par_id or ""),
    }


def calcular_perdida_hpd_ponderada(logits: Any, labels: Any, sample_weights: Any) -> Any:
    """Pérdida causal assistant-only ponderada por vista HPD (`peso_vista`), sin NaNs."""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    vocab = shift_logits.size(-1)
    token_loss = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.size())

    valid = shift_labels.ne(-100)
    counts = valid.sum(dim=-1)
    has_tokens = counts > 0
    per_sample_loss = token_loss.sum(dim=-1) / counts.clamp(min=1).to(token_loss.dtype)

    weights = sample_weights.to(device=per_sample_loss.device, dtype=per_sample_loss.dtype)
    eff_weights = torch.where(has_tokens, weights, torch.zeros_like(weights))
    denom = eff_weights.sum().clamp(min=1e-8)
    return (per_sample_loss * eff_weights).sum() / denom


def _colacionar_lote_hpd(features: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(f["input_ids"]) for f in features)
    input_ids, attention_mask, labels, weights = [], [], [], []
    con_meta_jepa = any("vista" in f or "par_id" in f for f in features)
    vistas: list[str] = []
    par_ids: list[str] = []
    for f in features:
        pad = max_len - len(f["input_ids"])
        input_ids.append(f["input_ids"] + [pad_id] * pad)
        attention_mask.append(f["attention_mask"] + [0] * pad)
        labels.append(f["labels"] + [-100] * pad)
        weights.append(float(f.get("sample_weight", 1.0)))
        if con_meta_jepa:
            vistas.append(str(f.get("vista", "")))
            par_ids.append(str(f.get("par_id", "")))
    lote: dict[str, Any] = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "sample_weight": torch.tensor(weights, dtype=torch.float32),
    }
    if con_meta_jepa:
        lote["vista"] = vistas
        lote["par_id"] = par_ids
    return lote


if _nn_mod is not None:
    class PredictorJEPA(_nn_mod.Module):
        """MLP ligero de 2 capas sin sesgo (`d_model -> cuello -> d_model`) para LLM-JEPA.

        Solo vive durante el entrenamiento: nunca se adjunta al modelo PEFT ni se exporta a GGUF.
        """

        def __init__(self, d_model: int, cuello: int | None = 576) -> None:
            super().__init__()
            if d_model <= 0:
                raise ValueError(f"d_model inválido para PredictorJEPA: {d_model}")
            cuello_eff = max(1, d_model // 4) if cuello is None else int(cuello)
            if cuello_eff <= 0:
                raise ValueError(f"cuello inválido para PredictorJEPA: {cuello}")
            self.d_model = int(d_model)
            self.cuello = cuello_eff
            self.entrada = _nn_mod.Linear(self.d_model, self.cuello, bias=False)
            self.activacion = _nn_mod.GELU()
            self.salida = _nn_mod.Linear(self.cuello, self.d_model, bias=False)

        def forward(self, h: Any) -> Any:
            return self.salida(self.activacion(self.entrada(h)))
else:
    class PredictorJEPA:  # pragma: no cover - solo cuando PyTorch no está instalado
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PredictorJEPA requiere PyTorch (`torch`).")


def peso_jepa_en_paso(
    paso: int,
    pasos_totales: int,
    peso_objetivo: float,
    warmup_ratio: float = 0.1,
) -> float:
    """Rampa lineal de `0.0` hasta `peso_objetivo` durante `warmup_ratio * pasos_totales`."""
    peso = float(peso_objetivo)
    if not math.isfinite(peso) or peso < 0.0:
        raise ValueError(f"peso_jepa inválido: {peso_objetivo!r}")
    if peso == 0.0:
        return 0.0
    ratio = float(warmup_ratio)
    if not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
        raise ValueError(f"jepa_warmup_ratio inválido: {warmup_ratio!r}")
    if ratio == 0.0:
        return peso
    total = max(1, int(pasos_totales))
    warmup_steps = max(1, int(round(total * ratio)))
    progreso = min(1.0, max(0.0, float(paso) / float(warmup_steps)))
    return peso * progreso


def indices_frontera_decision(labels: Any) -> tuple[Any, Any]:
    """Índice exacto del último token del prompt justo antes del primer token != -100.

    Devuelve `(indices: LongTensor[B], validos: BoolTensor[B])`.
    """
    import torch

    if labels.ndim == 1:
        labels = labels.unsqueeze(0)
    if labels.ndim != 2:
        raise ValueError(f"Se esperaba labels 2D [B, T], recibido {tuple(labels.shape)}")

    batch_size = labels.size(0)
    indices = torch.zeros(batch_size, dtype=torch.long, device=labels.device)
    validos = torch.zeros(batch_size, dtype=torch.bool, device=labels.device)
    for b in range(batch_size):
        activos = torch.nonzero(labels[b].ne(-100), as_tuple=False)
        if activos.numel() == 0:
            continue
        primero_resp = int(activos[0].item())
        if primero_resp > 0:
            indices[b] = primero_resp - 1
            validos[b] = True
    return indices, validos


def resolver_capa_jepa(model: Any, capa: str = "auto") -> tuple[Any, str]:
    """Resuelve el módulo objetivo para el forward hook JEPA sin activar `output_hidden_states`.

    Regla `"auto"`:
      - Si el modelo tiene >= 18 capas transformer de lenguaje, usa la capa física `17`
        (fin del núcleo en bucle `6..17` de Caveling 2 Mini / `inkling2_loop`).
      - Si tiene < 18 capas (modelos sintéticos/pequeños), usa la última capa del bloque transformer.
      - Si no hay `ModuleList` de bloques, busca la norma final (`norm`, `ln_f`, `final_layernorm`).
    """
    import torch.nn as nn

    espec = str(capa or "auto").strip()
    listas_bloques: list[tuple[str, nn.ModuleList]] = []
    normas_finales: list[tuple[str, nn.Module]] = []

    for nombre, mod in model.named_modules():
        low = nombre.lower()
        if "vision" in low:
            continue
        ultimo = nombre.rsplit(".", 1)[-1] if nombre else ""
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and ultimo in ("layers", "h", "blocks"):
            listas_bloques.append((nombre, mod))
        elif ultimo in ("norm", "ln_f", "final_layernorm", "norm_f"):
            normas_finales.append((nombre, mod))

    # Prefiere language_model.layers si existe, luego el primer ModuleList de lenguaje encontrado.
    bloques_nombre: str | None = None
    bloques: nn.ModuleList | None = None
    if listas_bloques:
        listas_bloques.sort(key=lambda item: (0 if "language_model" in item[0] else 1, len(item[0])))
        bloques_nombre, bloques = listas_bloques[0]

    if espec == "auto":
        if bloques is not None and bloques_nombre is not None:
            idx = 17 if len(bloques) >= 18 else len(bloques) - 1
            return bloques[idx], f"{bloques_nombre}.{idx}"
        if normas_finales:
            normas_finales.sort(key=lambda item: (0 if "language_model" in item[0] else 1, len(item[0])))
            return normas_finales[-1][1], normas_finales[-1][0]
        raise ValueError("No se encontró ninguna capa transformer ni norma final para --jepa-capa=auto.")

    # Índice numérico explícito sobre las capas del transformer (p. ej. "17" o "-1").
    try:
        idx = int(espec)
    except ValueError:
        idx = None
    if idx is not None:
        if bloques is None or bloques_nombre is None:
            raise ValueError(f"Se pidió --jepa-capa={espec!r}, pero el modelo no expone bloques transformer.")
        if idx < 0:
            idx += len(bloques)
        if not (0 <= idx < len(bloques)):
            raise ValueError(f"Índice de capa JEPA fuera de rango: {espec!r} (capas={len(bloques)})")
        return bloques[idx], f"{bloques_nombre}.{idx}"

    # Nombre exacto o sufijo de módulo (p. ej. "norm" o "model.layers.17").
    modulos = dict(model.named_modules())
    if espec in modulos:
        return modulos[espec], espec
    candidatos = [
        (n, m)
        for n, m in modulos.items()
        if "vision" not in n.lower() and (n == espec or n.endswith(f".{espec}"))
    ]
    if candidatos:
        candidatos.sort(key=lambda item: (0 if "language_model" in item[0] else 1, len(item[0])))
        return candidatos[0][1], candidatos[0][0]
    raise ValueError(f"No se encontró el módulo indicado por --jepa-capa={espec!r}.")


def inferir_d_model(model: Any, modulo_objetivo: Any = None) -> int:
    """Infiere `d_model` (hidden_size) desde `config`, embeddings o el módulo objetivo."""
    candidatos_cfg: list[Any] = []
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if getattr(cfg, "text_config", None) is not None:
            candidatos_cfg.append(cfg.text_config)
        candidatos_cfg.append(cfg)
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            bcfg = getattr(base, "config", None)
            if bcfg is not None:
                if getattr(bcfg, "text_config", None) is not None:
                    candidatos_cfg.append(bcfg.text_config)
                candidatos_cfg.append(bcfg)
        except Exception:
            pass
    for c in candidatos_cfg:
        for attr in ("hidden_size", "n_embd", "d_model"):
            val = getattr(c, attr, None)
            if isinstance(val, int) and val > 0:
                return val

    if hasattr(model, "get_input_embeddings"):
        try:
            emb = model.get_input_embeddings()
            if emb is not None and hasattr(emb, "embedding_dim"):
                return int(emb.embedding_dim)
            if emb is not None and hasattr(emb, "weight") and emb.weight.ndim == 2:
                return int(emb.weight.shape[1])
        except Exception:
            pass

    for mod in (modulo_objetivo, model):
        if mod is None:
            continue
        for p in mod.parameters():
            if p.ndim == 1 and p.shape[0] > 0:
                return int(p.shape[0])
            if p.ndim == 2 and p.shape[0] > 0:
                return int(p.shape[0])
    raise ValueError("No se pudo inferir d_model para construir PredictorJEPA.")


class CapturadorOcultoJEPA:
    """Forward hook ligero en una sola capa para extraer `h[b, idx_frontera[b], :]` sin `output_hidden_states`."""

    def __init__(self, modulo: Any) -> None:
        self.modulo = modulo
        self._activo = False
        self._indices: Any = None
        self.capturado: Any = None
        self.visitas = 0
        self._handle = modulo.register_forward_hook(self._hook)

    def _hook(self, _module: Any, _inputs: Any, output: Any) -> None:
        if not self._activo or self._indices is None:
            return
        import torch

        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if not hasattr(hidden, "ndim"):
            return
        if hidden.ndim == 2 and self._indices.numel() == 1:
            hidden = hidden.unsqueeze(0)
        if hidden.ndim != 3:
            return
        batch_size, seq_len, _ = hidden.shape
        if self._indices.numel() != batch_size or seq_len <= 0:
            return
        idx = self._indices.to(device=hidden.device).clamp(min=0, max=seq_len - 1)
        batch_idx = torch.arange(batch_size, device=hidden.device)
        # Sobrescribe en cada visita (capas en bucle 6..17 x3) y retiene solo [B, d_model].
        self.capturado = hidden[batch_idx, idx, :]
        self.visitas += 1

    @contextlib.contextmanager
    def capturar(self, indices: Any):
        self.capturado = None
        self.visitas = 0
        self._indices = indices
        self._activo = True
        try:
            yield self
        finally:
            # Desactiva antes de backward() para que gradient checkpointing no sobrescriba nada.
            self._activo = False
            self._indices = None

    def extraer(self) -> Any:
        h = self.capturado
        self.capturado = None
        return h

    def cerrar(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._activo = False
        self._indices = None
        self.capturado = None


def perdida_llm_jepa(h_nativa: Any, h_control: Any, predictor: Any) -> Any:
    """Pérdida coseno LLM-JEPA en float32 con stop-gradient estricto sobre `h_control`."""
    import torch
    import torch.nn.functional as F

    if h_nativa.ndim == 1:
        h_nativa = h_nativa.unsqueeze(0)
    if h_control.ndim == 1:
        h_control = h_control.unsqueeze(0)
    if h_nativa.shape != h_control.shape:
        raise ValueError(
            f"Formas incompatibles en perdida_llm_jepa: {tuple(h_nativa.shape)} vs {tuple(h_control.shape)}"
        )
    if h_nativa.size(0) == 0:
        return h_nativa.new_zeros((), dtype=torch.float32)

    primer_param = next(predictor.parameters())
    pred_in = h_nativa.to(device=primer_param.device, dtype=primer_param.dtype)
    pred = predictor(pred_in).float()
    objetivo = h_control.detach().to(device=primer_param.device, dtype=torch.float32)

    pred_norm = F.normalize(pred, p=2, dim=-1, eps=1e-8)
    obj_norm = F.normalize(objetivo, p=2, dim=-1, eps=1e-8)
    cos = (pred_norm * obj_norm).sum(dim=-1)
    return (1.0 - cos).mean()


def emparejar_ocultos_jepa(
    h_dec: Any,
    validos: Any,
    vistas: list[str],
    par_ids: list[str],
    cache_control: dict[str, Any] | None = None,
) -> tuple[Any | None, Any | None]:
    """Empareja `(nativa, con_control)` por `par_id` en el lote actual o dentro del mismo paso."""
    import torch

    if h_dec is None or not vistas or not par_ids:
        return None, None

    ctrl_en_lote: dict[str, Any] = {}
    batch_size = min(h_dec.size(0), len(vistas), len(par_ids), validos.size(0))
    for i in range(batch_size):
        if not bool(validos[i].item()):
            continue
        pid = par_ids[i]
        if not pid:
            continue
        if vistas[i] == "con_control":
            h_ctrl = h_dec[i].detach()
            ctrl_en_lote[pid] = h_ctrl
            if cache_control is not None:
                cache_control[pid] = h_ctrl.cpu()

    h_nat_list: list[Any] = []
    h_ctrl_list: list[Any] = []
    for i in range(batch_size):
        if not bool(validos[i].item()):
            continue
        pid = par_ids[i]
        if not pid or vistas[i] != "nativa":
            continue
        if pid in ctrl_en_lote:
            h_nat_list.append(h_dec[i])
            h_ctrl_list.append(ctrl_en_lote[pid])
            if cache_control is not None:
                cache_control.pop(pid, None)
        elif cache_control is not None and pid in cache_control:
            h_nat_list.append(h_dec[i])
            h_ctrl_list.append(cache_control.pop(pid).to(device=h_dec.device, dtype=h_dec.dtype))

    if not h_nat_list:
        return None, None
    return torch.stack(h_nat_list, dim=0), torch.stack(h_ctrl_list, dim=0)


def ordenar_indices_pares_jepa(
    items_meta: list[tuple[str, str]],
    *,
    bloque: int = 4,
    seed: int = 3407,
    epoch: int = 0,
) -> list[int]:
    """Ordena índices colocando cada pareja `(con_control, nativa)` contigua dentro del mismo bloque de paso."""
    bloque = max(2, int(bloque))
    por_par: dict[str, dict[str, list[int]]] = {}
    sueltos: list[int] = []

    for idx, (vista, par_id) in enumerate(items_meta):
        if par_id and vista in ("nativa", "con_control"):
            por_par.setdefault(par_id, {"con_control": [], "nativa": []})[vista].append(idx)
        else:
            sueltos.append(idx)

    pares: list[tuple[int, int]] = []
    for pid in sorted(por_par):
        ctrls = por_par[pid]["con_control"]
        nats = por_par[pid]["nativa"]
        n_match = min(len(ctrls), len(nats))
        for k in range(n_match):
            pares.append((ctrls[k], nats[k]))
        sueltos.extend(ctrls[n_match:])
        sueltos.extend(nats[n_match:])

    rng = random.Random(int(seed) + int(epoch))
    rng.shuffle(pares)
    rng.shuffle(sueltos)

    orden: list[int] = []
    p_i = 0
    s_i = 0
    while p_i < len(pares) or s_i < len(sueltos):
        rem = bloque
        while rem > 0 and (p_i < len(pares) or s_i < len(sueltos)):
            puede_par = rem >= 2 and p_i < len(pares)
            s_disp = len(sueltos) - s_i
            # Evita dejar 1 hueco huérfano en medio del bloque si quedan parejas por empaquetar.
            puede_suelto = s_disp > 0 and (
                not puede_par or ((rem - 1) % 2 == 0) or (s_disp >= 2)
            )
            if puede_par and puede_suelto:
                p_slots = (len(pares) - p_i) * 2
                if rng.randrange(p_slots + s_disp) < p_slots:
                    c_idx, n_idx = pares[p_i]
                    p_i += 1
                    orden.extend((c_idx, n_idx))
                    rem -= 2
                else:
                    orden.append(sueltos[s_i])
                    s_i += 1
                    rem -= 1
            elif puede_par:
                c_idx, n_idx = pares[p_i]
                p_i += 1
                orden.extend((c_idx, n_idx))
                rem -= 2
            elif s_disp > 0:
                orden.append(sueltos[s_i])
                s_i += 1
                rem -= 1
            else:
                # Solo quedan parejas y `rem == 1` (p. ej. bloque impar sin sueltos).
                c_idx, n_idx = pares[p_i]
                p_i += 1
                orden.extend((c_idx, n_idx))
                break
    return orden


def _construir_sampler_pares_jepa(items_meta: list[tuple[str, str]], *, bloque: int, seed: int) -> Any:
    from torch.utils.data import Sampler

    class SamplerParesJEPA(Sampler[int]):
        def __init__(self) -> None:
            self._meta = list(items_meta)
            self._bloque = max(2, int(bloque))
            self._seed = int(seed)
            self._epoch = 0

        def __iter__(self):
            orden = ordenar_indices_pares_jepa(
                self._meta,
                bloque=self._bloque,
                seed=self._seed,
                epoch=self._epoch,
            )
            self._epoch += 1
            return iter(orden)

        def __len__(self) -> int:
            return len(self._meta)

    return SamplerParesJEPA()


def paso_perdida_hpd_jepa(
    model: Any,
    inputs: dict[str, Any],
    *,
    capturador: CapturadorOcultoJEPA | None = None,
    predictor: Any = None,
    lambda_jepa: float = 0.0,
    cache_control: dict[str, Any] | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Ejecuta un paso forward + pérdida CE ponderada + término opcional LLM-JEPA.

    Devuelve `(loss_total, outputs, info)` donde `info` contiene `ce_loss`, `jepa_loss` y `pares`.
    Si el lote no tiene parejas `(nativa, con_control)` válidas, calcula solo la CE normal sin fallar.
    """
    import torch

    lote = dict(inputs)
    weights = lote.pop("sample_weight")
    labels = lote.pop("labels")
    vistas = lote.pop("vista", None)
    par_ids = lote.pop("par_id", None)

    activo_jepa = (
        capturador is not None
        and predictor is not None
        and model.training
        and torch.is_grad_enabled()
        and vistas is not None
        and par_ids is not None
    )
    if not activo_jepa:
        outputs = model(**lote)
        ce_loss = calcular_perdida_hpd_ponderada(outputs.logits, labels, weights)
        return ce_loss, outputs, {
            "ce_loss": float(ce_loss.detach().item()),
            "jepa_loss": None,
            "pares": 0,
        }

    indices, validos = indices_frontera_decision(labels)
    with capturador.capturar(indices):
        outputs = model(**lote)
    h_dec = capturador.extraer()

    ce_loss = calcular_perdida_hpd_ponderada(outputs.logits, labels, weights)
    h_nat, h_ctrl = emparejar_ocultos_jepa(
        h_dec,
        validos,
        vistas,
        par_ids,
        cache_control=cache_control,
    )
    if h_nat is None or h_ctrl is None:
        return ce_loss, outputs, {
            "ce_loss": float(ce_loss.detach().item()),
            "jepa_loss": None,
            "pares": 0,
        }

    jepa_loss = perdida_llm_jepa(h_nat, h_ctrl, predictor)
    total = ce_loss + (float(lambda_jepa) * jepa_loss).to(device=ce_loss.device, dtype=ce_loss.dtype)
    return total, outputs, {
        "ce_loss": float(ce_loss.detach().item()),
        "jepa_loss": float(jepa_loss.detach().item()),
        "pares": int(h_nat.size(0)),
    }


def crear_trainer_hpd(
    *,
    model: Any,
    t_args: Any,
    train_dataset: Any,
    eval_dataset: Any,
    pad_id: int,
    callbacks: list[Any] | None = None,
    usar_jepa: bool = False,
    peso_jepa: float = 0.2,
    jepa_warmup_ratio: float = 0.1,
    jepa_cuello: int = 576,
    jepa_capa: str = "auto",
    train_items_meta: list[tuple[str, str]] | None = None,
    bloque_jepa: int = 4,
) -> tuple[Any, dict[str, Any] | None]:
    """Construye `HpdWeightedTrainer` (idéntico al original si `usar_jepa=False`, o con hook + `PredictorJEPA`)."""
    import torch
    from transformers import Trainer

    capturador: CapturadorOcultoJEPA | None = None
    predictor: PredictorJEPA | None = None
    jepa_info: dict[str, Any] | None = None

    if usar_jepa:
        modulo_obj, capa_nombre = resolver_capa_jepa(model, jepa_capa)
        d_model = inferir_d_model(model, modulo_obj)
        try:
            capa_device = next(modulo_obj.parameters()).device
        except StopIteration:
            capa_device = next(model.parameters()).device
        predictor = PredictorJEPA(d_model=d_model, cuello=jepa_cuello).to(device=capa_device, dtype=torch.float32)
        capturador = CapturadorOcultoJEPA(modulo_obj)
        jepa_info = {
            "capa": capa_nombre,
            "d_model": d_model,
            "cuello": predictor.cuello,
            "peso_jepa": float(peso_jepa),
            "jepa_warmup_ratio": float(jepa_warmup_ratio),
            "predictor_params": sum(p.numel() for p in predictor.parameters()),
        }

    class HpdWeightedTrainer(Trainer):
        def __init__(self, *args_t: Any, **kwargs_t: Any) -> None:
            super().__init__(*args_t, **kwargs_t)
            self.usar_jepa = bool(usar_jepa)
            self.peso_jepa = float(peso_jepa)
            self.jepa_warmup_ratio = float(jepa_warmup_ratio)
            self.capturador_jepa = capturador
            self.predictor_jepa = predictor
            self._train_items_meta = list(train_items_meta) if train_items_meta else []
            self._bloque_jepa = max(2, int(bloque_jepa))
            self._cache_control_jepa: dict[str, Any] = {}
            self._paso_cache_jepa = -1
            self._jepa_losses_paso: list[float] = []
            self._ultimo_lambda_jepa = 0.0
            self.jepa_pares_totales = 0
            self.jepa_loss_ultima: float | None = None

        def _get_train_sampler(self, train_dataset: Any = None) -> Any:
            if self.usar_jepa and self._train_items_meta:
                return _construir_sampler_pares_jepa(
                    self._train_items_meta,
                    bloque=self._bloque_jepa,
                    seed=self.args.seed,
                )
            return super()._get_train_sampler(train_dataset)

        def create_optimizer(self, model: Any = None) -> Any:
            opt = super().create_optimizer(model)
            if self.usar_jepa and self.predictor_jepa is not None:
                incluidos = {id(p) for g in opt.param_groups for p in g["params"]}
                params_jepa = [
                    p for p in self.predictor_jepa.parameters()
                    if p.requires_grad and id(p) not in incluidos
                ]
                if params_jepa:
                    opt.add_param_group({"params": params_jepa, "weight_decay": self.args.weight_decay})
            return opt

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            paso_actual = int(getattr(self.state, "global_step", 0))
            lam = 0.0
            if self.usar_jepa and model.training and torch.is_grad_enabled():
                if paso_actual != self._paso_cache_jepa:
                    self._cache_control_jepa.clear()
                    if self.predictor_jepa is not None:
                        self.predictor_jepa.zero_grad(set_to_none=True)
                    self._paso_cache_jepa = paso_actual
                pasos_totales = max(1, int(self.args.max_steps or getattr(self.state, "max_steps", 1) or 1))
                lam = peso_jepa_en_paso(paso_actual, pasos_totales, self.peso_jepa, self.jepa_warmup_ratio)

            loss, outputs, info = paso_perdida_hpd_jepa(
                model,
                inputs,
                capturador=self.capturador_jepa if self.usar_jepa else None,
                predictor=self.predictor_jepa if self.usar_jepa else None,
                lambda_jepa=lam,
                cache_control=self._cache_control_jepa if self.usar_jepa else None,
            )
            if info["jepa_loss"] is not None:
                self._ultimo_lambda_jepa = lam
                self._jepa_losses_paso.append(info["jepa_loss"])
                self.jepa_loss_ultima = info["jepa_loss"]
                self.jepa_pares_totales += info["pares"]
            return (loss, outputs) if return_outputs else loss

        def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
            if self.usar_jepa and "loss" in logs:
                if self._jepa_losses_paso:
                    jepa_prom = sum(self._jepa_losses_paso) / len(self._jepa_losses_paso)
                    logs["jepa_loss"] = round(jepa_prom, 6)
                    logs["jepa_weight"] = round(self._ultimo_lambda_jepa, 6)
                    self._jepa_losses_paso.clear()
                elif "jepa_loss" not in logs:
                    logs["jepa_loss"] = 0.0
                    logs["jepa_weight"] = round(self._ultimo_lambda_jepa, 6)
            super().log(logs, start_time)

        def cerrar_jepa(self) -> None:
            if self.capturador_jepa is not None:
                self.capturador_jepa.cerrar()
            self._cache_control_jepa.clear()

    trainer = HpdWeightedTrainer(
        model=model,
        args=t_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=lambda feats: _colacionar_lote_hpd(feats, pad_id),
        callbacks=callbacks or [],
    )
    return trainer, jepa_info


def mapear_tensores_lora_a_gguf(
    matrices: dict[str, Any],
    *,
    solo_nucleo: bool = False,
) -> dict[str, Any]:
    """Mapea tensores PEFT safetensors de Caveling/Inkling 2 Mini a nombres GGUF `inkling2_loop`."""
    mapped: dict[str, Any] = {}
    for name, tensor in matrices.items():
        match = RE_CLAVE_LORA.fullmatch(name)
        if match is None or match[2] not in NOMBRES_ATENCION_INKLING:
            raise ValueError(f"Proyección LoRA inesperada para inkling2_loop: {name}")
        native_name = f"blk.{match[1]}.{NOMBRES_ATENCION_INKLING[match[2]]}.weight.lora_{match[3].lower()}"
        if native_name in mapped:
            raise ValueError(f"Proyección LoRA duplicada: {native_name}")
        mapped[native_name] = tensor

    layers = range(6, 18) if solo_nucleo else range(24)
    expected = {
        f"blk.{layer}.{proj}.weight.lora_{mat}"
        for layer in layers
        for proj in NOMBRES_ATENCION_INKLING.values()
        for mat in "ab"
    }
    if mapped.keys() != expected:
        faltan = sorted(expected - mapped.keys())[:5]
        sobran = sorted(mapped.keys() - expected)[:5]
        raise ValueError(
            f"Conjunto de matrices LoRA incompleto ({len(mapped)}/{len(expected)}): "
            f"faltan={faltan}, sobran={sobran}"
        )
    return mapped


def exportar_adaptador_gguf(adapter_dir: Path, salida_gguf: Path, *, solo_nucleo: bool = False) -> dict[str, Any]:
    from gguf import GGUFType, GGUFWriter, Keys
    from safetensors.numpy import load_file

    if salida_gguf.exists():
        raise FileExistsError(f"El GGUF de salida ya existe: {salida_gguf}")
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA" or config.get("use_rslora") or config.get("rank_pattern"):
        raise ValueError("Se esperaba un adaptador LoRA estándar con un único rango y alpha.")
    matrices = load_file(adapter_dir / "adapter_model.safetensors")
    mapped = mapear_tensores_lora_a_gguf(matrices, solo_nucleo=solo_nucleo)

    salida_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(salida_gguf, "inkling2_loop")
    writer.add_type(GGUFType.ADAPTER)
    writer.add_string(Keys.Adapter.TYPE, "lora")
    writer.add_float32(Keys.Adapter.LORA_ALPHA, float(config["lora_alpha"]))
    for name, data in sorted(mapped.items()):
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {
        "adaptador_gguf": str(salida_gguf),
        "arquitectura": "inkling2_loop",
        "matrices": len(mapped),
        "lora_alpha": float(config["lora_alpha"]),
        "solo_nucleo": solo_nucleo,
    }


def fusionar_adaptador_gguf(
    base_gguf: Path,
    adapter_gguf: Path,
    destino_gguf: Path,
    *,
    solo_nucleo: bool = False,
) -> dict[str, Any]:
    """Fusiona un adaptador LoRA GGUF sobre Caveling-2-Mini GGUF preservando tipos cuantizados."""
    import numpy as np
    from gguf import GGUFReader, dequantize, quantize

    if destino_gguf.exists():
        raise FileExistsError(f"El GGUF destino ya existe: {destino_gguf}")

    base = GGUFReader(base_gguf)
    adapter = GGUFReader(adapter_gguf)
    if base.fields["general.architecture"].contents() != adapter.fields["general.architecture"].contents():
        raise ValueError("La arquitectura del GGUF base y del adaptador no coincide.")
    alpha = float(adapter.fields["adapter.lora.alpha"].contents())
    weights = {t.name: t for t in base.tensors}
    by_name = {t.name: t for t in adapter.tensors}
    a_names = {n.removesuffix(".lora_a") for n in by_name if n.endswith(".lora_a")}
    b_names = {n.removesuffix(".lora_b") for n in by_name if n.endswith(".lora_b")}
    if not a_names or a_names != b_names or len(by_name) != 2 * len(a_names):
        raise ValueError("El adaptador debe contener pares completos lora_a / lora_b.")
    if not a_names.issubset(weights) or any(".attn_" not in n for n in a_names):
        raise ValueError("Solo se fusionan proyecciones de atención presentes en el GGUF base.")
    layers = set(range(6, 18)) if solo_nucleo else None
    names = sorted(n for n in a_names if layers is None or int(n.split(".")[1]) in layers)
    if not names:
        raise ValueError("Ningún tensor del adaptador coincide con las capas seleccionadas.")

    destino_gguf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hpd-merge-", dir=destino_gguf.parent) as tmpdir:
        tmp_out = Path(tmpdir) / "model.gguf"
        subprocess.run(["cp", "--reflink=auto", "--", str(base_gguf), str(tmp_out)], check=True)
        updated = 0
        with tmp_out.open("r+b") as handle:
            for name in names:
                tensor = weights[name]
                a = dequantize(by_name[name + ".lora_a"].data, by_name[name + ".lora_a"].tensor_type)
                b = dequantize(by_name[name + ".lora_b"].data, by_name[name + ".lora_b"].tensor_type)
                original = dequantize(tensor.data, tensor.tensor_type).astype(np.float32, copy=False)
                if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                    raise ValueError(f"Dimensiones LoRA inválidas en {name}")
                delta = b.astype(np.float32) @ a.astype(np.float32)
                if delta.shape != original.shape or not np.isfinite(delta).all():
                    raise ValueError(f"Delta no finito o incompatible en {name}")
                merged = quantize(original + delta * (alpha / a.shape[0]), tensor.tensor_type)
                if merged.shape != tensor.data.shape or merged.nbytes != tensor.n_bytes:
                    raise ValueError(f"Desajuste de tamaño cuantizado en {name}")
                if np.array_equal(merged, tensor.data):
                    continue
                handle.seek(tensor.data_offset)
                handle.write(merged.tobytes(order="C"))
                updated += 1
            handle.flush()
            os.fsync(handle.fileno())
        if not updated:
            raise ValueError("El adaptador no modificó ningún peso tras recuantizar.")
        os.link(tmp_out, destino_gguf)
    return {
        "destino": str(destino_gguf),
        "tensors_con_lora": len(names),
        "tensors_modificados": updated,
        "alpha": alpha,
        "solo_nucleo": solo_nucleo,
    }


def _entrenar(args: argparse.Namespace) -> None:
    train_raw, eval_raw, resumen = cargar_dataset_hpd(args.datos)
    print("DATASET_HPD", json.dumps(resumen, ensure_ascii=False), flush=True)
    if args.solo_validar:
        print("VALIDACION_HPD_OK", flush=True)
        return

    if not args.modelo_base:
        raise ValueError("Define --modelo-base (carpeta local o repo HF de Caveling 2 Mini).")

    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments

    if not args.permitir_cpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA no está disponible. Usa una GPU L4 (24 GB) o --permitir-cpu solo para pruebas sintéticas.")
        gib = 1024 ** 3
        vram = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / gib
        if vram < 22.0:
            raise RuntimeError(f"VRAM detectada: {vram:.1f} GiB. El entrenamiento QLoRA de Caveling 2 Mini requiere >= 24 GB (L4).")

    layer_scope = {"layers_to_transform": list(range(6, 18)), "layers_pattern": "layers"} if args.solo_nucleo else {}

    if args.backend == "unsloth":
        from unsloth import FastModel

        load_kwargs: dict[str, Any] = {
            "model_name": args.modelo_base,
            "max_seq_length": args.max_length,
            "load_in_4bit": not args.sin_4bit,
            "full_finetuning": False,
        }
        if args.revision:
            load_kwargs["revision"] = args.revision
        model, processor = FastModel.from_pretrained(**load_kwargs)
        model = FastModel.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=False,
            r=args.rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
            **layer_scope,
        )
        tokenizer = getattr(processor, "tokenizer", processor)
    else:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(args.modelo_base, trust_remote_code=args.trust_remote_code)
        processor = tokenizer
        model_kwargs: dict[str, Any] = {"trust_remote_code": args.trust_remote_code}
        if args.revision:
            model_kwargs["revision"] = args.revision
        if not args.sin_4bit and torch.cuda.is_available():
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
            model_kwargs["device_map"] = "auto"
        elif torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(args.modelo_base, **model_kwargs)
        if not args.sin_4bit and torch.cuda.is_available():
            model = prepare_model_for_kbit_training(model)

        nombres_modulos = [n for n, _ in model.named_modules()]
        if any("self_attn.q_proj.linear" in n for n in nombres_modulos):
            targets = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj"]
        else:
            targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        lora_cfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
            **layer_scope,
        )
        model = get_peft_model(model, lora_cfg)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    def construir_ds(filas: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        validos, descartados = [], 0
        for f in filas:
            enc = tokenizar_ejemplo_hpd(f, tokenizer, max_length=args.max_length)
            if enc is None:
                descartados += 1
            else:
                validos.append(enc)
        return validos, descartados

    train_items, desc_train = construir_ds(train_raw)
    eval_items, desc_eval = construir_ds(eval_raw)
    if not train_items:
        raise ValueError(f"Ningún ejemplo de entrenamiento entró en --max-length={args.max_length} (descartados={desc_train}).")

    if args.usar_jepa:
        if not math.isfinite(args.peso_jepa) or args.peso_jepa < 0.0:
            raise ValueError(f"--peso-jepa inválido: {args.peso_jepa!r}")
        if not math.isfinite(args.jepa_warmup_ratio) or not (0.0 <= args.jepa_warmup_ratio <= 1.0):
            raise ValueError(f"--jepa-warmup-ratio debe estar en [0.0, 1.0]: {args.jepa_warmup_ratio!r}")
        if args.jepa_cuello <= 0:
            raise ValueError(f"--jepa-cuello debe ser positivo: {args.jepa_cuello!r}")

    def a_dataset(items: list[dict[str, Any]], *, conservar_meta_jepa: bool = False) -> Dataset:
        ocultos = () if conservar_meta_jepa else ("vista", "par_id")
        return Dataset.from_list([
            {k: v for k, v in it.items() if k not in ocultos}
            for it in items
        ])

    train_ds = a_dataset(train_items, conservar_meta_jepa=args.usar_jepa)
    eval_ds = a_dataset(eval_items) if eval_items else None
    eval_por_vista: dict[str, Dataset] = {}
    for v in VISTAS_HPD:
        sub = [it for it in eval_items if it["vista"] == v]
        if sub:
            eval_por_vista[v] = a_dataset(sub)

    print(
        json.dumps(
            {
                "train_validos": len(train_items),
                "train_descartados": desc_train,
                "eval_validos": len(eval_items),
                "eval_descartados": desc_eval,
                "eval_vistas": {k: len(v) for k, v in eval_por_vista.items()},
                **({"usar_jepa": True, "peso_jepa": args.peso_jepa} if args.usar_jepa else {}),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    best = {"metrica": math.inf, "step": 0}
    historial_eval: list[dict[str, Any]] = []

    class MejorCheckpointHpd(TrainerCallback):
        def on_evaluate(self, training_args, state, control, metrics=None, **kwargs):
            if not metrics:
                return
            clave = "eval_nativa_loss" if "eval_nativa_loss" in metrics else "eval_loss"
            if clave not in metrics:
                return
            val = float(metrics[clave])
            registro = {"step": state.global_step, "clave": clave, "valor": round(val, 4)}
            for k, v in metrics.items():
                if k.endswith("_loss"):
                    registro[k] = round(float(v), 4)
            historial_eval.append(registro)
            if val < best["metrica"]:
                best["metrica"] = val
                best["step"] = state.global_step
                args.salida.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(args.salida)
                processor.save_pretrained(args.salida)
                (args.salida / "best_hpd.json").write_text(json.dumps(registro, indent=2) + "\n", encoding="utf-8")
                shutil.make_archive(str(args.salida), "gztar", root_dir=args.salida)
                print(f"MEJOR_HPD_GUARDADO paso={state.global_step} {clave}={val:.4f}", flush=True)

    warmup = max(3, int(args.steps * 0.08))
    optim = "adamw_8bit" if (torch.cuda.is_available() and not args.permitir_cpu) else "adamw_torch"
    eval_target: Any = eval_por_vista if eval_por_vista else eval_ds
    train_bs = 2 if (args.usar_jepa and args.grad_accum == 1) else 1
    bloque_jepa = max(2, train_bs * args.grad_accum)

    t_args = TrainingArguments(
        output_dir=str(args.salida / "_trainer"),
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=min(warmup, max(1, args.steps - 1)),
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type=args.scheduler,
        seed=args.seed,
        optim=optim,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and not args.permitir_cpu),
        eval_strategy="steps" if eval_target is not None else "no",
        eval_steps=args.eval_steps,
    )

    train_meta = [(str(it["vista"]), str(it.get("par_id", ""))) for it in train_items] if args.usar_jepa else None
    trainer, jepa_info = crear_trainer_hpd(
        model=model,
        t_args=t_args,
        train_dataset=train_ds,
        eval_dataset=eval_target,
        pad_id=pad_id,
        callbacks=[MejorCheckpointHpd()],
        usar_jepa=args.usar_jepa,
        peso_jepa=args.peso_jepa,
        jepa_warmup_ratio=args.jepa_warmup_ratio,
        jepa_cuello=args.jepa_cuello,
        jepa_capa=args.jepa_capa,
        train_items_meta=train_meta,
        bloque_jepa=bloque_jepa,
    )
    if jepa_info is not None:
        print("LLM_JEPA_CONFIG", json.dumps(jepa_info, ensure_ascii=False), flush=True)

    try:
        # Verifica la máscara assistant-only antes de iniciar el paso 1.
        primer_lote = next(iter(trainer.get_train_dataloader()))
        lbl = primer_lote["labels"]
        if not ((lbl == -100).any().item() and (lbl != -100).any().item()):
            raise RuntimeError("El collator no preservó la máscara assistant-only (-100).")

        resultado = trainer.train()
        if eval_target is not None:
            trainer.evaluate()
    finally:
        trainer.cerrar_jepa()

    if not (args.salida / "adapter_config.json").is_file():
        args.salida.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.salida)
        processor.save_pretrained(args.salida)

    resumen_final: dict[str, Any] = {
        "modelo_base": args.modelo_base,
        "backend": args.backend,
        "solo_nucleo": args.solo_nucleo,
        "best_step": best["step"],
        "best_eval_nativa_loss": None if math.isinf(best["metrica"]) else round(best["metrica"], 4),
        "eval_history": historial_eval,
        "train_metrics": resultado.metrics,
        "dataset": resumen,
        "huella_datos": hashlib.sha256(args.datos.read_bytes()).hexdigest()[:16],
    }
    if jepa_info is not None:
        resumen_final["jepa"] = {
            **jepa_info,
            "pares_totales": trainer.jepa_pares_totales,
            "jepa_loss_ultima": None if trainer.jepa_loss_ultima is None else round(trainer.jepa_loss_ultima, 6),
        }
    (args.salida / "hpd_metrics.json").write_text(json.dumps(resumen_final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.rmtree(args.salida / "_trainer", ignore_errors=True)
    shutil.make_archive(str(args.salida), "gztar", root_dir=args.salida)
    print("ENTRENAMIENTO_HPD_OK", json.dumps({"salida": str(args.salida), "best_step": best["step"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline LoRA HPD (3 vistas) para Caveling 2 Mini.")
    sub = parser.add_subparsers(dest="comando", required=True)

    p_tr = sub.add_parser("entrenar", help="Entrena el adaptador LoRA HPD de 3 vistas (listo para L4 24 GB).")
    p_tr.add_argument("--datos", type=Path, required=True, help="JSONL generado por hpd_preparar.py")
    p_tr.add_argument("--salida", type=Path, required=True, help="Directorio donde guardar el adaptador PEFT")
    p_tr.add_argument("--modelo-base", default=None, help="Repo HF o carpeta local de Caveling 2 Mini")
    p_tr.add_argument("--revision", default=None)
    p_tr.add_argument("--backend", choices=("unsloth", "peft"), default="unsloth")
    p_tr.add_argument("--steps", type=int, default=64)
    p_tr.add_argument("--lr", type=float, default=5e-5)
    p_tr.add_argument("--rank", type=int, default=8)
    p_tr.add_argument("--lora-alpha", type=int, default=8)
    p_tr.add_argument("--dropout", type=float, default=0.0)
    p_tr.add_argument("--max-length", type=int, default=2048)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--scheduler", default="cosine")
    p_tr.add_argument("--eval-steps", type=int, default=16)
    p_tr.add_argument("--seed", type=int, default=3407)
    p_tr.add_argument("--solo-nucleo", action="store_true", help="Adapta solo capas 6..17 (núcleo en bucle 3x)")
    p_tr.add_argument("--sin-4bit", action="store_true")
    p_tr.add_argument("--trust-remote-code", action="store_true")
    p_tr.add_argument("--permitir-cpu", action="store_true")
    p_tr.add_argument("--solo-validar", action="store_true", help="Valida el dataset HPD en CPU sin cargar el modelo")
    p_tr.add_argument("--usar-jepa", action="store_true", help="Activa pérdida auxiliar LLM-JEPA entre vistas nativa y con_control")
    p_tr.add_argument("--peso-jepa", type=float, default=0.2, help="Peso objetivo lambda de la pérdida LLM-JEPA")
    p_tr.add_argument("--jepa-warmup-ratio", type=float, default=0.1, help="Fracción de pasos para rampa lineal de 0 a --peso-jepa")
    p_tr.add_argument("--jepa-cuello", type=int, default=576, help="Dimensión cuello de botella del predictor JEPA (d_model // 4)")
    p_tr.add_argument("--jepa-capa", type=str, default="auto", help="Capa objetivo del forward hook JEPA ('auto' usa capa 17 si hay >=18 capas)")

    p_exp = sub.add_parser("exportar-gguf", help="Convierte el adaptador PEFT a GGUF `inkling2_loop`.")
    p_exp.add_argument("adaptador", type=Path)
    p_exp.add_argument("salida_gguf", type=Path)
    p_exp.add_argument("--solo-nucleo", action="store_true")

    p_fus = sub.add_parser("fusionar-gguf", help="Fusiona el adaptador GGUF sobre Caveling-2-Mini GGUF.")
    p_fus.add_argument("base_gguf", type=Path)
    p_fus.add_argument("adaptador_gguf", type=Path)
    p_fus.add_argument("destino_gguf", type=Path)
    p_fus.add_argument("--solo-nucleo", action="store_true")

    args = parser.parse_args()
    if args.comando == "entrenar":
        _entrenar(args)
    elif args.comando == "exportar-gguf":
        print(json.dumps(exportar_adaptador_gguf(args.adaptador, args.salida_gguf, solo_nucleo=args.solo_nucleo), indent=2))
    elif args.comando == "fusionar-gguf":
        print(json.dumps(fusionar_adaptador_gguf(args.base_gguf, args.adaptador_gguf, args.destino_gguf, solo_nucleo=args.solo_nucleo), indent=2))


if __name__ == "__main__":
    main()
