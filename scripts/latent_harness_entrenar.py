#!/usr/bin/env python3
"""Destilación y exportación de Latent Harness (proyecciones post-bloque de rango 8) para PolyStrata.

Entrena únicamente adaptadores residuales de rango `r` (por defecto `r=8`) inyectados a la salida
de cada bloque/visita lógica del transformer congelado:
    h' = h + alpha * (h @ A_l^T) @ B_l^T     con A_l in R^{r x d}, B_l in R^{d x r}

Características diseñadas para Caveling 2 Mini (`inkling2_loop`, 24 capas físicas / 48 visitas,
`d = 2304`, `r = 8` -> ~3.38 MiB en fp16 por conducta) en una GPU L4 de 24 GB:
  - Base congelada al 100 % (`requires_grad = False`); inicialización en cero de `B_l` (identidad
    exacta en el paso 0).
  - Soporte de arquitecturas con bucle (`inkling2_loop`): contador de visitas lógicas por pasada
    forward para asignar matrices distintas a cada una de las 48 visitas.
  - Destilación supervisada sobre trayectorias verificadas + término opcional KL contra el maestro
    con `documento_control` (auto-destilación HPD -> flujo residual) + regularización L2 suave.
  - Exportación directa al formato binario `.slh` v1 (`SLH1`) leído por `strata-poly --latent-dir`.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

SLH_MAGIC = b"SLH1"
SLH_VERSION = 1
SLH_DTYPE_F32 = 0
SLH_DTYPE_F16 = 1
SLH_HEADER_FMT = "<4sIIIII"


def guardar_slh(
    ruta: Path,
    matrices_a: Any,
    matrices_b: Any,
    *,
    fp16: bool = True,
) -> dict[str, Any]:
    """Escribe un archivo binario `.slh` v1 (`SLH1`) compatible con PolyStrata C++/CUDA.

    Args:
        matrices_a: arreglo `[n_layers, rank, n_embd]` (numpy o torch).
        matrices_b: arreglo `[n_layers, n_embd, rank]` (numpy o torch).
    """
    import numpy as np

    a_np = matrices_a.detach().cpu().float().numpy() if hasattr(matrices_a, "detach") else np.asarray(matrices_a, dtype=np.float32)
    b_np = matrices_b.detach().cpu().float().numpy() if hasattr(matrices_b, "detach") else np.asarray(matrices_b, dtype=np.float32)

    if a_np.ndim != 3 or b_np.ndim != 3:
        raise ValueError(f"Se esperaban tensores 3D: A={a_np.shape}, B={b_np.shape}")
    n_layers, rank, n_embd = a_np.shape
    if b_np.shape != (n_layers, n_embd, rank):
        raise ValueError(f"Forma incompatible de B: esperada {(n_layers, n_embd, rank)}, obtenida {b_np.shape}")
    if not (1 <= rank <= 64):
        raise ValueError(f"Rango fuera de [1, 64]: {rank}")
    if not (np.isfinite(a_np).all() and np.isfinite(b_np).all()):
        raise ValueError("Matrices A/B contienen valores no finitos (NaN/Inf).")

    dtype_code = SLH_DTYPE_F16 if fp16 else SLH_DTYPE_F32
    np_dtype = np.dtype("<f2") if fp16 else np.dtype("<f4")
    a_out = np.ascontiguousarray(a_np, dtype=np_dtype)
    b_out = np.ascontiguousarray(b_np, dtype=np_dtype)

    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("wb") as f:
        f.write(struct.pack(SLH_HEADER_FMT, SLH_MAGIC, SLH_VERSION, n_layers, n_embd, rank, dtype_code))
        for il in range(n_layers):
            f.write(a_out[il].tobytes(order="C"))
            f.write(b_out[il].tobytes(order="C"))

    return {
        "archivo": str(ruta),
        "formato": "SLH1",
        "n_layers": int(n_layers),
        "n_embd": int(n_embd),
        "rank": int(rank),
        "dtype": "fp16" if fp16 else "fp32",
        "bytes": ruta.stat().st_size,
    }


def leer_slh(ruta: Path) -> tuple[dict[str, Any], Any, Any]:
    """Lee un archivo binario `.slh` v1 y devuelve `(meta, A[L, r, d], B[L, d, r])` en float32."""
    import numpy as np

    raw = ruta.read_bytes()
    hdr_size = struct.calcsize(SLH_HEADER_FMT)
    if len(raw) < hdr_size:
        raise ValueError("Archivo .slh truncado en la cabecera.")
    magic, version, n_layers, n_embd, rank, dtype_code = struct.unpack(SLH_HEADER_FMT, raw[:hdr_size])
    if magic != SLH_MAGIC or version != SLH_VERSION:
        raise ValueError(f"Cabecera .slh inválida: magic={magic!r}, version={version}")
    if dtype_code == SLH_DTYPE_F16:
        np_dtype, elem_bytes = np.dtype("<f2"), 2
    elif dtype_code == SLH_DTYPE_F32:
        np_dtype, elem_bytes = np.dtype("<f4"), 4
    else:
        raise ValueError(f"dtype .slh desconocido: {dtype_code}")

    per_mat = rank * n_embd * elem_bytes
    expected_bytes = hdr_size + n_layers * 2 * per_mat
    if len(raw) != expected_bytes:
        raise ValueError(f"Tamaño .slh inválido: {len(raw)} bytes (esperados {expected_bytes})")

    a_all = np.empty((n_layers, rank, n_embd), dtype=np.float32)
    b_all = np.empty((n_layers, n_embd, rank), dtype=np.float32)
    off = hdr_size
    for il in range(n_layers):
        a_all[il] = np.frombuffer(raw, dtype=np_dtype, count=rank * n_embd, offset=off).reshape(rank, n_embd)
        off += per_mat
        b_all[il] = np.frombuffer(raw, dtype=np_dtype, count=n_embd * rank, offset=off).reshape(n_embd, rank)
        off += per_mat

    meta = {
        "n_layers": n_layers,
        "n_embd": n_embd,
        "rank": rank,
        "dtype": "fp16" if dtype_code == SLH_DTYPE_F16 else "fp32",
    }
    return meta, a_all, b_all


def construir_adaptador_latente(n_layers: int, n_embd: int, rank: int = 8, seed: int = 3407):
    """Construye el módulo PyTorch `LatentHarnessAdapter` (A: normal acotada, B: ceros exactos)."""
    import torch
    import torch.nn as nn

    class LatentHarnessAdapter(nn.Module):
        def __init__(self, layers: int, embd: int, r: int, s: int) -> None:
            super().__init__()
            self.n_layers = layers
            self.n_embd = embd
            self.rank = r
            gen = torch.Generator().manual_seed(s)
            a_init = torch.randn(layers, r, embd, generator=gen) * (1.0 / math.sqrt(embd))
            b_init = torch.zeros(layers, embd, r)
            self.A = nn.Parameter(a_init)
            self.B = nn.Parameter(b_init)
            self._visit = 0
            self.alpha = 1.0
            self.activo = True
            self.mascara_tokens: torch.Tensor | None = None

        def reiniciar_visitas(self) -> None:
            self._visit = 0

        def aplicar_capa(self, hidden: torch.Tensor, visit_idx: int) -> torch.Tensor:
            if not self.activo or abs(self.alpha) <= 1e-8 or visit_idx >= self.n_layers:
                return hidden
            orig_dtype = hidden.dtype
            h = hidden.to(self.A.dtype)
            a_l = self.A[visit_idx]  # [r, d]
            b_l = self.B[visit_idx]  # [d, r]
            # (..., d) @ (d, r) -> (..., r) @ (r, d) -> (..., d)
            delta = (h @ a_l.transpose(0, 1)) @ b_l.transpose(0, 1)
            delta = delta * self.alpha
            if self.mascara_tokens is not None:
                m = self.mascara_tokens.to(device=delta.device, dtype=delta.dtype)
                while m.ndim < delta.ndim:
                    m = m.unsqueeze(-1)
                delta = delta * m
            return (h + delta).to(orig_dtype)

        def hook_post_bloque(self, _modulo: nn.Module, _inp: Any, output: Any) -> Any:
            idx = self._visit
            self._visit += 1
            if isinstance(output, tuple):
                return (self.aplicar_capa(output[0], idx),) + output[1:]
            return self.aplicar_capa(output, idx)

        def regularizacion_l2(self) -> torch.Tensor:
            return (self.A.pow(2).mean() + self.B.pow(2).mean()) * 0.5

    return LatentHarnessAdapter(n_layers, n_embd, rank, seed)


def encontrar_bloques_transformer(modelo: Any) -> list[Any]:
    """Descubre la lista de bloques del decoder para Inkling/Caveling y arquitecturas estándar HF."""
    candidatos = [
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for ruta in candidatos:
        cur = modelo
        ok = True
        for attr in ruta:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return list(cur)
    raise ValueError("No se encontraron bloques de capas transformer en el modelo base.")


def calcular_perdida_destilacion_latente(
    logits_estudiante: Any,
    labels: Any,
    *,
    logits_maestro: Any | None = None,
    peso_kl: float = 0.5,
    temperatura: float = 1.5,
    reg_l2: Any | None = None,
    peso_l2: float = 1e-4,
) -> Any:
    """Pérdida de destilación assistant-only: CE sobre acción verificada + KL opcional + L2."""
    import torch.nn.functional as F

    shift_s = logits_estudiante[..., :-1, :].contiguous()
    shift_y = labels[..., 1:].contiguous()
    vocab = shift_s.size(-1)
    ce = F.cross_entropy(shift_s.view(-1, vocab), shift_y.view(-1), ignore_index=-100)
    total = ce

    if logits_maestro is not None and peso_kl > 0.0:
        shift_t = logits_maestro[..., :-1, :].contiguous().detach()
        mask = shift_y.ne(-100)
        if mask.any():
            s_act = shift_s[mask] / temperatura
            t_act = shift_t[mask] / temperatura
            kl = F.kl_div(
                F.log_softmax(s_act, dim=-1),
                F.softmax(t_act, dim=-1),
                reduction="batchmean",
            ) * (temperatura ** 2)
            total = (1.0 - peso_kl) * ce + peso_kl * kl

    if reg_l2 is not None and peso_l2 > 0.0:
        total = total + peso_l2 * reg_l2
    return total


def _entrenar_cli(args: argparse.Namespace) -> None:
    import sys

    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import hpd_lora

    train_raw, eval_raw, resumen = hpd_lora.cargar_dataset_hpd(args.datos)
    # Latent Harness destila conductas en la vista nativa (cero tokens extra en inferencia).
    train_nativa = [r for r in train_raw if r.get("vista") == "nativa"] or train_raw
    eval_nativa = [r for r in eval_raw if r.get("vista") == "nativa"]
    print(
        "LATENT_DATASET",
        json.dumps(
            {
                **resumen,
                "train_nativa": len(train_nativa),
                "eval_nativa": len(eval_nativa),
                "rank": args.rank,
                "fase": args.fase,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.solo_validar:
        print("VALIDACION_LATENT_OK", flush=True)
        return

    if not args.modelo_base:
        raise ValueError("Define --modelo-base para entrenar el adaptador Latent Harness.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = "cuda" if (torch.cuda.is_available() and not args.permitir_cpu) else "cpu"
    if device == "cuda":
        gib = 1024 ** 3
        vram = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) / gib
        if vram < 20.0:
            raise RuntimeError(f"VRAM insuficiente ({vram:.1f} GiB); se recomienda una L4 (24 GB).")

    tokenizer = AutoTokenizer.from_pretrained(args.modelo_base, trust_remote_code=args.trust_remote_code)
    model_kwargs: dict[str, Any] = {"trust_remote_code": args.trust_remote_code}
    if device == "cuda" and not args.sin_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        model_kwargs["device_map"] = "auto"
    elif device == "cuda":
        model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.modelo_base, **model_kwargs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    bloques = encontrar_bloques_transformer(model)
    n_embd = int(getattr(getattr(model.config, "text_config", model.config), "hidden_size"))
    n_visitas = args.visitas_logicas or len(bloques)

    adapter = construir_adaptador_latente(n_visitas, n_embd, rank=args.rank, seed=args.seed).to(device)
    handles = [b.register_forward_hook(adapter.hook_post_bloque) for b in bloques]

    encoded_train = [
        enc
        for r in train_nativa
        if (enc := hpd_lora.tokenizar_ejemplo_hpd(r, tokenizer, max_length=args.max_length)) is not None
    ]
    if not encoded_train:
        raise ValueError("Ningún ejemplo de entrenamiento cupo en --max-length.")

    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.0)
    try:
        for step in range(1, args.steps + 1):
            ej = encoded_train[(step - 1) % len(encoded_train)]
            ids = torch.tensor([ej["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([ej["labels"]], dtype=torch.long, device=device)

            # Si fase == "generation", aplica el shift solo sobre tokens del turno asistente.
            if args.fase == "generation":
                adapter.mascara_tokens = labels.ne(-100).to(torch.float32)
            elif args.fase == "prompt":
                adapter.mascara_tokens = labels.eq(-100).to(torch.float32)
            else:
                adapter.mascara_tokens = None

            opt.zero_grad(set_to_none=True)
            adapter.reiniciar_visitas()
            out = model(input_ids=ids)
            loss = calcular_perdida_destilacion_latente(
                out.logits,
                labels,
                reg_l2=adapter.regularizacion_l2(),
                peso_l2=args.peso_l2,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            if step == 1 or step % max(1, args.steps // 8) == 0 or step == args.steps:
                print(f"paso={step}/{args.steps} loss={loss.item():.4f}", flush=True)
    finally:
        for h in handles:
            h.remove()

    info = guardar_slh(args.salida_slh, adapter.A, adapter.B, fp16=not args.fp32)
    print("LATENT_HARNESS_OK", json.dumps(info, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Destilación y exportación .slh de Latent Harness para PolyStrata.")
    sub = parser.add_subparsers(dest="comando", required=True)

    p_tr = sub.add_parser("entrenar", help="Entrena un adaptador Latent Harness rango-r y lo exporta a .slh.")
    p_tr.add_argument("--datos", type=Path, required=True, help="JSONL generado por hpd_preparar.py")
    p_tr.add_argument("--salida-slh", type=Path, required=True, help="Archivo .slh de salida para strata-poly --latent-dir")
    p_tr.add_argument("--modelo-base", default=None, help="Repo HF o carpeta local de Caveling 2 Mini")
    p_tr.add_argument("--visitas-logicas", type=int, default=None, help="48 para Caveling/Inkling 2 Mini (loop 3x)")
    p_tr.add_argument("--rank", type=int, default=8)
    p_tr.add_argument("--fase", choices=("generation", "prompt", "both"), default="generation")
    p_tr.add_argument("--steps", type=int, default=128)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--peso-l2", type=float, default=1e-4)
    p_tr.add_argument("--max-length", type=int, default=2048)
    p_tr.add_argument("--seed", type=int, default=3407)
    p_tr.add_argument("--sin-4bit", action="store_true")
    p_tr.add_argument("--fp32", action="store_true")
    p_tr.add_argument("--trust-remote-code", action="store_true")
    p_tr.add_argument("--permitir-cpu", action="store_true")
    p_tr.add_argument("--solo-validar", action="store_true")

    p_ins = sub.add_parser("inspeccionar", help="Inspecciona metadatos y normas de un archivo .slh.")
    p_ins.add_argument("archivo", type=Path)

    args = parser.parse_args()
    if args.comando == "entrenar":
        _entrenar_cli(args)
    elif args.comando == "inspeccionar":
        meta, a, b = leer_slh(args.archivo)
        import numpy as np

        meta["norma_a_media"] = float(np.linalg.norm(a, axis=(1, 2)).mean())
        meta["norma_b_media"] = float(np.linalg.norm(b, axis=(1, 2)).mean())
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
