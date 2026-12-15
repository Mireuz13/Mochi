#!/usr/bin/env python3
"""Fusión v3 (2026-12-07): Q8_0 con optimización de escala por bloque (100 % compatible con Q8_0 estándar).

Sobre fusionar_lora_v2.py:
- Sigue pasando los tensores Q5_K tocados a Q8_0 y verificando los 120 offsets de expertos + marca `.lora.json`.
- Para cada bloque de 32 pesos busca la escala fp16 (entre `s_orig` y una rejilla en torno a `max|W+dW|/127`)
  que minimiza el error cuadrático `||q*s - (W+dW)||_2^2`, reduciendo el ruido de recuantización cuando el
  delta LoRA es pequeño (0,3–1,0 % de ||W||) con 0 bytes y 0 costo extra en inferencia.

Uso: python fusionar_lora_v3.py SHARD1_BASE.gguf LORA.gguf SHARD1_DESTINO.gguf [--pack-propio] [--compensar-proyeccion]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

_GGUF_CANDIDATES = [
    Path.home() / "ai/src/llama.cpp-flint/gguf-py",
    Path.home() / "ai/terceros/PolyStrata/third_party/llama.cpp/gguf-py",
]
for _cand in _GGUF_CANDIDATES:
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break
from gguf import GGUFReader, GGUFValueType, GGUFWriter, GGMLQuantizationType as T  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

MARCA = "strata.lora_fusionado"
FACTORES = np.array(
    [1.0, 0.992, 0.996, 0.998, 1.002, 1.004, 1.008, 1.012, 1.016, 1.024, 1.032],
    dtype=np.float32,
)


def marca_de(shard: Path) -> Path:
    return shard.with_name(shard.name + ".lora.json")


def valor(field):
    vtype = field.types[0]
    return field.contents(), vtype, (field.types[-1] if vtype == GGUFValueType.ARRAY else None)


def _empaquetar_q8_0_core(wi: np.ndarray, wb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cuantiza `wi = wb + dw` a bloques Q8_0 estándar (2 B fp16 + 32 B int8) minimizando MSE por bloque.

    Retorna `(raw_bytes, rec_f32)` donde `rec_f32` es la reconstrucción cuantizada.
    """
    blk_i = np.ascontiguousarray(wi, dtype=np.float32).reshape(-1, 32)
    blk_w = np.ascontiguousarray(wb, dtype=np.float32).reshape(-1, 32)
    n_blk = blk_i.shape[0]
    amax_i = np.max(np.abs(blk_i), axis=1)
    amax_b = np.max(np.abs(blk_w), axis=1)
    s_std = amax_i / 127.0
    s_orig = np.maximum(amax_b / 127.0, amax_i / 127.49)

    cands = [s_std * f for f in FACTORES]
    cands.append(s_orig)

    best_err = np.full(n_blk, np.inf, dtype=np.float32)
    best_s = np.zeros(n_blk, dtype=np.float16)
    best_q = np.zeros((n_blk, 32), dtype=np.int8)

    for s in cands:
        s16 = s.astype(np.float16)
        s32 = s16.astype(np.float32)
        nz = s32 > 0
        q = np.zeros((n_blk, 32), dtype=np.int8)
        if np.any(nz):
            q[nz] = np.clip(np.rint(blk_i[nz] / s32[nz, None]), -127, 127).astype(np.int8)
        rec = q.astype(np.float32) * s32[:, None]
        err = np.sum((rec - blk_i) ** 2, axis=1)
        mejor = err < best_err
        best_err[mejor] = err[mejor]
        best_s[mejor] = s16[mejor]
        best_q[mejor] = q[mejor]

    # Formato GGUF Q8_0: cada bloque = 2 bytes float16 (little-endian) + 32 bytes int8 = 34 bytes
    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, :2] = best_s.view(np.uint8).reshape(n_blk, 2)
    out[:, 2:] = best_q.view(np.uint8)
    rec_final = (best_q.astype(np.float32) * best_s.astype(np.float32)[:, None]).reshape(wi.shape)
    return out.reshape(wi.shape[:-1] + (wi.shape[-1] // 32 * 34,)), rec_final


def empaquetar_q8_0_opt(
    wi: np.ndarray,
    wb: np.ndarray,
    *,
    dw: np.ndarray | None = None,
    compensar_proyeccion: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Cuantiza `wi = wb + dw` a Q8_0-opt; si `compensar_proyeccion` está activo corrige el sesgo de encogimiento."""
    raw, rec = _empaquetar_q8_0_core(wi, wb)
    delta = (wi - wb) if dw is None else dw
    norm2 = float(np.dot(delta.ravel(), delta.ravel()))
    gamma = 1.0
    if compensar_proyeccion and norm2 > 1e-12:
        proj0 = float(np.dot((rec - wb).ravel(), delta.ravel())) / norm2
        if 0.35 <= proj0 < 0.985:
            gamma = min(1.35, max(1.0, 1.0 / proj0))
            raw, rec = _empaquetar_q8_0_core(wb + gamma * delta, wb)
    diff = rec - wb
    n_d = float(np.sqrt(max(norm2, 1e-24)))
    n_f = float(np.linalg.norm(diff))
    dot = float(np.dot(diff.ravel(), delta.ravel()))
    metrics = {
        "gamma": round(gamma, 4),
        "proj": round(dot / (norm2 + 1e-12), 4),
        "cos": round(dot / (n_d * n_f + 1e-12), 4),
        "rel_mse": round(float(np.linalg.norm(rec - (wb + delta)) / (np.linalg.norm(wb) + 1e-12)), 6),
    }
    return raw, metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Fusión LoRA v3 Q8_0-opt sobre GGUF base limpio")
    ap.add_argument("base", type=Path)
    ap.add_argument("lora", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument(
        "--pack-propio",
        action="store_true",
        help="Permite cambiar offsets de expertos (ej. GSQ-RCO IQ3_XXS) exigiendo reconstruir pack con iq_pack.py",
    )
    ap.add_argument(
        "--compensar-proyeccion",
        action="store_true",
        help="Calibra en 1 paso la proyección del delta LoRA para mantener proj≈1.0 en deltas quirúrgicos",
    )
    args = ap.parse_args()
    base_p, lora_p, dest_p = args.base, args.lora, args.dest
    if dest_p.exists():
        sys.exit(f"ya existe {dest_p}")
    base, lora = GGUFReader(base_p), GGUFReader(lora_p)
    if MARCA in base.fields or marca_de(base_p).exists() or "-hpd" in base_p.parent.name:
        sys.exit(f"{base_p} ya trae un LoRA fusionado ({MARCA}); usa el shard del modelo base limpio")
    alpha = float(lora.fields["adapter.lora.alpha"].contents())
    lt = {t.name: t for t in lora.tensors}
    objetivo = {n.removesuffix(".lora_a") for n in lt if n.endswith(".lora_a")}
    w = GGUFWriter(dest_p, base.fields["general.architecture"].contents())
    for k, f in base.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        v, t, sub = valor(f)
        w.add_key_value(k, v, t, sub)
    cambiados, a_q8 = 0, 0
    projs, coss, mses, gammas = [], [], [], []
    for t in base.tensors:
        if t.name not in objetivo:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
            continue
        a = dequantize(lt[t.name + ".lora_a"].data, lt[t.name + ".lora_a"].tensor_type).astype(np.float32)
        b = dequantize(lt[t.name + ".lora_b"].data, lt[t.name + ".lora_b"].tensor_type).astype(np.float32)
        wb = dequantize(t.data, t.tensor_type).astype(np.float32)
        dw = (b @ a) * (alpha / a.shape[0])
        if dw.shape != wb.shape:
            dw = dw.reshape(wb.shape)
        wi = wb + dw
        a_q8 += t.tensor_type != T.Q8_0
        raw_q8, met = empaquetar_q8_0_opt(wi, wb, dw=dw, compensar_proyeccion=args.compensar_proyeccion)
        projs.append(met["proj"])
        coss.append(met["cos"])
        mses.append(met["rel_mse"])
        gammas.append(met["gamma"])
        w.add_tensor(t.name, raw_q8, raw_dtype=T.Q8_0)
        cambiados += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    nuevo = GGUFReader(dest_p)
    off_base = {t.name: int(t.data_offset) for t in base.tensors if "_exps" in t.name}
    off_nuevo = {t.name: int(t.data_offset) for t in nuevo.tensors if "_exps" in t.name}
    distintos = [n for n in off_base if off_nuevo.get(n) != off_base[n]]
    if distintos and not args.pack_propio:
        n = distintos[0]
        sys.exit(f"ERROR: {len(distintos)} tensores de expertos cambiaron de offset ({n}: {off_base[n]} -> {off_nuevo.get(n)})")
    resumen = {
        "lora": lora_p.name,
        "base": str(base_p),
        "fusion": "v3_q8_opt_proj" if args.compensar_proyeccion else "v3_q8_opt",
        "tensores_fusionados": cambiados,
        "a_q8": a_q8,
        "proj_media": round(float(np.mean(projs)), 4) if projs else 0.0,
        "cos_medio": round(float(np.mean(coss)), 4) if coss else 0.0,
        "rel_mse_medio": round(float(np.mean(mses)), 6) if mses else 0.0,
        "gamma_medio": round(float(np.mean(gammas)), 4) if gammas else 1.0,
    }
    if distintos:
        resumen["nota"] = "offsets de expertos distintos a la base: usar el pack propio"
    marca_de(dest_p).write_text(json.dumps(resumen, ensure_ascii=False, indent=2) + "\n")
    estado_off = (
        f"{len(off_base)} offsets de expertos idénticos a la base"
        if not distintos
        else f"{len(distintos)} offsets de expertos distintos (pack propio requerido)"
    )
    print(
        f"{cambiados} tensores fusionados ({resumen['fusion']}, {a_q8} pasados a Q8_0) -> {dest_p}; "
        f"proj={resumen['proj_media']:.4f} cos={resumen['cos_medio']:.4f} "
        f"rel_mse={resumen['rel_mse_medio']:.6f} gamma={resumen['gamma_medio']:.4f}; {estado_off}"
    )


if __name__ == "__main__":
    main()
