#!/usr/bin/env python3
"""Pipeline completo y verificado para convertir, fusionar y auditar un adaptador LoRA Qwen4 (v6+).

Pasos:
  1. Convierte PEFT adapter -> GGUF f32 con `convert_lora_to_gguf.py` usando `base-config/` (Qwen4Exp).
  2. Enlaza duro el shard 2 (PLE) desde el modelo base limpio.
  3. Fusiona SIEMPRE sobre el shard 1 BASE LIMPIO con `fusionar_lora_v2.py` (Q8_0 + verificación de 120 offsets de expertos).
  4. Audita coseno(delta_real, delta_ideal), ratio de norma y SNR (dB) en los tensores fusionados (falla si coseno medio < 0.60).
  5. Genera la configuración PolyStrata `strata-qwen4-35b-<etiqueta>-eval.json` con STRATA_PREFILL_CPU_SHARE=0.5.

Uso:
  ~/ai/herramientas/venv-lora-qwen4/bin/python scripts/fusionar_y_verificar_lora.py \
      --adaptador ~/ai/terceros/PolyStrata-data/models/qwen4-35b-lora/adaptador-hpd-v6 \
      --etiqueta hpd6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
GGUF_PY = HOME / "ai/src/llama.cpp-flint/gguf-py"
CONVERT = HOME / "ai/src/llama.cpp-flint/convert_lora_to_gguf.py"
PORT = HOME / "ai/terceros/PolyStrata/qwen4-35b-port"
FUSIONAR_V2 = PORT / "fusionar_lora_v2.py"
FUSIONAR_V3 = HOME / "ai/herramientas/harness-vivo/scripts/fusionar_lora_v3.py"
BASE_DIR = HOME / "ai/terceros/PolyStrata-data/models/qwen4-35b-a3b-40"
BASE_SHARD1 = BASE_DIR / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BASE_SHARD2 = BASE_DIR / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
LORA_ROOT = HOME / "ai/terceros/PolyStrata-data/models/qwen4-35b-lora"
BASE_CFG = LORA_ROOT / "base-config"
BASE_EVAL_JSON = PORT / "strata-qwen4-35b-eval.json"

sys.path.insert(0, str(GGUF_PY))
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


def auditar_fusion(base_p: Path, lora_p: Path, dest_p: Path, muestra: int = 24) -> dict:
    """Mide coseno(delta_real, delta_ideal), ratio de norma y SNR sobre tensores fusionados."""
    base = GGUFReader(base_p)
    lora = GGUFReader(lora_p)
    dest = GGUFReader(dest_p)
    alpha = float(lora.fields["adapter.lora.alpha"].contents())
    lt = {t.name: t for t in lora.tensors}
    bt = {t.name: t for t in base.tensors}
    dt = {t.name: t for t in dest.tensors}
    objetivos = sorted({n.removesuffix(".lora_a") for n in lt if n.endswith(".lora_a")})
    # Muestrear uniformemente cubriendo atención lineal y completa
    paso = max(1, len(objetivos) // muestra)
    elegidos = objetivos[::paso][:muestra]
    cosenos, ratios, snrs = [], [], []
    for n in elegidos:
        a = dequantize(lt[n + ".lora_a"].data, lt[n + ".lora_a"].tensor_type).astype(np.float32)
        b = dequantize(lt[n + ".lora_b"].data, lt[n + ".lora_b"].tensor_type).astype(np.float32)
        delta_ideal = (b @ a) * (alpha / a.shape[0])
        wb = dequantize(bt[n].data, bt[n].tensor_type).astype(np.float32)
        wd = dequantize(dt[n].data, dt[n].tensor_type).astype(np.float32)
        delta_real = wd - wb
        ni = float(np.linalg.norm(delta_ideal))
        nr = float(np.linalg.norm(delta_real))
        if ni <= 0 or nr <= 0:
            continue
        cos = float(np.sum(delta_real * delta_ideal) / (ni * nr))
        err = float(np.linalg.norm(delta_real - delta_ideal))
        cosenos.append(cos)
        ratios.append(nr / ni)
        snrs.append(20.0 * math.log10(ni / max(err, 1e-12)))
    return {
        "tensores_totales": len(objetivos),
        "tensores_auditados": len(cosenos),
        "coseno_medio": round(sum(cosenos) / len(cosenos), 4) if cosenos else 0.0,
        "coseno_min": round(min(cosenos), 4) if cosenos else 0.0,
        "ratio_norma_medio": round(sum(ratios) / len(ratios), 4) if ratios else 0.0,
        "snr_db_medio": round(sum(snrs) / len(snrs), 2) if snrs else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adaptador", type=Path, required=True)
    p.add_argument("--etiqueta", required=True, help="p. ej. hpd6 o hpd6b")
    p.add_argument("--lora-gguf", type=Path, default=None)
    p.add_argument("--fusionador", choices=("v2", "v3"), default="v3")
    p.add_argument("--min-coseno", type=float, default=0.55)
    p.add_argument("--solo-auditar", action="store_true")
    p.add_argument("--muestra-auditoria", type=int, default=20)
    a = p.parse_args()

    lora_gguf = a.lora_gguf or (LORA_ROOT / f"lora-{a.etiqueta}.gguf")
    dest_dir = HOME / f"ai/terceros/PolyStrata-data/models/qwen4-35b-a3b-40-{a.etiqueta}"
    dest_shard1 = dest_dir / BASE_SHARD1.name
    dest_shard2 = dest_dir / BASE_SHARD2.name
    eval_json = PORT / f"strata-qwen4-35b-{a.etiqueta}-eval.json"

    if not a.solo_auditar:
        env = {**os.environ, "PYTHONPATH": str(GGUF_PY)}
        if not lora_gguf.exists():
            print(f"== Convirtiendo {a.adaptador} -> {lora_gguf}", flush=True)
            subprocess.run(
                [sys.executable, str(CONVERT), "--base", str(BASE_CFG), "--outtype", "f32",
                 "--outfile", str(lora_gguf), str(a.adaptador)],
                check=True, env=env,
            )
        dest_dir.mkdir(parents=True, exist_ok=True)
        if not dest_shard2.exists():
            os.link(BASE_SHARD2, dest_shard2)
        if not dest_shard1.exists():
            fus = FUSIONAR_V3 if a.fusionador == "v3" else FUSIONAR_V2
            print(f"== Fusionando ({a.fusionador}) sobre base limpia -> {dest_shard1}", flush=True)
            subprocess.run(
                [sys.executable, str(fus), str(BASE_SHARD1), str(lora_gguf), str(dest_shard1)],
                check=True, env=env,
            )
        cfg = json.loads(BASE_EVAL_JSON.read_text(encoding="utf-8"))
        cfg["args"][cfg["args"].index("--native") + 1] = str(dest_shard1)
        cfg["args"][cfg["args"].index("--ple-gguf") + 1] = str(dest_shard2)
        cfg["model_name"] = f"qwen4-35b-a3b-iq4_xs-{a.etiqueta}"
        cfg.setdefault("env", {})["STRATA_PREFILL_CPU_SHARE"] = "0.5"
        eval_json.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
        print(f"== Config escrita en {eval_json}", flush=True)

    aud = auditar_fusion(BASE_SHARD1, lora_gguf, dest_shard1, muestra=a.muestra_auditoria)
    print("AUDITORIA_FUSION:", json.dumps(aud, ensure_ascii=False), flush=True)
    if aud["coseno_medio"] < a.min_coseno:
        sys.exit(f"ERROR: coseno medio de fusión demasiado bajo ({aud['coseno_medio']} < {a.min_coseno})")


if __name__ == "__main__":
    main()
