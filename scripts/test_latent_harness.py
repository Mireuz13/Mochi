#!/usr/bin/env python3
"""Pruebas deterministas en CPU del destilador Latent Harness + paridad binaria .slh con PolyStrata C++."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import latent_harness_entrenar as lh

PARCHE_POLYSTRATA = SCRIPTS_DIR.parent / "docs/parches/polystrata-latent-harness.patch"


def _extraer_archivos_del_parche(parche: Path, destino: Path) -> None:
    """Extrae `latent_harness.hpp` y `latent_harness_test.cpp` desde el parche unificado para probar paridad C++."""
    actual: Path | None = None
    lineas: list[str] = []
    for raw in parche.read_text(encoding="utf-8").splitlines():
        if raw.startswith("+++ b/"):
            if actual is not None:
                actual.parent.mkdir(parents=True, exist_ok=True)
                actual.write_text("\n".join(lineas) + "\n", encoding="utf-8")
            rel = raw.removeprefix("+++ b/").split("\t")[0]
            if rel in ("src/poly/latent_harness.hpp", "src/poly/latent_harness_test.cpp"):
                actual = destino / Path(rel).name
                lineas = []
            else:
                actual = None
        elif actual is not None:
            if raw.startswith("@@"):
                continue
            if raw.startswith("+"):
                lineas.append(raw[1:])
    if actual is not None:
        actual.parent.mkdir(parents=True, exist_ok=True)
        actual.write_text("\n".join(lineas) + "\n", encoding="utf-8")


class LatentHarnessTests(unittest.TestCase):
    def test_formato_slh_roundtrip_y_tamano_caveling(self):
        import numpy as np

        rng = np.random.default_rng(7)
        a = rng.standard_normal((4, 8, 32)).astype(np.float32) * 0.1
        b = rng.standard_normal((4, 32, 8)).astype(np.float32) * 0.1
        with tempfile.TemporaryDirectory() as tmp:
            p16 = Path(tmp) / "caveling_fp16.slh"
            info = lh.guardar_slh(p16, a, b, fp16=True)
            self.assertEqual(info["formato"], "SLH1")
            self.assertEqual(info["bytes"], 24 + 4 * 2 * 8 * 32 * 2)
            meta, a2, b2 = lh.leer_slh(p16)
            self.assertEqual(meta, {"n_layers": 4, "n_embd": 32, "rank": 8, "dtype": "fp16"})
            self.assertLess(float(np.max(np.abs(a - a2))), 1e-3)
            self.assertLess(float(np.max(np.abs(b - b2))), 1e-3)

            # Verifica el tamaño exacto de un adaptador Caveling 2 Mini (48 visitas, d=2304, r=8, fp16).
            bytes_caveling = 24 + 48 * 2 * 8 * 2304 * 2
            self.assertEqual(bytes_caveling, 3_538_968)

    def test_destilacion_congela_base_y_soporta_capas_en_bucle_como_caveling(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch no está instalado en este Python")

        torch.manual_seed(42)

        class _Bloque(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.lin = nn.Linear(d, d)

            def forward(self, x):
                return x + torch.tanh(self.lin(x)) * 0.2

        class _ModeloConBucle(nn.Module):
            """2 bloques físicos ejecutados 2 veces = 4 visitas lógicas (mismo patrón que inkling2_loop)."""

            def __init__(self, vocab: int = 16, d: int = 24):
                super().__init__()
                self.emb = nn.Embedding(vocab, d)
                self.layers = nn.ModuleList([_Bloque(d), _Bloque(d)])
                self.head = nn.Linear(d, vocab)

            def forward(self, input_ids):
                h = self.emb(input_ids)
                for _ in range(2):
                    for blk in self.layers:
                        h = blk(h)
                return self.head(h)

        model = _ModeloConBucle()
        for p in model.parameters():
            p.requires_grad_(False)
        pesos_base_antes = [p.detach().clone() for p in model.parameters()]

        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        labels = torch.tensor([[-100, -100, -100, 7, 8, 9]], dtype=torch.long)

        with torch.no_grad():
            logits_base = model(ids).clone()

        adapter = lh.construir_adaptador_latente(n_layers=4, n_embd=24, rank=4, seed=11)
        handles = [b.register_forward_hook(adapter.hook_post_bloque) for b in lh.encontrar_bloques_transformer(model)]
        try:
            # En el paso 0 (B == 0), la salida debe ser idéntica al modelo base.
            adapter.reiniciar_visitas()
            with torch.no_grad():
                logits_paso0 = model(ids)
            self.assertEqual(adapter._visit, 4)
            self.assertTrue(torch.allclose(logits_base, logits_paso0, atol=1e-6))

            # Entrenamiento en fase `generation`: enmascara tokens de prompt.
            adapter.mascara_tokens = labels.ne(-100).to(torch.float32)
            opt = torch.optim.AdamW(adapter.parameters(), lr=3e-2)
            losses = []
            for _ in range(25):
                opt.zero_grad()
                adapter.reiniciar_visitas()
                logits = model(ids)
                loss = lh.calcular_perdida_destilacion_latente(
                    logits,
                    labels,
                    logits_maestro=logits_base,
                    peso_kl=0.1,
                    reg_l2=adapter.regularizacion_l2(),
                    peso_l2=1e-4,
                )
                loss.backward()
                opt.step()
                losses.append(loss.item())

            self.assertLess(losses[-1], losses[0] * 0.6)
            for p_antes, p_despues in zip(pesos_base_antes, model.parameters(), strict=True):
                self.assertTrue(torch.equal(p_antes, p_despues), "ningún peso del modelo base debe cambiar")

            # Con alpha=0 vuelve a la salida exacta del modelo base sin tocar pesos.
            adapter.alpha = 0.0
            adapter.reiniciar_visitas()
            with torch.no_grad():
                logits_off = model(ids)
            self.assertTrue(torch.allclose(logits_base, logits_off, atol=1e-6))
        finally:
            for h in handles:
                h.remove()

    def test_paridad_numerica_pytorch_contra_polystrata_cpp(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("torch/numpy no disponibles")
        if not PARCHE_POLYSTRATA.is_file():
            self.skipTest("no se encontró polystrata-latent-harness.patch")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            _extraer_archivos_del_parche(PARCHE_POLYSTRATA, tdir)
            bin_cpp = tdir / "latent_harness_test"
            subprocess.run(
                ["g++", "-std=c++20", "-O2", str(tdir / "latent_harness_test.cpp"), "-o", str(bin_cpp)],
                check=True,
            )

            # Genera un adaptador con pesos no nulos, lo exporta a .slh fp16 y compara PyTorch vs C++.
            torch.manual_seed(99)
            adapter = lh.construir_adaptador_latente(n_layers=3, n_embd=32, rank=8, seed=99)
            with torch.no_grad():
                adapter.B.copy_(torch.randn_like(adapter.B) * 0.15)
            slh_path = tdir / "paridad.slh"
            lh.guardar_slh(slh_path, adapter.A, adapter.B, fp16=True)

            # Recarga fp16 cuantizado para comparar exactamente el mismo tensor que lee C++.
            _, a_q, b_q = lh.leer_slh(slh_path)
            with torch.no_grad():
                adapter.A.copy_(torch.from_numpy(a_q))
                adapter.B.copy_(torch.from_numpy(b_q))
            adapter.alpha = 0.75

            x = torch.tensor([((i % 7) - 3) * 0.25 for i in range(32)], dtype=torch.float32)
            with torch.no_grad():
                y_py = adapter.aplicar_capa(x, visit_idx=1).numpy()

            out_cpp = subprocess.check_output([str(bin_cpp), str(slh_path), "1", "0.75"], text=True).strip()
            y_cpp = np.array([float(tok) for tok in out_cpp.split(",")], dtype=np.float32)
            max_diff = float(np.max(np.abs(y_py - y_cpp)))
            self.assertLess(max_diff, 1e-4, f"paridad PyTorch vs PolyStrata C++ excedida: {max_diff}")


if __name__ == "__main__":
    unittest.main()
