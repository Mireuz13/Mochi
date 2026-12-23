#!/usr/bin/env python3
"""Pruebas unitarias locales en CPU para `jepa_nucleo_entrenar.py` (LeJEPA / SIGReg)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import jepa_nucleo_entrenar as jepa


class TestJepaNucleo(unittest.TestCase):
    def test_excluye_tinyquery_siempre(self) -> None:
        self.assertTrue(jepa.es_traza_excluida(Path("estado-tinyquery_caveling-cav-a.sqlite")))
        self.assertTrue(jepa.es_traza_excluida(Path("estado-otra.sqlite"), "Construye TinyQuery en Rust"))
        self.assertFalse(jepa.es_traza_excluida(Path("estado-ledger_caveling-cav-a.sqlite"), "LedgerPulse"))

    def test_etiquetado_regimenes_futuros(self) -> None:
        # 1. Bucle de cortes
        seq_cortes = [
            {"rasgos": [0.0] * 18, "es_corte": i >= 2, "es_edicion": False, "es_lectura": False, "es_comp": False, "errores_abiertos": 0, "es_fallo": i >= 2}
            for i in range(10)
        ]
        self.assertEqual(jepa.etiquetar_regimen_futuro(seq_cortes, 0), 2)

        # 2. Parálisis de lectura
        seq_lec = [
            {"rasgos": [0.0] * 18, "es_corte": False, "es_edicion": False, "es_lectura": True, "es_comp": False, "errores_abiertos": 0, "es_fallo": False}
            for _ in range(10)
        ]
        self.assertEqual(jepa.etiquetar_regimen_futuro(seq_lec, 0), 1)

        # 3. Atascado compilación
        seq_err = [
            {"rasgos": [0.0] * 18, "es_corte": False, "es_edicion": i == 1, "es_lectura": False, "es_comp": True, "errores_abiertos": 4, "es_fallo": False}
            for i in range(10)
        ]
        self.assertEqual(jepa.etiquetar_regimen_futuro(seq_err, 0), 3)

    def test_descarta_ventanas_que_un_aviso_pudo_cambiar(self) -> None:
        paso = {"rasgos": [0.0] * 18, "es_corte": False, "es_edicion": True, "es_lectura": False, "es_comp": False, "errores_abiertos": 0, "es_fallo": False}
        sin = [dict(paso, aviso=False) for _ in range(20)]
        con = [dict(p, aviso=k == 12) for k, p in enumerate(sin)]
        self.assertEqual(len(jepa.construir_muestras([("g", sin)])), 12)
        # quedan fuera las ventanas t = 6..11, cuyo futuro de 6 pasos incluye el paso 12
        self.assertEqual(len(jepa.construir_muestras([("g", con)])), 6)

    def test_sigreg_penaliza_colapso_constante(self) -> None:
        import torch

        torch.manual_seed(0)
        z_iso = torch.randn(128, jepa.DIM_LATENTE)
        z_colapsado = torch.ones(128, jepa.DIM_LATENTE) * 0.5
        loss_iso = float(jepa.sigreg_loss(z_iso, n_slices=64).item())
        loss_col = float(jepa.sigreg_loss(z_colapsado, n_slices=64).item())
        self.assertGreater(loss_col, loss_iso * 5.0)

    def test_entrenamiento_cpu_y_exporta_red_y_cabeza(self) -> None:
        import random

        rng = random.Random(7)
        muestras = []
        for g in range(4):
            for clase in range(4):
                for _ in range(8):
                    base = [rng.uniform(0.0, 0.1) for _ in range(jepa.DIM_OBSERVACION)]
                    if clase == 1:
                        base[10] = 1.5
                        base[15] = 1.0
                    elif clase == 2:
                        base[5] = 1.6
                        base[8] = 1.0
                    elif clase == 3:
                        base[0] = 1.4
                        base[1] = 1.2
                        base[17] = 1.0
                    else:
                        base[16] = 1.0
                    x_t = [list(base) for _ in range(jepa.VENTANA_JEPA)]
                    x_f = [list(base) for _ in range(jepa.VENTANA_JEPA)]
                    muestras.append({"grupo": f"g{g}", "x_t": x_t, "x_f": x_f, "y": clase})

        with tempfile.TemporaryDirectory(prefix="test-jepa-nucleo-") as td:
            res = jepa.entrenar_y_exportar(muestras, Path(td), epocas=12, lote=32, ema=0.9)
            self.assertGreater(res["acc_train"], 0.75)
            self.assertGreater(res["std_latente_media"], 0.2)
            cab = json.loads((Path(td) / "cabeza_laplace.json").read_text())
            self.assertEqual(len(cab["pesos"]), jepa.NUM_REGIMENES)
            self.assertEqual(len(cab["pesos"][0]), jepa.DIM_LATENTE + 1)
            self.assertTrue((Path(td) / "pesos_mundo.json").is_file())
            import hashlib
            mundo = (Path(td) / "pesos_mundo.json").read_bytes()
            self.assertEqual(cab["world_sha256"], hashlib.sha256(mundo).hexdigest())


class TestContinuar(unittest.TestCase):
    def test_no_adopta_una_red_que_deja_de_ver_los_bucles(self) -> None:
        import jepa_nucleo_continuar as C

        def informe(v2: float, bucle: float) -> dict:
            return {"v2": v2, "avisos": {k: {"acierta": 0.8, "cubre": bucle if k.startswith("bucle") else 0.5} for k in C.UMBRALES_EN_USO}}

        vigente = informe(0.68, 0.12)
        self.assertEqual(C.motivos_en_contra(vigente, informe(0.64, 0.13)), [])
        self.assertTrue(C.motivos_en_contra(vigente, informe(0.64, 0.004))[0].startswith("bucle_cortes"))
        self.assertTrue(C.motivos_en_contra(vigente, informe(0.70, 0.13)))


if __name__ == "__main__":
    unittest.main()
