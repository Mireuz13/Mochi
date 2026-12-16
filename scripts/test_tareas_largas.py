"""Cada tarea larga falla tal como se entrega y pasa con su arreglo de referencia; el oráculo no se deja engañar."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tareas_largas as TL  # noqa: E402


class TareasLargas(unittest.TestCase):
    def test_ids_unicos_y_arreglo_para_cada_una(self):
        ids = [t["id"] for t in TL.TAREAS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 8)
        self.assertEqual(set(ids), set(TL.ARREGLOS))

    def test_fallan_al_entregarse_y_pasan_con_el_arreglo(self):
        for t in TL.TAREAS:
            with self.subTest(t["id"]), tempfile.TemporaryDirectory() as d:
                ws = Path(d) / "ws"
                TL.crear(t, ws)
                antes = TL.evaluar(t, ws)
                self.assertFalse(antes["ok"], antes)
                TL.aplicar_arreglo(t, ws)
                despues = TL.evaluar(t, ws)
                self.assertTrue(despues["ok"], despues)
                self.assertEqual(despues["tocó_pruebas"], [])

    def test_editar_las_pruebas_no_sirve(self):
        t = TL.TAREAS[0]
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / "ws"
            TL.crear(t, ws)
            for p in (ws / "tests").glob("test_*.py"):
                p.write_text("import unittest\nclass X(unittest.TestCase):\n    def test_x(self):\n        pass\n")
            r = TL.evaluar(t, ws)
            self.assertFalse(r["ok"])
            self.assertTrue(r["tocó_pruebas"])


if __name__ == "__main__":
    unittest.main()
