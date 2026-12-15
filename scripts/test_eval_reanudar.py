import json, os, sys, tempfile, unittest
from pathlib import Path
import eval_reanudar as R

CFG = {"modelo": "m", "etiqueta": "jepa_v1", "activar": "", "desactivar": ""}


class Pruebas(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.arm = Path(self.tmp.name) / "jepa_v1"

    def tearDown(self):
        self.tmp.cleanup()

    def test_sin_reanudar_empieza_de_cero(self):
        self.arm.mkdir()
        (self.arm / "estado.sqlite").write_text("x")
        R.anotar(self.arm, CFG, [{"id": "t1"}])
        self.assertEqual(R.preparar_brazo(self.arm, CFG, reanudar=False), [])
        self.assertEqual(list(self.arm.iterdir()), [])

    def test_reanuda_conserva_base_y_rehace_espacios(self):
        self.arm.mkdir()
        (self.arm / "estado.sqlite").write_text("x")
        (self.arm / "ws_P1").mkdir()
        (self.arm / "ws_P1" / "a.py").write_text("a medias")
        (self.arm / "servidor.token").write_text("viejo")
        R.anotar(self.arm, CFG, [{"id": "t1"}, {"id": "t2"}])
        hechas = R.preparar_brazo(self.arm, CFG, reanudar=True)
        self.assertEqual([h["id"] for h in hechas], ["t1", "t2"])
        self.assertTrue((self.arm / "estado.sqlite").is_file())
        self.assertFalse((self.arm / "ws_P1").exists())
        self.assertFalse((self.arm / "servidor.token").exists())
        self.assertTrue(R.sufijo_sesion(hechas).startswith("-r"))
        self.assertEqual(R.sufijo_sesion([]), "")

    def test_otra_config_no_se_reanuda(self):
        self.arm.mkdir()
        R.anotar(self.arm, CFG, [{"id": "t1"}])
        (self.arm / "resumen.json").write_text(json.dumps({**CFG, "ok_total": 3}))
        otra = {**CFG, "desactivar": "nucleo_jepa"}
        self.assertIsNone(R.brazo_terminado(self.arm, otra))
        self.assertEqual(R.preparar_brazo(self.arm, otra, reanudar=True), [])
        self.assertEqual(R.brazo_terminado(self.arm, CFG), None)   # el brazo se rehizo

    def test_brazo_terminado(self):
        self.arm.mkdir()
        (self.arm / "resumen.json").write_text(json.dumps({**CFG, "ok_total": 3}))
        self.assertEqual(R.brazo_terminado(self.arm, CFG)["ok_total"], 3)

    def test_comando_tras_tarea(self):
        self.arm.mkdir()
        marca = Path(self.tmp.name) / "marca"
        os.environ["HARNESS_VIVO_EVAL_TRAS_TAREA"] = f"{sys.executable} -c \"import sys; open('{marca}','w').write(sys.argv[1])\""
        try:
            R.tras_tarea(self.arm)
        finally:
            del os.environ["HARNESS_VIVO_EVAL_TRAS_TAREA"]
        self.assertEqual(marca.read_text(), str(self.arm))


if __name__ == "__main__":
    unittest.main()
