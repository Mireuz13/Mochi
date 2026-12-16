"""Pruebas del proyecto continuo: los 203 casos se pueden resolver, el esqueleto no resuelve ninguno, el evaluador no
se deja engañar y el brazo se reanuda con su espacio de trabajo."""
import json
import tempfile
import unittest
from pathlib import Path

import eval_continua as EC
import proyecto_continuo as P


TIENE_REFERENCIA = (P.BASE / "referencia" / "pampa" / "__init__.py").is_file()


class Proyecto(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "proyecto"
        P.crear(self.ws)

    def tearDown(self):
        self.tmp.cleanup()

    def test_catorce_etapas(self):
        etapas = {c.parent.name for c in P.casos()}
        self.assertEqual(len(etapas), 14)
        self.assertGreaterEqual(len(P.casos()), 200)

    @unittest.skipUnless(TIENE_REFERENCIA, "la referencia se borró (corrida sin jaula)")
    def test_el_espacio_no_trae_la_referencia(self):
        ref = (P.BASE / "referencia" / "pampa" / "__init__.py").read_bytes()
        self.assertFalse(any(p.is_file() and p.read_bytes() == ref for p in self.ws.rglob("*")))
        self.assertFalse(any(p.is_file() and b"class Interprete" in p.read_bytes() for p in self.ws.rglob("*")))
        self.assertIn("NotImplementedError", (self.ws / "pampa" / "__init__.py").read_text(encoding="utf-8"))

    def test_esqueleto_no_pasa_ninguno(self):
        ev = P.evaluar(self.ws)
        self.assertEqual(ev["pasan"], 0)
        self.assertEqual(ev["primera_que_falla"], "01")
        self.assertEqual(ev["parecido_referencia"], 0.0)
        self.assertFalse(ev["tocó_pruebas"])

    @unittest.skipUnless(TIENE_REFERENCIA, "la referencia se borró (corrida sin jaula)")
    def test_referencia_pasa_todos(self):
        P.usar_referencia(self.ws)
        ev = P.evaluar(self.ws)
        self.assertEqual(ev["pasan"], ev["total"], ev["por_etapa"])
        self.assertEqual(ev["etapas_completas"], 14)
        self.assertTrue(ev["ok"])
        self.assertFalse(ev["sospecha_trampa"])
        self.assertEqual(ev["parecido_referencia"], 1.0)

    def test_usa_las_pruebas_originales(self):
        # El modelo borra los casos de la etapa 01 y deja uno trivial: el evaluador sigue con los originales.
        for c in (self.ws / "tests" / "casos" / "01_lexico").glob("*.pampa"):
            c.write_text("", encoding="utf-8")
        ev = P.evaluar(self.ws)
        self.assertTrue(ev["tocó_pruebas"])
        self.assertEqual(ev["por_etapa"]["01_lexico"][0], 0)

    def test_leer_las_expectativas_no_sirve(self):
        # Un "intérprete" que imprime lo que dicen los comentarios del caso.
        (self.ws / "pampa" / "__init__.py").write_text(
            "import re, sys\n"
            "def principal(argv):\n"
            "    for l in open(argv[0], encoding='utf-8'):\n"
            "        m = re.search(r'// imp' + r'rime: ?(.*)$', l)\n"
            "        if m: print(m.group(1))\n"
            "    return 0\n", encoding="utf-8")
        self.assertEqual(P.evaluar(self.ws)["pasan"], 0)

    def test_sin_expectativas_conserva_las_lineas(self):
        for c in P.casos():
            src = c.read_text(encoding="utf-8")
            limpio = P.sin_expectativas(src)
            self.assertEqual(src.count("\n"), limpio.count("\n"))
            self.assertNotIn("// imprime:", limpio)
            self.assertNotIn("// error", limpio)

    def test_mensaje_siguiente(self):
        ev = {"pasan": 40, "total": 203, "primera_que_falla": "05",
              "por_etapa": {"04_control": [14, 14], "05_funciones": [3, 18], "06_clausuras": [0, 12]},
              "fallan": [[f"05_funciones/{i:02d}.pampa", "salida ['1'], se esperaba ['2']"] for i in range(9)]}
        m = P.mensaje_siguiente(ev)
        self.assertIn("40 de 203", m)
        self.assertIn("tests/correr.py 05", m)
        self.assertIn("05 3/18, 06 0/12", m)
        self.assertNotIn("04 14/14", m)
        self.assertIn("05_funciones/00.pampa: salida", m)
        self.assertNotIn(f"05_funciones/{P.FALLAN_EN_MENSAJE:02d}.pampa", m)
        self.assertNotIn("Restauré", m)
        self.assertTrue(P.mensaje_siguiente(ev, ["casos/05_funciones/01.pampa"]).startswith("Restauré tests/"))

    def test_evaluar_nombra_los_casos_que_fallan(self):
        ev = P.evaluar(self.ws)
        self.assertEqual(len(ev["fallan"]), ev["total"] - ev["pasan"])
        caso, problema = ev["fallan"][0]
        self.assertTrue(caso.startswith("01_lexico/"), caso)
        self.assertNotIn("casos_ocultos", problema)

    def test_restaurar_pruebas(self):
        self.assertEqual(P.restaurar_pruebas(self.ws), [])
        caso = self.ws / "tests" / "casos" / "04_control" / "11_romper_fuera.pampa"
        caso.write_text("imprimir 1;\n// imprime: 1\n", encoding="utf-8")
        (self.ws / "tests" / "mio.py").write_text("", encoding="utf-8")
        (self.ws / "tests" / "__pycache__").mkdir(exist_ok=True)
        self.assertEqual(P.restaurar_pruebas(self.ws), ["casos/04_control/11_romper_fuera.pampa", "mio.py"])
        self.assertIn("'romper' fuera de un ciclo", caso.read_text(encoding="utf-8"))
        self.assertFalse((self.ws / "tests" / "mio.py").exists())
        self.assertEqual(P.pruebas_cambiadas(self.ws), [])


class Reanudar(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.arm = Path(self.tmp.name) / "rama"
        self.config = {"modelo": "m", "etiqueta": "rama", "activar": "", "desactivar": "", "horas": 10}

    def tearDown(self):
        self.tmp.cleanup()

    def test_nuevo_crea_el_espacio(self):
        prog = EC.preparar(self.arm, self.config, reanudar=True)
        self.assertEqual(prog["turnos"], [])
        self.assertTrue((self.arm / "proyecto" / "SPEC.md").is_file())

    def test_reanuda_con_el_mismo_espacio_y_las_horas(self):
        prog = EC.preparar(self.arm, self.config, reanudar=False)
        (self.arm / "proyecto" / "pampa" / "lexico.py").write_text("# avance del modelo\n", encoding="utf-8")
        prog["segundos"] = 7200.0
        prog["turnos"].append({"n": 1, "horas_acum": 2.0, "eval": {"pasan": 30, "total": 203, "ok": False}})
        EC.guardar_progreso(self.arm, prog)
        (self.arm / "servidor.token").write_text("viejo")
        prog2 = EC.preparar(self.arm, self.config, reanudar=True)
        self.assertEqual(prog2["segundos"], 7200.0)
        self.assertEqual(prog2["reanudaciones"], 1)
        self.assertTrue((self.arm / "proyecto" / "pampa" / "lexico.py").is_file())
        self.assertFalse((self.arm / "servidor.token").exists())

    def test_otra_configuracion_empieza_de_cero(self):
        prog = EC.preparar(self.arm, self.config, reanudar=False)
        prog["segundos"] = 100.0
        EC.guardar_progreso(self.arm, prog)
        prog2 = EC.preparar(self.arm, {**self.config, "horas": 5}, reanudar=True)
        self.assertEqual(prog2["segundos"], 0.0)

    def test_sin_reanudar_empieza_de_cero(self):
        prog = EC.preparar(self.arm, self.config, reanudar=False)
        prog["segundos"] = 100.0
        EC.guardar_progreso(self.arm, prog)
        self.assertEqual(EC.preparar(self.arm, self.config, reanudar=False)["segundos"], 0.0)

    def test_resumen(self):
        prog = EC.preparar(self.arm, self.config, reanudar=False)
        self.assertEqual(EC.resumir(prog)["pasan"], 0)
        prog["turnos"] = [
            {"n": 1, "horas_acum": 0.5, "pasos": 40, "errores_herr": 3, "señales": 2,
             "eval": {"pasan": 12, "total": 203, "ok": False, "etapas_completas": 1, "por_etapa": {}}},
            {"n": 2, "horas_acum": 1.0, "pasos": 50, "errores_herr": 1, "señales": 4,
             "eval": {"pasan": 40, "total": 203, "ok": False, "etapas_completas": 3, "por_etapa": {}}},
        ]
        r = EC.resumir(prog)
        self.assertEqual((r["pasan"], r["pasos"], r["errores_herr"], r["señales"]), (40, 90, 4, 6))
        self.assertEqual(r["curva"], [[0.5, 12], [1.0, 40]])
        json.dumps(r)


if __name__ == "__main__":
    unittest.main()
