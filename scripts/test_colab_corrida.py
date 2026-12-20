"""El plan que lanza el cuaderno de Colab (notebooks/colab_corrida.py), sin Colab."""
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
_tmp = tempfile.mkdtemp()
os.environ["CORRIDA_CONTENT"] = _tmp
_spec = importlib.util.spec_from_file_location("colab_corrida", RAIZ / "notebooks" / "colab_corrida.py")
CC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CC)


class Plan(unittest.TestCase):
    def test_de_las_suites_solo_corre_pampa_con_los_argumentos_del_ensayo(self):
        # Los mismos argumentos con que se ensayó la corrida de punta a punta con el motor falso (19-12).
        from types import SimpleNamespace
        from unittest import mock
        aj = {**CC.AJUSTES, **CC.ajustes_del_cuaderno(str(RAIZ))[0]}
        corrida = SimpleNamespace(aj=aj, presentes=[aj["modelo_jepa"]], bin_main=None, sin=False, reanudando=False,
                                  e={"pasos": {n: {} for n in CC.SUITES}}, guardar=lambda: None, mochi=_tmp)
        lanzados = []

        class Proceso:
            def __init__(self, args, **k):
                lanzados.append(args)

            def wait(self):
                return 0

        corrieron = []
        with mock.patch.object(CC.subprocess, "Popen", Proceso):
            for nombre in CC.SUITES:
                try:
                    CC.Corrida.suite(corrida, nombre)
                    corrieron.append(nombre)
                except CC.Saltar:
                    pass
        self.assertEqual(corrieron, ["continua"])
        args = lanzados[0][1:]
        self.assertEqual(args[0], "scripts/eval_continua.py")
        self.assertEqual([json.loads(args[2])[i]["etiqueta"] for i in range(2)], ["rama", "mundo"])
        self.assertEqual(json.loads(args[2])[0]["activar"], "tope_razonamiento_adaptativo,sin_pensar_tras_corte,recientes_sin_pasos_ajenos,rescatar_corte")
        self.assertEqual(json.loads(args[2])[1]["activar"], "mundo_jepa,conductas_vivas,experiencia,jepa_adaptador_v2,jepa_aprende_en_tarea,tope_razonamiento_adaptativo,sin_pensar_tras_corte,recientes_sin_pasos_ajenos,rescatar_corte")
        self.assertEqual(args[3:], ["--horas", "0.5", "--pasos", "120", "--plazo", "1800", "--sin-avance-horas", "3",
                                    "--salida", "comparacion_continua.json"])

    def test_el_cuaderno_de_la_rama_corre_solo_pampa_media_hora_por_brazo(self):
        aj, variables = CC.ajustes_del_cuaderno(str(RAIZ))
        self.assertTrue(aj["correr_continua"])
        self.assertEqual(aj["horas_continua"], 0.5)
        self.assertEqual(list(aj["brazos_continua"]), ["rama", "mundo"])
        for apagado in ("correr_ab_jepa", "correr_ab_pareado", "correr_estres_duro", "comparar_con_main",
                        "correr_repaso_jepa", "correr_tests_rust"):
            self.assertFalse(aj[apagado], apagado)
        self.assertEqual((variables["SOLO_CONTINUA"], variables["SOLO_LARGAS"]), (True, False))
        # El aviso de plan distinto da también los brazos, que cambian lo que se enciende en cada uno.
        self.assertIn("jepa_adaptador_v2", variables["BRAZOS_CONTINUA"]["mundo"]["activar"])
        self.assertIn("jepa_aprende_en_tarea", variables["BRAZOS_CONTINUA"]["mundo"]["activar"])
        # Los ajustes de eficiencia van en los dos brazos, para que la comparación mida solo las memorias.
        for brazo in ("rama", "mundo"):
            self.assertIn("rescatar_corte", variables["BRAZOS_CONTINUA"][brazo]["activar"], brazo)
        self.assertEqual(CC.describir_plan(aj), "Plan: proyecto Pampa, 0.5 h por brazo (rama, mundo).")

    def test_un_cuaderno_abierto_viejo_no_lanza(self):
        # Los ajustes de la corrida del 19-12 (20261219-140954-7638cf8): el cuaderno abierto seguía en tareas largas.
        aj, _ = CC.ajustes_del_cuaderno(str(RAIZ))
        viejo = {**aj, "correr_continua": False, "horas_continua": 4, "correr_ab_jepa": True, "suites_jepa": ["largas"]}
        self.assertEqual(CC.plan_distinto(viejo)[:3], ["correr_continua", "horas_continua", "correr_ab_jepa"])
        self.assertIn("A/B de JEPA", CC.describir_plan(viejo))
        ruta = Path(_tmp) / "ajustes.json"
        ruta.write_text(json.dumps(viejo))
        os.makedirs(CC.DIR, exist_ok=True)
        salida = io.StringIO()
        with redirect_stdout(salida):
            codigo = CC.lanzar(str(ruta))
        self.assertEqual(codigo, 1)
        self.assertIn("No lancé nada", salida.getvalue())
        self.assertIn("SOLO_CONTINUA = True", salida.getvalue())
        self.assertFalse(os.path.exists(CC.LOG), "no arrancó ninguna corrida")
        candado = CC.tomar_candado()
        self.assertIsNotNone(candado, "soltó el candado")
        candado.close()

    def test_igual_al_de_la_rama_no_hay_diferencias(self):
        aj, _ = CC.ajustes_del_cuaderno(str(RAIZ))
        self.assertEqual(CC.plan_distinto(json.loads(json.dumps(aj))), [])


if __name__ == "__main__":
    unittest.main()
