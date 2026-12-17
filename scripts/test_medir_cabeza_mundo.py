import unittest

import medir_cabeza_mundo as m


def fila(tarea, grupo, firma, gano, casos=2):
    return {"tarea": tarea, "intento": {"grupo": grupo, "firma": firma, "gano": gano, "dirigido": True,
                                         "casos": casos, "sin_ganar": 0, "ediciones": 1, "bloque": 1}}


class Medir(unittest.TestCase):
    def test_la_creencia_del_grupo_ordena_mejor_que_la_constante(self):
        filas = []
        for t in range(10):
            # El grupo «facil» casi siempre se arregla; el «duro», nunca.
            filas += [fila(f"t{t}", "facil", "salida_distinta", True), fila(f"t{t}", "duro", "se_cae", False)]
        r = m.medir(filas)
        self.assertEqual(r["constante"]["auc"], 0.5)
        self.assertGreater(r["prior + grupo (producción)"]["auc"], 0.9)
        self.assertLess(r["prior + grupo (producción)"]["log_loss"], r["constante"]["log_loss"])


if __name__ == "__main__":
    unittest.main()
