import unittest

import eval_ab_largas as L


def falso(duracion_por_tarea: float, llamadas: list):
    """Un `correr` que no toca el harness: cada ronda son 8 tareas de `duracion_por_tarea` segundos."""
    hechas: dict[str, list] = {}

    def correr(b, rondas, reanudar):
        llamadas.append((b["etiqueta"], rondas, reanudar))
        res = hechas.setdefault(b["etiqueta"], [])
        for k in range(len(res) // 8 + 1, rondas + 1):
            res += [{"ronda": k, "duracion_s": duracion_por_tarea} for _ in range(8)]
        return {"etiqueta": b["etiqueta"], "resultados": list(res)}

    return correr


class Pruebas(unittest.TestCase):
    BRAZOS = [{"etiqueta": "rama"}, {"etiqueta": "mundo"}]

    def test_se_turnan_y_paran_cuando_no_cabe_otra_ronda(self):
        llamadas = []
        # Cada ronda de los dos brazos tarda 16 × 100 s; en 1 h caben 2 (3200 s) y la 3.ª ya no (4800 s).
        comp = L.turnar_rondas(self.BRAZOS, 10, 3600, False, falso(100, llamadas))
        self.assertEqual(llamadas, [("rama", 1, False), ("mundo", 1, False), ("rama", 2, True), ("mundo", 2, True)])
        self.assertEqual({k: len(v["resultados"]) for k, v in comp.items()}, {"rama": 16, "mundo": 16})

    def test_rondas_es_el_tope(self):
        llamadas = []
        L.turnar_rondas(self.BRAZOS, 3, 10**9, True, falso(1, llamadas))
        self.assertEqual([r for _, r, _ in llamadas], [1, 1, 2, 2, 3, 3])
        self.assertTrue(all(re for _, _, re in llamadas))


if __name__ == "__main__":
    unittest.main()
