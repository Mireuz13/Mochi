import math, random, unittest
import ab_secuencial as A


class Pruebas(unittest.TestCase):
    def test_cota_por_par_y_sin_datos(self):
        r = A.evalores([])
        self.assertEqual(r["decision"], "seguir")
        # el máximo crecimiento por par es 1 + 0,5·1
        r = A.evalores([(0, 12, 12)] * 5)
        self.assertLessEqual(r["e_gana"], 1.5 ** 5 + 1e-9)

    def test_promueve_mejora_consistente_y_aborta_perdida_consistente(self):
        self.assertEqual(A.evalores([(6, 12, 12)] * 12)["decision"], "promover")
        self.assertEqual(A.evalores([(12, 6, 12)] * 12)["decision"], "abortar_futilidad")

    def test_catastrofe_bloquea_promocion(self):
        r = A.evalores([(6, 12, 12)] * 12 + [(12, 0, 12)])
        self.assertNotEqual(r["decision"], "promover")

    def test_lambda_predecible(self):
        # λ_i solo depende de pares anteriores: cambiar el último par no cambia la traza previa
        a = A.evalores([(6, 9, 12), (6, 8, 12), (6, 12, 12)])["traza"][:2]
        b = A.evalores([(6, 9, 12), (6, 8, 12), (6, 0, 12)])["traza"][:2]
        self.assertEqual(a, b)

    def test_validez_bajo_hipotesis_nula(self):
        # sin diferencia real (d simétrico), la tasa de "promover" mirando tras cada par debe quedar ≤ 1/10 (Ville)
        rng, falsos = random.Random(7), 0
        for _ in range(2000):
            pares = [(6, 6 + rng.choice([-3, -1, 0, 1, 3]), 12) for _ in range(30)]
            e, d = 1.0, []
            for x, y, m in pares:
                di = (y - x) / m
                e *= 1 + A._lambda(d, 1.0) * di
                d.append(di)
                if e >= 10:
                    falsos += 1
                    break
        self.assertLess(falsos / 2000, 0.10)

    def test_p_evol_asimetrico(self):
        base = A.p_evol([70, 70], 70, 100, 100, 126, 126)
        # más rápido con la misma calidad: leve bono; más llamadas: castigo; más rápido no rescata una caída
        self.assertGreater(A.p_evol([70, 70], 70, 50, 100, 126, 126), base)
        self.assertLess(A.p_evol([66, 70], 70, 100, 100, 315, 126), base)
        self.assertLess(A.p_evol([60, 60], 70, 10, 100, 126, 126), base)
        self.assertAlmostEqual(A.p_evol([70], 70, 100, 100, 315, 126), 70 * math.exp(-0.2 * math.log(2.5)), 6)


if __name__ == "__main__":
    unittest.main()
