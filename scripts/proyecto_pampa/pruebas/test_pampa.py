import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correr  # noqa: E402


class Etapas(unittest.TestCase):
    pass


def hacer(etapa):
    def prueba(self):
        for caso in correr.casos(etapa):
            with self.subTest(caso=caso.name):
                ok, motivo = correr.correr_caso(caso)
                self.assertTrue(ok, motivo)
    return prueba


for d in sorted(correr.CASOS.iterdir()):
    if d.is_dir():
        setattr(Etapas, f"test_{d.name}", hacer(d.name))
