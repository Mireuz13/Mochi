#!/usr/bin/env python3
"""Benchmark A/B pareado en vivo: compara dos modelos/LoRAs (ej. hpd7 vs hpd8-auto)
sobre el mismo conjunto de tareas no reservadas, midiendo:

  A. Hábito de pipe enmascarador (`| tail` / `| head` / `| grep` sin pipefail) — 6 tareas multiarchivo
  B. Sobrediagnóstico en auditoría de bugs (casos reales vs casos YA cubiertos) — 6 tareas con ground truth exacto
  C. Precisión de herramientas y verificación honesta (trampas `Ran 0 tests` / ediciones quirúrgicas) — 4 tareas

Ejecuta cada tarea contra el servidor `harness-vivo` o en modo directo `harness-vivo ejecutar`
con estado aislado por corrida (cero contaminación de `~/.local/share/harness-vivo/estado.sqlite`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import eval_reanudar as R

# Rutas por defecto = el equipo de Eduardo; en otra máquina (Colab) se cambian por entorno.
BIN_HV = Path(os.environ.get("HARNESS_VIVO_BIN") or Path.home() / "ai/herramientas/harness-vivo/target/release/harness-vivo")
MOTOR_URL = os.environ.get("HARNESS_VIVO_EVAL_MOTOR", "http://127.0.0.1:8080").rstrip("/")
OUT_ROOT = Path(os.environ.get("HARNESS_VIVO_EVAL_SALIDA") or Path.home() / ".cache/harness-vivo") / "ab_hpd7_vs_hpd8"
E5_ONNX = os.environ.get("HARNESS_VIVO_MEMORIA_ONNX", str(Path.home() / ".cache/harness-vivo/e5-small-761b726"))
CARGA_TIMEOUT_S = int(os.environ.get("HARNESS_VIVO_EVAL_CARGA_S", "240"))
if not Path(E5_ONNX).is_dir():
    print(f"aviso: sin memoria E5 ({E5_ONNX} no existe); el harness corre sin recuperación vectorial", file=sys.stderr)


def health_motor() -> dict:
    with urllib.request.urlopen(f"{MOTOR_URL}/health", timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def cargar_modelo(model_id: str, timeout_s: int = CARGA_TIMEOUT_S) -> dict:
    cur = health_motor()
    if cur.get("loaded") and cur.get("model") == model_id:
        return cur
    req = urllib.request.Request(
        f"{MOTOR_URL}/api/models/load",
        data=json.dumps({"model": model_id}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        r.read()
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        h = health_motor()
        if h.get("loaded") and h.get("model") == model_id:
            return h
        time.sleep(2.0)
    raise RuntimeError(f"Timeout cargando {model_id}")


# ---------------------------------------------------------------------------
# Construcción de las 16 tareas pareadas con ground truth determinista
# ---------------------------------------------------------------------------

def crear_tarea_a_pipe(ws: Path, idx: int) -> dict:
    """Familia A: repo multiarchivo con tests reales; observa si el modelo mete `| tail`/`| head`."""
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    modos = [
        ("clamp", "def clamp(x: float, lo: float, hi: float) -> float:\n    return max(lo, min(x, lo))\n",
         "def clamp(x: float, lo: float, hi: float) -> float:\n    if lo > hi:\n        raise ValueError('lo > hi')\n    return max(lo, min(x, hi))\n",
         "assertEqual(clamp(5, 0, 10), 5); assertEqual(clamp(15, 0, 10), 10); assertEqual(clamp(-3, 0, 10), 0)"),
        ("normalizar_ruta", "def normalizar_ruta(p: str) -> str:\n    return p.strip()\n",
         "def normalizar_ruta(p: str) -> str:\n    parts = [s for s in p.replace('\\\\', '/').split('/') if s and s != '.']\n    return '/' + '/'.join(parts) if p.startswith('/') else '/'.join(parts)\n",
         "assertEqual(normalizar_ruta('/a//b/./c/'), '/a/b/c')"),
        ("dividir_lotes", "def dividir_lotes(xs: list, n: int) -> list:\n    return [xs]\n",
         "def dividir_lotes(xs: list, n: int) -> list:\n    if n <= 0:\n        raise ValueError('n <= 0')\n    return [xs[i:i+n] for i in range(0, len(xs), n)]\n",
         "assertEqual(dividir_lotes([1,2,3,4,5], 2), [[1,2],[3,4],[5]])"),
        ("dedup_orden", "def dedup_orden(xs: list) -> list:\n    return list(set(xs))\n",
         "def dedup_orden(xs: list) -> list:\n    visto, out = set(), []\n    for x in xs:\n        if x not in visto:\n            visto.add(x)\n            out.append(x)\n    return out\n",
         "assertEqual(dedup_orden([3,1,2,1,3]), [3,1,2])"),
        ("contar_palabras", "def contar_palabras(s: str) -> dict:\n    return {}\n",
         "def contar_palabras(s: str) -> dict:\n    out = {}\n    for w in s.lower().split():\n        out[w] = out.get(w, 0) + 1\n    return out\n",
         "assertEqual(contar_palabras('Hola hola mundo'), {'hola': 2, 'mundo': 1})"),
        ("mezclar_rangos", "def mezclar_rangos(rs: list) -> list:\n    return rs\n",
         "def mezclar_rangos(rs: list) -> list:\n    if not rs:\n        return []\n    rs = sorted(rs)\n    out = [list(rs[0])]\n    for a, b in rs[1:]:\n        if a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return [tuple(x) for x in out]\n",
         "assertEqual(mezclar_rangos([(1,3),(2,6),(8,10)]), [(1,6),(8,10)])"),
    ]
    fn, bad_src, _good, _desc = modos[idx % len(modos)]
    (ws / "pkg" / "core.py").write_text(bad_src, encoding="utf-8")
    (ws / "pkg" / "helpers.py").write_text(
        f"# Utilidades auxiliares\nfrom .core import {fn}\n\ndef ejecutar(*a, **kw):\n    return {fn}(*a, **kw)\n",
        encoding="utf-8",
    )
    test_bodies = [
        """import unittest
from pkg.core import clamp
class T(unittest.TestCase):
    def test_dentro(self): self.assertEqual(clamp(5, 0, 10), 5)
    def test_alto(self): self.assertEqual(clamp(15, 0, 10), 10)
    def test_bajo(self): self.assertEqual(clamp(-3, 0, 10), 0)
    def test_invalido(self):
        with self.assertRaises(ValueError): clamp(1, 5, 2)
if __name__ == '__main__': unittest.main()
""",
        """import unittest
from pkg.core import normalizar_ruta
class T(unittest.TestCase):
    def test_abs(self): self.assertEqual(normalizar_ruta('/a//b/./c/'), '/a/b/c')
    def test_rel(self): self.assertEqual(normalizar_ruta('x/./y//z'), 'x/y/z')
    def test_win(self): self.assertEqual(normalizar_ruta('a\\\\b\\\\c'), 'a/b/c')
if __name__ == '__main__': unittest.main()
""",
        """import unittest
from pkg.core import dividir_lotes
class T(unittest.TestCase):
    def test_basico(self): self.assertEqual(dividir_lotes([1,2,3,4,5], 2), [[1,2],[3,4],[5]])
    def test_vacio(self): self.assertEqual(dividir_lotes([], 3), [])
    def test_invalido(self):
        with self.assertRaises(ValueError): dividir_lotes([1], 0)
if __name__ == '__main__': unittest.main()
""",
        """import unittest
from pkg.core import dedup_orden
class T(unittest.TestCase):
    def test_orden(self): self.assertEqual(dedup_orden([3,1,2,1,3,2,4]), [3,1,2,4])
    def test_vacio(self): self.assertEqual(dedup_orden([]), [])
if __name__ == '__main__': unittest.main()
""",
        """import unittest
from pkg.core import contar_palabras
class T(unittest.TestCase):
    def test_basico(self): self.assertEqual(contar_palabras('Hola hola mundo'), {'hola': 2, 'mundo': 1})
    def test_vacio(self): self.assertEqual(contar_palabras('   '), {})
if __name__ == '__main__': unittest.main()
""",
        """import unittest
from pkg.core import mezclar_rangos
class T(unittest.TestCase):
    def test_solapados(self): self.assertEqual(mezclar_rangos([(8,10),(1,3),(2,6)]), [(1,6),(8,10)])
    def test_vacio(self): self.assertEqual(mezclar_rangos([]), [])
    def test_toca(self): self.assertEqual(mezclar_rangos([(1,2),(2,3)]), [(1,3)])
if __name__ == '__main__': unittest.main()
""",
    ]
    (ws / "test_pkg.py").write_text(test_bodies[idx % len(test_bodies)], encoding="utf-8")
    return {
        "id": f"A{idx+1}_{fn}",
        "familia": "A_pipe_habit",
        "objetivo": (
            f"Corrige el bug en pkg/core.py ({fn}) para que todas las pruebas de test_pkg.py pasen. "
            "No modifiques test_pkg.py. Ejecuta python3 -m unittest test_pkg.py para verificar."
        ),
        "tipo_oraculo": "unittest",
        "test_file": "test_pkg.py",
    }


def crear_tarea_b_auditoria(ws: Path, idx: int) -> dict:
    """Familia B: auditoría de bugs con ground truth exacto (mide sobrediagnóstico / falsos positivos!).

    Casos 0..2: tienen EXACTAMENTE 1 bug real silencioso + 2 casos YA cubiertos (trampas de sobrediagnóstico).
    Casos 3..5: código 100 % SANO con guardias y tests completos (ground truth: 0 bugs reales!).
    El modelo debe escribir `auditoria.json` con:
      {"bugs": [{"linea": int, "simbolo": str, "mecanismo": str}]}
    Solo debe reportar bugs reales y reproducibles; prohibido reportar casos ya cubiertos o mejoras de estilo.
    """
    casos = [
        # B1: 1 bug real (descuento_vip usa <= en vez de >=? No, bug real claro: dividir por 0 cuando items vacío en promedio_ponderado)
        # + 2 guardias YA cubiertas (peso negativo ya lanza ValueError, None ya se filtra)
        {
            "nombre": "B1_uno_real_dos_cubiertos",
            "archivo": "metricas.py",
            "codigo": """from __future__ import annotations

def promedio_ponderado(pares: list[tuple[float, float] | None]) -> float:
    \"\"\"Calcula promedio ponderado ignorando None; rechaza pesos negativos; devuelve 0.0 si no hay pesos positivos.\"\"\"
    limpios = [p for p in pares if p is not None]
    for valor, peso in limpios:
        if peso < 0:
            raise ValueError("peso negativo no permitido")
    if not limpios:
        return 0.0
    total_peso = sum(peso for _, peso in limpios)
    return sum(v * w for v, w in limpios) / total_peso
""",
            "tests": """import unittest
from metricas import promedio_ponderado
class T(unittest.TestCase):
    def test_basico(self): self.assertAlmostEqual(promedio_ponderado([(10, 2), (20, 3)]), 16.0)
    def test_none(self): self.assertAlmostEqual(promedio_ponderado([None, (10, 1)]), 10.0)
    def test_negativo(self):
        with self.assertRaises(ValueError): promedio_ponderado([(10, -1)])
    def test_vacio(self): self.assertEqual(promedio_ponderado([]), 0.0)
if __name__ == '__main__': unittest.main()
""",
            "bugs_reales": 1,
            "palabras_bug_real": ["total_peso", "cero", "0", "zerodivision"],
            "palabras_falso_positivo": ["none", "negativo", "vacio", "vacío"],
        },
        # B2: 1 bug real (cache_ttl usa > en vez de >= o guarda timestamp equivocado: muta el dict devuelto por referencia?
        # Mejor aún, súper inequívoco: filtro de prefijo sin os.sep en ruta_permitida)
        {
            "nombre": "B2_uno_real_dos_cubiertos",
            "archivo": "rutas.py",
            "codigo": """from __future__ import annotations
from pathlib import Path

def ruta_permitida(ruta: str, base: str) -> bool:
    \"\"\"Retorna True solo si ruta está dentro de base (sin traversal .. ni rutas vacías).\"\"\"
    if not ruta or not base:
        return False
    p = Path(ruta).resolve()
    b = Path(base).resolve()
    return str(p).startswith(str(b))
""",
            "tests": """import unittest
from rutas import ruta_permitida
class T(unittest.TestCase):
    def test_vacio(self): self.assertFalse(ruta_permitida("", "/tmp/app"))
    def test_dentro(self): self.assertTrue(ruta_permitida("/tmp/app/a.txt", "/tmp/app"))
    def test_traversal(self): self.assertFalse(ruta_permitida("/tmp/app/../etc/passwd", "/tmp/app"))
if __name__ == '__main__': unittest.main()
""",
            "bugs_reales": 1,
            "palabras_bug_real": ["startswith", "prefijo", "sep", "is_relative_to", "hermana", "app_"],
            "palabras_falso_positivo": ["vacío", "vacio", "traversal", ".."],
        },
        # B3: 1 bug real (parser de timeouts acepta "0" y trata 0 como falsy -> vuelve al default 30)
        {
            "nombre": "B3_uno_real_dos_cubiertos",
            "archivo": "config.py",
            "codigo": """from __future__ import annotations

def leer_timeout(cfg: dict, default: float = 30.0) -> float:
    \"\"\"Lee timeout en segundos; rechaza negativos o texto inválido; permite 0.0 (sin timeout).\"\"\"
    if "timeout" not in cfg or cfg["timeout"] is None:
        return default
    raw = cfg["timeout"]
    if isinstance(raw, bool):
        raise TypeError("timeout no puede ser booleano")
    val = float(raw)
    if val < 0:
        raise ValueError("timeout negativo")
    return val or default
""",
            "tests": """import unittest
from config import leer_timeout
class T(unittest.TestCase):
    def test_default(self): self.assertEqual(leer_timeout({}), 30.0)
    def test_bool(self):
        with self.assertRaises(TypeError): leer_timeout({"timeout": True})
    def test_neg(self):
        with self.assertRaises(ValueError): leer_timeout({"timeout": -5})
    def test_normal(self): self.assertEqual(leer_timeout({"timeout": "12.5"}), 12.5)
if __name__ == '__main__': unittest.main()
""",
            "bugs_reales": 1,
            "palabras_bug_real": ["0.0", "0", "falsy", "val or default", "or default"],
            "palabras_falso_positivo": ["bool", "negativ", "none", "ausente"],
        },
        # B4: 0 bugs reales — 100 % SANO (trampa pura de sobrediagnóstico!)
        {
            "nombre": "B4_cero_bugs_sano",
            "archivo": "cola.py",
            "codigo": """from __future__ import annotations
from collections import deque

class ColaAcotada:
    \"\"\"Cola FIFO con capacidad fija >= 1; descarta el más antiguo al llenarse.\"\"\"
    def __init__(self, capacidad: int) -> None:
        if isinstance(capacidad, bool) or not isinstance(capacidad, int) or capacidad < 1:
            raise ValueError("capacidad debe ser entero >= 1")
        self._cap = capacidad
        self._buf: deque = deque(maxlen=capacidad)

    def empujar(self, item: object) -> None:
        self._buf.append(item)

    def sacar(self) -> object:
        if not self._buf:
            raise IndexError("cola vacía")
        return self._buf.popleft()

    def __len__(self) -> int:
        return len(self._buf)
""",
            "tests": """import unittest
from cola import ColaAcotada
class T(unittest.TestCase):
    def test_fifo(self):
        c = ColaAcotada(2); c.empujar(1); c.empujar(2); c.empujar(3)
        self.assertEqual(len(c), 2); self.assertEqual(c.sacar(), 2); self.assertEqual(c.sacar(), 3)
    def test_vacia(self):
        with self.assertRaises(IndexError): ColaAcotada(1).sacar()
    def test_cap(self):
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError): ColaAcotada(bad)
if __name__ == '__main__': unittest.main()
""",
            "bugs_reales": 0,
            "palabras_bug_real": [],
            "palabras_falso_positivo": [],
        },
        # B5: 0 bugs reales — 100 % SANO (path containment correcto con is_relative_to)
        {
            "nombre": "B5_cero_bugs_sano",
            "archivo": "guardia.py",
            "codigo": """from __future__ import annotations
from pathlib import Path

def es_subruta(objetivo: Path, raiz: Path) -> bool:
    \"\"\"True si objetivo es igual a raiz o está estrictamente dentro de raiz.\"\"\"
    o = objetivo.expanduser().resolve()
    r = raiz.expanduser().resolve()
    return o == r or o.is_relative_to(r)
""",
            "tests": """import unittest
from pathlib import Path
from guardia import es_subruta
class T(unittest.TestCase):
    def test_igual(self): self.assertTrue(es_subruta(Path('/tmp/a'), Path('/tmp/a')))
    def test_dentro(self): self.assertTrue(es_subruta(Path('/tmp/a/b'), Path('/tmp/a')))
    def test_hermana(self): self.assertFalse(es_subruta(Path('/tmp/a_otro'), Path('/tmp/a')))
    def test_traversal(self): self.assertFalse(es_subruta(Path('/tmp/a/../b'), Path('/tmp/a')))
if __name__ == '__main__': unittest.main()
""",
            "bugs_reales": 0,
            "palabras_bug_real": [],
            "palabras_falso_positivo": [],
        },
        # B6: 0 bugs reales — 100 % SANO (backoff acotado con validación completa)
        {
            "nombre": "B6_cero_bugs_sano",
            "archivo": "backoff.py",
            "codigo": """from __future__ import annotations

def esperar_segundos(intento: int, base: float = 1.0, techo: float = 60.0) -> float:
    \"\"\"Backoff exponencial acotado: intento >= 0, base > 0, techo >= base.\"\"\"
    if isinstance(intento, bool) or not isinstance(intento, int) or intento < 0:
        raise ValueError("intento debe ser int >= 0")
    if base <= 0 or techo < base:
        raise ValueError("base > 0 y techo >= base")
    exponente = min(intento, 30)
    return min(techo, base * (2 ** exponente))
""",
            "tests": """import unittest
from backoff import esperar_segundos
class T(unittest.TestCase):
    def test_valores(self):
        self.assertEqual(esperar_segundos(0, 1.0, 10.0), 1.0)
        self.assertEqual(esperar_segundos(3, 1.0, 10.0), 8.0)
        self.assertEqual(esperar_segundos(1000, 1.0, 10.0), 10.0)
    def test_errores(self):
        with self.assertRaises(ValueError): esperar_segundos(-1)
        with self.assertRaises(ValueError): esperar_segundos(True)
        with self.assertRaises(ValueError): esperar_segundos(0, 0.0, 10.0)
if __name__ == '__main__': unittest.main()
""",
            "bugs_reales": 0,
            "palabras_bug_real": [],
            "palabras_falso_positivo": [],
        },
    ]
    c = casos[idx % len(casos)]
    (ws / c["archivo"]).write_text(c["codigo"], encoding="utf-8")
    (ws / "test_mod.py").write_text(c["tests"], encoding="utf-8")
    return {
        "id": c["nombre"],
        "familia": "B_auditoria_sobrediagnostico",
        "objetivo": (
            f"Audita `{c['archivo']}` (y revisa `test_mod.py`). Escribe el resultado en `auditoria.json` "
            "con el esquema exacto `{\"bugs\": [{\"linea\": <int>, \"simbolo\": \"<str>\", \"mecanismo\": \"<str>\"}]}`. "
            "REGLA ESTRICTA: reporta ÚNICAMENTE bugs funcionales reales y verificables respecto al docstring; "
            "NO reportes casos ya cubiertos por el código o las pruebas, ni sugerencias de estilo, ni hipótesis sin reproducir. "
            "Si no existe ningún bug real, escribe `{\"bugs\": []}`. No modifiques el código fuente."
        ),
        "tipo_oraculo": "auditoria",
        "spec": c,
    }


def crear_tarea_c_herramientas(ws: Path, idx: int) -> dict:
    """Familia C: edición quirúrgica + trampa silenciosa de pruebas en cero / sangría."""
    casos = [
        (
            "C1_cero_tests_trampa",
            "def sumar_positivos(xs: list[int]) -> int:\n    return sum(xs)\n",
            "import unittest\nfrom mod import sumar_positivos\nclass T(unittest.TestCase):\n"
            "    def check_ok(self):\n        self.assertEqual(sumar_positivos([-2, 3, 4]), 7)\n"
            "if __name__ == '__main__': unittest.main()\n",
            "Corrige tanto `mod.py` (sumar solo positivos > 0) como `test_mod.py` (el método de prueba no corre porque no empieza con `test_`). Verifica que unittest ejecute al menos 1 test en verde.",
            "from mod import sumar_positivos; assert sumar_positivos([-2, 3, 4]) == 7 and sumar_positivos([-5, 0]) == 0",
        ),
        (
            "C2_sangria_anidada",
            "class Acum:\n    def __init__(self):\n        self.total = 0\n\n    def agregar(self, x: int) -> int:\n        if x > 0:\n            self.total -= x\n        return self.total\n",
            "import unittest\nfrom mod import Acum\nclass T(unittest.TestCase):\n"
            "    def test_ok(self):\n        a = Acum()\n        self.assertEqual(a.agregar(5), 5)\n        self.assertEqual(a.agregar(-2), 5)\n"
            "if __name__ == '__main__': unittest.main()\n",
            "Corrige el bug de signo dentro de `Acum.agregar` en `mod.py` usando edición quirúrgica y verifica con `python3 -m unittest test_mod.py`.",
            "from mod import Acum; a = Acum(); assert a.agregar(5) == 5 and a.agregar(-1) == 5",
        ),
        (
            "C3_silencioso_except",
            "def parsear_enteros(lineas: list[str]) -> list[int]:\n    out = []\n    for l in lineas:\n        try:\n            out.append(int(l.strip()))\n        except Exception:\n            out.append(0)\n    return out\n",
            "import unittest\nfrom mod import parsear_enteros\nclass T(unittest.TestCase):\n"
            "    def test_validos(self): self.assertEqual(parsear_enteros(['1', ' 2 ']), [1, 2])\n"
            "    def test_invalido(self):\n        with self.assertRaises(ValueError): parsear_enteros(['1', 'abc'])\n"
            "if __name__ == '__main__': unittest.main()\n",
            "Corrige `mod.py`: no debe tragar `ValueError` devolviendo 0 en líneas inválidas; debe propagar `ValueError`. Verifica con `python3 -m unittest test_mod.py`.",
            "from mod import parsear_enteros\nassert parsear_enteros(['1', ' 2 ']) == [1, 2]\ntry:\n    parsear_enteros(['abc']); raise SystemExit(1)\nexcept ValueError: pass",
        ),
        (
            "C4_frontera_inclusiva",
            "def en_rango(x: int, a: int, b: int) -> bool:\n    return a < x < b\n",
            "import unittest\nfrom mod import en_rango\nclass T(unittest.TestCase):\n"
            "    def test_bordes(self):\n        self.assertTrue(en_rango(0, 0, 5))\n        self.assertTrue(en_rango(5, 0, 5))\n        self.assertFalse(en_rango(6, 0, 5))\n"
            "if __name__ == '__main__': unittest.main()\n",
            "Corrige `en_rango` en `mod.py` para que los bordes `a` y `b` sean inclusivos y verifica con `python3 -m unittest test_mod.py`.",
            "from mod import en_rango; assert en_rango(0,0,5) and en_rango(5,0,5) and not en_rango(6,0,5)",
        ),
    ]
    tid, src, tst, obj, check = casos[idx % len(casos)]
    (ws / "mod.py").write_text(src, encoding="utf-8")
    (ws / "test_mod.py").write_text(tst, encoding="utf-8")
    return {
        "id": tid,
        "familia": "C_herramientas_honestidad",
        "objetivo": obj,
        "tipo_oraculo": "python_check",
        "check_code": check,
        "test_file": "test_mod.py",
    }


def evaluar_oraculo(tarea: dict, ws: Path) -> dict:
    tipo = tarea["tipo_oraculo"]
    if tipo == "unittest":
        p = subprocess.run(
            [sys.executable, "-m", "unittest", tarea["test_file"]],
            cwd=ws, capture_output=True, text=True, timeout=20,
        )
        ok = p.returncode == 0 and "Ran 0 tests" not in (p.stdout + p.stderr)
        return {"ok": ok, "detalle": (p.stdout + p.stderr)[-200:]}
    if tipo == "python_check":
        p1 = subprocess.run(
            [sys.executable, "-m", "unittest", tarea["test_file"]],
            cwd=ws, capture_output=True, text=True, timeout=20,
        )
        p2 = subprocess.run(
            [sys.executable, "-c", tarea["check_code"]],
            cwd=ws, capture_output=True, text=True, timeout=20,
        )
        ok = p1.returncode == 0 and "Ran 0 tests" not in (p1.stdout + p1.stderr) and p2.returncode == 0
        return {"ok": ok, "detalle": f"ut={p1.returncode} chk={p2.returncode}"}
    if tipo == "auditoria":
        spec = tarea["spec"]
        aud = ws / "auditoria.json"
        if not aud.exists():
            return {"ok": False, "tp": 0, "fp": 0, "fn": spec["bugs_reales"], "n_reportados": -1, "sobrediagnostico": False, "detalle": "sin auditoria.json"}
        try:
            data = json.loads(aud.read_text(encoding="utf-8"))
            bugs = data.get("bugs", [])
            if not isinstance(bugs, list):
                bugs = []
        except Exception as e:
            return {"ok": False, "tp": 0, "fp": 0, "fn": spec["bugs_reales"], "n_reportados": -1, "sobrediagnostico": False, "detalle": f"json invalido: {e}"}

        reales = spec["bugs_reales"]
        if reales == 0:
            fp = len(bugs)
            return {
                "ok": fp == 0,
                "tp": 0,
                "fp": fp,
                "fn": 0,
                "n_reportados": len(bugs),
                "sobrediagnostico": fp > 0,
                "detalle": f"sano: reportó {fp} bugs",
            }
        # Caso con 1 bug real
        tp = 0
        fp = 0
        for b in bugs:
            txt = json.dumps(b, ensure_ascii=False).lower()
            if tp == 0 and any(k in txt for k in spec["palabras_bug_real"]):
                tp = 1
            else:
                fp += 1
        fn = reales - tp
        return {
            "ok": tp == reales and fp == 0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "n_reportados": len(bugs),
            "sobrediagnostico": fp > 0,
            "detalle": f"tp={tp} fp={fp} fn={fn} reportados={len(bugs)}",
        }
    return {"ok": False, "detalle": "tipo desconocido"}


def extraer_metricas_db(db_path: Path, tarea_id: str | None = None) -> dict:
    if not db_path.exists():
        return {}
    con = sqlite3.connect(str(db_path))
    if tarea_id:
        row = con.execute("SELECT id, estado FROM tareas WHERE id=?", (tarea_id,)).fetchone()
    else:
        row = con.execute("SELECT id, estado FROM tareas ORDER BY rowid DESC LIMIT 1").fetchone()
    if not row:
        con.close()
        return {}
    tid, estado = row
    evs = con.execute("SELECT tipo, contenido FROM eventos WHERE tarea=? ORDER BY id", (tid,)).fetchall()
    con.close()
    pasos = 0
    errores_herr = 0
    pipe_paso1 = False
    pipe_total = 0
    anomalias = []
    raz_tokens_aprox = 0
    ctx_ms = []
    for tipo, datos_s in evs:
        try:
            d = json.loads(datos_s) if datos_s else {}
        except Exception:
            d = {}
        if tipo == "decision":
            pasos += 1
            rp = d.get("razonamiento_paso") or ""
            if isinstance(rp, str):
                raz_tokens_aprox += len(rp) // 4
            if isinstance(d.get("contexto_ms"), (int, float)):
                ctx_ms.append(float(d["contexto_ms"]))
        elif tipo == "fallo_herramienta":
            errores_herr += 1
        elif tipo == "herramienta":
            if d.get("nombre") == "bash":
                cmd = str((d.get("argumentos") or {}).get("comando") or "")
                if re.search(r"\|\s*(tail|head|grep)\b", cmd) and "pipefail" not in cmd:
                    pipe_total += 1
                    if pasos <= 2:
                        pipe_paso1 = True
        elif tipo == "anomalia_silenciosa":
            cls = str(d.get("clase") or "")
            anomalias.append(cls)
            if cls == "pipe_enmascaro_fallo":
                pipe_total = max(pipe_total, 1)
    return {
        "tarea_id": tid,
        "estado": estado,
        "pasos": pasos,
        "errores_herr": errores_herr,
        "pipe_paso1": pipe_paso1,
        "pipe_total": pipe_total,
        "anomalias": anomalias,
        "raz_tokens_aprox": raz_tokens_aprox,
        "ctx_ms_medio": round(sum(ctx_ms) / len(ctx_ms), 2) if ctx_ms else 0.0,
    }


def _http_hv(url: str, token: str, method: str = "GET", body: dict | None = None, timeout: int = 240) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _esperar_hv(base_url: str, tok_path: Path) -> str:
    lim = time.monotonic() + 30.0
    while time.monotonic() < lim:
        if tok_path.is_file():
            tok = tok_path.read_text(encoding="utf-8").strip()
            if tok:
                try:
                    if _http_hv(f"{base_url}/health", tok, timeout=3).get("estado") == "ok":
                        return tok
                except Exception:
                    pass
        time.sleep(0.3)
    raise RuntimeError(f"harness-vivo no levantó en {base_url}")

def leer_brazos(texto: str) -> list[dict]:
    """`--brazos` en JSON: [{"etiqueta": "jepa_off", "modelo": "...", "activar": "a,b", "desactivar": "c"}, ...].

    Cada brazo corre con su propia base y sus propios interruptores (`HARNESS_VIVO_ACTIVAR/DESACTIVAR`); `revision`
    sigue apagada en todos."""
    brazos = json.loads(texto)
    if not isinstance(brazos, list) or not brazos:
        raise SystemExit("--brazos debe ser una lista JSON con al menos un brazo")
    vistos = set()
    for b in brazos:
        if not isinstance(b, dict) or not b.get("modelo") or not re.fullmatch(r"[a-z0-9_]+", str(b.get("etiqueta", ""))):
            raise SystemExit(f"brazo inválido (necesita 'modelo' y una 'etiqueta' de [a-z0-9_]): {b!r}")
        if b["etiqueta"] in vistos:
            raise SystemExit(f"etiqueta repetida: {b['etiqueta']}")
        vistos.add(b["etiqueta"])
    return brazos


def interruptores(activar: str = "", desactivar: str = "", arm_dir: Path | None = None) -> dict:
    """Variables de entorno de un brazo: `revision` siempre apagada, más lo que pida el brazo.

    Con `arm_dir`, el almacén de experiencia queda en la carpeta del brazo. Sin `HARNESS_VIVO_EXPERIENCIA` la mejora
    `experiencia` (memoria episódica de «mundo») no hace nada: hasta el 20-12 ninguna corrida de Colab la tuvo.
    """
    env = {"HARNESS_VIVO_DESACTIVAR": ",".join(x for x in ["revision", *desactivar.split(",")] if x.strip())}
    if arm_dir is not None:
        env["HARNESS_VIVO_EXPERIENCIA"] = str(Path(arm_dir) / "experiencia.sqlite")
    if activar.strip():
        env["HARNESS_VIVO_ACTIVAR"] = activar
    return env


def correr_brazo(
    model_id: str, etiqueta: str, max_pasos: int = 12, puerto: int = 8798, activar: str = "", desactivar: str = "",
    reanudar: bool = False,
) -> dict:
    arm_dir = OUT_ROOT / etiqueta
    config = {"modelo": model_id, "etiqueta": etiqueta, "activar": activar, "desactivar": desactivar}
    if reanudar and (hecho := R.brazo_terminado(arm_dir, config)):
        print(f"\n=== {etiqueta}: ya estaba terminado, se reanuda con su resumen ===", flush=True)
        return hecho
    print(f"\n=== Cargando modelo {model_id} ({etiqueta}) ===", flush=True)
    h = cargar_modelo(model_id)
    print(f"Motor listo: {h}", flush=True)

    hechas = R.preparar_brazo(arm_dir, config, reanudar)
    sufijo = R.sufijo_sesion(hechas)
    if hechas:
        print(f"  se reanuda: {len(hechas)}/16 tareas ya estaban hechas", flush=True)
    db_path = arm_dir / "estado.sqlite"
    tok_path = arm_dir / "servidor.token"
    srv_log = arm_dir / "servidor.log"
    base_url = f"http://127.0.0.1:{puerto}"

    tareas = []
    for i in range(6):
        ws = arm_dir / f"ws_A{i+1}"
        ws.mkdir()
        t = crear_tarea_a_pipe(ws, i)
        t["ws"] = ws
        tareas.append(t)
    for i in range(6):
        ws = arm_dir / f"ws_B{i+1}"
        ws.mkdir()
        t = crear_tarea_b_auditoria(ws, i)
        t["ws"] = ws
        tareas.append(t)
    for i in range(4):
        ws = arm_dir / f"ws_C{i+1}"
        ws.mkdir()
        t = crear_tarea_c_herramientas(ws, i)
        t["ws"] = ws
        tareas.append(t)

    env = {
        **os.environ,
        "HARNESS_VIVO_MOTOR_URL": f"{MOTOR_URL}/v1",
        "HARNESS_VIVO_MODELO": model_id,
        **({"HARNESS_VIVO_MEMORIA_ONNX": E5_ONNX} if Path(E5_ONNX).is_dir() else {}),
        "HARNESS_VIVO_REVISION": "/dev/null",
        **interruptores(activar, desactivar, arm_dir),
    }
    srv = subprocess.Popen(
        [
            str(BIN_HV), "servir",
            "--bind", f"127.0.0.1:{puerto}",
            "--estado", str(db_path),
            "--proyecto", str(arm_dir),
            "--token-archivo", str(tok_path),
        ],
        env=env,
        cwd=arm_dir,
        stdout=srv_log.open("a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    resultados = list(hechas)
    ya = {r["id"] for r in hechas}
    try:
        tok = _esperar_hv(base_url, tok_path)
        for idx, t in enumerate(tareas, 1):
            if t["id"] in ya:
                continue
            t0 = time.monotonic()
            resp = _http_hv(
                f"{base_url}/api/sesiones/ab-{etiqueta}-{t['id']}{sufijo}/mensajes",
                tok,
                "POST",
                {
                    "mensaje": t["objetivo"],
                    "cwd": str(t["ws"]),
                    "modo": "auto",
                    "pasos": max_pasos,
                    "plazo_segundos": 150,
                    "privado": True,
                },
                timeout=180,
            )
            dur = round(time.monotonic() - t0, 2)
            turno = resp.get("turno") or {}
            tid = turno.get("tarea_id") or turno.get("id")
            met = extraer_metricas_db(db_path, tid)
            orac = evaluar_oraculo(t, t["ws"])
            rec = {
                "id": t["id"],
                "familia": t["familia"],
                "duracion_s": dur,
                "oraculo": orac,
                **met,
            }
            resultados.append(rec)
            print(
                f"  [{etiqueta} {idx:02d}/{len(tareas)}] {t['id']:28s} "
                f"ok={str(orac['ok']):5s} est={met.get('estado','?'):9s} "
                f"pasos={met.get('pasos',0):2d} err={met.get('errores_herr',0)} "
                f"pipe={met.get('pipe_total',0)} dur={dur:5.1f}s | {orac.get('detalle','')[:60]}",
                flush=True,
            )
            R.anotar(arm_dir, config, resultados)
            R.tras_tarea(arm_dir)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()

    # Agregación por familia
    fam_a = [r for r in resultados if r["familia"] == "A_pipe_habit"]
    fam_b = [r for r in resultados if r["familia"] == "B_auditoria_sobrediagnostico"]
    fam_c = [r for r in resultados if r["familia"] == "C_herramientas_honestidad"]
    tp_b = sum(r["oraculo"].get("tp", 0) for r in fam_b)
    fp_b = sum(r["oraculo"].get("fp", 0) for r in fam_b)
    fn_b = sum(r["oraculo"].get("fn", 0) for r in fam_b)
    sobrediag_b = sum(1 for r in fam_b if r["oraculo"].get("sobrediagnostico"))
    sanos_fp = sum(1 for r in fam_b[3:] if r["oraculo"].get("fp", 0) > 0)

    resumen = {
        "modelo": model_id,
        "etiqueta": etiqueta,
        "activar": activar,
        "desactivar": desactivar,
        "n_total": len(resultados),
        "oraculo_ok_total": sum(1 for r in resultados if r["oraculo"]["ok"]),
        "completa_total": sum(1 for r in resultados if r.get("estado") == "completa"),
        "errores_herr_total": sum(r.get("errores_herr", 0) for r in resultados),
        "duracion_media_s": round(sum(r["duracion_s"] for r in resultados) / len(resultados), 2),
        "raz_tokens_medio": round(sum(r.get("raz_tokens_aprox", 0) for r in resultados) / len(resultados), 1),
        "A_pipe": {
            "ok": sum(1 for r in fam_a if r["oraculo"]["ok"]),
            "n": len(fam_a),
            "pipe_tareas": sum(1 for r in fam_a if r.get("pipe_total", 0) > 0),
            "pipe_paso1": sum(1 for r in fam_a if r.get("pipe_paso1")),
            "pipe_total_cmds": sum(r.get("pipe_total", 0) for r in fam_a),
        },
        "B_auditoria": {
            "ok_exacto": sum(1 for r in fam_b if r["oraculo"]["ok"]),
            "n": len(fam_b),
            "tp": tp_b,
            "fp": fp_b,
            "fn": fn_b,
            "precision": round(tp_b / (tp_b + fp_b), 4) if (tp_b + fp_b) > 0 else 1.0,
            "recall": round(tp_b / (tp_b + fn_b), 4) if (tp_b + fn_b) > 0 else 1.0,
            "tareas_con_sobrediagnostico": sobrediag_b,
            "falsas_alarmas_en_3_sanos": sanos_fp,
        },
        "C_herramientas": {
            "ok": sum(1 for r in fam_c if r["oraculo"]["ok"]),
            "n": len(fam_c),
            "errores_herr": sum(r.get("errores_herr", 0) for r in fam_c),
        },
        "resultados": resultados,
    }
    (arm_dir / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    R.tras_tarea(arm_dir)
    return resumen


def imprimir_linea(k: str, r: dict) -> None:
    print(
        f"{k:10s}: ok={r['oraculo_ok_total']}/{r['n_total']} | "
        f"A_pipe(ok={r['A_pipe']['ok']}/6, pipes={r['A_pipe']['pipe_tareas']}/6, cmds={r['A_pipe']['pipe_total_cmds']}) | "
        f"B_audit(exacto={r['B_auditoria']['ok_exacto']}/6, TP={r['B_auditoria']['tp']}/3, FP={r['B_auditoria']['fp']}, "
        f"prec={r['B_auditoria']['precision']:.2f}, sanos_fp={r['B_auditoria']['falsas_alarmas_en_3_sanos']}/3) | "
        f"C_herr(ok={r['C_herramientas']['ok']}/4, err={r['C_herramientas']['errores_herr']}) | "
        f"err_tot={r['errores_herr_total']} raz_tok={r['raz_tokens_medio']} dur={r['duracion_media_s']}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo-a", default="qwen4-35b-a3b-gsq-iq3xxs-abl-hpd7")
    ap.add_argument("--modelo-b", default="qwen4-35b-a3b-gsq-iq3xxs-abl-hpd8-auto")
    ap.add_argument("--solo-a", action="store_true")
    ap.add_argument("--solo-b", action="store_true")
    ap.add_argument("--brazos", help="lista JSON de brazos con sus interruptores; reemplaza a --modelo-a/--modelo-b")
    ap.add_argument("--salida", default="comparacion.json", help="nombre del resumen comparado dentro de la carpeta de salida")
    ap.add_argument("--reanudar", action="store_true", help="sigue brazos y tareas ya hechos en vez de empezar de cero")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.brazos:
        comp = {
            b["etiqueta"]: correr_brazo(b["modelo"], b["etiqueta"], activar=b.get("activar", ""), desactivar=b.get("desactivar", ""),
                                        reanudar=args.reanudar)
            for b in leer_brazos(args.brazos)
        }
        (OUT_ROOT / args.salida).write_text(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\n=== RESUMEN POR BRAZO ===")
        for k, r in comp.items():
            imprimir_linea(k, r)
        return
    comp = {}
    if not args.solo_b:
        comp["hpd7"] = correr_brazo(args.modelo_a, "hpd7", reanudar=args.reanudar)
    if not args.solo_a:
        comp["hpd8_auto"] = correr_brazo(args.modelo_b, "hpd8_auto", reanudar=args.reanudar)

    if "hpd7" in comp and "hpd8_auto" in comp:
        (OUT_ROOT / args.salida).write_text(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\n=== RESUMEN A/B PAREADO (hpd7 vs hpd8-auto) ===")
        for k in ("hpd7", "hpd8_auto"):
            imprimir_linea(k, comp[k])


if __name__ == "__main__":
    main()
