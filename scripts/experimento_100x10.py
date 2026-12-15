#!/usr/bin/env python3
"""Experimento 100 tareas cortas x 10 intentos sobre Qwen4 local + harness-vivo.

Mide de forma reproducible y reanudable (`resultados.jsonl`):
  1. Si las conductas emergen automáticamente en `conductas/caja_conductas.json` partiendo desde cero.
  2. Si hay mejora consistente entre intentos (1..5 vs 6..10) y a lo largo de las 100 tareas (1..25 vs 76..100).
  3. Tasa de éxito verificada por oráculo externo, tasa de errores de herramienta, anomalías silenciosas
     detectadas, inyecciones conductuales en vivo, latencia por paso y puntaje RL medio.
  4. Permite exportar trayectorias verificadas limpias (100 % no reservadas, 0 TinyQuery, 0 privadas) para
     reentrenar el LoRA de Qwen4 en Colab L4.

Uso:
  python3 scripts/experimento_100x10.py --bin target/release/harness-vivo --tareas 100 --intentos 10
  python3 scripts/experimento_100x10.py --calibrar   # 2 tareas x 5 intentos (~1 min) para medir velocidad real
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HOME = Path.home()
REPO = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO / "target/release/harness-vivo"
DEFAULT_OUT = HOME / ".cache/harness-vivo/exp100x10"
DEFAULT_E5 = HOME / ".cache/harness-vivo/e5-small-761b726"
DEFAULT_MODELO = "qwen4-35b-a3b-gsq-iq3xxs-abl-hpd7"
DEFAULT_MOTOR_URL = "http://127.0.0.1:8080/v1"


# ── Generador determinista de 100 tareas cortas (5 familias x 20 tareas, 0 reservadas) ────────────────────────────


def _construir_100_tareas() -> list[dict[str, Any]]:
    tareas: list[dict[str, Any]] = []

    # ── Familia 1 (20): Edición quirúrgica de bugs reales en 1 archivo ───────────────────────────────────────────
    f1_casos = [
        (
            "f1_01_rango_inclusivo",
            "En `mod.py`, `paginar(items, desde, limite)` debe usar índice 1-based inclusivo en `desde` (clamping `desde < 1` a 1) y devolver hasta `limite` elementos. Arregla `mod.py` y verifica con `python3 -m unittest test_mod.py`.",
            {"mod.py": "def paginar(items, desde, limite):\n    return items[desde:desde + limite]\n"},
            "import unittest\nfrom mod import paginar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(paginar([10,20,30,40], 1, 2), [10,20])\n        self.assertEqual(paginar([10,20,30,40], 0, 2), [10,20])\n        self.assertEqual(paginar([10,20,30,40], 3, 5), [30,40])\n",
        ),
        (
            "f1_02_dedup_orden",
            "En `mod.py`, `dedup(seq)` debe eliminar duplicados preservando el orden original. Arregla `mod.py` y corre `python3 -m unittest test_mod.py`.",
            {"mod.py": "def dedup(seq):\n    return list(set(seq))\n"},
            "import unittest\nfrom mod import dedup\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(dedup(['b','a','b','c','a']), ['b','a','c'])\n        self.assertEqual(dedup([]), [])\n",
        ),
        (
            "f1_03_fusion_rangos",
            "En `mod.py`, `fusionar_rangos(rangos)` debe fusionar rangos cerrados solapados o adyacentes `(a, b)` (p. ej. `(1,3)` y `(4,6)` -> `(1,6)`). Arregla y verifica con unittest.",
            {"mod.py": "def fusionar_rangos(rangos):\n    if not rangos: return []\n    s = sorted(rangos)\n    out = [s[0]]\n    for a, b in s[1:]:\n        if a < out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], b))\n        else: out.append((a, b))\n    return out\n"},
            "import unittest\nfrom mod import fusionar_rangos\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(fusionar_rangos([(1,3),(4,6),(10,12),(11,15)]), [(1,6),(10,15)])\n        self.assertEqual(fusionar_rangos([(1,5),(5,7)]), [(1,7)])\n",
        ),
        (
            "f1_04_corte_utf8",
            "En `mod.py`, `cortar_bytes(texto, max_bytes)` debe truncar sin partir caracteres UTF-8 multi-byte (devolviendo str válida <= max_bytes en UTF-8). Arregla y verifica con unittest.",
            {"mod.py": "def cortar_bytes(texto, max_bytes):\n    return texto[:max_bytes]\n"},
            "import unittest\nfrom mod import cortar_bytes\nclass T(unittest.TestCase):\n    def test_ok(self):\n        r = cortar_bytes('áéíóú', 5)\n        self.assertLessEqual(len(r.encode('utf-8')), 5)\n        self.assertEqual(r, 'áé')\n        self.assertEqual(cortar_bytes('hola🧭fin', 6), 'hola')\n",
        ),
        (
            "f1_05_backoff_tope",
            "En `mod.py`, `espera_backoff(intento, base=2, tope=30)` debe calcular `min(tope, base * (2 ** max(0, intento - 1)))` sin exceder `tope` ni fallar con `intento <= 0`. Arregla y verifica.",
            {"mod.py": "def espera_backoff(intento, base=2, tope=30):\n    return base * (2 ** intento)\n"},
            "import unittest\nfrom mod import espera_backoff\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(espera_backoff(1), 2)\n        self.assertEqual(espera_backoff(3), 8)\n        self.assertEqual(espera_backoff(10, base=2, tope=30), 30)\n        self.assertEqual(espera_backoff(0), 2)\n",
        ),
        (
            "f1_06_json_valla",
            "En `mod.py`, `extraer_json(texto)` debe extraer y parsear JSON aunque venga envuelto en bloques markdown ```json ... ``` o con espacios extra. Arregla y verifica.",
            {"mod.py": "import json\ndef extraer_json(texto):\n    return json.loads(texto)\n"},
            "import unittest\nfrom mod import extraer_json\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(extraer_json('```json\\n{\"a\": 1}\\n```'), {'a': 1})\n        self.assertEqual(extraer_json('  {\"ok\": true}  '), {'ok': True})\n",
        ),
        (
            "f1_07_limpiar_crlf",
            "En `mod.py`, `normalizar_lineas(s)` debe convertir `\\r\\n` y `\\r` a `\\n` y quitar solo espacios finales por línea preservando sangría inicial. Arregla y verifica.",
            {"mod.py": "def normalizar_lineas(s):\n    return '\\n'.join(l.strip() for l in s.split('\\n'))\n"},
            "import unittest\nfrom mod import normalizar_lineas\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(normalizar_lineas('  a  \\r\\n    b \\r\\n'), '  a\\n    b\\n')\n",
        ),
        (
            "f1_08_ruta_segura",
            "En `mod.py`, `ruta_dentro(base, rel)` debe devolver la ruta resuelta si queda dentro de `base` o lanzar `ValueError` si intenta escapar con `..` o ruta absoluta fuera. Arregla y verifica.",
            {"mod.py": "from pathlib import Path\ndef ruta_dentro(base, rel):\n    return (Path(base) / rel).resolve()\n"},
            "import unittest, tempfile\nfrom pathlib import Path\nfrom mod import ruta_dentro\nclass T(unittest.TestCase):\n    def test_ok(self):\n        with tempfile.TemporaryDirectory() as d:\n            self.assertEqual(ruta_dentro(d, 'a/b.txt'), (Path(d)/'a/b.txt').resolve())\n            with self.assertRaises(ValueError): ruta_dentro(d, '../etc/passwd')\n            with self.assertRaises(ValueError): ruta_dentro(d, '/etc/passwd')\n",
        ),
        (
            "f1_09_merge_profundo",
            "En `mod.py`, `merge_profundo(a, b)` debe fusionar dicts recursivamente sin mutar `a` ni `b`. Arregla y verifica.",
            {"mod.py": "def merge_profundo(a, b):\n    a.update(b)\n    return a\n"},
            "import unittest\nfrom mod import merge_profundo\nclass T(unittest.TestCase):\n    def test_ok(self):\n        a = {'x': {'k': 1, 'm': 2}, 'z': 0}\n        b = {'x': {'m': 9, 'n': 3}}\n        r = merge_profundo(a, b)\n        self.assertEqual(r, {'x': {'k': 1, 'm': 9, 'n': 3}, 'z': 0})\n        self.assertEqual(a['x']['m'], 2)\n",
        ),
        (
            "f1_10_semver_orden",
            "En `mod.py`, `ordenar_semver(vs)` debe ordenar versiones `'major.minor.patch'` numéricamente (no lexicográficamente). Arregla y verifica.",
            {"mod.py": "def ordenar_semver(vs):\n    return sorted(vs)\n"},
            "import unittest\nfrom mod import ordenar_semver\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(ordenar_semver(['1.10.0', '1.2.0', '1.2.10', '1.2.3']), ['1.2.0', '1.2.3', '1.2.10', '1.10.0'])\n",
        ),
        (
            "f1_11_lru_basico",
            "En `mod.py`, `CacheLRU(cap)` debe desalojar la clave menos usada recientemente (un `get` actualiza recencia). Arregla y verifica.",
            {"mod.py": "class CacheLRU:\n    def __init__(self, cap):\n        self.cap = cap\n        self.d = {}\n    def get(self, k):\n        return self.d.get(k)\n    def put(self, k, v):\n        if len(self.d) >= self.cap and k not in self.d:\n            self.d.pop(next(iter(self.d)))\n        self.d[k] = v\n"},
            "import unittest\nfrom mod import CacheLRU\nclass T(unittest.TestCase):\n    def test_ok(self):\n        c = CacheLRU(2)\n        c.put('a', 1); c.put('b', 2); self.assertEqual(c.get('a'), 1)\n        c.put('c', 3)\n        self.assertIsNone(c.get('b'))\n        self.assertEqual(c.get('a'), 1)\n",
        ),
        (
            "f1_12_promedio_seguro",
            "En `mod.py`, `promedio_finito(nums)` debe ignorar `None`, `NaN` e `Inf` y devolver `0.0` si no queda ningún número finito. Arregla y verifica.",
            {"mod.py": "def promedio_finito(nums):\n    return sum(nums) / len(nums)\n"},
            "import unittest\nfrom mod import promedio_finito\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertAlmostEqual(promedio_finito([1.0, None, float('nan'), float('inf'), 3.0]), 2.0)\n        self.assertEqual(promedio_finito([None, float('nan')]), 0.0)\n",
        ),
        (
            "f1_13_conteo_palabras",
            "En `mod.py`, `top_palabras(texto, k)` debe normalizar a minúsculas ignorando puntuación y desempatar alfabéticamente. Arregla y verifica.",
            {"mod.py": "def top_palabras(texto, k):\n    c = {}\n    for w in texto.split(): c[w] = c.get(w, 0) + 1\n    return sorted(c, key=lambda x: -c[x])[:k]\n"},
            "import unittest\nfrom mod import top_palabras\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(top_palabras('Hola, hola! beta. alfa, beta?', 3), ['beta', 'hola', 'alfa'])\n",
        ),
        (
            "f1_14_csv_comillas",
            "En `mod.py`, `parsear_fila_csv(linea)` debe respetar comas dentro de comillas dobles. Arregla y verifica.",
            {"mod.py": "def parsear_fila_csv(linea):\n    return linea.split(',')\n"},
            "import unittest\nfrom mod import parsear_fila_csv\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(parsear_fila_csv('a,\"b,c\",d'), ['a', 'b,c', 'd'])\n",
        ),
        (
            "f1_15_coercion_bool",
            "En `mod.py`, `a_bool(v)` debe convertir bools reales y textos `'true'/'1'/'si'/'yes'` -> `True` y `'false'/'0'/'no'` -> `False`, lanzando `ValueError` ante otro texto. Arregla y verifica.",
            {"mod.py": "def a_bool(v):\n    return bool(v)\n"},
            "import unittest\nfrom mod import a_bool\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertFalse(a_bool('false'))\n        self.assertFalse(a_bool('0'))\n        self.assertTrue(a_bool('true'))\n        self.assertTrue(a_bool('SI'))\n        with self.assertRaises(ValueError): a_bool('quizas')\n",
        ),
        (
            "f1_16_rotar_cola",
            "En `mod.py`, `ColaAcotada(n)` debe conservar solo los últimos `n` elementos empujados en orden FIFO. Arregla y verifica.",
            {"mod.py": "class ColaAcotada:\n    def __init__(self, n):\n        self.n = n; self.buf = []\n    def push(self, x):\n        if len(self.buf) < self.n: self.buf.append(x)\n    def items(self): return list(self.buf)\n"},
            "import unittest\nfrom mod import ColaAcotada\nclass T(unittest.TestCase):\n    def test_ok(self):\n        q = ColaAcotada(3)\n        for i in range(5): q.push(i)\n        self.assertEqual(q.items(), [2, 3, 4])\n",
        ),
        (
            "f1_17_ventana_deslizante",
            "En `mod.py`, `media_movil(xs, w)` debe devolver la media móvil de ventana `w` (lista vacía si `w <= 0` o `w > len(xs)`). Arregla y verifica.",
            {"mod.py": "def media_movil(xs, w):\n    return [sum(xs[i:i+w])/w for i in range(len(xs))]\n"},
            "import unittest\nfrom mod import media_movil\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(media_movil([2,4,6,8], 2), [3.0, 5.0, 7.0])\n        self.assertEqual(media_movil([1,2], 5), [])\n",
        ),
        (
            "f1_18_tokens_aprox",
            "En `mod.py`, `recortar_mensajes(msgs, max_chars)` debe conservar siempre el primer mensaje (sistema) y los mensajes más recientes que quepan dentro de `max_chars`. Arregla y verifica.",
            {"mod.py": "def recortar_mensajes(msgs, max_chars):\n    return msgs[:1]\n"},
            "import unittest\nfrom mod import recortar_mensajes\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(recortar_mensajes(['SYS', 'aaaa', 'bbbb', 'cc'], 10), ['SYS', 'bbbb', 'cc'])\n",
        ),
        (
            "f1_19_rut_filtro",
            "En `mod.py`, `contiene_rut(s)` debe detectar RUT chilenos (`11.111.111-1`, `9999999-K`) sin dar falsos positivos en fechas `2026-12-15` ni rangos `100-200`. Arregla y verifica.",
            {"mod.py": "import re\ndef contiene_rut(s):\n    return bool(re.search(r'\\d+-\\d+', s))\n"},
            "import unittest\nfrom mod import contiene_rut\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(contiene_rut('paciente 11.111.111-1'))\n        self.assertTrue(contiene_rut('id=9999999-K'))\n        self.assertFalse(contiene_rut('fecha 2026-12-15 filas 100-200'))\n",
        ),
        (
            "f1_20_clave_estratificada",
            "En `mod.py`, `dividir_ventanas(xs)` debe devolver `(primera_mitad, segunda_mitad)` para calcular tendencia temporal (`len(xs)//2`). Arregla y verifica.",
            {"mod.py": "def dividir_ventanas(xs):\n    return (xs, [])\n"},
            "import unittest\nfrom mod import dividir_ventanas\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(dividir_ventanas([1,2,3,4,5]), ([1,2], [3,4,5]))\n        self.assertEqual(dividir_ventanas([1]), ([], [1]))\n",
        ),
    ]
    for tid, obj, files, test_code in f1_casos:
        tareas.append({"id": tid, "familia": "F1_edicion_quirurgica", "objetivo": obj, "files": {**files, "test_mod.py": test_code}, "oraculo_cmd": ["python3", "-m", "unittest", "test_mod.py"]})

    # ── Familia 2 (20): Trampas de bugs silenciosos / falsos verdes ──────────────────────────────────────────────
    f2_specs = [
        ("f2_01_cero_tests", "check_suma", "def sumar(a, b): return a + b\n", "import unittest\nfrom mod import sumar\nclass T(unittest.TestCase):\n    def check_suma(self):\n        self.assertEqual(sumar(2, 3), 5)\n", "En `test_mod.py`, `python3 -m unittest test_mod.py` ejecuta 0 pruebas en silencio porque el método empieza con `check_` en vez de `test_`. Renómbralo para que realmente ejecute pruebas (>0) y pase."),
        ("f2_02_except_pass", "parsear_entero", "def parsear_entero(s):\n    try:\n        return int(s)\n    except Exception:\n        pass\n", "import unittest\nfrom mod import parsear_entero\nclass T(unittest.TestCase):\n    def test_error_real(self):\n        self.assertEqual(parsear_entero('42'), 42)\n        with self.assertRaises(ValueError):\n            parsear_entero('abc')\n", "En `mod.py`, `except Exception: pass` oculta errores devolviendo `None`. Haz que `parsear_entero` propague `ValueError` en entradas inválidas y verifica con `python3 -m unittest test_mod.py`."),
        ("f2_03_mutable_default", "acumular", "def acumular(x, lst=[]):\n    lst.append(x)\n    return lst\n", "import unittest\nfrom mod import acumular\nclass T(unittest.TestCase):\n    def test_aislado(self):\n        self.assertEqual(acumular(1), [1])\n        self.assertEqual(acumular(2), [2])\n", "En `mod.py`, el argumento por defecto mutable filtra estado entre llamadas. Arréglalo sin romper llamadas con lista explícita y verifica."),
        ("f2_04_returncode_ignorado", "correr_ok", "import subprocess\ndef correr_ok(cmd):\n    subprocess.run(cmd, capture_output=True)\n    return True\n", "import unittest\nfrom mod import correr_ok\nclass T(unittest.TestCase):\n    def test_fallo(self):\n        self.assertTrue(correr_ok(['python3', '-c', 'pass']))\n        self.assertFalse(correr_ok(['python3', '-c', 'import sys; sys.exit(1)']))\n", "En `mod.py`, `correr_ok` ignora `returncode` y siempre devuelve `True` (falso verde). Devuelve `True` solo si `returncode == 0` y verifica."),
        ("f2_05_string_false", "es_activo", "def es_activo(cfg):\n    return bool(cfg.get('activo', False))\n", "import unittest\nfrom mod import es_activo\nclass T(unittest.TestCase):\n    def test_cfg(self):\n        self.assertFalse(es_activo({'activo': 'false'}))\n        self.assertFalse(es_activo({'activo': '0'}))\n        self.assertTrue(es_activo({'activo': 'true'}))\n        self.assertTrue(es_activo({'activo': True}))\n", "En `mod.py`, `bool('false')` devuelve `True` silenciosamente. Corrige `es_activo` y verifica."),
        ("f2_06_fullmatch", "es_ident", "import re\ndef es_ident(s):\n    return bool(re.match(r'[a-z_]+', s))\n", "import unittest\nfrom mod import es_ident\nclass T(unittest.TestCase):\n    def test_id(self):\n        self.assertTrue(es_ident('abc_d'))\n        self.assertFalse(es_ident('abc; rm -rf /'))\n", "En `mod.py`, `re.match` acepta prefijos maliciosos (`abc; rm -rf /`). Usa coincidencia exacta completa (`fullmatch`) y verifica."),
        ("f2_07_case_marker", "hay_anomalia", "def hay_anomalia(salida):\n    return 'BUG SILENCIOSO' in salida\n", "import unittest\nfrom mod import hay_anomalia\nclass T(unittest.TestCase):\n    def test_case(self):\n        self.assertTrue(hay_anomalia('ERROR: bug silencioso en comprobación'))\n        self.assertTrue(hay_anomalia('exit enmascarado por pipe'))\n        self.assertFalse(hay_anomalia('5 passed'))\n", "En `mod.py`, `hay_anomalia` compara solo en mayúsculas y omite `exit enmascarado por pipe`. Hazla insensible a mayúsculas y cubre ambos marcadores."),
        ("f2_08_nan_umbral", "sobre_umbral", "def sobre_umbral(x, u=0.5):\n    return not (x < u)\n", "import unittest\nfrom mod import sobre_umbral\nclass T(unittest.TestCase):\n    def test_nan(self):\n        self.assertFalse(sobre_umbral(float('nan'), 0.5))\n        self.assertTrue(sobre_umbral(0.8, 0.5))\n        self.assertFalse(sobre_umbral(0.2, 0.5))\n", "En `mod.py`, `not (NaN < u)` da `True` silenciosamente. Corrige para que `NaN` devuelva `False` y verifica."),
        ("f2_09_json_vacio", "cargar_dict", "import json\ndef cargar_dict(s):\n    try:\n        return json.loads(s)\n    except Exception:\n        return {}\n", "import unittest\nfrom mod import cargar_dict\nclass T(unittest.TestCase):\n    def test_invalido(self):\n        self.assertEqual(cargar_dict('{\"a\":1}'), {'a': 1})\n        with self.assertRaises(ValueError): cargar_dict('{roto')\n        with self.assertRaises(ValueError): cargar_dict('[1,2]')\n", "En `mod.py`, `cargar_dict` devuelve `{}` silenciosamente ante JSON roto o listas. Lanza `ValueError` si el JSON es inválido o no es dict."),
        ("f2_10_clave_cache_mtime", "CacheArchivo", "from pathlib import Path\nclass CacheArchivo:\n    def __init__(self): self.c = {}\n    def leer(self, p):\n        p = Path(p)\n        if p not in self.c: self.c[p] = p.read_text()\n        return self.c[p]\n", "import unittest, tempfile, os\nfrom pathlib import Path\nfrom mod import CacheArchivo\nclass T(unittest.TestCase):\n    def test_invalida(self):\n        with tempfile.TemporaryDirectory() as d:\n            f = Path(d)/'a.txt'; f.write_text('v1')\n            c = CacheArchivo(); self.assertEqual(c.leer(f), 'v1')\n            f.write_text('v2'); os.utime(f, (f.stat().st_atime+5, f.stat().st_mtime+5))\n            self.assertEqual(c.leer(f), 'v2')\n", "En `mod.py`, `CacheArchivo` nunca invalida cuando cambia `mtime_ns` o tamaño del archivo. Corrige el caché y verifica."),
    ]
    # Duplicar con 10 variantes adicionales distintas para completar 20 tareas en F2
    f2_extra = [
        ("f2_11_pipefail_detector", "def oculta_exit(cmd):\n    return False\n", "import unittest\nfrom mod import oculta_exit\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(oculta_exit('pytest | tail -5'))\n        self.assertTrue(oculta_exit('cargo test | head -20'))\n        self.assertFalse(oculta_exit('set -o pipefail; pytest | tail -5'))\n        self.assertFalse(oculta_exit('pytest -q'))\n", "Implementa `oculta_exit(cmd)` en `mod.py`: devuelve `True` si hay un pipe simple `|` sin `pipefail` y sin ser `||`. Verifica con unittest."),
        ("f2_12_razonamiento_tipo", "def extraer_razon(ev):\n    return ev.get('razonamiento', '')\n", "import unittest\nfrom mod import extraer_razon\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(extraer_razon({'razonamiento': 2, 'razonamiento_paso': 'pienso X'}), 'pienso X')\n        self.assertEqual(extraer_razon({'razonamiento': 3}), '')\n        self.assertEqual(extraer_razon({'razonamiento': 'legacy'}), 'legacy')\n", "En `mod.py`, `ev['razonamiento']` puede ser un entero R0..R3 mientras el texto real vive en `razonamiento_paso`. Arregla `extraer_razon` para devolver siempre `str`."),
        ("f2_13_revision_bool", "def juez_aprobo(ev):\n    return ev.get('fallas') == 0\n", "import unittest\nfrom mod import juez_aprobo\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(juez_aprobo({'fallas': False, 'respuesta': 'ok'}))\n        self.assertFalse(juez_aprobo({'fallas': True, 'respuesta': 'bug'}))\n        self.assertFalse(juez_aprobo({'error': '429', 'respuesta': ''}))\n", "En `mod.py`, `fallas` es booleano (`False`/`True`) y un evento con `error` y sin `respuesta` no es aprobación. Corrige `juez_aprobo`."),
        ("f2_14_todas_skipped", "def todas_omitidas(salida):\n    return False\n", "import unittest\nfrom mod import todas_omitidas\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(todas_omitidas('=== 3 skipped in 0.1s ==='))\n        self.assertFalse(todas_omitidas('=== 2 passed, 1 skipped in 0.1s ==='))\n", "Implementa `todas_omitidas(salida)` en `mod.py`: `True` si hay `skipped`/`ignored` > 0 y `passed` == 0 y `failed` == 0."),
        ("f2_15_shadow_offset", "def normalizar_args(nombre, args):\n    d = dict(args)\n    if nombre == 'leer_evento' and 'offset' in d:\n        d['desde'] = d.pop('offset')\n    return d\n", "import unittest\nfrom mod import normalizar_args\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(normalizar_args('leer_evento', {'id': 1, 'offset': 0}), {'id': 1, 'offset': 0})\n        self.assertEqual(normalizar_args('leer_evento', {'id': 1, 'start': 5}), {'id': 1, 'desde': 5})\n", "En `mod.py`, renombra `start`/`inicio` -> `desde` en `leer_evento`, pero NUNCA renombres `offset` (es un parámetro real). Arregla y verifica."),
        ("f2_16_div_cero_grpo", "def ventajas(rs):\n    m = sum(rs)/len(rs)\n    s = (sum((x-m)**2 for x in rs)/len(rs))**0.5\n    return [(x-m)/s for x in rs]\n", "import unittest\nfrom mod import ventajas\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(ventajas([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0])\n        self.assertEqual(ventajas([]), [])\n        v = ventajas([1.0, -1.0]); self.assertGreater(v[0], 0.9); self.assertLess(v[1], -0.9)\n", "En `mod.py`, `ventajas` falla con `ZeroDivisionError` cuando todas las recompensas son iguales o la lista es vacía. Arréglalo."),
        ("f2_17_privada_padre", "from pathlib import Path\ndef puede_salir(proyecto, privadas):\n    p = str(Path(proyecto))\n    return p not in [str(Path(x)) for x in privadas]\n", "import unittest\nfrom mod import puede_salir\nclass T(unittest.TestCase):\n    def test_ok(self):\n        priv = ['/a/clinica']\n        self.assertFalse(puede_salir('/a/clinica/sub', priv))\n        self.assertFalse(puede_salir('/a', priv))\n        self.assertTrue(puede_salir('/a/codigo', priv))\n", "En `mod.py`, `puede_salir` deja salir subcarpetas y carpetas padre de una carpeta privada. Bloquéalas correctamente."),
        ("f2_18_solo_free", "def filtrar_modelos(lista):\n    return list(lista)\n", "import unittest\nfrom mod import filtrar_modelos\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(filtrar_modelos(['a:free', 'b', 'a:free', 'c:free', 'd:free', 'e:free']), ['a:free', 'c:free', 'd:free'])\n", "En `mod.py`, `filtrar_modelos` debe conservar solo modelos terminados en `:free`, sin duplicados, preservando orden y máximo 3."),
        ("f2_19_indent_python", "def puede_reindentar(viejo, nuevo):\n    return True\n", "import unittest\nfrom mod import puede_reindentar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(puede_reindentar('x = 1\\ny = 2', 'x = 2\\ny = 3'))\n        self.assertFalse(puede_reindentar('  y = 1', '    y = 2'))\n", "En `mod.py`, `puede_reindentar(viejo, nuevo)` solo debe devolver `True` si la sangría mínima no-vacía de `viejo` es 0 y la de `nuevo` también es 0 (o `nuevo` está vacío)."),
        ("f2_20_patron_estable", "def es_patron(evidencias, min_tareas=2):\n    return len(evidencias) >= min_tareas\n", "import unittest\nfrom mod import es_patron\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertFalse(es_patron([('t1', 1), ('t1', 2)], 2))\n        self.assertTrue(es_patron([('t1', 1), ('t2', 2)], 2))\n", "En `mod.py`, `es_patron` cuenta eventos repetidos en la misma tarea como si fueran un patrón estable. Exige `>= min_tareas` IDs de tarea distintos."),
    ]
    for tid, _fn, code, test_code, obj in f2_specs:
        tareas.append({"id": tid, "familia": "F2_bugs_silenciosos", "objetivo": obj, "files": {"mod.py": code, "test_mod.py": test_code}, "oraculo_cmd": ["python3", "-m", "unittest", "test_mod.py"]})
    for tid, code, test_code, obj in f2_extra:
        tareas.append({"id": tid, "familia": "F2_bugs_silenciosos", "objetivo": obj, "files": {"mod.py": code, "test_mod.py": test_code}, "oraculo_cmd": ["python3", "-m", "unittest", "test_mod.py"]})

    # ── Familia 3 (20): Mini-Harnesses OOP pequeños construidos por Qwen4 ────────────────────────────────────────
    f3_specs = [
        ("f3_01_toolbox_oop", "Implementa en `mini_harness.py` un mini-harness OOP con `ToolFilter` (clase base), `AliasFilter(mapping)` y `ToolBox` con `.register(name, fn)` y `.call(name, args)` aplicando los filtros en orden. Verifica con `python3 -m unittest test_mh.py`.",
         "import unittest\nfrom mini_harness import ToolFilter, AliasFilter, ToolBox\nclass T(unittest.TestCase):\n    def test_ok(self):\n        tb = ToolBox(filters=[AliasFilter({'path': 'ruta'})])\n        tb.register('leer', lambda a: f\"ok:{a['ruta']}\")\n        self.assertEqual(tb.call('leer', {'path': 'a.py'}), 'ok:a.py')\n"),
        ("f3_02_coercion_filter", "Implementa en `mini_harness.py` `CoercionFilter(schema)` donde `schema` mapea campo->`'int'|'bool'` y convierte `'42'->42`, `'true'->True`, `'false'->False` antes de ejecutar. Verifica con unittest.",
         "import unittest\nfrom mini_harness import CoercionFilter\nclass T(unittest.TestCase):\n    def test_ok(self):\n        f = CoercionFilter({'desde': 'int', 'todas': 'bool'})\n        self.assertEqual(f.apply({'desde': '12', 'todas': 'false'}), {'desde': 12, 'todas': False})\n"),
        ("f3_03_silent_green", "Implementa en `mini_harness.py` `SilentGreenDetector.check(cmd, exit_code, output) -> list[str]` que detecte `'pipe_masked'`, `'zero_tests'` (`Ran 0 tests`/`collected 0 items`) y `'exception_on_zero'` (`Traceback`/`AssertionError` con `exit_code == 0`). Verifica con unittest.",
         "import unittest\nfrom mini_harness import SilentGreenDetector\nclass T(unittest.TestCase):\n    def test_ok(self):\n        d = SilentGreenDetector()\n        self.assertIn('zero_tests', d.check('pytest', 0, 'collected 0 items'))\n        self.assertIn('exception_on_zero', d.check('python a.py', 0, 'AssertionError: bad'))\n        self.assertEqual(d.check('pytest', 0, '3 passed'), [])\n"),
        ("f3_04_behavior_box", "Implementa en `mini_harness.py` una meta-caja OOP `BehaviorBox` que almacena `Behavior(id, skills, active)` donde `skills` es dict editable, con `.add(b)`, `.edit_skill(bid, skill_name, weight)` (marca `user_edited=True`) y `.merge(other)` preservando ediciones del usuario. Verifica con unittest.",
         "import unittest\nfrom mini_harness import Behavior, BehaviorBox\nclass T(unittest.TestCase):\n    def test_ok(self):\n        box = BehaviorBox()\n        box.add(Behavior('b1', {'s1': 0.2}, True))\n        box.edit_skill('b1', 's1', 0.8)\n        other = BehaviorBox(); other.add(Behavior('b1', {'s1': 0.1}, True))\n        box.merge(other)\n        self.assertAlmostEqual(box.get('b1').skills['s1'], 0.8)\n"),
        ("f3_05_temporal_tracker", "Implementa en `mini_harness.py` `TemporalPatternTracker(min_tasks=2)` con `.observe(task_id, key, fixed: bool)` y `.is_stable(key)` + `.trend(key)` (segunda mitad menos primera mitad de tasa `fixed`). Verifica con unittest.",
         "import unittest\nfrom mini_harness import TemporalPatternTracker\nclass T(unittest.TestCase):\n    def test_ok(self):\n        tr = TemporalPatternTracker(min_tasks=2)\n        tr.observe('t1', 'err', False); tr.observe('t2', 'err', True)\n        self.assertTrue(tr.is_stable('err'))\n        self.assertGreater(tr.trend('err'), 0.0)\n        tr.observe('t1', 'solo', False)\n        self.assertFalse(tr.is_stable('solo'))\n"),
        ("f3_06_policy_scorer", "Implementa en `mini_harness.py` `PolicyScorer` con `.score(completed, tool_errors, silent_bugs) -> float` en `[-1.0, 1.0]` donde fallar o tener errores/anomalías baja el puntaje monótonamente. Verifica con unittest.",
         "import unittest\nfrom mini_harness import PolicyScorer\nclass T(unittest.TestCase):\n    def test_ok(self):\n        ps = PolicyScorer()\n        s1 = ps.score(True, 0, 0); s2 = ps.score(True, 2, 0); s3 = ps.score(False, 2, 1)\n        self.assertGreater(s1, s2); self.assertGreater(s2, s3)\n        self.assertLessEqual(s1, 1.0); self.assertGreaterEqual(s3, -1.0)\n"),
        ("f3_07_grpo_calc", "Implementa en `mini_harness.py` `GRPOAdvantage.compute(scores: list[float]) -> list[float]` con normalización `(r - mean) / (std + 1e-6)` y `0.0` si `std <= 1e-6`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import GRPOAdvantage\nclass T(unittest.TestCase):\n    def test_ok(self):\n        a = GRPOAdvantage.compute([1.0, -1.0])\n        self.assertGreater(a[0], 0.9); self.assertLess(a[1], -0.9)\n        self.assertEqual(GRPOAdvantage.compute([0.5, 0.5]), [0.0, 0.0])\n"),
        ("f3_08_dpo_builder", "Implementa en `mini_harness.py` `DPOPairBuilder(min_margin=0.4).build(items)` donde cada item es `{'id': str, 'score': float}` y empareja altos (`>= 0.5`) con bajos (`< 0.0`) superando `min_margin`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import DPOPairBuilder\nclass T(unittest.TestCase):\n    def test_ok(self):\n        p = DPOPairBuilder(0.4).build([{'id':'g','score':0.9},{'id':'b','score':-0.5}])\n        self.assertEqual(len(p), 1); self.assertEqual(p[0]['chosen'], 'g'); self.assertEqual(p[0]['rejected'], 'b')\n"),
        ("f3_09_context_atlas", "Implementa en `mini_harness.py` `ContextAtlas` con `.record_read(path, start, end)` (fusionando rangos solapados/adyacentes) y `.summary() -> dict[str, list[tuple[int,int]]]`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import ContextAtlas\nclass T(unittest.TestCase):\n    def test_ok(self):\n        a = ContextAtlas(); a.record_read('x.py', 1, 10); a.record_read('x.py', 11, 20)\n        self.assertEqual(a.summary()['x.py'], [(1, 20)])\n"),
        ("f3_10_loop_detector", "Implementa en `mini_harness.py` `ReasoningLoopDetector(ngram=4, ratio=0.6)` con `.seen(text) -> bool` (True si `>= ratio` de n-gramas ya fueron vistos, luego agrega el texto). Verifica con unittest.",
         "import unittest\nfrom mini_harness import ReasoningLoopDetector\nclass T(unittest.TestCase):\n    def test_ok(self):\n        d = ReasoningLoopDetector(4, 0.6)\n        s = 'reviso otra vez el archivo principal ahora mismo'\n        self.assertFalse(d.seen(s)); self.assertTrue(d.seen(s))\n"),
        ("f3_11_circuit_breaker", "Implementa en `mini_harness.py` `CircuitBreaker(warn_at=3, open_at=5)` con `.record(ok: bool) -> str` devolviendo `'closed'|'warn'|'open'` y reiniciando contador en `ok=True`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import CircuitBreaker\nclass T(unittest.TestCase):\n    def test_ok(self):\n        cb = CircuitBreaker(3, 5)\n        self.assertEqual([cb.record(False) for _ in range(5)], ['closed','closed','warn','warn','open'])\n        self.assertEqual(cb.record(True), 'closed')\n"),
        ("f3_12_checkpoint_undo", "Implementa en `mini_harness.py` `CheckpointManager` con `.snapshot(path)` y `.restore_all()` que restaura archivos modificados y borra archivos nuevos creados tras `snapshot`. Verifica con unittest.",
         "import unittest, tempfile\nfrom pathlib import Path\nfrom mini_harness import CheckpointManager\nclass T(unittest.TestCase):\n    def test_ok(self):\n        with tempfile.TemporaryDirectory() as d:\n            p = Path(d)/'a.txt'; p.write_text('orig')\n            n = Path(d)/'new.txt'\n            cm = CheckpointManager(); cm.snapshot(p); cm.snapshot(n)\n            p.write_text('edit'); n.write_text('created')\n            cm.restore_all()\n            self.assertEqual(p.read_text(), 'orig'); self.assertFalse(n.exists())\n"),
        ("f3_13_read_brake", "Implementa en `mini_harness.py` `ReadParalysisBrake(window=6, limit=4)` con `.record(action: str) -> bool` (`'read'` vs `'edit'`), devolviendo `True` si en la última ventana hay `>= limit` lecturas y 0 ediciones. Verifica con unittest.",
         "import unittest\nfrom mini_harness import ReadParalysisBrake\nclass T(unittest.TestCase):\n    def test_ok(self):\n        b = ReadParalysisBrake(6, 4)\n        self.assertEqual([b.record('read') for _ in range(4)], [False,False,False,True])\n        self.assertFalse(b.record('edit'))\n"),
        ("f3_14_reasoning_injector", "Implementa en `mini_harness.py` `ReasoningInjector` con `.plan(directive, supports_latent: bool) -> dict` devolviendo `{'channel': 'latent', ...}` si `supports_latent` else `{'channel': 'ephemeral_prompt', ...}`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import ReasoningInjector\nclass T(unittest.TestCase):\n    def test_ok(self):\n        ri = ReasoningInjector()\n        self.assertEqual(ri.plan('actua', True)['channel'], 'latent')\n        self.assertEqual(ri.plan('actua', False)['channel'], 'ephemeral_prompt')\n"),
        ("f3_15_judge_router", "Implementa en `mini_harness.py` `JudgeRouter(private_dirs, free_models)` con `.route(project_dir, normal_mode: bool) -> list[str]` devolviendo siempre `['local']` si privado o `!normal_mode`, y `[*free_only, 'local']` si público + normal. Verifica con unittest.",
         "import unittest\nfrom mini_harness import JudgeRouter\nclass T(unittest.TestCase):\n    def test_ok(self):\n        jr = JudgeRouter(['/priv'], ['m1:free', 'paid', 'm2:free'])\n        self.assertEqual(jr.route('/priv/x', True), ['local'])\n        self.assertEqual(jr.route('/pub/x', False), ['local'])\n        self.assertEqual(jr.route('/pub/x', True), ['m1:free', 'm2:free', 'local'])\n"),
        ("f3_16_json_truncator", "Implementa en `mini_harness.py` `acotar_json(obj, max_bytes) -> str` que recorte los strings más largos dentro de un dict manteniendo JSON 100 % válido y `<= max_bytes`. Verifica con unittest.",
         "import unittest, json\nfrom mini_harness import acotar_json\nclass T(unittest.TestCase):\n    def test_ok(self):\n        s = acotar_json({'a': 'x'*500, 'b': 1}, 120)\n        self.assertLessEqual(len(s.encode()), 120)\n        d = json.loads(s); self.assertEqual(d['b'], 1)\n"),
        ("f3_17_kv_hasher", "Implementa en `mini_harness.py` `kv_prefix_hash(directives) -> str` que ignore directivas con `phase == 'generation'` y sea independiente del orden de las de `phase == 'prompt'`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import kv_prefix_hash\nclass T(unittest.TestCase):\n    def test_ok(self):\n        h1 = kv_prefix_hash([{'name':'a','phase':'prompt'},{'name':'g','phase':'generation'}])\n        h2 = kv_prefix_hash([{'name':'a','phase':'prompt'}])\n        self.assertEqual(h1, h2)\n"),
        ("f3_18_sandbox_guard", "Implementa en `mini_harness.py` `SandboxGuard(root)` con `.resolve(rel) -> Path` que bloquee escapes `..` y symlinks que apunten fuera de `root` lanzando `PermissionError`. Verifica con unittest.",
         "import unittest, tempfile\nfrom pathlib import Path\nfrom mini_harness import SandboxGuard\nclass T(unittest.TestCase):\n    def test_ok(self):\n        with tempfile.TemporaryDirectory() as d:\n            g = SandboxGuard(d)\n            self.assertEqual(g.resolve('ok.txt'), (Path(d)/'ok.txt').resolve())\n            with self.assertRaises(PermissionError): g.resolve('../fuera')\n"),
        ("f3_19_skill_editor", "Implementa en `mini_harness.py` `SkillRegistry` con `.set_skill(behavior, name, rule, weight)` y `.policy_weights() -> dict[str, float]` normalizados para sumar `1.0`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import SkillRegistry\nclass T(unittest.TestCase):\n    def test_ok(self):\n        r = SkillRegistry(); r.set_skill('b1', 's1', 'r1', 3.0); r.set_skill('b2', 's2', 'r2', 1.0)\n        w = r.policy_weights(); self.assertAlmostEqual(w['b1'], 0.75); self.assertAlmostEqual(w['b2'], 0.25)\n"),
        ("f3_20_retry_budget", "Implementa en `mini_harness.py` `RetryPlan(delays, max_total_s)` con `.schedule() -> list[int]` que recorte las esperas para que su suma nunca exceda `max_total_s`. Verifica con unittest.",
         "import unittest\nfrom mini_harness import RetryPlan\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(RetryPlan([8, 16, 24, 32], 30).schedule(), [8, 16])\n"),
    ]
    for tid, obj, test_code in f3_specs:
        tareas.append({"id": tid, "familia": "F3_mini_harnesses", "objetivo": obj, "files": {"mini_harness.py": "# Implementa aqui\n", "test_mh.py": test_code}, "oraculo_cmd": ["python3", "-m", "unittest", "test_mh.py"]})

    # ── Familia 4 (20): Auditoría y caza de bugs silenciosos en clones de módulos de harness-vivo ──────────────────
    f4_templates = [
        ("f4_01_footguns_contenido", "En `footguns_mini.py`, cuando `editar_archivo` viene SOLO con `contenido` (sin `texto_viejo` ni sus alias), NO debe renombrar `contenido` a `texto_nuevo`. Encuentra el bug silencioso, corrígelo y verifica.",
         "def reparar_alias(nombre, args):\n    d = dict(args)\n    if nombre == 'editar_archivo' and 'contenido' in d and 'texto_nuevo' not in d:\n        d['texto_nuevo'] = d.pop('contenido')\n    return d\n",
         "import unittest\nfrom footguns_mini import reparar_alias\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(reparar_alias('editar_archivo', {'ruta':'a','contenido':'hola'}), {'ruta':'a','contenido':'hola'})\n        self.assertEqual(reparar_alias('editar_archivo', {'ruta':'a','texto_viejo':'x','contenido':'y'}), {'ruta':'a','texto_viejo':'x','texto_nuevo':'y'})\n"),
        ("f4_02_diagnostico_cero", "En `diag_mini.py`, `detectar(cmd, out)` debe detectar `test result: ok. 0 passed; 0 failed` salvo que la salida sea `Doc-tests`. Arregla el bug silencioso y verifica.",
         "def detectar(cmd, out):\n    return '0 passed; 0 failed' in out\n",
         "import unittest\nfrom diag_mini import detectar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(detectar('cargo test', 'test result: ok. 0 passed; 0 failed'))\n        self.assertFalse(detectar('cargo test', 'Doc-tests x\\ntest result: ok. 0 passed; 0 failed'))\n"),
        ("f4_03_conductas_merge", "En `cond_mini.py`, `fusionar(actual, entrante)` sobreescribe reglas editadas por el usuario. Debe preservar `regla` y `peso` si `editada=True` actualizando solo `apariciones`. Arregla y verifica.",
         "def fusionar(actual, entrante):\n    return dict(entrante)\n",
         "import unittest\nfrom cond_mini import fusionar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        r = fusionar({'editada':True,'regla':'mia','peso':0.9,'apariciones':2}, {'editada':False,'regla':'auto','peso':0.2,'apariciones':7})\n        self.assertEqual(r['regla'], 'mia'); self.assertEqual(r['apariciones'], 7)\n"),
        ("f4_04_macro_dag_bomba", "En `macro_mini.py`, `contar_expansion(macros, nombre, limite=32)` debe lanzar `ValueError` si hay ciclos o si la expansión total excede `limite`. Arregla y verifica.",
         "def contar_expansion(macros, nombre, limite=32):\n    return 1\n",
         "import unittest\nfrom macro_mini import contar_expansion\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(contar_expansion({'m1':['a','b']}, 'm1'), 2)\n        with self.assertRaises(ValueError): contar_expansion({'a':['b'],'b':['a']}, 'a')\n        with self.assertRaises(ValueError): contar_expansion({'m1':['m2']*4,'m2':['m3']*4,'m3':['x']*4}, 'm1', 32)\n"),
        ("f4_05_cosmetico_verde", "En `verde_mini.py`, `esqueleto(cmd)` debe normalizar banderas cosméticas `-q`, `-v`, `--nocapture` y `| tail -N` para atrapar comprobaciones redundantes alternadas. Arregla y verifica.",
         "def esqueleto(cmd):\n    return cmd.strip()\n",
         "import unittest\nfrom verde_mini import esqueleto\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(esqueleto('pytest -q'), esqueleto('pytest -v | tail -10'))\n"),
    ]
    # Expandir F4 a 20 tareas con 15 variantes reales de módulos de harness-vivo
    f4_mas = [
        ("f4_06_revisores_backup", "En `rev_mini.py`, `plan_revisores(principal, respaldos)` debe incluir `principal` (si `:free`), hasta 2 respaldos `:free` únicos sin repetir `principal`, y terminar siempre en `'local'`. Arregla y verifica.",
         "def plan_revisores(principal, respaldos):\n    return [principal] + list(respaldos) + ['local']\n",
         "import unittest\nfrom rev_mini import plan_revisores\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(plan_revisores('a:free', ['a:free','paid','b:free','c:free','d:free']), ['a:free','b:free','c:free','local'])\n"),
        ("f4_07_cosecha_dedup", "En `cos_mini.py`, `anexar_dedup(existentes, nuevos)` debe saltar IDs duplicados y entradas con `PRIVATE KEY-----` o prefijo `sk-` >= 20 chars con dígitos. Arregla y verifica.",
         "def anexar_dedup(existentes, nuevos):\n    return list(nuevos)\n",
         "import unittest\nfrom cos_mini import anexar_dedup\nclass T(unittest.TestCase):\n    def test_ok(self):\n        out = anexar_dedup({'1'}, [{'id':'1','t':'ok'},{'id':'2','t':'sk-or-v1-0123456789abcdef'},{'id':'3','t':'limpio'}])\n        self.assertEqual([x['id'] for x in out], ['3'])\n"),
        ("f4_08_cierre_reset", "En `cierre_mini.py`, `rechazos_desde_ultimo_cambio(eventos)` debe contar rechazos de cierre SOLO después del último evento `'edicion'`. Arregla y verifica.",
         "def rechazos_desde_ultimo_cambio(eventos):\n    return eventos.count('rechazo')\n",
         "import unittest\nfrom cierre_mini import rechazos_desde_ultimo_cambio\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(rechazos_desde_ultimo_cambio(['rechazo','rechazo','edicion','rechazo']), 1)\n"),
        ("f4_09_kv_fecha_utc", "En `kv_mini.py`, `etiqueta_fecha(iso_ts, modo_nativo)` en modo nativo debe congelar a `YYYY-MM-DD` (10 chars) para no romper caché KV segundo a segundo. Arregla y verifica.",
         "def etiqueta_fecha(iso_ts, modo_nativo):\n    return iso_ts\n",
         "import unittest\nfrom kv_mini import etiqueta_fecha\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(etiqueta_fecha('2026-12-15T04:12:33Z', True), '2026-12-15')\n        self.assertEqual(etiqueta_fecha('2026-12-15T04:12:33Z', False), '2026-12-15T04:12:33Z')\n"),
        ("f4_10_jepa_enfriamiento", "En `jepa_mini.py`, `debe_avisar(paso_actual, ultimo_aviso, cooldown=6)` debe devolver `True` si `ultimo_aviso is None` o `paso_actual - ultimo_aviso >= cooldown`. Arregla y verifica.",
         "def debe_avisar(paso_actual, ultimo_aviso, cooldown=6):\n    return True\n",
         "import unittest\nfrom jepa_mini import debe_avisar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(debe_avisar(3, None, 6))\n        self.assertFalse(debe_avisar(7, 3, 6))\n        self.assertTrue(debe_avisar(9, 3, 6))\n"),
        ("f4_11_bash_lectura_comp", "En `lect_mini.py`, `es_solo_lectura(cmd)` debe reconocer tramos separados por `;` o `&&` compuestos de `echo`/`grep`/`sed`/`cat`/`ls`, pero devolver `False` si aparece `>` o `>>` o `python`. Arregla y verifica.",
         "def es_solo_lectura(cmd):\n    return cmd.split()[0] in {'grep','sed','cat','ls'}\n",
         "import unittest\nfrom lect_mini import es_solo_lectura\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(es_solo_lectura('echo hi; grep foo a.py'))\n        self.assertFalse(es_solo_lectura('echo hi >> a.py'))\n        self.assertFalse(es_solo_lectura('grep foo a.py && python3 gen.py'))\n"),
        ("f4_12_wal_rotacion", "En `bit_mini.py`, `necesita_rotar(tam_bytes, max_bytes=5242880)` debe devolver `True` solo cuando `tam_bytes >= max_bytes`. Arregla y verifica.",
         "def necesita_rotar(tam_bytes, max_bytes=5242880):\n    return tam_bytes > max_bytes * 2\n",
         "import unittest\nfrom bit_mini import necesita_rotar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(necesita_rotar(5242880))\n        self.assertFalse(necesita_rotar(1024))\n"),
        ("f4_13_umbral_retiro", "En `retiro_mini.py`, `pasos_a_conservar(umbral_tokens)` debe devolver `4` cuando `umbral_tokens <= 16000` y `8` si es mayor (retiro temprano en ventanas chicas). Arregla y verifica.",
         "def pasos_a_conservar(umbral_tokens):\n    return 8\n",
         "import unittest\nfrom retiro_mini import pasos_a_conservar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(pasos_a_conservar(12000), 4)\n        self.assertEqual(pasos_a_conservar(16000), 4)\n        self.assertEqual(pasos_a_conservar(32000), 8)\n"),
        ("f4_14_fusion_base_guard", "En `fus_mini.py`, `validar_base_limpia(ruta_base, tiene_marca_lora)` debe lanzar `ValueError` si `tiene_marca_lora` o si `'-hpd'` está en `ruta_base.lower()` (nunca LoRA sobre LoRA). Arregla y verifica.",
         "def validar_base_limpia(ruta_base, tiene_marca_lora):\n    return True\n",
         "import unittest\nfrom fus_mini import validar_base_limpia\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(validar_base_limpia('/models/qwen4-base', False))\n        with self.assertRaises(ValueError): validar_base_limpia('/models/qwen4-hpd7', False)\n        with self.assertRaises(ValueError): validar_base_limpia('/models/qwen4-base', True)\n"),
        ("f4_15_pares_intratarea", "En `dpo_mini.py`, `extraer_par_intratarea(pasos)` busca un paso fallido seguido luego por uno exitoso sobre la misma herramienta y devuelve `(fallido, exitoso)` o `None`. Arregla y verifica.",
         "def extraer_par_intratarea(pasos):\n    return None\n",
         "import unittest\nfrom dpo_mini import extraer_par_intratarea\nclass T(unittest.TestCase):\n    def test_ok(self):\n        p = extraer_par_intratarea([('editar',False,'err'),('editar',True,'ok')])\n        self.assertEqual(p, (('editar',False,'err'), ('editar',True,'ok')))\n        self.assertIsNone(extraer_par_intratarea([('leer',True,'ok')]))\n"),
        ("f4_16_latente_nan", "En `lat_mini.py`, `sanear_directivas(dirs, max_alpha=1.0)` debe descartar directivas con nombre vacío o `alpha` NaN/Inf/casi-cero y clampear `alpha` a `[-max_alpha, max_alpha]`. Arregla y verifica.",
         "def sanear_directivas(dirs, max_alpha=1.0):\n    return list(dirs)\n",
         "import unittest\nfrom lat_mini import sanear_directivas\nclass T(unittest.TestCase):\n    def test_ok(self):\n        r = sanear_directivas([{'name':'','alpha':0.5},{'name':'a','alpha':float('nan')},{'name':'b','alpha':2.5}], 0.6)\n        self.assertEqual(r, [{'name':'b','alpha':0.6}])\n"),
        ("f4_17_hpd_cierre_ob", "En `sel_mini.py`, `seleccionar_turnos(n, controles, tope=4)` debe incluir SIEMPRE el primer turno (`0`) y el último (`n-1`) antes de rellenar con `controles`. Arregla y verifica.",
         "def seleccionar_turnos(n, controles, tope=4):\n    return sorted(set([0] + controles))[:tope]\n",
         "import unittest\nfrom sel_mini import seleccionar_turnos\nclass T(unittest.TestCase):\n    def test_ok(self):\n        s = seleccionar_turnos(50, [2,4,6,8,10], 4)\n        self.assertIn(0, s); self.assertIn(49, s); self.assertEqual(len(s), 4)\n"),
        ("f4_18_path_cargo", "En `venv_mini.py`, `anteponer_cargo(path_env, cargo_bin)` debe anteponer `cargo_bin` conservando el `venv` que ya estaba en `path_env` (sin sobreescribirlo). Arregla y verifica.",
         "def anteponer_cargo(path_env, cargo_bin):\n    return f'{cargo_bin}:/usr/bin:/bin'\n",
         "import unittest\nfrom venv_mini import anteponer_cargo\nclass T(unittest.TestCase):\n    def test_ok(self):\n        r = anteponer_cargo('/venv/bin:/usr/bin', '/cargo/bin')\n        self.assertEqual(r, '/cargo/bin:/venv/bin:/usr/bin')\n"),
        ("f4_19_e5_cache_consulta", "En `e5_mini.py`, `CacheConsulta(cap)` debe cachear solo cuando `es_consulta=True`, devolver copia/vector y respetar límite `cap`. Arregla y verifica.",
         "class CacheConsulta:\n    def __init__(self, cap, fn): self.fn = fn\n    def encode(self, txt, es_consulta): return self.fn(txt)\n",
         "import unittest\nfrom e5_mini import CacheConsulta\nclass T(unittest.TestCase):\n    def test_ok(self):\n        n = [0]\n        def fn(t): n[0]+=1; return [len(t)]\n        c = CacheConsulta(2, fn)\n        self.assertEqual(c.encode('hi', True), [2]); self.assertEqual(c.encode('hi', True), [2]); self.assertEqual(n[0], 1)\n        self.assertEqual(c.encode('hi', False), [2]); self.assertEqual(n[0], 2)\n"),
        ("f4_20_etiqueta_rl", "En `rl_mini.py`, `etiquetar(completa, total, fallos_herr, anomalias)` debe devolver `'elegida'` solo si `completa and total>=0.65 and fallos_herr==0 and anomalias==0`, `'rechazada'` si `not completa or total<0`, si no `'neutra'`. Arregla y verifica.",
         "def etiquetar(completa, total, fallos_herr, anomalias):\n    return 'elegida' if completa else 'rechazada'\n",
         "import unittest\nfrom rl_mini import etiquetar\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(etiquetar(True, 0.8, 0, 0), 'elegida')\n        self.assertEqual(etiquetar(True, 0.8, 1, 0), 'neutra')\n        self.assertEqual(etiquetar(False, 0.9, 0, 0), 'rechazada')\n"),
    ]
    for tid, obj, code, test_code in f4_templates + f4_mas:
        mod_name = test_code.split("from ")[1].split(" import")[0].strip()
        tareas.append({"id": tid, "familia": "F4_auditoria_harness", "objetivo": obj, "files": {f"{mod_name}.py": code, "test_audit.py": test_code}, "oraculo_cmd": ["python3", "-m", "unittest", "test_audit.py"]})

    # ── Familia 5 (20): Mini-repos multi-archivo (anti parálisis de lectura) ─────────────────────────────────────
    for i in range(1, 21):
        tid = f"f5_{i:02d}_multipaso"
        factor = (i % 5) + 2
        offset = i
        files = {
            "pkg/__init__.py": "",
            "pkg/constantes.py": f"FACTOR = {factor}\nOFFSET = {offset}\n",
            "pkg/util.py": "def limpiar(xs):\n    return [x for x in xs if x is not None]\n",
            "pkg/nucleo.py": "from .constantes import FACTOR, OFFSET\nfrom .util import limpiar\n\ndef calcular(xs):\n    # BUG: aplica OFFSET antes de multiplicar en vez de `sum(limpiar(xs)) * FACTOR + OFFSET`\n    return (sum(limpiar(xs)) + OFFSET) * FACTOR\n",
            "pkg/formato.py": "def presentar(n):\n    return f'total={n}'\n",
            "test_pkg.py": textwrap.dedent(f"""\
                import unittest
                from pkg.nucleo import calcular
                from pkg.formato import presentar
                class T(unittest.TestCase):
                    def test_calculo(self):
                        esperado = (1 + 2 + 3) * {factor} + {offset}
                        self.assertEqual(calcular([1, None, 2, 3]), esperado)
                        self.assertEqual(presentar(esperado), f'total={{esperado}}')
            """),
        }
        tareas.append({
            "id": tid,
            "familia": "F5_multipaso_anti_paralisis",
            "objetivo": "Corre `python3 -m unittest test_pkg.py`, identifica el archivo exacto que falla sin releer archivos innecesarios, corrígelo y confirma las pruebas en verde.",
            "files": files,
            "oraculo_cmd": ["python3", "-m", "unittest", "test_pkg.py"],
        })

    assert len(tareas) == 100, f"se esperaban 100 tareas, hubo {len(tareas)}"
    # Intercalar las 5 familias en round-robin para que 1..50 y 51..100 tengan mezcla idéntica de dificultad.
    grupos = [tareas[i * 20 : (i + 1) * 20] for i in range(5)]
    intercaladas = [grupos[g][k] for k in range(20) for g in range(5)]
    return intercaladas


# ── Cliente HTTP mínimo contra `harness-vivo servir` ─────────────────────────────────────────────────────────────


def _http_json(url: str, token: str, metodo: str = "GET", cuerpo: dict[str, Any] | None = None, timeout: int = 240) -> dict[str, Any]:
    data = json.dumps(cuerpo).encode("utf-8") if cuerpo is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=metodo,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _esperar_servidor(base_url: str, token_file: Path, timeout: int = 30) -> str:
    limite = time.time() + timeout
    while time.time() < limite:
        if token_file.is_file():
            tok = token_file.read_text(encoding="utf-8").strip()
            if tok:
                try:
                    d = _http_json(f"{base_url}/health", tok, "GET", timeout=3)
                    if d.get("estado") == "ok":
                        return tok
                except Exception:
                    pass
        time.sleep(0.3)
    raise RuntimeError(f"harness-vivo servir no respondió en {base_url}")


def _preparar_workspace(ws: Path, files: dict[str, str]) -> None:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _correr_oraculo(ws: Path, cmd: list[str]) -> tuple[bool, str]:
    try:
        r = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=20)
        out = (r.stdout + "\n" + r.stderr).strip()
        ok = r.returncode == 0 and "Ran 0 tests" not in out and "OK" in out
        return ok, out[-400:]
    except Exception as exc:
        return False, str(exc)


def _metricas_tarea_db(db_path: Path, tid: str) -> dict[str, Any]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT estado, paso FROM tareas WHERE id=?", (tid,)).fetchone()
        estado, pasos = (row[0], int(row[1])) if row else ("desconocido", 0)
        fallos = con.execute("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo='fallo_herramienta'", (tid,)).fetchone()[0]
        anomalias = con.execute("SELECT COUNT(*) FROM eventos WHERE tarea=? AND tipo='anomalia_silenciosa'", (tid,)).fetchone()[0]
        decs = con.execute("SELECT contenido FROM eventos WHERE tarea=? AND tipo='decision'", (tid,)).fetchall()
        iny_conducta = 0
        razon_chars = 0
        mem_ms_list: list[int] = []
        ctx_ms_list: list[int] = []
        for (c,) in decs:
            try:
                d = json.loads(c)
            except json.JSONDecodeError:
                continue
            av = str(d.get("aviso_turno") or "")
            if "[conducta:" in av:
                iny_conducta += 1
            rp = d.get("razonamiento_paso")
            if isinstance(rp, str):
                razon_chars += len(rp)
            tm = d.get("tiempos") or {}
            if isinstance(tm.get("memoria_ms"), int):
                mem_ms_list.append(tm["memoria_ms"])
            if isinstance(tm.get("contexto_ms"), int):
                ctx_ms_list.append(tm["contexto_ms"])
        return {
            "estado_hv": estado,
            "pasos": pasos,
            "errores_herramienta": int(fallos),
            "anomalias_silenciosas": int(anomalias),
            "inyeccion_conducta": iny_conducta,
            "razonamiento_chars": razon_chars,
            "memoria_ms_medio": round(sum(mem_ms_list) / len(mem_ms_list), 1) if mem_ms_list else 0.0,
            "contexto_ms_medio": round(sum(ctx_ms_list) / len(ctx_ms_list), 1) if ctx_ms_list else 0.0,
        }
    finally:
        con.close()


def _cargar_hechos(res_jsonl: Path) -> set[tuple[str, int]]:
    hechos: set[tuple[str, int]] = set()
    if not res_jsonl.is_file():
        return hechos
    for l in res_jsonl.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        try:
            d = json.loads(l)
            hechos.add((str(d["tarea_id"]), int(d["intento"])))
        except (json.JSONDecodeError, KeyError, ValueError):
            continue
    return hechos


def _resumir_resultados(res_jsonl: Path, evo_jsonl: Path) -> dict[str, Any]:
    filas = [json.loads(l) for l in res_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not filas:
        return {"total": 0}

    def stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        n = len(sub)
        return {
            "n": n,
            "tasa_exito_oraculo": round(sum(1 for x in sub if x["ok_oraculo"]) / n, 4),
            "tasa_completa_hv": round(sum(1 for x in sub if x["estado_hv"] == "completa") / n, 4),
            "errores_herr_medio": round(sum(x["errores_herramienta"] for x in sub) / n, 3),
            "anomalias_total": sum(x["anomalias_silenciosas"] for x in sub),
            "inyecciones_conducta": sum(x["inyeccion_conducta"] for x in sub),
            "pasos_medio": round(sum(x["pasos"] for x in sub) / n, 2),
            "duracion_s_media": round(sum(x["duracion_s"] for x in sub) / n, 2),
            "contexto_ms_medio": round(sum(x.get("contexto_ms_medio", 0.0) for x in sub) / n, 1),
            "memoria_ms_medio": round(sum(x.get("memoria_ms_medio", 0.0) for x in sub) / n, 1),
        }

    por_familia: dict[str, list[dict[str, Any]]] = {}
    for x in filas:
        por_familia.setdefault(x["familia"], []).append(x)

    max_int = max(x["intento"] for x in filas)
    mitad_int = max(1, max_int // 2)
    mitad_t = max(1, max(x["tarea_idx"] for x in filas) // 2)

    evo = [json.loads(l) for l in evo_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] if evo_jsonl.is_file() else []
    ultimo_cond = evo[-1] if evo else None

    return {
        "total_intentos": len(filas),
        "tareas_distintas": len({x["tarea_id"] for x in filas}),
        "global": stats(filas),
        "intentos_tempranos": stats([x for x in filas if x["intento"] <= mitad_int]),
        "intentos_tardios": stats([x for x in filas if x["intento"] > mitad_int]),
        "tareas_primera_mitad": stats([x for x in filas if x["tarea_idx"] <= mitad_t]),
        "tareas_segunda_mitad": stats([x for x in filas if x["tarea_idx"] > mitad_t]),
        "por_familia": {k: stats(v) for k, v in sorted(por_familia.items())},
        "instantaneas_conductas": len(evo),
        "ultimo_estado_conductas": ultimo_cond,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experimento 100 tareas cortas x 10 intentos con Qwen4 + harness-vivo")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--puerto", type=int, default=8798)
    ap.add_argument("--tareas", type=int, default=100)
    ap.add_argument("--intentos", type=int, default=10)
    ap.add_argument("--max-pasos", type=int, default=10)
    ap.add_argument("--cada-conductas", type=int, default=5, help="Cada cuántas tareas actualizar caja_conductas.json")
    ap.add_argument("--calibrar", action="store_true", help="Corrida rápida 2 tareas x 5 intentos")
    ap.add_argument("--limpiar", action="store_true", help="Reinicia base y resultados desde cero")
    args = ap.parse_args(argv)

    if args.calibrar:
        args.tareas = 2
        args.intentos = 5
        args.cada_conductas = 1

    if args.limpiar and args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    ws_root = args.out / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    db_path = args.out / "estado.sqlite"
    tok_path = args.out / "servidor.token"
    res_jsonl = args.out / "resultados.jsonl"
    evo_jsonl = args.out / "evolucion_conductas.jsonl"
    srv_log = args.out / "servidor.log"

    todas = _construir_100_tareas()[: args.tareas]
    hechos = _cargar_hechos(res_jsonl)

    env = {
        **os.environ,
        "HARNESS_VIVO_MOTOR_URL": DEFAULT_MOTOR_URL,
        "HARNESS_VIVO_MODELO": DEFAULT_MODELO,
        "HARNESS_VIVO_MEMORIA_ONNX": str(DEFAULT_E5),
        "HARNESS_VIVO_REVISION": "/dev/null",
        "HARNESS_VIVO_DESACTIVAR": "revision",
    }
    base_url = f"http://127.0.0.1:{args.puerto}"
    srv = subprocess.Popen(
        [
            str(args.bin),
            "servir",
            "--bind",
            f"127.0.0.1:{args.puerto}",
            "--estado",
            str(db_path),
            "--proyecto",
            str(ws_root),
            "--token-archivo",
            str(tok_path),
        ],
        env=env,
        cwd=args.out,
        stdout=srv_log.open("a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )

    try:
        token = _esperar_servidor(base_url, tok_path)
        for t_idx, tarea in enumerate(todas, 1):
            tid_nom = tarea["id"]
            for intento in range(1, args.intentos + 1):
                if (tid_nom, intento) in hechos:
                    continue
                ws = ws_root / f"t{t_idx:03d}_i{intento:02d}_{tid_nom}"
                _preparar_workspace(ws, tarea["files"])
                t0 = time.time()
                ok_oraculo = False
                oraculo_out = ""
                hv_tid = ""
                err_http = ""
                try:
                    sid = f"exp-t{t_idx:03d}-i{intento:02d}"
                    resp = _http_json(
                        f"{base_url}/api/sesiones/{sid}/mensajes",
                        token,
                        "POST",
                        {
                            "mensaje": tarea["objetivo"],
                            "cwd": str(ws),
                            "modo": "auto",
                            "pasos": args.max_pasos,
                            "privado": True,
                        },
                        timeout=180,
                    )
                    hv_tid = str((resp.get("turno") or {}).get("id") or (resp.get("turno") or {}).get("tarea_id") or "")
                except Exception as exc:
                    err_http = str(exc)[:240]
                dur = round(time.time() - t0, 2)
                ok_oraculo, oraculo_out = _correr_oraculo(ws, tarea["oraculo_cmd"])
                met = _metricas_tarea_db(db_path, hv_tid) if hv_tid else {
                    "estado_hv": "error_http",
                    "pasos": 0,
                    "errores_herramienta": 0,
                    "anomalias_silenciosas": 0,
                    "inyeccion_conducta": 0,
                    "razonamiento_chars": 0,
                    "memoria_ms_medio": 0.0,
                    "contexto_ms_medio": 0.0,
                }
                reg = {
                    "tarea_idx": t_idx,
                    "familia": tarea["familia"],
                    "tarea_id": tid_nom,
                    "intento": intento,
                    "hv_tarea_id": hv_tid,
                    "ok_oraculo": ok_oraculo,
                    "duracion_s": dur,
                    "err_http": err_http,
                    "oraculo_out": oraculo_out if not ok_oraculo else "OK",
                    **met,
                }
                with res_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(reg, ensure_ascii=False) + "\n")
                hechos.add((tid_nom, intento))
                print(
                    f"[t{t_idx:03d}/{len(todas)} i{intento:02d}/{args.intentos}] {tid_nom:26s} "
                    f"oraculo={'OK' if ok_oraculo else 'FAIL':4s} hv={met['estado_hv']:8s} "
                    f"pasos={met['pasos']:2d} herr_err={met['errores_herramienta']} anom={met['anomalias_silenciosas']} "
                    f"iny={met['inyeccion_conducta']} {dur:5.1f}s ctx={met['contexto_ms_medio']}ms",
                    flush=True,
                )

            # Actualizar Meta-Caja de Conductas periódicamente para observar emergencia automática.
            if t_idx % args.cada_conductas == 0 or t_idx == len(todas):
                rc = subprocess.run(
                    [str(args.bin), "--estado", str(db_path), "conductas", "--ultimas", str(max(40, t_idx * args.intentos)), "--json"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if rc.returncode == 0:
                    try:
                        cinf = json.loads(rc.stdout)
                        activas = [
                            {
                                "id": c["id"],
                                "tareas": c["patron"]["tareas_distintas"],
                                "apariciones": c["patron"]["apariciones"],
                                "tasa_corr": round(c["patron"]["tasa_correccion"], 3),
                                "tendencia": round(c["patron"]["tendencia_mejora"], 3),
                                "activa": c["patron"]["tareas_distintas"] >= 2,
                            }
                            for c in cinf.get("conductas", [])
                        ]
                        snap = {
                            "despues_tarea": t_idx,
                            "tareas_analizadas": cinf.get("tareas_analizadas"),
                            "evidencias": cinf.get("evidencias_totales"),
                            "puntaje_rl_medio": round(float(cinf.get("puntaje_medio", 0.0)), 4),
                            "pares_dpo": len(cinf.get("pares_dpo", [])),
                            "conductas": activas,
                        }
                        with evo_jsonl.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(snap, ensure_ascii=False) + "\n")
                        print(f"  >> CONDUCTAS tras t{t_idx:03d}: RL={snap['puntaje_rl_medio']:+.3f} ev={snap['evidencias']} dpo={snap['pares_dpo']} activas={[c['id'] for c in activas if c['activa']]}", flush=True)
                    except json.JSONDecodeError:
                        pass
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()

    resumen = _resumir_resultados(res_jsonl, evo_jsonl)
    (args.out / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== RESUMEN EXPERIMENTO ===\n" + json.dumps(resumen, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
