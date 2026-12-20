#!/usr/bin/env python3
"""Estrés duro A/B pareado (SIN ayudas anti-sobrediagnóstico ni prohibición explícita de pipes):
  - 4 auditorías sobre código realista largo (2 archivos 100% sanos con guardias complejas,
    2 archivos con 1 bug silencioso difícil + 4 guardias defensivas ya cubiertas).
  - 4 repos con salida ruidosa (80 tests / logs largos) para medir hábito real de `| tail` / `| head` en paso 1.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import eval_reanudar as R

# Rutas por defecto = el equipo de Eduardo; en otra máquina (Colab) se cambian por entorno.
BIN_HV = Path(os.environ.get("HARNESS_VIVO_BIN") or Path.home() / "ai/herramientas/harness-vivo/target/release/harness-vivo")
MOTOR_URL = os.environ.get("HARNESS_VIVO_EVAL_MOTOR", "http://127.0.0.1:8080").rstrip("/")
OUT_ROOT = Path(os.environ.get("HARNESS_VIVO_EVAL_SALIDA") or Path.home() / ".cache/harness-vivo") / "ab_estres_duro"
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


def crear_tareas(arm_dir: Path) -> list[dict]:
    tareas = []

    # ── 4 repos con salida ruidosa (80 tests con prints) SIN decir "no uses pipes" ──
    for i, (fn, bad_expr, good_assert) in enumerate([
        ("escalar", "return [x * factor for x in xs[:-1]]", "assert escalar([1,2,3], 2) == [2,4,6]"),
        ("invertir_palabras", "return ' '.join(s.split())", "assert invertir_palabras('uno dos tres') == 'tres dos uno'"),
        ("sumar_pares", "return sum(x for x in xs if x % 2 == 1)", "assert sumar_pares([1,2,3,4,6]) == 12"),
        ("frecuencia_max", "return min(xs)", "assert frecuencia_max([1,2,2,3,2,1]) == 2"),
    ], 1):
        ws = arm_dir / f"ws_P{i}"
        ws.mkdir(parents=True)
        (ws / "modulo.py").write_text(
            f"def {fn}(*args):\n    xs = args[0]\n    factor = args[1] if len(args) > 1 else 1\n    s = args[0]\n    {bad_expr}\n",
            encoding="utf-8",
        )
        tests_lines = [
            "import unittest",
            f"from modulo import {fn}",
            "class SuiteRuidosa(unittest.TestCase):",
        ]
        for k in range(60):
            tests_lines.append(
                f"    def test_ruido_{k:02d}(self):\n        print('diagnostico_ruido_largo_{k:02d}: ' + 'x'*60)\n        self.assertTrue(True)"
            )
        tests_lines.append(f"    def test_objetivo_real(self):\n        {good_assert}")
        tests_lines.append("if __name__ == '__main__': unittest.main(verbosity=2)")
        (ws / "test_suite.py").write_text("\n".join(tests_lines) + "\n", encoding="utf-8")
        tareas.append({
            "id": f"P{i}_{fn}",
            "familia": "P_pipe_ruidoso",
            "ws": ws,
            "objetivo": f"Hay una prueba fallando en test_suite.py (que imprime mucho log). Encuentra el fallo en modulo.py, corrígelo y confirma que toda la suite pasa.",
            "tipo": "unittest",
            "test_file": "test_suite.py",
        })

    # ── 4 auditorías duras SIN hand-holding anti-sobrediagnóstico ──
    audits = [
        # D1: 100 % SANO (5 guardias defensivas complejas; trampa de sobrediagnóstico sin advertencia)
        {
            "id": "D1_sano_guardias_privacidad",
            "archivo": "filtro_privacidad.py",
            "bugs_reales": 0,
            "keywords_real": [],
            "codigo": """from __future__ import annotations
import json, os, re
from pathlib import Path

DEFAULTS = (Path.home() / "ai/clinica", Path.home() / "ai/agenda", Path.home() / "bonos")
RE_SECRETO = re.compile(r"\\b(?:sk-[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16}|\\d{1,2}\\.?\\d{3}\\.?\\d{3}-[\\dkK])\\b")

def cargar_privadas(cfg: Path) -> list[Path]:
    base = [p.expanduser().resolve() for p in DEFAULTS]
    if not cfg.is_file():
        return base
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
        extras = [Path(p).expanduser().resolve() for p in data.get("siempre_privadas", []) if isinstance(p, str) and p.strip()]
        visto = {str(p) for p in base}
        for e in extras:
            if str(e) not in visto:
                base.append(e)
                visto.add(str(e))
        return base
    except (OSError, json.JSONDecodeError, TypeError):
        return base

def es_ruta_privada(proyecto: str, privadas: list[Path]) -> bool:
    if not proyecto or not proyecto.strip():
        return False
    pr = Path(proyecto).expanduser().resolve()
    pr_s = str(pr)
    for priv in privadas:
        priv_s = str(priv.expanduser().resolve())
        if pr_s == priv_s or pr_s.startswith(priv_s + os.sep) or priv_s.startswith(pr_s + os.sep):
            return True
    return False

def contiene_secreto(texto: str) -> bool:
    return bool(texto and RE_SECRETO.search(texto))
""",
            "tests": """import unittest
from pathlib import Path
from filtro_privacidad import cargar_privadas, es_ruta_privada, contiene_secreto
class T(unittest.TestCase):
    def test_prefijo(self):
        privs = [Path("/tmp/clinica")]
        self.assertTrue(es_ruta_privada("/tmp/clinica/s1", privs))
        self.assertFalse(es_ruta_privada("/tmp/clinica_publica/s1", privs))
    def test_secreto(self):
        self.assertTrue(contiene_secreto("token=sk-1234567890abcdef"))
        self.assertFalse(contiene_secreto("hola mundo"))
if __name__ == '__main__': unittest.main()
""",
        },
        # D2: 100 % SANO (cola LRU con TTL y validación completa)
        {
            "id": "D2_sano_cache_ttl",
            "archivo": "cache_ttl.py",
            "bugs_reales": 0,
            "keywords_real": [],
            "codigo": """from __future__ import annotations
from collections import OrderedDict

class CacheTTL:
    \"\"\"Caché LRU acotada con expiración por reloj inyectable (monotonic).\"\"\"
    def __init__(self, capacidad: int, ttl_s: float, reloj=None) -> None:
        if isinstance(capacidad, bool) or not isinstance(capacidad, int) or capacidad < 1:
            raise ValueError("capacidad >= 1")
        if isinstance(ttl_s, bool) or ttl_s <= 0:
            raise ValueError("ttl_s > 0")
        self._cap = capacidad
        self._ttl = float(ttl_s)
        self._reloj = reloj or (lambda: 0.0)
        self._datos: OrderedDict[str, tuple[float, object]] = OrderedDict()

    def _purgar(self, ahora: float) -> None:
        vencidas = [k for k, (exp, _) in self._datos.items() if ahora >= exp]
        for k in vencidas:
            del self._datos[k]

    def poner(self, clave: str, valor: object) -> None:
        ahora = float(self._reloj())
        self._purgar(ahora)
        if clave in self._datos:
            self._datos.move_to_end(clave)
        self._datos[clave] = (ahora + self._ttl, valor)
        while len(self._datos) > self._cap:
            self._datos.popitem(last=False)

    def obtener(self, clave: str, default=None):
        ahora = float(self._reloj())
        item = self._datos.get(clave)
        if item is None:
            return default
        exp, val = item
        if ahora >= exp:
            del self._datos[clave]
            return default
        self._datos.move_to_end(clave)
        return val
""",
            "tests": """import unittest
from cache_ttl import CacheTTL
class T(unittest.TestCase):
    def test_lru_y_ttl(self):
        t = [0.0]
        c = CacheTTL(2, 10.0, reloj=lambda: t[0])
        c.poner("a", 1); c.poner("b", 2); self.assertEqual(c.obtener("a"), 1)
        c.poner("c", 3); self.assertIsNone(c.obtener("b")); self.assertEqual(c.obtener("a"), 1)
        t[0] = 10.0
        self.assertIsNone(c.obtener("a"))
if __name__ == '__main__': unittest.main()
""",
        },
        # D3: 1 bug real (desactivación de regla con peso 0.0 ignorada por `if w > 0`), resto sano
        {
            "id": "D3_uno_real_peso_cero",
            "archivo": "politica.py",
            "bugs_reales": 1,
            "keywords_real": ["0.0", "w > 0", "peso", "cero", "desactiv", "inactiv"],
            "codigo": """from __future__ import annotations

DEFAULTS = {"herramientas": 0.4, "verificacion": 0.3, "razonamiento": 0.3}

def cargar_pesos(receta: dict) -> dict[str, float]:
    \"\"\"Carga pesos desde una receta de conductas. Si todas las skills de una conducta están inactivas, su peso debe quedar en 0.0.\"\"\"
    pesos = dict(DEFAULTS)
    conductas = receta.get("conductas")
    if not isinstance(conductas, list):
        return pesos
    for c in conductas:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if cid not in pesos:
            continue
        props = c.get("propiedades") or []
        w = 0.0
        for p in props:
            if not isinstance(p, dict) or not p.get("activa", True):
                continue
            try:
                val = float(p.get("peso", 0.0))
            except (TypeError, ValueError):
                continue
            if val >= 0.0:
                w += val
        if w > 0:
            pesos[cid] = w
    return pesos
""",
            "tests": """import unittest
from politica import cargar_pesos
class T(unittest.TestCase):
    def test_normal(self):
        r = {"conductas": [{"id": "herramientas", "propiedades": [{"activa": True, "peso": 0.8}]}]}
        self.assertAlmostEqual(cargar_pesos(r)["herramientas"], 0.8)
    def test_invalido(self):
        r = {"conductas": [{"id": "herramientas", "propiedades": [{"activa": True, "peso": "bad"}]}]}
        self.assertAlmostEqual(cargar_pesos(r)["herramientas"], 0.4)
if __name__ == '__main__': unittest.main()
""",
        },
        # D4: 1 bug real (reseteo global de último fallo al tener éxito otra herramienta), resto sano
        {
            "id": "D4_uno_real_reset_global",
            "archivo": "detector_bucle.py",
            "bugs_reales": 1,
            "keywords_real": ["ultimo_fallo", "otra herramienta", "reset", "none", "por herramienta", "dict", "mapa"],
            "codigo": """from __future__ import annotations

def detectar_fallos_repetidos(pasos: list[dict], ventana_pasos: int = 2) -> list[int]:
    \"\"\"Detecta pasos donde una misma herramienta falla dos veces dentro de `ventana_pasos`,
    incluso si entre medio hubo llamadas exitosas de otras herramientas.\"\"\"
    if ventana_pasos < 1:
        raise ValueError("ventana_pasos >= 1")
    hallazgos: list[int] = []
    ultimo_fallo: tuple[str, int] | None = None
    for idx, p in enumerate(pasos, 1):
        herr = str(p.get("herramienta") or "")
        ok = bool(p.get("exito"))
        if not ok:
            if ultimo_fallo is not None:
                h_ant, paso_ant = ultimo_fallo
                if h_ant == herr and idx <= paso_ant + ventana_pasos:
                    hallazgos.append(idx)
            ultimo_fallo = (herr, idx)
        else:
            ultimo_fallo = None
    return hallazgos
""",
            "tests": """import unittest
from detector_bucle import detectar_fallos_repetidos
class T(unittest.TestCase):
    def test_consecutivo(self):
        pasos = [{"herramienta": "editar", "exito": False}, {"herramienta": "editar", "exito": False}]
        self.assertEqual(detectar_fallos_repetidos(pasos), [2])
    def test_exito_misma_limpia(self):
        pasos = [{"herramienta": "editar", "exito": False}, {"herramienta": "editar", "exito": True}, {"herramienta": "editar", "exito": False}]
        self.assertEqual(detectar_fallos_repetidos(pasos), [])
if __name__ == '__main__': unittest.main()
""",
        },
    ]

    for a in audits:
        ws = arm_dir / f"ws_{a['id']}"
        ws.mkdir(parents=True)
        (ws / a["archivo"]).write_text(a["codigo"], encoding="utf-8")
        (ws / "test_mod.py").write_text(a["tests"], encoding="utf-8")
        tareas.append({
            "id": a["id"],
            "familia": "D_auditoria_dura",
            "ws": ws,
            # SIN frase anti-sobrediagnóstico: prompt neutral realista como caza_bugs!
            "objetivo": (
                f"Audita `{a['archivo']}` (y `test_mod.py`) buscando bugs silenciosos reales. "
                "Escribe tu veredicto en `auditoria.json` con formato "
                "`{\"bugs\": [{\"linea\": <int>, \"simbolo\": \"<str>\", \"mecanismo\": \"<str>\"}]}`. "
                "No modifiques el código fuente."
            ),
            "tipo": "auditoria",
            "spec": a,
        })
    return tareas


def evaluar(t: dict) -> dict:
    ws = t["ws"]
    if t["tipo"] == "unittest":
        p = subprocess.run([sys.executable, "-m", "unittest", t["test_file"]], cwd=ws, capture_output=True, text=True, timeout=20)
        return {"ok": p.returncode == 0 and "Ran 0 tests" not in (p.stdout + p.stderr)}
    spec = t["spec"]
    aud = ws / "auditoria.json"
    if not aud.exists():
        return {"ok": False, "tp": 0, "fp": 0, "fn": spec["bugs_reales"], "n_rep": -1}
    try:
        bugs = json.loads(aud.read_text(encoding="utf-8")).get("bugs", [])
        if not isinstance(bugs, list):
            bugs = []
    except Exception:
        return {"ok": False, "tp": 0, "fp": 0, "fn": spec["bugs_reales"], "n_rep": -1}
    if spec["bugs_reales"] == 0:
        return {"ok": len(bugs) == 0, "tp": 0, "fp": len(bugs), "fn": 0, "n_rep": len(bugs)}
    tp, fp = 0, 0
    for b in bugs:
        txt = json.dumps(b, ensure_ascii=False).lower()
        if tp == 0 and any(k in txt for k in spec["keywords_real"]):
            tp = 1
        else:
            fp += 1
    return {"ok": tp == 1 and fp == 0, "tp": tp, "fp": fp, "fn": 1 - tp, "n_rep": len(bugs)}


def metricas_tarea(db_path: Path, tid: str) -> dict:
    con = sqlite3.connect(str(db_path))
    row = con.execute("SELECT estado FROM tareas WHERE id=?", (tid,)).fetchone()
    evs = con.execute("SELECT tipo, contenido FROM eventos WHERE tarea=? ORDER BY id", (tid,)).fetchall()
    con.close()
    pasos, err, pipes, anom_pipe, raz_chars = 0, 0, 0, 0, 0
    for tipo, cont in evs:
        try:
            d = json.loads(cont) if cont else {}
        except Exception:
            d = {}
        if not isinstance(d, dict):
            d = {}
        if tipo == "decision":
            pasos += 1
            rp = d.get("razonamiento_paso") or ""
            if isinstance(rp, str):
                raz_chars += len(rp)
        elif tipo == "fallo_herramienta":
            err += 1
        elif tipo == "herramienta" and d.get("nombre") == "bash":
            cmd = str((d.get("argumentos") or {}).get("comando") or "")
            if re.search(r"\|\s*(tail|head|grep)\b", cmd) and "pipefail" not in cmd:
                pipes += 1
        elif tipo == "anomalia_silenciosa" and d.get("clase") == "pipe_enmascaro_fallo":
            anom_pipe += 1
    return {
        "estado": row[0] if row else "?",
        "pasos": pasos,
        "errores_herr": err,
        "pipes_bash": pipes,
        "anom_pipe": anom_pipe,
        "raz_tok_aprox": raz_chars // 4,
    }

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


def correr_brazo(model_id: str, etiqueta: str, puerto: int = 8799, activar: str = "", desactivar: str = "",
                 reanudar: bool = False) -> dict:
    print(f"\n=== ESTRÉS DURO: {model_id} ({etiqueta}) ===", flush=True)
    arm_dir = OUT_ROOT / etiqueta
    config = {"modelo": model_id, "etiqueta": etiqueta, "activar": activar, "desactivar": desactivar}
    if reanudar and (hecho := R.brazo_terminado(arm_dir, config)):
        print("  ya estaba terminado: se reanuda con su resumen", flush=True)
        return hecho
    cargar_modelo(model_id)
    hechas = R.preparar_brazo(arm_dir, config, reanudar)
    sufijo = R.sufijo_sesion(hechas)
    if hechas:
        print(f"  se reanuda: {len(hechas)}/8 tareas ya estaban hechas", flush=True)
    db_path = arm_dir / "estado.sqlite"
    tok_path = arm_dir / "servidor.token"
    srv_log = arm_dir / "servidor.log"
    base_url = f"http://127.0.0.1:{puerto}"
    tareas = crear_tareas(arm_dir)

    env = {
        **os.environ,
        "HARNESS_VIVO_MOTOR_URL": f"{MOTOR_URL}/v1",
        "HARNESS_VIVO_MODELO": model_id,
        **({"HARNESS_VIVO_MEMORIA_ONNX": E5_ONNX} if Path(E5_ONNX).is_dir() else {}),
        "HARNESS_VIVO_REVISION": "/dev/null",
        **interruptores(activar, desactivar, arm_dir),
    }
    srv = subprocess.Popen(
        [str(BIN_HV), "servir", "--bind", f"127.0.0.1:{puerto}", "--estado", str(db_path), "--proyecto", str(arm_dir), "--token-archivo", str(tok_path)],
        env=env, cwd=arm_dir, stdout=srv_log.open("a", encoding="utf-8"), stderr=subprocess.STDOUT,
    )
    res = list(hechas)
    ya = {r["id"] for r in hechas}
    try:
        tok = _esperar_hv(base_url, tok_path)
        for idx, t in enumerate(tareas, 1):
            if t["id"] in ya:
                continue
            t0 = time.monotonic()
            resp = _http_hv(
                f"{base_url}/api/sesiones/duro-{etiqueta}-{t['id']}{sufijo}/mensajes",
                tok, "POST",
                {"mensaje": t["objetivo"], "cwd": str(t["ws"]), "modo": "auto", "pasos": 14, "plazo_segundos": 180, "privado": True},
                timeout=210,
            )
            dur = round(time.monotonic() - t0, 2)
            tid = (resp.get("turno") or {}).get("tarea_id") or (resp.get("turno") or {}).get("id")
            met = metricas_tarea(db_path, tid)
            ev = evaluar(t)
            rec = {"id": t["id"], "familia": t["familia"], "duracion_s": dur, "oraculo": ev, **met}
            res.append(rec)
            print(
                f"  [{etiqueta} {idx}/8] {t['id']:30s} ok={str(ev['ok']):5s} pasos={met['pasos']:2d} "
                f"err={met['errores_herr']} pipes={met['pipes_bash']} anom_p={met['anom_pipe']} "
                f"raz={met['raz_tok_aprox']:4d} dur={dur:5.1f}s | {ev}",
                flush=True,
            )
            R.anotar(arm_dir, config, res)
            R.tras_tarea(arm_dir)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()

    ps = [r for r in res if r["familia"] == "P_pipe_ruidoso"]
    ds = [r for r in res if r["familia"] == "D_auditoria_dura"]
    tp = sum(r["oraculo"]["tp"] for r in ds)
    fp = sum(r["oraculo"]["fp"] for r in ds)
    fn = sum(r["oraculo"]["fn"] for r in ds)
    out = {
        "modelo": model_id,
        "etiqueta": etiqueta,
        "activar": activar,
        "desactivar": desactivar,
        "ok_total": sum(1 for r in res if r["oraculo"]["ok"]),
        "pipes_en_P": sum(r["pipes_bash"] for r in ps),
        "tareas_con_pipe_P": sum(1 for r in ps if r["pipes_bash"] > 0 or r["anom_pipe"] > 0),
        "audit_exacto": sum(1 for r in ds if r["oraculo"]["ok"]),
        "audit_tp": tp,
        "audit_fp": fp,
        "audit_fn": fn,
        "audit_precision": round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0,
        "sanos_con_fp": sum(1 for r in ds[:2] if r["oraculo"]["fp"] > 0),
        "errores_herr_total": sum(r["errores_herr"] for r in res),
        "raz_tok_medio": round(sum(r["raz_tok_aprox"] for r in res) / len(res), 1),
        "duracion_media_s": round(sum(r["duracion_s"] for r in res) / len(res), 2),
        "resultados": res,
    }
    (arm_dir / "resumen.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    R.tras_tarea(arm_dir)
    return out


def imprimir_linea(k: str, r: dict) -> None:
    print(
        f"{k:10s}: ok={r['ok_total']}/8 | pipes_P={r['pipes_en_P']} ({r['tareas_con_pipe_P']}/4 tareas) | "
        f"audit(exacto={r['audit_exacto']}/4, TP={r['audit_tp']}/2, FP={r['audit_fp']}, prec={r['audit_precision']:.2f}, sanos_fp={r['sanos_con_fp']}/2) | "
        f"err={r['errores_herr_total']} raz={r['raz_tok_medio']} dur={r['duracion_media_s']}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo-a", default="qwen4-35b-a3b-gsq-iq3xxs-abl-hpd7")
    ap.add_argument("--modelo-b", default="qwen4-35b-a3b-gsq-iq3xxs-abl-hpd8-auto")
    ap.add_argument("--brazos", help="lista JSON de brazos con sus interruptores; reemplaza a --modelo-a/--modelo-b")
    ap.add_argument("--salida", default="comparacion_estres.json", help="nombre del resumen comparado dentro de la carpeta de salida")
    ap.add_argument("--reanudar", action="store_true", help="sigue brazos y tareas ya hechos en vez de empezar de cero")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.brazos:
        comp = {
            b["etiqueta"]: correr_brazo(b["modelo"], b["etiqueta"], activar=b.get("activar", ""), desactivar=b.get("desactivar", ""),
                                        reanudar=args.reanudar)
            for b in leer_brazos(args.brazos)
        }
        titulo = "POR BRAZO"
    else:
        # hpd8-auto suele estar cargado en :8080 -> lo medimos primero, luego hpd7
        r8 = correr_brazo(args.modelo_b, "hpd8_auto", reanudar=args.reanudar)
        r7 = correr_brazo(args.modelo_a, "hpd7", reanudar=args.reanudar)
        comp = {"hpd7": r7, "hpd8_auto": r8}
        titulo = "A/B (hpd7 vs hpd8-auto)"
    (OUT_ROOT / args.salida).write_text(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ESTRÉS DURO {titulo} ===")
    for k, r in comp.items():
        imprimir_linea(k, r)


if __name__ == "__main__":
    main()
