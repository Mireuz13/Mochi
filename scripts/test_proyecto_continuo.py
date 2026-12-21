"""Pruebas del proyecto continuo: los 203 casos se pueden resolver, el esqueleto no resuelve ninguno, el evaluador no
se deja engañar y el brazo se reanuda con su espacio de trabajo."""
import json
import shutil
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

    @unittest.skipUnless(TIENE_REFERENCIA, "sin la referencia en el repo")
    def test_el_parecido_se_mide_aunque_se_borre_la_referencia(self):
        import shutil
        from unittest import mock
        copia = Path(self.tmp.name) / "base"
        shutil.copytree(P.BASE / "referencia", copia / "referencia")
        ref, huellas = copia / "referencia" / "pampa" / "__init__.py", copia / "referencia_huellas.txt"
        with mock.patch.object(P, "REFERENCIA", ref), mock.patch.object(P, "HUELLAS_REFERENCIA", huellas):
            P.usar_referencia(self.ws)
            self.assertEqual(P.parecido_referencia(self.ws), 1.0)
            self.assertTrue(P.esconder_referencia())
            self.assertFalse((copia / "referencia").exists())
            self.assertEqual(P.parecido_referencia(self.ws), 1.0)
            self.assertNotIn("def ", huellas.read_text(encoding="utf-8"))
        self.assertTrue(TIENE_REFERENCIA and (P.BASE / "referencia").is_dir())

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

    def test_el_mensaje_empieza_por_los_casos_que_ya_pasaban_y_se_rompieron(self):
        todos = sorted(P.nombres_que_pasan({"fallan": []}))
        antes_ev = {"fallan": [[c, "x"] for c in todos[20:]]}     # pasaban los 20 primeros
        ahora = {"pasan": 15, "total": len(todos), "primera_que_falla": "01",
                 "por_etapa": {"01_lexico": [7, 12]},
                 "fallan": [[c, "se cayó en pampa/i.py:3 en f: KeyError: 'a'"] for c in todos[15:]]}
        antes = P.nombres_que_pasan(antes_ev)
        self.assertEqual(len(antes), 20)
        m = P.mensaje_siguiente(ahora, None, antes, mejor=20)
        self.assertTrue(m.startswith("Ojo: 5 casos que ya pasaban"), m[:80])
        self.assertIn("el mejor resultado fue 20 de", m)
        self.assertIn(todos[15], m.split("\n\n")[0])
        self.assertIn("Antes de terminar el turno corre todas", m)
        # Sin casos rotos, o con un progreso viejo que no guardaba cuáles fallaban, no hay aviso.
        self.assertFalse(P.mensaje_siguiente(ahora, None, set(todos[:15]), 15).startswith("Ojo"))
        self.assertEqual(P.nombres_que_pasan({"pasan": 3}), set())
        con_copia = P.mensaje_siguiente(ahora, None, antes, mejor=20, copia_mejor=True)
        self.assertIn("Guardé la versión con 20 casos en `.mejor/pampa/`", con_copia.split("\n\n")[0])
        self.assertNotIn("Guardé", P.mensaje_siguiente(ahora, None, antes, mejor=20))

    def test_guardar_mejor_copia_el_paquete(self):
        (self.ws / "pampa" / "x.py").write_text("v1\n", encoding="utf-8")
        P.guardar_mejor(self.ws)
        (self.ws / "pampa" / "x.py").write_text("v2\n", encoding="utf-8")
        self.assertEqual((self.ws / ".mejor" / "pampa" / "x.py").read_text(encoding="utf-8"), "v1\n")
        P.guardar_mejor(self.ws)
        self.assertEqual((self.ws / ".mejor" / "pampa" / "x.py").read_text(encoding="utf-8"), "v2\n")
        # La copia no cambia la medida: se mide `pampa/`, con o sin `.mejor/` al lado.
        P.usar_referencia(self.ws)
        con = P.evaluar(self.ws)["pasan"]
        shutil.rmtree(self.ws / ".mejor")
        self.assertEqual(con, P.evaluar(self.ws)["pasan"])
        self.assertEqual(con, 203)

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


class Actividad(unittest.TestCase):
    def test_cuenta_lecturas_primera_escritura_y_razonamientos_al_tope(self):
        import sqlite3  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "estado.sqlite"
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE eventos(id INTEGER PRIMARY KEY, tarea TEXT, tipo TEXT, contenido TEXT)")
            filas = [
                ("decision", {"razonamiento_paso": "voy a leer"}),
                ("herramienta", {"nombre": "leer_archivo", "argumentos": {"ruta": "SPEC.md"}, "salida": "x"}),
                ("decision", {"razonamiento_paso": "class Parser: ...\n\n" + EC.FRASE_DE_CORTE}),
                ("herramienta", {"nombre": "bash", "argumentos": {"comando": "cat tests/a.pampa"}, "salida": "y"}),
                ("herramienta", {"nombre": "escribir_archivo", "argumentos": {"ruta": "a.py"}, "salida": "creado"}),
            ]
            for tipo, c in filas:
                con.execute("INSERT INTO eventos(tarea,tipo,contenido) VALUES ('t',?,?)", (tipo, json.dumps(c)))
            con.commit()
            con.close()
            a = EC.actividad_lecturas(db, "t")
        self.assertEqual(a, {"lecturas": 2, "relecturas_cortadas": 0, "primera_escritura": 3,
                             "cortes_razonamiento": 1})

    def test_una_edicion_por_bash_cuenta_como_escritura(self):
        for c in ["sed -i 's/a/b/' pampa/interprete.py", "cat > pampa/interprete.py <<'EOF'\nx\nEOF",
                  "python3 - <<'EOF'\nopen('pampa/interprete.py','w').write(s)\nEOF", "perl -pi -e 's/a/b/' x.py"]:
            self.assertTrue(EC.es_edicion_bash(c), c)
        for c in ["sed -n '1,20p' pampa/interprete.py", "python3 tests/correr.py 03 2>&1 | tail -5",
                  "cat > /tmp/prueba.py <<'EOF'\nx\nEOF", "grep -n def pampa/interprete.py > /tmp/x.txt"]:
            self.assertFalse(EC.es_edicion_bash(c), c)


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


class Bucle(unittest.TestCase):
    """El bucle de turnos sin harness ni modelo: el tiempo, el servidor y las evaluaciones son simulados."""

    def setUp(self):
        from unittest import mock
        self.tmp = tempfile.TemporaryDirectory()
        self.reloj = [0.0]
        self.casos = []      # casos que pasan tras cada turno; se repite el último
        self.duraciones = []  # segundos de cada turno; se repite el último
        self.levantados = []
        self.turnos = 0
        test = self

        class Servidor:
            def __init__(self, *a, **k):
                self.returncode = None
                test.levantados.append(self)

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

        def http(url, tok, metodo, cuerpo, timeout):
            d = test.duraciones[min(test.turnos, len(test.duraciones) - 1)]
            test.reloj[0] += d
            test.turnos += 1
            if d == 0:
                raise ConnectionError("sin servidor")
            return {"turno": {"tarea_id": "t"}}

        def evaluar(ws):
            n = test.casos[min(test.turnos - 1, len(test.casos) - 1)]
            return {"pasan": n, "total": 203, "ok": False, "etapas_completas": 0, "por_etapa": {},
                    "primera_que_falla": "01", "fallan": []}

        parches = [
            mock.patch.object(EC, "OUT_ROOT", Path(self.tmp.name)),
            mock.patch.object(EC.E, "cargar_modelo", lambda m: None),
            mock.patch.object(EC.E, "_esperar_hv", lambda u, t: "tok"),
            mock.patch.object(EC.E, "_http_hv", http),
            mock.patch.object(EC.E, "metricas_tarea", lambda db, tid: {"estado": "completa", "pasos": 1}),
            mock.patch.object(EC, "actividad_jepa", lambda db, tid: {}),
            mock.patch.object(EC.P, "evaluar", evaluar),
            mock.patch.object(EC.P, "restaurar_pruebas", lambda ws: []),
            mock.patch.object(EC.R, "tras_tarea", lambda d: None),
            mock.patch.object(EC.subprocess, "Popen", Servidor),
            mock.patch.object(EC.time, "monotonic", lambda: test.reloj[0]),
        ]
        for x in parches:
            x.start()
            self.addCleanup(x.stop)
        self.addCleanup(self.tmp.cleanup)

    def correr(self, horas=10.0, sin_avance_horas=3.0):
        return EC.correr_brazo("m", "rama", horas, 120, 1800, sin_avance_horas)

    def test_turnos_cortos_sin_mejorar_no_paran_antes_de_las_horas_sin_avance(self):
        # Como en la corrida del 16-12: tras mejorar, siete turnos cortos sin mejorar (0,9 h) y luego mejora.
        self.casos = [85] * 8 + [89] * 3 + [89]
        self.duraciones = [1000] + [480] * 7 + [1800]
        r = self.correr()
        self.assertEqual(r["fin"], "sin_avance")
        self.assertEqual(r["mejor"], 89)
        # Paró a las 3 h de trabajo sin mejorar contadas desde el turno 9, no a los ocho turnos.
        self.assertGreater(r["turnos"], 9)
        self.assertAlmostEqual(r["curva"][-1][0] - r["curva"][8][0], 3.0, delta=0.5)

    def test_la_corrida_corta_no_suma_un_turno_de_un_minuto_al_final(self):
        # Ensayo del 19-12 con el motor falso: 1634 s + 165 s dejaban 0,7 s y se corría otro turno de 60 s.
        self.casos = [0]
        self.duraciones = [1634, 165.3, 60]
        r = self.correr(horas=0.5)
        self.assertEqual((r["fin"], r["turnos"]), ("tiempo", 2))

    def test_se_acaban_las_horas(self):
        self.casos = list(range(1, 100))
        self.duraciones = [1800]
        r = self.correr(horas=2.0)
        self.assertEqual((r["fin"], r["turnos"]), ("tiempo", 4))

    def test_vuelve_a_levantar_el_servidor_caido(self):
        self.casos = list(range(1, 100))
        self.duraciones = [1800]
        orig = EC.E._http_hv

        def cae_en_el_segundo(url, tok, metodo, cuerpo, timeout):
            r = orig(url, tok, metodo, cuerpo, timeout)
            if self.turnos == 2:
                self.levantados[-1].returncode = -9
            return r
        from unittest import mock
        with mock.patch.object(EC.E, "_http_hv", cae_en_el_segundo):
            r = self.correr(horas=2.0)
        self.assertEqual(r["fin"], "tiempo")
        self.assertEqual(len(self.levantados), 2)

    def test_cinco_turnos_sin_respuesta_paran(self):
        self.casos = [10]
        self.duraciones = [1800, 0]
        r = self.correr()
        self.assertEqual(r["fin"], "sin_respuesta")
        self.assertEqual(r["turnos"], 6)


class CorrerPruebas(unittest.TestCase):
    """`tests/correr.py` del proyecto: su informe tiene que llegar antes de que el harness corte el comando."""

    def setUp(self):
        import contextlib, io
        self.C = P.correr
        self.salida = io.StringIO()
        self.redir = contextlib.redirect_stdout(self.salida)

    def correr(self, resultados):
        viejo, viejos_casos = self.C.correr_caso, self.C.CASOS
        it = iter(resultados)
        self.C.correr_caso = lambda c: next(it)
        self.C.CASOS = Path(self.C.__file__).resolve().parent.parent / "casos"   # en el repositorio, junto a pruebas/
        try:
            with self.redir:
                codigo = self.C.main(["01"])
        finally:
            self.C.correr_caso, self.C.CASOS = viejo, viejos_casos
        return codigo, self.salida.getvalue()

    def test_dos_casos_colgados_saltan_el_resto_de_su_etapa(self):
        colgado = (False, f"tardó más de {self.C.LIMITE_S} s")
        codigo, texto = self.correr([(True, ""), colgado, colgado] + [(True, "")] * 50)
        self.assertEqual(codigo, 1)
        self.assertIn("Etapa 01_lexico: 2 casos tardaron más de 5 s y salté los 9 que faltaban", texto)
        self.assertIn("1 de 12 casos pasan (3 corridos)", texto)

    def test_si_se_cuelga_con_todo_para_pronto(self):
        colgado = (False, f"tardó más de {self.C.LIMITE_S} s")
        viejo, viejos_casos = self.C.correr_caso, self.C.CASOS
        self.C.correr_caso = lambda c: colgado
        self.C.CASOS = Path(self.C.__file__).resolve().parent.parent / "casos"
        try:
            with self.redir:
                codigo = self.C.main([])
        finally:
            self.C.correr_caso, self.C.CASOS = viejo, viejos_casos
        texto = self.salida.getvalue()
        self.assertEqual(codigo, 1)
        self.assertIn("Paré: 4 casos seguidos", texto)
        self.assertIn("(4 corridos)", texto)

    def test_un_traceback_queda_en_una_linea_con_el_lugar_y_la_excepcion(self):
        raiz = Path("/tmp/proyecto")
        err = ["Traceback (most recent call last):",
               '  File "<frozen runpy>", line 203, in _run_module_as_main',
               '  File "/tmp/proyecto/pampa/__main__.py", line 5, in <module>',
               "    sys.exit(principal(sys.argv[1:]))",
               '  File "/tmp/proyecto/pampa/interprete.py", line 632, in expr',
               "    self.expr(e[2])",
               "              ~^^^",
               "IndexError: tuple index out of range",
               "[línea 3] Error: algo"]
        self.assertEqual(self.C.resumir_errores(err, raiz),
                         ["se cayó en pampa/interprete.py:632 en expr: IndexError: tuple index out of range",
                          "[línea 3] Error: algo"])

    def test_sin_colgados_corre_todo(self):
        codigo, texto = self.correr([(True, "")] * 12)
        self.assertEqual((codigo, texto.strip()), (0, "12 de 12 casos pasan"))


if __name__ == "__main__":
    unittest.main()
