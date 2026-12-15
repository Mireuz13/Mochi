#!/usr/bin/env python3
"""Pruebas unitarias offline (0 unidades Colab, 0 GPU) para `scripts/colab_entrenar.py`."""
from __future__ import annotations

import argparse
import ast
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_entrenar as ce
import hpd_preparar


def _crear_hpd_jsonl(destino: Path) -> None:
    filas = []
    for i in range(4):
        tray = {
            "tarea": f"t-{i}",
            "perfil": "caveling",
            "estado": "completa",
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "messages": [
                {"role": "system", "content": "Harness Caveling"},
                {"role": "user", "content": f"Tarea {i}"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"comando":"cargo test"}'}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "test result: ok. 2 passed; 0 failed"},
                {"role": "assistant", "content": "Hecho."},
            ],
        }
        filas.append(tray)
    crudo = destino.with_suffix(".crudo.jsonl")
    crudo.write_text("\n".join(json.dumps(r) for r in filas) + "\n", encoding="utf-8")
    hpd_preparar.preparar_desde_archivos([crudo], destino, eval_ratio=0.25)


class ColabEntrenarTests(unittest.TestCase):
    def test_si_el_lanzamiento_falla_tras_encender_la_l4_se_detiene_y_verifica(self):
        llamadas = []
        orig_helper, orig_lanzar, orig_run, orig_which = (
            ce._llamar_l4_helper, ce._lanzar_en_sesion, ce.subprocess.run, ce.shutil.which)
        try:
            ce.shutil.which = lambda _n: "/usr/bin/colab"
            ce._llamar_l4_helper = lambda _h, accion, sesion, timeout=0: llamadas.append(accion) or "ok"
            def falla(*_a, **_k):
                raise ce.ErrorColabPipeline("subida fallida")
            ce._lanzar_en_sesion = falla
            ce.subprocess.run = lambda *a, **k: argparse.Namespace(stdout="0 sesiones activas")
            with tempfile.TemporaryDirectory() as tmp:
                datos = Path(tmp) / "hpd.jsonl"
                _crear_hpd_jsonl(datos)
                parser = argparse.ArgumentParser()
                ce._agregar_args_entrenamiento(parser)
                args = parser.parse_args(["--modelo-base", "unsloth/modelo-base", "--modo", "hpd", "--datos", str(datos), "--etiqueta", "t1"])
                with self.assertRaises(ce.ErrorColabPipeline):
                    ce._cmd_lanzar(args)
        finally:
            ce._llamar_l4_helper, ce._lanzar_en_sesion, ce.subprocess.run, ce.shutil.which = (
                orig_helper, orig_lanzar, orig_run, orig_which)
        self.assertEqual(llamadas, ["iniciar", "detener"])

    def test_empaquetar_bundle_valida_dataset_y_crea_tgz_completo(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            datos = tdir / "hpd.jsonl"
            _crear_hpd_jsonl(datos)
            tgz = tdir / "entrada.tgz"

            info = ce.empaquetar_bundle(datos, tgz)
            self.assertEqual(set(info["archivos"]), {"datos_hpd.jsonl", "hpd_lora.py", "latent_harness_entrenar.py"})
            with tarfile.open(tgz, "r:gz") as tar:
                self.assertEqual(set(tar.getnames()), {"datos_hpd.jsonl", "hpd_lora.py", "latent_harness_entrenar.py"})

    def test_scripts_remotos_son_python_valido_y_usan_marcadores_explicitos(self):
        prov = ce.generar_script_aprovisionamiento()
        ast.parse(prov)
        self.assertIn("COLAB_PROV_OK=", prov)
        self.assertIn("PREPARACION_OK", prov)

        lanz = ce.generar_script_lanzador(
            etiqueta="cav-hpd",
            bundle_remoto="/content/harness-vivo-colab/entrada-cav-hpd.tgz",
            script_entrenador="hpd_lora.py",
            train_args=["entrenar", "--datos", "datos_hpd.jsonl", "--salida", "adapter-cav-hpd"],
        )
        ast.parse(lanz)
        self.assertIn("COLAB_JOB_LANZADO=", lanz)
        self.assertIn("expandable_segments:True", lanz)

        obs = ce.generar_script_observador("cav-hpd")
        ast.parse(obs)
        self.assertIn("COLAB_JOB_ESTADO=", obs)

    def test_construir_args_remotos_hpd_y_latent_y_rechaza_traversal(self):
        base = argparse.Namespace(
            modo="hpd",
            etiqueta="cav-v1",
            modelo_base="unsloth/modelo-base",
            revision=None,
            backend="unsloth",
            steps=64,
            lr=5e-5,
            rank=8,
            lora_alpha=8,
            dropout=0.0,
            max_length=2048,
            grad_accum=4,
            scheduler="cosine",
            eval_steps=16,
            solo_nucleo=True,
            fase="generation",
            visitas_logicas=48,
            trust_remote_code=False,
        )
        script, argv, art = ce.construir_args_remotos(base)
        self.assertEqual(script, "hpd_lora.py")
        self.assertIn("--solo-nucleo", argv)
        self.assertEqual(art, "adapter-cav-v1.tar.gz")

        base.modo = "latent"
        script_l, argv_l, art_l = ce.construir_args_remotos(base)
        self.assertEqual(script_l, "latent_harness_entrenar.py")
        self.assertIn("--visitas-logicas", argv_l)
        self.assertEqual(art_l, "cav-v1.slh")

        with self.assertRaises(ce.ErrorColabPipeline):
            ce.validar_identificador("../escape", "etiqueta")

    def test_extraer_marcador_falla_si_python_remoto_lanzo_excepcion_con_rc_0(self):
        with self.assertRaises(ce.ErrorColabPipeline):
            ce._extraer_marcador_json("Traceback (most recent call last):\nRuntimeError: boom\n", "COLAB_JOB_LANZADO=")
        ok = ce._extraer_marcador_json("log previo\nCOLAB_JOB_LANZADO={\"estado\":\"lanzado\",\"pid\":123}\n", "COLAB_JOB_LANZADO=")
        self.assertEqual(ok["pid"], 123)


if __name__ == "__main__":
    unittest.main()
