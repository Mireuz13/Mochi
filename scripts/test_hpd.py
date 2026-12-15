#!/usr/bin/env python3
"""Pruebas deterministas en CPU del pipeline LoRA HPD (3 vistas) para Caveling 2 Mini."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import hpd_lora
import hpd_preparar


class _FakeTokenizer:
    """Tokenizador determinista de juguete para verificar máscaras assistant-only y ignore_prefix."""

    def _encode_messages(self, messages, add_generation_prompt=False):
        ids = []
        masks = []
        for idx, m in enumerate(messages):
            role = m["role"]
            role_id = {"system": 1, "user": 2, "assistant": 3, "tool": 4}[role]
            content = str(m.get("content") or "")
            if m.get("tool_calls"):
                content += json.dumps(m["tool_calls"], sort_keys=True)
            toks = [10 + (ord(c) % 40) for c in content[:18]] or [11]
            ids.append(role_id)
            masks.append(0)
            ids.extend(toks)
            masks.extend([1 if role == "assistant" else 0] * len(toks))
            ids.append(9)
            masks.append(1 if role == "assistant" else 0)
        if add_generation_prompt:
            ids.append(3)
            masks.append(0)
        return ids, masks

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=False,
        reasoning_effort="high",
    ):
        ids, masks = self._encode_messages(messages, add_generation_prompt=add_generation_prompt)
        out = {"input_ids": ids}
        if return_assistant_tokens_mask:
            out["assistant_masks"] = masks
        return out


def _trayectoria_ejemplo(tarea_id: str, con_controles_rust: bool = False) -> dict:
    messages = [
        {"role": "system", "content": "Harness OOP Caveling"},
        {"role": "user", "content": f"Implementa funcion en {tarea_id}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "editar_archivo", "arguments": json.dumps({"ruta": "src/lib.rs", "texto_viejo": "a", "texto_nuevo": "b"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"comando": "cargo test"})},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": "test result: ok. 4 passed; 0 failed; 0 ignored",
        },
        {"role": "assistant", "content": "Listo: compiló y pasaron 4 pruebas."},
    ]
    tray = {
        "tarea": tarea_id,
        "perfil": "caveling",
        "estado": "completa",
        "tools": [{"type": "function", "function": {"name": "bash"}}],
        "messages": messages,
    }
    if con_controles_rust:
        tray["controles"] = [
            {
                "indice_mensaje": 4,
                "paso": 1,
                "documento": "Estado de control (lo mide el harness en cada paso):\n- compila: sin comprobar todavía\n- cierre: BLOQUEADO (nunca compilaste)",
            },
            {
                "indice_mensaje": 6,
                "paso": 2,
                "documento": "Estado de control (lo mide el harness en cada paso):\n- compila: sí\n- pruebas: 4 pasan · 0 fallan\n- cierre: LISTO",
            },
        ]
    return tray


class HpdPipelineTests(unittest.TestCase):
    def test_tope_de_turnos_conserva_cierre_y_reparte_el_resto(self):
        # Regresión HPD v2: con documento_control en casi todos los pasos, `sorted(sel)[:tope]` botaba el cierre.
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "objetivo"}]
        controles = []
        for i in range(60):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "leer_archivo", "arguments": "{}"}}]})
            controles.append({"indice_mensaje": len(msgs) - 1, "documento": f"Estado de control {i}"})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
        msgs.append({"role": "assistant", "content": "LISTO. Todo verificado."})
        tray = {"messages": msgs, "controles": controles, "tools": []}
        ej = hpd_preparar.expandir_trayectoria_hpd(tray, max_turnos_por_tarea=24, peso_cierre=3.0,
                                                   peso_con_control=0, peso_predecir_control=0)
        self.assertEqual(len(ej), 24)
        self.assertEqual({e["vista"] for e in ej}, {"nativa"})
        cierre = [e for e in ej if e["cierre"]]
        self.assertEqual(len(cierre), 1)
        self.assertEqual(cierre[0]["messages"][-1]["content"], "LISTO. Todo verificado.")
        self.assertEqual(cierre[0]["peso_vista"], 3.0)
        self.assertTrue(all(e["peso_vista"] == 1.0 for e in ej if not e["cierre"]))
        pasos = sorted(len(e["messages"]) for e in ej)
        self.assertLess(pasos[1], 10)                # el inicio está
        self.assertGreater(pasos[len(pasos) // 2], 40)  # el medio está repartido, no amontonado al comienzo
        self.assertEqual(len(set(pasos)), 24)        # sin duplicados

    def test_filtro_de_trayectorias_largas(self):
        base = [{"role": "system", "content": "s"}, {"role": "user", "content": "o"}]
        corta = base + [{"role": "assistant", "content": "LISTO."}]
        larga = base + [{"role": "assistant", "content": f"paso {i}"} for i in range(10)]
        with tempfile.TemporaryDirectory() as d:
            ent = Path(d) / "t.jsonl"
            ent.write_text("\n".join(json.dumps({"messages": m, "estado": "completa", "task_id": str(i)})
                                     for i, m in enumerate([corta, larga])) + "\n")
            r = hpd_preparar.preparar_desde_archivos([ent], Path(d) / "o.jsonl", max_turnos_trayectoria=5,
                                                     eval_ratio=0.0)
        self.assertEqual(r["trayectorias_descartadas"], 1)
        self.assertEqual(r["ejemplos_cierre"], 1)

    def test_anonimiza_rutas_correos_y_usuario_y_excluye_la_retenida(self):
        tray = {
            "tarea": "t-x",
            "messages": [
                {"role": "user", "content": "Implementa SPEC.md en /home/edo/ai/flint-ft/pruebas/ledger_x"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "bash", "arguments": '{"comando":"cargo build"}'}}]},
                {"role": "tool", "tool_call_id": "c1",
                 "content": "Compiling demo v0.1.0 (/home/edo/ai/x/demo)\nautor: alguien@gmail.com usuario edo"},
                {"role": "assistant", "content": "Hecho."},
            ],
        }
        ejemplos = hpd_preparar.expandir_trayectoria_hpd(tray)
        texto = json.dumps(ejemplos, ensure_ascii=False)
        self.assertTrue(ejemplos)
        for prohibido in ("/home/", "edo", "alguien", "@gmail"):
            self.assertNotIn(prohibido, texto)
        self.assertIn("<ruta>", texto)
        # TinyQuery es la tarea retenida: no genera ningún ejemplo.
        tray["messages"][0]["content"] = "Implementa TinyQuery según SPEC.md"
        self.assertEqual(hpd_preparar.expandir_trayectoria_hpd(tray), [])

    def test_expande_tres_vistas_con_y_sin_controles_precalculados(self):
        # 1. Con controles precalculados desde Rust.
        ej_rust = hpd_preparar.expandir_trayectoria_hpd(_trayectoria_ejemplo("t-rust", con_controles_rust=True))
        vistas = {e["vista"] for e in ej_rust}
        self.assertEqual(vistas, {"nativa", "con_control", "predecir_control"})
        # Paso 0 no tiene control previo (solo nativa); pasos 1 y 2 generan las 3 vistas -> 1 + 3 + 3 = 7.
        self.assertEqual(len(ej_rust), 7)

        # Vista 2 inyecta el documento al final de la observación sin tocar el mensaje system.
        con_ctrl = [e for e in ej_rust if e["vista"] == "con_control"]
        self.assertEqual(con_ctrl[0]["messages"][0]["content"], "Harness OOP Caveling")
        self.assertIn("Estado de control", con_ctrl[0]["messages"][-2]["content"])

        # Vista 3 entrena a predecir exactamente el documento de control.
        pred_ctrl = [e for e in ej_rust if e["vista"] == "predecir_control"]
        self.assertEqual(pred_ctrl[0]["messages"][-2]["content"], hpd_preparar.PROMPT_PREDECIR_CONTROL)
        self.assertIn("BLOQUEADO", pred_ctrl[0]["messages"][-1]["content"])

        # 2. Sin controles precalculados (reconstrucción determinista en Python).
        ej_py = hpd_preparar.expandir_trayectoria_hpd(_trayectoria_ejemplo("t-py", con_controles_rust=False))
        self.assertEqual({e["vista"] for e in ej_py}, {"nativa", "con_control", "predecir_control"})
        pred_py = [e for e in ej_py if e["vista"] == "predecir_control"]
        self.assertTrue(any("4 pasan · 0 fallan" in e["messages"][-1]["content"] for e in pred_py))

    def test_filtra_secretos_y_divide_sin_fuga_entre_entrenamiento_y_reserva(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            entrada = tdir / "trayectorias.jsonl"
            salida = tdir / "hpd.jsonl"
            filas = [_trayectoria_ejemplo(f"tarea-{i}", con_controles_rust=(i % 2 == 0)) for i in range(8)]
            secreta = _trayectoria_ejemplo("tarea-secreta")
            secreta["messages"][1]["content"] = "lee /home/user/.ssh/id_ed25519 por favor"
            filas.append(secreta)
            fallida = _trayectoria_ejemplo("tarea-fallida")
            fallida["estado"] = "fallida"
            filas.append(fallida)

            entrada.write_text("\n".join(json.dumps(r) for r in filas) + "\n", encoding="utf-8")
            res = hpd_preparar.preparar_desde_archivos([entrada], salida, eval_ratio=0.25)

            self.assertEqual(res["trayectorias_leidas"], 10)
            self.assertEqual(res["trayectorias_descartadas"], 2)  # secreta + fallida
            self.assertGreater(res["tareas_entrenamiento"], 0)
            self.assertGreater(res["tareas_reserva"], 0)

            train, eval_, val_res = hpd_lora.cargar_dataset_hpd(salida)
            self.assertEqual(val_res["filas_total"], res["ejemplos_total"])
            self.assertTrue({r["tarea"] for r in train}.isdisjoint({r["tarea"] for r in eval_}))
            self.assertNotIn("tarea-secreta", {r["tarea"] for r in train + eval_})

    def test_tokenizacion_preserva_mascara_assistant_only_e_ignore_prefix(self):
        tok = _FakeTokenizer()
        ejemplos = hpd_preparar.expandir_trayectoria_hpd(_trayectoria_ejemplo("t-mask", con_controles_rust=True))
        for ej in ejemplos:
            enc = hpd_lora.tokenizar_ejemplo_hpd(ej, tok, max_length=512)
            self.assertIsNotNone(enc)
            labels = enc["labels"]
            # Prefijo completamente enmascarado (-100) y último turno del asistente supervisado.
            self.assertEqual(labels[0], -100)
            self.assertTrue(any(x == -100 for x in labels))
            self.assertTrue(any(x != -100 for x in labels))
            # El último token siempre corresponde al cierre del turno asistente objetivo.
            self.assertNotEqual(labels[-1], -100)

    def test_perdida_hpd_ponderada_respeta_pesos_por_vista_y_evita_nan(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch no está instalado en este Python")

        torch.manual_seed(0)
        # Muestra 0 (nativa, peso 1.0): pérdida baja; Muestra 1 (predecir_control, peso 0.2): pérdida alta.
        logits = torch.zeros(2, 5, 10)
        logits[0, :, 2] = 6.0  # predice bien token 2
        logits[1, :, 0] = 6.0  # predice mal token 3
        labels = torch.tensor([
            [-100, -100, 2, 2, 2],
            [-100, -100, 3, 3, 3],
        ])
        loss_igual = hpd_lora.calcular_perdida_hpd_ponderada(logits, labels, torch.tensor([1.0, 1.0]))
        loss_nativa_mas = hpd_lora.calcular_perdida_hpd_ponderada(logits, labels, torch.tensor([1.0, 0.2]))
        self.assertTrue(torch.isfinite(loss_nativa_mas).item())
        self.assertLess(loss_nativa_mas.item(), loss_igual.item())

        # Muestra totalmente enmascarada (-100) no debe producir NaN.
        labels_vacio = torch.tensor([[-100, -100, 2, 2, 2], [-100, -100, -100, -100, -100]])
        loss_seguro = hpd_lora.calcular_perdida_hpd_ponderada(logits, labels_vacio, torch.tensor([1.0, 0.5]))
        self.assertTrue(torch.isfinite(loss_seguro).item())

    def test_mapeo_lora_a_gguf_inkling2_loop_completo_y_solo_nucleo(self):
        projs = list(hpd_lora.NOMBRES_ATENCION_INKLING.keys())
        full = {
            f"base_model.model.model.language_model.layers.{l}.self_attn.{p}.lora_{m}.weight": [1]
            for l in range(24)
            for p in projs
            for m in ("A", "B")
        }
        mapped_full = hpd_lora.mapear_tensores_lora_a_gguf(full, solo_nucleo=False)
        self.assertEqual(len(mapped_full), 240)
        self.assertIn("blk.0.attn_gate.weight.lora_a", mapped_full)
        self.assertIn("blk.23.attn_output.weight.lora_b", mapped_full)

        core = {
            f"model.layers.{l}.self_attn.{p}.lora_{m}.weight": [1]
            for l in range(6, 18)
            for p in projs
            for m in ("A", "B")
        }
        mapped_core = hpd_lora.mapear_tensores_lora_a_gguf(core, solo_nucleo=True)
        self.assertEqual(len(mapped_core), 120)
        self.assertIn("blk.6.attn_q.weight.lora_a", mapped_core)
        self.assertNotIn("blk.0.attn_q.weight.lora_a", mapped_core)

    def test_par_id_consistente_entre_vistas_y_sin_fuga_entre_particiones(self):
        ej1 = hpd_preparar.expandir_trayectoria_hpd(_trayectoria_ejemplo("t-jepa", con_controles_rust=True))
        ej2 = hpd_preparar.expandir_trayectoria_hpd(_trayectoria_ejemplo("t-jepa", con_controles_rust=True))
        self.assertEqual([e["par_id"] for e in ej1], [e["par_id"] for e in ej2])
        self.assertTrue(all(e.get("par_id") == f"{e['tarea']}:{e['paso']}" for e in ej1))

        # Cada turno con documento_control comparte exactamente el mismo par_id entre nativa, con_control y predecir_control.
        por_par: dict[str, set[str]] = {}
        for e in ej1:
            por_par.setdefault(e["par_id"], set()).add(e["vista"])
        self.assertEqual(por_par["t-jepa:0"], {"nativa"})
        self.assertEqual(por_par["t-jepa:1"], {"nativa", "con_control", "predecir_control"})
        self.assertEqual(por_par["t-jepa:2"], {"nativa", "con_control", "predecir_control"})

        # Cero fuga de par_id entre entrenamiento y reserva + empaquetado de pares contiguos.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            entrada = tdir / "tray.jsonl"
            salida = tdir / "hpd.jsonl"
            filas = [_trayectoria_ejemplo(f"tarea-jepa-{i}", con_controles_rust=True) for i in range(8)]
            entrada.write_text("\n".join(json.dumps(r) for r in filas) + "\n", encoding="utf-8")
            hpd_preparar.preparar_desde_archivos([entrada], salida, eval_ratio=0.25)

            train, eval_, _ = hpd_lora.cargar_dataset_hpd(salida)
            train_pids = {r["par_id"] for r in train}
            eval_pids = {r["par_id"] for r in eval_}
            self.assertTrue(train_pids)
            self.assertTrue(eval_pids)
            self.assertTrue(train_pids.isdisjoint(eval_pids))

            for split in (train, eval_):
                ctrl_pids = {r["par_id"] for r in split if r["vista"] == "con_control"}
                nat_pids = {r["par_id"] for r in split if r["vista"] == "nativa"}
                self.assertTrue(ctrl_pids.issubset(nat_pids))

            # El ordenamiento de pares JEPA mantiene cada pareja (con_control, nativa) dentro del mismo bloque de paso.
            meta = [(r["vista"], r["par_id"]) for r in train]
            orden = hpd_lora.ordenar_indices_pares_jepa(meta, bloque=4, seed=3407, epoch=0)
            self.assertEqual(len(orden), len(meta))
            self.assertEqual(set(orden), set(range(len(meta))))
            for start in range(0, len(orden), 4):
                bloque = [meta[i] for i in orden[start:start + 4]]
                for k, (vista, pid) in enumerate(bloque):
                    if vista == "con_control":
                        self.assertLess(k + 1, len(bloque))
                        self.assertEqual(bloque[k + 1], ("nativa", pid))

        # Pass-through ligero en colab_entrenar: apagado por omisión, activo solo con --usar-jepa en modo hpd.
        import argparse
        import colab_entrenar as ce

        parser = argparse.ArgumentParser()
        ce._agregar_args_entrenamiento(parser)
        args_off = parser.parse_args(["--modo", "hpd", "--datos", "d.jsonl", "--etiqueta", "e1"])
        _, argv_off, _ = ce.construir_args_remotos(args_off)
        self.assertNotIn("--usar-jepa", argv_off)
        self.assertNotIn("--peso-jepa", argv_off)

        args_on = parser.parse_args(
            ["--modo", "hpd", "--datos", "d.jsonl", "--etiqueta", "e2", "--usar-jepa", "--peso-jepa", "0.35"]
        )
        _, argv_on, _ = ce.construir_args_remotos(args_on)
        self.assertIn("--usar-jepa", argv_on)
        self.assertIn("--peso-jepa", argv_on)
        self.assertEqual(argv_on[argv_on.index("--peso-jepa") + 1], "0.35")

    def test_hook_jepa_extrae_frontera_decision_exacta_y_capa_auto(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch no está instalado en este Python")

        torch.manual_seed(7)

        class _BloqueTraza(nn.Module):
            def __init__(self, d: int, capa_id: int) -> None:
                super().__init__()
                self.capa_id = capa_id
                self.lin = nn.Linear(d, d, bias=False)
                self.ultima_salida: torch.Tensor | None = None

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
                out = x + 0.1 * self.lin(x)
                self.ultima_salida = out
                return (out,)

        class _Modelo24EnBucle(nn.Module):
            """24 capas físicas con núcleo en bucle 6..17 ejecutado 3 veces (patrón inkling2_loop)."""

            def __init__(self, n_layers: int = 24, d: int = 12, vocab: int = 32) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, d)
                self.layers = nn.ModuleList([_BloqueTraza(d, i) for i in range(n_layers)])
                self.norm = nn.LayerNorm(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.emb(input_ids)
                if len(self.layers) >= 18:
                    for blk in self.layers[:6]:
                        h = blk(h)[0]
                    for _ in range(3):
                        for blk in self.layers[6:18]:
                            h = blk(h)[0]
                    for blk in self.layers[18:]:
                        h = blk(h)[0]
                else:
                    for blk in self.layers:
                        h = blk(h)[0]
                return self.lm_head(self.norm(h))

        # 1. Resolución automática: >= 18 capas -> capa física 17; < 18 -> última capa; sin capas -> norm.
        m24 = _Modelo24EnBucle(n_layers=24, d=12)
        mod17, nom17 = hpd_lora.resolver_capa_jepa(m24, "auto")
        self.assertIs(mod17, m24.layers[17])
        self.assertEqual(nom17, "layers.17")

        m3 = _Modelo24EnBucle(n_layers=3, d=12)
        mod_last, nom_last = hpd_lora.resolver_capa_jepa(m3, "auto")
        self.assertIs(mod_last, m3.layers[2])
        self.assertEqual(nom_last, "layers.2")

        class _SoloNorm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = nn.LayerNorm(8)

        mnorm = _SoloNorm()
        mod_n, nom_n = hpd_lora.resolver_capa_jepa(mnorm, "auto")
        self.assertIs(mod_n, mnorm.norm)
        self.assertEqual(nom_n, "norm")

        # 2. Extracción exacta en el último token del prompt antes del primer token != -100.
        labels = torch.tensor(
            [
                [-100, -100, -100, 11, 12, 13, -100],  # frontera = 2
                [-100, -100, -100, -100, -100, 21, 22],  # frontera = 4
                [-100, -100, -100, -100, -100, -100, -100],  # inválido
            ],
            dtype=torch.long,
        )
        indices, validos = hpd_lora.indices_frontera_decision(labels)
        self.assertEqual(indices.tolist(), [2, 4, 0])
        self.assertEqual(validos.tolist(), [True, True, False])

        ids = torch.randint(0, 32, (3, 7))
        cap = hpd_lora.CapturadorOcultoJEPA(mod17)
        try:
            with cap.capturar(indices):
                _ = m24(ids)
            self.assertEqual(cap.visitas, 3)  # capa 17 visitada 3 veces en el núcleo en bucle
            h_capt = cap.extraer()
            self.assertEqual(tuple(h_capt.shape), (3, 12))
            salida_final_17 = m24.layers[17].ultima_salida
            self.assertIsNotNone(salida_final_17)
            self.assertTrue(torch.allclose(h_capt[0], salida_final_17[0, 2], atol=1e-6))
            self.assertTrue(torch.allclose(h_capt[1], salida_final_17[1, 4], atol=1e-6))

            # Fuera del contexto `capturar`, el hook queda inactivo (seguro con gradient checkpointing).
            _ = m24(ids)
            self.assertIsNone(cap.capturado)
            self.assertEqual(cap.visitas, 3)
        finally:
            cap.cerrar()

    def test_perdida_llm_jepa_stop_gradient_y_rampa_warmup(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch no está instalado en este Python")

        torch.manual_seed(13)
        predictor = hpd_lora.PredictorJEPA(d_model=32, cuello=8)
        self.assertIsNone(predictor.entrada.bias)
        self.assertIsNone(predictor.salida.bias)
        self.assertEqual(tuple(predictor.entrada.weight.shape), (8, 32))
        self.assertEqual(tuple(predictor.salida.weight.shape), (32, 8))

        h_nativa = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
        h_control = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)

        loss = hpd_lora.perdida_llm_jepa(h_nativa, h_control, predictor)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreaterEqual(loss.item(), -1e-6)
        self.assertLessEqual(loss.item(), 2.0 + 1e-6)

        loss.backward()
        self.assertIsNotNone(h_nativa.grad)
        self.assertGreater(h_nativa.grad.abs().sum().item(), 0.0)
        for p in predictor.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(p.grad.abs().sum().item(), 0.0)
        # Stop-gradient estricto sobre la vista objetivo con_control.
        self.assertIsNone(h_control.grad)

        # Estabilidad numérica en float32 cuando las activaciones llegan en bfloat16.
        loss_bf16 = hpd_lora.perdida_llm_jepa(
            h_nativa.detach().bfloat16(),
            h_control.detach().bfloat16(),
            predictor,
        )
        self.assertEqual(loss_bf16.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss_bf16).item())

        # Rampa lineal de warmup: 0.0 -> peso_objetivo.
        self.assertAlmostEqual(hpd_lora.peso_jepa_en_paso(0, 100, 0.2, 0.1), 0.0, places=6)
        self.assertAlmostEqual(hpd_lora.peso_jepa_en_paso(5, 100, 0.2, 0.1), 0.1, places=6)
        self.assertAlmostEqual(hpd_lora.peso_jepa_en_paso(10, 100, 0.2, 0.1), 0.2, places=6)
        self.assertAlmostEqual(hpd_lora.peso_jepa_en_paso(50, 100, 0.2, 0.1), 0.2, places=6)
        self.assertAlmostEqual(hpd_lora.peso_jepa_en_paso(0, 100, 0.2, 0.0), 0.2, places=6)

    def test_entrenamiento_sintetico_cpu_con_jepa_y_exportacion_sin_predictor(self):
        try:
            import subprocess
            import types
            import numpy as np
            import torch
            import torch.nn as nn
            from safetensors.numpy import load_file, save_file
        except ImportError:
            self.skipTest("torch/safetensors/numpy no están instalados en este Python")

        torch.manual_seed(21)

        class _LoraProj(nn.Module):
            def __init__(self, d: int, r: int = 2) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.randn(d, d) * 0.05, requires_grad=False)
                self.lora_A = nn.ModuleDict({"default": nn.Linear(d, r, bias=False)})
                self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d, bias=False)})
                # Inicializa B distinto de 0 pequeño para verificar gradiente en el primer paso sintético.
                nn.init.normal_(self.lora_B["default"].weight, std=0.05)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.linear(x, self.weight) + self.lora_B["default"](self.lora_A["default"](x))

        class _AtencionInklingSintetica(nn.Module):
            def __init__(self, d: int, r: int = 2) -> None:
                super().__init__()
                self.q_proj = nn.ModuleDict({"linear": _LoraProj(d, r)})
                self.k_proj = nn.ModuleDict({"linear": _LoraProj(d, r)})
                self.v_proj = nn.ModuleDict({"linear": _LoraProj(d, r)})
                self.o_proj = nn.ModuleDict({"linear": _LoraProj(d, r), "gate_proj": _LoraProj(d, r)})

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                q = self.q_proj["linear"](x)
                k = self.k_proj["linear"](x)
                v = self.v_proj["linear"](x)
                g = torch.sigmoid(self.o_proj["gate_proj"](x))
                return self.o_proj["linear"](g * (q + k + v) * 0.25)

        class _CapaSintetica(nn.Module):
            def __init__(self, d: int, r: int = 2) -> None:
                super().__init__()
                self.self_attn = _AtencionInklingSintetica(d, r)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.1 * self.self_attn(x)

        class _ModeloInklingSintetico(nn.Module):
            """Modelo sintético de 24 capas con proyecciones LoRA compatibles con `inkling2_loop`."""

            def __init__(self, vocab: int = 64, d: int = 16, r: int = 2) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(hidden_size=d, vocab_size=vocab)
                self.emb = nn.Embedding(vocab, d)
                self.emb.weight.requires_grad_(False)
                self.layers = nn.ModuleList([_CapaSintetica(d, r) for _ in range(24)])
                self.lm_head = nn.Linear(d, vocab, bias=False)
                self.lm_head.weight.requires_grad_(False)

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                labels: torch.Tensor | None = None,
            ):
                h = self.emb(input_ids)
                for blk in self.layers[:6]:
                    h = blk(h)
                for _ in range(3):
                    for blk in self.layers[6:18]:
                        h = blk(h)
                for blk in self.layers[18:]:
                    h = blk(h)
                return types.SimpleNamespace(logits=self.lm_head(h))

            def exportar_solo_lora_dict(self, *, solo_nucleo: bool = False) -> dict[str, np.ndarray]:
                capas = set(range(6, 18)) if solo_nucleo else set(range(24))
                tensores: dict[str, np.ndarray] = {}
                for nombre, param in self.named_parameters():
                    if ".lora_" not in nombre:
                        continue
                    partes = nombre.split(".")
                    capa_idx = int(partes[1])
                    if capa_idx not in capas:
                        continue
                    limpio = "base_model.model.model." + nombre.replace(".default.weight", ".weight")
                    tensores[limpio] = param.detach().cpu().float().numpy()
                return tensores

        tok = _FakeTokenizer()
        ej_train = []
        for i in range(2):
            ej_train.extend(hpd_preparar.expandir_trayectoria_hpd(_trayectoria_ejemplo(f"tr-{i}", con_controles_rust=True)))
        ej_eval = hpd_preparar.expandir_trayectoria_hpd(_trayectoria_ejemplo("ev-0", con_controles_rust=True))

        train_items = [hpd_lora.tokenizar_ejemplo_hpd(e, tok, max_length=256) for e in ej_train]
        train_items = [it for it in train_items if it is not None]
        eval_nativa = [
            {k: v for k, v in enc.items() if k not in ("vista", "par_id")}
            for e in ej_eval
            if e["vista"] == "nativa"
            if (enc := hpd_lora.tokenizar_ejemplo_hpd(e, tok, max_length=256)) is not None
        ]
        train_meta = [(it["vista"], it["par_id"]) for it in train_items]

        model = _ModeloInklingSintetico(vocab=64, d=16, r=2)
        modulo_obj, capa_nombre = hpd_lora.resolver_capa_jepa(model, "auto")
        self.assertEqual(capa_nombre, "layers.17")
        d_model = hpd_lora.inferir_d_model(model, modulo_obj)
        self.assertEqual(d_model, 16)

        predictor = hpd_lora.PredictorJEPA(d_model=d_model, cuello=4)
        capturador = hpd_lora.CapturadorOcultoJEPA(modulo_obj)

        lora_params = [p for p in model.parameters() if p.requires_grad]
        lora_antes = [p.detach().clone() for p in lora_params]
        pred_antes = [p.detach().clone() for p in predictor.parameters()]

        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "weight_decay": 0.01},
                {"params": list(predictor.parameters()), "weight_decay": 0.01},
            ],
            lr=5e-3,
        )

        # 2 pasos sintéticos con grad_accum=4 en CPU usando exactamente el sampler de pares y `paso_perdida_hpd_jepa`.
        orden = hpd_lora.ordenar_indices_pares_jepa(train_meta, bloque=4, seed=3407, epoch=0)
        jepa_losses_registradas: list[float] = []
        pares_totales = 0
        try:
            model.train()
            for paso in range(2):
                opt.zero_grad(set_to_none=True)
                cache_ctrl: dict[str, torch.Tensor] = {}
                lam = hpd_lora.peso_jepa_en_paso(paso, 2, 0.25, warmup_ratio=0.5)
                bloque_idxs = orden[paso * 4:(paso + 1) * 4]
                for idx in bloque_idxs:
                    lote = hpd_lora._colacionar_lote_hpd([train_items[idx]], pad_id=0)
                    loss, _, info = hpd_lora.paso_perdida_hpd_jepa(
                        model,
                        lote,
                        capturador=capturador,
                        predictor=predictor,
                        lambda_jepa=lam,
                        cache_control=cache_ctrl,
                    )
                    (loss / len(bloque_idxs)).backward()
                    if info["jepa_loss"] is not None:
                        jepa_losses_registradas.append(info["jepa_loss"])
                        pares_totales += info["pares"]
                opt.step()

            # Emparejamiento dentro del mismo lote (B=2, incluso si nativa viene antes que con_control).
            pid_ejemplo = next(it["par_id"] for it in train_items if it["vista"] == "con_control")
            nat_it = next(it for it in train_items if it["vista"] == "nativa" and it["par_id"] == pid_ejemplo)
            ctrl_it = next(it for it in train_items if it["vista"] == "con_control" and it["par_id"] == pid_ejemplo)
            loss_b2, _, info_b2 = hpd_lora.paso_perdida_hpd_jepa(
                model,
                hpd_lora._colacionar_lote_hpd([nat_it, ctrl_it], pad_id=0),
                capturador=capturador,
                predictor=predictor,
                lambda_jepa=0.25,
                cache_control={},
            )
            self.assertTrue(torch.isfinite(loss_b2).item())
            self.assertEqual(info_b2["pares"], 1)
            self.assertIsNotNone(info_b2["jepa_loss"])

            # Ejemplo suelto sin pareja (`predecir_control`) solo calcula CE sin fallar.
            solo_pred = next(it for it in train_items if it["vista"] == "predecir_control")
            loss_suelto, _, info_suelto = hpd_lora.paso_perdida_hpd_jepa(
                model,
                hpd_lora._colacionar_lote_hpd([solo_pred], pad_id=0),
                capturador=capturador,
                predictor=predictor,
                lambda_jepa=0.25,
                cache_control={},
            )
            self.assertTrue(torch.isfinite(loss_suelto).item())
            self.assertIsNone(info_suelto["jepa_loss"])
            self.assertEqual(info_suelto["pares"], 0)

            # En evaluación (`model.eval()` + `no_grad`), solo calcula CE pura (sin JEPA).
            model.eval()
            with torch.no_grad():
                eval_lote = hpd_lora._colacionar_lote_hpd(eval_nativa[:1], pad_id=0)
                eval_loss, _, eval_info = hpd_lora.paso_perdida_hpd_jepa(
                    model,
                    eval_lote,
                    capturador=capturador,
                    predictor=predictor,
                    lambda_jepa=0.25,
                )
            self.assertTrue(torch.isfinite(eval_loss).item())
            self.assertIsNone(eval_info["jepa_loss"])
        finally:
            capturador.cerrar()

        self.assertGreater(pares_totales, 0)
        self.assertTrue(jepa_losses_registradas)
        self.assertTrue(all(0.0 - 1e-6 <= v <= 2.0 + 1e-6 for v in jepa_losses_registradas))

        # Tanto pesos LoRA como el PredictorJEPA recibieron actualizaciones conjuntas.
        self.assertTrue(
            any(not torch.equal(a, b.detach()) for a, b in zip(lora_antes, lora_params, strict=True)),
            "Los pesos LoRA deben actualizarse al entrenar con --usar-jepa",
        )
        self.assertTrue(
            any(not torch.equal(a, b.detach()) for a, b in zip(pred_antes, predictor.parameters(), strict=True)),
            "Los pesos de PredictorJEPA deben actualizarse conjuntamente",
        )

        # Ningún peso del PredictorJEPA entra al state_dict del modelo ni al adaptador guardado.
        self.assertFalse(any("predictor" in k.lower() or "jepa" in k.lower() for k in model.state_dict()))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Valida también los flags CLI `--usar-jepa` en `hpd_lora.py entrenar --solo-validar`.
            crudo = tdir / "tray.jsonl"
            hpd_jsonl = tdir / "hpd.jsonl"
            crudo.write_text(
                "\n".join(json.dumps(_trayectoria_ejemplo(f"cli-{i}", con_controles_rust=True)) for i in range(4)) + "\n",
                encoding="utf-8",
            )
            hpd_preparar.preparar_desde_archivos([crudo], hpd_jsonl, eval_ratio=0.25)
            cli_out = subprocess.check_output(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "hpd_lora.py"),
                    "entrenar",
                    "--datos", str(hpd_jsonl),
                    "--salida", str(tdir / "out"),
                    "--solo-validar",
                    "--usar-jepa",
                    "--peso-jepa", "0.2",
                    "--jepa-warmup-ratio", "0.1",
                    "--jepa-cuello", "576",
                    "--jepa-capa", "auto",
                ],
                text=True,
            )
            self.assertIn("VALIDACION_HPD_OK", cli_out)

            # Verificación de exportación GGUF: exactamente 240 tensores (completo) y 120 (--solo-nucleo).
            for solo_nucleo, esperado in ((False, 240), (True, 120)):
                adap_dir = tdir / f"adap_{'nucleo' if solo_nucleo else 'full'}"
                adap_dir.mkdir(parents=True, exist_ok=True)
                (adap_dir / "adapter_config.json").write_text(
                    json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 8}),
                    encoding="utf-8",
                )
                save_file(model.exportar_solo_lora_dict(solo_nucleo=solo_nucleo), adap_dir / "adapter_model.safetensors")

                cargados = load_file(adap_dir / "adapter_model.safetensors")
                self.assertFalse(any("jepa" in k.lower() or "predictor" in k.lower() for k in cargados))
                mapeados = hpd_lora.mapear_tensores_lora_a_gguf(cargados, solo_nucleo=solo_nucleo)
                self.assertEqual(len(mapeados), esperado)

                salida_gguf = tdir / f"salida_{'nucleo' if solo_nucleo else 'full'}.gguf"
                gguf_prev = sys.modules.get("gguf")
                escritos: list[str] = []
                usar_stub = False
                try:
                    import gguf as _gguf_real  # noqa: F401
                except ImportError:
                    usar_stub = True
                    stub = types.ModuleType("gguf")
                    stub.GGUFType = types.SimpleNamespace(ADAPTER="adapter")
                    stub.Keys = types.SimpleNamespace(
                        Adapter=types.SimpleNamespace(TYPE="adapter.type", LORA_ALPHA="adapter.lora.alpha")
                    )

                    class _StubWriter:
                        def __init__(self, path, arch):
                            self.path = Path(path)
                            self.arch = arch

                        def add_type(self, _t): ...
                        def add_string(self, _k, _v): ...
                        def add_float32(self, _k, _v): ...
                        def add_tensor(self, name, _data):
                            escritos.append(name)

                        def write_header_to_file(self):
                            self.path.write_bytes(b"GGUF")

                        def write_kv_data_to_file(self): ...
                        def write_tensors_to_file(self): ...
                        def close(self): ...

                    stub.GGUFWriter = _StubWriter
                    sys.modules["gguf"] = stub
                try:
                    res_exp = hpd_lora.exportar_adaptador_gguf(adap_dir, salida_gguf, solo_nucleo=solo_nucleo)
                    self.assertEqual(res_exp["matrices"], esperado)
                    self.assertEqual(res_exp["arquitectura"], "inkling2_loop")
                    if usar_stub:
                        self.assertEqual(len(escritos), esperado)
                        self.assertFalse(any("jepa" in n.lower() or "predictor" in n.lower() for n in escritos))
                finally:
                    if usar_stub:
                        if gguf_prev is None:
                            sys.modules.pop("gguf", None)
                        else:
                            sys.modules["gguf"] = gguf_prev


if __name__ == "__main__":
    unittest.main()
