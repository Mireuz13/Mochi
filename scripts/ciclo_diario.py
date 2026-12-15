#!/usr/bin/env python3
"""Ciclo diario de mantenimiento, indexación de memoria, destilación de experiencias y auto-mejora JEPA (solo CPU).

Disparado por `harness-vivo-diario.timer` (04:00) o manualmente:
  python3 scripts/ciclo_diario.py [--estado ~/.local/share/harness-vivo/estado.sqlite] [--forzar-jepa]

Reglas de seguridad:
- Nunca toca la GPU ni corre mantenimiento pesado si hay tareas activas o en cola.
- Solo indexa y destila experiencias de tareas verificadas (`completa` y sin anomalías silenciosas bloqueantes).
- Toda promoción de pesos JEPA exige >= 200 muestras nuevas respecto al activo, sin colapso
  (`std_latente_media >= 0.05`) y mejora en partición reservada (`acc_val` y `entropia_val`);
  siempre guarda respaldo antes de reemplazar.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO / "target/release/harness-vivo"
DEFAULT_DB = Path.home() / ".local/share/harness-vivo/estado.sqlite"
DEFAULT_EXP_DB = Path.home() / ".local/share/harness-vivo/experiencia.sqlite"
DEFAULT_E5_DIR = Path.home() / ".cache/harness-vivo/e5-small-761b726"
DEFAULT_JEPA_ACTIVO = Path.home() / ".local/share/harness-vivo/jepa-activo"
DEFAULT_JEPA_BASE = Path.home() / ".local/share/harness-vivo/jepa-20261213"
DEFAULT_JEPA_CANDIDATO = Path.home() / ".local/share/harness-vivo/jepa-candidato"
DEFAULT_TORCH_PY = Path.home() / "ai/herramientas/venv-lora-qwen4/bin/python"
DEFAULT_CORPUS_HIST = Path.home() / "ai/flint-ft/mejora-codigo-modelos/inkling-brevedad/resultados"
MIN_MUESTRAS_NUEVAS = 200


def _correr(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def _leer_json(ruta: Path) -> dict[str, Any] | None:
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _python_torch() -> Path:
    if DEFAULT_TORCH_PY.is_file():
        return DEFAULT_TORCH_PY
    return Path(sys.executable)


def _recolectar_bases(db_prod: Path) -> list[Path]:
    vistos: set[Path] = set()
    bases: list[Path] = []

    def agregar(p: Path) -> None:
        rp = p.resolve()
        if rp not in vistos and rp.is_file() and rp.stat().st_size > 4096:
            vistos.add(rp)
            bases.append(rp)

    if db_prod.is_file():
        agregar(db_prod)
    for raiz, patron in [
        (DEFAULT_CORPUS_HIST, "**/*.sqlite"),
        (Path.home() / ".cache/harness-vivo/revision", "*/*/estado.sqlite"),
        (Path.home() / ".cache/harness-vivo/gigante/corridas", "*/estado.sqlite"),
    ]:
        if raiz.is_dir():
            for sqlite in sorted(raiz.glob(patron)):
                agregar(sqlite)
    return bases


def _debe_promover(cand: dict[str, Any], activo: dict[str, Any] | None) -> tuple[bool, str]:
    acc_c = cand.get("acc_val")
    loss_c = cand.get("entropia_val")
    std_c = float(cand.get("std_latente_media") or 0.0)
    if acc_c is None or loss_c is None:
        return False, "sin partición de validación (`acc_val`/`entropia_val` ausentes)"
    acc_c = float(acc_c)
    loss_c = float(loss_c)
    if std_c < 0.05:
        return False, f"colapso de representación (std_latente_media={std_c:.4f} < 0.05)"
    if activo is None or activo.get("acc_val") is None or activo.get("entropia_val") is None:
        return acc_c >= 0.70, f"sin modelo base comparable (acc_val={acc_c:.4f}, entropia_val={loss_c:.4f})"
    acc_a = float(activo["acc_val"])
    loss_a = float(activo["entropia_val"])
    mejora = (acc_c >= acc_a and loss_c <= loss_a) and (acc_c > acc_a + 1e-4 or loss_c < loss_a - 1e-4)
    if mejora:
        return True, f"mejora estricta: acc_val {acc_a:.4f}->{acc_c:.4f}, entropia_val {loss_a:.4f}->{loss_c:.4f}"
    return False, f"no supera al activo (activo={acc_a:.4f}/{loss_a:.4f}, cand={acc_c:.4f}/{loss_c:.4f}, std={std_c:.4f})"


def _indexar_y_compactar_memoria(binario: Path, db_prod: Path, e5_dir: Path) -> dict[str, Any]:
    if not e5_dir.is_dir() or not db_prod.is_file():
        return {"omitido": True, "motivo": "sin E5 o sin DB"}
    with sqlite3.connect(f"file:{db_prod}?mode=ro", uri=True) as con:
        sesiones = [r[0] for r in con.execute("SELECT id FROM sesiones ORDER BY rowid DESC LIMIT 32").fetchall()]
    env = dict(os.environ, HARNESS_VIVO_MEMORIA_ONNX=str(e5_dir))
    indexados = 0
    compactados = 0
    for s in sesiones:
        r1 = _correr([str(binario), "--estado", str(db_prod), "indexar-memoria", s, "--eventos", "200"], env=env, timeout=180)
        if r1.returncode == 0:
            try:
                d = json.loads(r1.stdout)
                indexados += int(d.get("procesados") or d.get("indexados") or 0)
            except json.JSONDecodeError:
                pass
        r2 = _correr([str(binario), "--estado", str(db_prod), "compactar-memoria", s, "--pasajes", "1000"], env=env, timeout=180)
        if r2.returncode == 0:
            try:
                d = json.loads(r2.stdout)
                compactados += int(d.get("procesados") or 0)
            except json.JSONDecodeError:
                pass
    return {"sesiones": len(sesiones), "eventos_indexados": indexados, "pasajes_compactados_i8": compactados}


def _destilar_experiencias_verificadas(binario: Path, db_prod: Path, exp_db: Path) -> dict[str, Any]:
    if not db_prod.is_file():
        return {"destiladas": 0, "omitidas": 0}
    marca_path = exp_db.with_suffix(".destiladas.json")
    ya_hechas = set(_leer_json(marca_path) or []) if marca_path.exists() else set()
    with sqlite3.connect(f"file:{db_prod}?mode=ro", uri=True) as con:
        tareas = [
            r[0]
            for r in con.execute(
                """
                SELECT t.id FROM tareas t
                WHERE t.estado = 'completa'
                  AND NOT EXISTS (
                      SELECT 1 FROM eventos e
                      WHERE e.tarea = t.id AND e.tipo = 'anomalia_silenciosa'
                        AND json_extract(e.contenido, '$.bloquea_verde') = 1
                  )
                ORDER BY t.rowid DESC LIMIT 50
                """
            ).fetchall()
        ]
    env = dict(
        os.environ,
        HARNESS_VIVO_EXPERIENCIA=str(exp_db),
        HARNESS_VIVO_ACTIVAR="experiencia,memoria_mdl,memoria_bf",
    )
    destiladas = 0
    nuevas_total = 0
    errores = 0
    for tid in tareas:
        if tid in ya_hechas:
            continue
        r = _correr([str(binario), "--estado", str(db_prod), "destilar", tid], env=env, timeout=60)
        if r.returncode == 0:
            destiladas += 1
            ya_hechas.add(tid)
            try:
                d = json.loads(r.stdout)
                nuevas_total += int(d.get("experiencias") or 0)
            except json.JSONDecodeError:
                pass
        else:
            errores += 1
    marca_path.parent.mkdir(parents=True, exist_ok=True)
    marca_path.write_text(json.dumps(sorted(ya_hechas), indent=2), encoding="utf-8")
    return {
        "tareas_verificadas": len(tareas),
        "destiladas_nuevas": destiladas,
        "lecciones_experiencia_nuevas": nuevas_total,
        "errores": errores,
        "almacen": str(exp_db),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ciclo diario de mantenimiento, memoria, experiencias y auto-mejora JEPA")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--estado", type=Path, default=DEFAULT_DB)
    ap.add_argument("--experiencia", type=Path, default=DEFAULT_EXP_DB)
    ap.add_argument("--memoria-onnx", type=Path, default=DEFAULT_E5_DIR)
    ap.add_argument("--jepa-activo", type=Path, default=DEFAULT_JEPA_ACTIVO)
    ap.add_argument("--solo-informe", action="store_true")
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--forzar-jepa", action="store_true")
    args = ap.parse_args(argv)

    if not args.bin.is_file():
        print(f"error: binario no encontrado en {args.bin}", file=sys.stderr)
        return 1

    # 1) Mantenimiento SQLite, poda de vectores no verificados e informe de bugs silenciosos.
    env_hv = dict(os.environ, HARNESS_VIVO_MEMORIA_ONNX=str(args.memoria_onnx))
    cmd_diario = [str(args.bin), "--estado", str(args.estado), "ciclo-diario"]
    if args.solo_informe:
        cmd_diario.append("--solo-informe")
    if args.forzar:
        cmd_diario.append("--forzar")
    res = _correr(cmd_diario, env=env_hv)
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode

    info = json.loads(res.stdout)
    informe_md = Path(info["informe_md"])
    mem_resumen: dict[str, Any] = {"omitido": True}
    exp_resumen: dict[str, Any] = {"omitido": True}
    conductas_resumen: dict[str, Any] = {"omitido": True}
    lora_resumen: dict[str, Any] = {"omitido": True}
    jepa_resumen: dict[str, Any] = {"accion": "omitido", "motivo": "solo_informe"}

    if not args.solo_informe:
        # 2) Indexar memoria episódica/semántica (E5 + compacta int8) de sesiones verificadas.
        mem_resumen = _indexar_y_compactar_memoria(args.bin, args.estado, args.memoria_onnx)

        # 3) Destilar experiencias (errores resueltos y flujos) de tareas verificadas.
        exp_resumen = _destilar_experiencias_verificadas(args.bin, args.estado, args.experiencia)

        # 3a) Actualizar Meta-Caja de Conductas (patrones temporales + skills + política RL).
        res_cond = _correr([str(args.bin), "--estado", str(args.estado), "conductas", "--ultimas", "40", "--json"])
        if res_cond.returncode == 0:
            try:
                c_inf = json.loads(res_cond.stdout)
                conductas_resumen = {
                    "ruta_caja": c_inf.get("ruta_caja"),
                    "tareas_analizadas": c_inf.get("tareas_analizadas"),
                    "evidencias_totales": c_inf.get("evidencias_totales"),
                    "puntaje_medio": c_inf.get("puntaje_medio"),
                    "pares_dpo": len(c_inf.get("pares_dpo", [])),
                }
            except json.JSONDecodeError:
                conductas_resumen = {"error": "json_invalido"}
        else:
            conductas_resumen = {"error": (res_cond.stderr or res_cond.stdout)[:240]}

        # 3b) Cosechar correcciones verificadas + puntajes RL/GRPO + pares DPO + receta auto-calibrada.
        try:
            sys.path.insert(0, str(REPO / "scripts"))
            import cosechar_lora  # type: ignore[import-not-found]

            lora_resumen = cosechar_lora.cosechar_todo(binario=args.bin, db_prod=args.estado)
        except Exception as exc:  # noqa: BLE001
            lora_resumen = {"error": str(exc)[:300]}

        # 4) Entrenamiento candidato JEPA en CPU sobre el corpus completo (excluyendo reservadas).
        bases = _recolectar_bases(args.estado)
        meta_activo = _leer_json(args.jepa_activo / "resumen_jepa.json") or _leer_json(
            DEFAULT_JEPA_BASE / "resumen_jepa.json"
        )
        prev_muestras = int((meta_activo or {}).get("muestras_entrenamiento", 0))
        prev_bases = int((meta_activo or {}).get("bases_usadas", 0))

        # Si no hay suficientes bases nuevas y no se forzó, solo entrenar cuando haya acumulación real.
        if not args.forzar_jepa and prev_bases > 0 and len(bases) - prev_bases < 5:
            jepa_resumen = {
                "accion": "sin_reentrenar",
                "bases_totales": len(bases),
                "bases_nuevas": len(bases) - prev_bases,
                "muestras_activo": prev_muestras,
            }
        else:
            with tempfile.TemporaryDirectory(prefix="hv-diario-") as tmp:
                lista = Path(tmp) / "bases.txt"
                lista.write_text("\n".join(str(b) for b in bases) + "\n", encoding="utf-8")
                shutil.rmtree(DEFAULT_JEPA_CANDIDATO, ignore_errors=True)
                DEFAULT_JEPA_CANDIDATO.mkdir(parents=True, exist_ok=True)
                env_ent = dict(os.environ, HARNESS_VIVO_BIN=str(args.bin))
                ent = _correr(
                    [
                        str(_python_torch()),
                        str(REPO / "scripts/jepa_nucleo_entrenar.py"),
                        "--trazas",
                        str(lista),
                        "--salida",
                        str(DEFAULT_JEPA_CANDIDATO),
                    ],
                    env=env_ent,
                    timeout=1800,
                )
                cand_meta = _leer_json(DEFAULT_JEPA_CANDIDATO / "resumen_jepa.json")
                if ent.returncode != 0 or not cand_meta:
                    jepa_resumen = {
                        "accion": "error_entrenamiento",
                        "bases_totales": len(bases),
                        "detalle": (ent.stderr or ent.stdout)[-400:],
                    }
                else:
                    cand_meta["bases_usadas"] = len(bases)
                    (DEFAULT_JEPA_CANDIDATO / "resumen_jepa.json").write_text(
                        json.dumps(cand_meta, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    muestras_c = int(cand_meta.get("muestras_entrenamiento", 0))
                    if not args.forzar_jepa and prev_muestras > 0 and (muestras_c - prev_muestras) < MIN_MUESTRAS_NUEVAS:
                        jepa_resumen = {
                            "accion": "retenido_pocas_nuevas",
                            "muestras_activo": prev_muestras,
                            "muestras_candidata": muestras_c,
                            "acc_val": cand_meta.get("acc_val"),
                            "entropia_val": cand_meta.get("entropia_val"),
                        }
                    else:
                        promover, motivo = _debe_promover(cand_meta, meta_activo)
                        if promover:
                            if args.jepa_activo.exists():
                                sello = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                                backup = args.jepa_activo.with_name(f"jepa-respaldo-{sello}")
                                shutil.copytree(args.jepa_activo, backup, dirs_exist_ok=True)
                            tmp_dst = args.jepa_activo.with_name(f"{args.jepa_activo.name}.tmp")
                            shutil.rmtree(tmp_dst, ignore_errors=True)
                            shutil.copytree(DEFAULT_JEPA_CANDIDATO, tmp_dst)
                            shutil.rmtree(args.jepa_activo, ignore_errors=True)
                            tmp_dst.rename(args.jepa_activo)
                            dropin_dir = Path.home() / ".config/systemd/user/harness-vivo.service.d"
                            dropin_dir.mkdir(parents=True, exist_ok=True)
                            (dropin_dir / "jepa-activo.conf").write_text(
                                f"[Service]\nEnvironment=HARNESS_VIVO_JEPA_ONNX={args.jepa_activo}\n",
                                encoding="utf-8",
                            )
                            _correr(["systemctl", "--user", "daemon-reload"], timeout=15)
                            jepa_resumen = {
                                "accion": "promovido",
                                "motivo": motivo,
                                "bases": len(bases),
                                "muestras_entrenamiento": muestras_c,
                                "acc_val": cand_meta.get("acc_val"),
                                "entropia_val": cand_meta.get("entropia_val"),
                                "std_latente_media": cand_meta.get("std_latente_media"),
                            }
                        else:
                            jepa_resumen = {
                                "accion": "retenido",
                                "motivo": motivo,
                                "bases": len(bases),
                                "muestras_entrenamiento": muestras_c,
                                "acc_val": cand_meta.get("acc_val"),
                                "entropia_val": cand_meta.get("entropia_val"),
                                "std_latente_media": cand_meta.get("std_latente_media"),
                            }

    # 5) Anexar resultados completos al informe diario Markdown.
    if informe_md.is_file():
        with informe_md.open("a", encoding="utf-8") as f:
            f.write(
                "\n## Memoria E5/int8, Experiencias, Cosecha LoRA y Auto-mejora JEPA (CPU)\n\n```json\n"
                + json.dumps(
                    {
                        "memoria": mem_resumen,
                        "experiencias": exp_resumen,
                        "conductas": conductas_resumen,
                        "cosecha_lora": lora_resumen,
                        "jepa": jepa_resumen,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n```\n"
            )

    print(
        json.dumps(
            {
                "ciclo_diario": info,
                "memoria": mem_resumen,
                "experiencias": exp_resumen,
                "conductas": conductas_resumen,
                "cosecha_lora": lora_resumen,
                "jepa": jepa_resumen,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
