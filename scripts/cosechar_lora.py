#!/usr/bin/env python3
"""Cosechador diario de correcciones verificadas para reentrenamiento LoRA / HPD.

Extrae de las bases SQLite de `harness-vivo` (producción + corridas no reservadas opcionales):
  1. `correcciones_revisor.jsonl`: tareas completadas donde el juez (OpenRouter `meta/muse-ember-1.1:free`
     o local) anotó fallas reales, el modelo las corrigió y luego pasó revisión limpia.
  2. `autocorreccion_herramientas.jsonl`: pares `(fallo_herramienta -> llamada corregida exitosa)` y
     auto-reparaciones del harness (`alias_argumentos` / indentación) para llevar al modelo a 0 errores.
  3. `hpd_verificadas.jsonl`: trayectorias completas verificadas (`exportar-trayectorias --con-control`)
     listas para `scripts/hpd_preparar.py` -> `scripts/hpd_lora.py`.

Seguridad y privacidad estricta:
- Respeta `siempre_privadas` de `~/.config/harness-vivo/revision.json`: nada clínico/personal entra jamás.
- Excluye tareas reservadas de evaluación (`tinyquery`, `acortador`, etc.) para no contaminar benchmarks.
- Filtra RUTs, claves API y llaves privadas (`_trae_reservado`).
- Deduplica por hash estable; nunca dispara entrenamiento en GPU sin confirmación humana.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO / "target/release/harness-vivo"
DEFAULT_DB = Path.home() / ".local/share/harness-vivo/estado.sqlite"
DEFAULT_OUT = Path.home() / ".local/share/harness-vivo/entrenamiento"
DEFAULT_REV_CFG = Path.home() / ".config/harness-vivo/revision.json"

RESERVADAS = {
    "tinyquery",
    "acortador",
    "atencion_causal",
    "autograd_mini",
    "cuantizador_lora_gguf",
    "cusum_atasco",
    "estadisticas",
    "gqa_rope_kv",
    "inventario",
    "laplace_probit",
    "mini_harness",
    "optimizador_lbfgs_line",
    "planificador_dag",
    "reparador_motor_agente",
    "romanos",
}
_RUT_RE = re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b")
_PREFIJOS_CLAVE = ("sk-", "ghp_", "gho_", "github_pat_", "glpat-", "AKIA", "AIza", "xoxb-", "xoxp-", "hf_", "APP_USR-")


def _cargar_privadas(cfg_path: Path) -> list[Path]:
    defaults = [
        Path.home() / "ai/clinica-psicoterapia",
        Path.home() / "ai/agenda-terapia",
        Path.home() / "bonos-fonasa",
    ]
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        extra = [Path(p).expanduser() for p in data.get("siempre_privadas", [])]
        vistos: set[Path] = set()
        out: list[Path] = []
        for p in defaults + extra:
            if p not in vistos:
                vistos.add(p)
                out.append(p)
        return out
    except (OSError, json.JSONDecodeError):
        return defaults


def _es_privada(proyecto: str, privadas: list[Path]) -> bool:
    if not proyecto:
        return True
    p = Path(proyecto).expanduser()
    try:
        pr = p.resolve()
    except OSError:
        pr = p
    s_pr = str(pr)
    for priv in privadas:
        try:
            priv_r = priv.resolve()
        except OSError:
            priv_r = priv
        s_priv = str(priv_r)
        if s_pr == s_priv or s_pr.startswith(s_priv + os.sep) or s_priv.startswith(s_pr + os.sep):
            return True
    return False


def _es_reservada(texto: str) -> bool:
    low = texto.lower()
    return any(r in low for r in RESERVADAS)


def _trae_reservado(texto: str) -> bool:
    if "PRIVATE KEY-----" in texto or _RUT_RE.search(texto):
        return True
    for tok in re.split(r"[^A-Za-z0-9_-]+", texto):
        if len(tok) >= 20 and any(c.isdigit() for c in tok) and any(tok.startswith(p) for p in _PREFIJOS_CLAVE):
            return True
    return False


def _leer_ids_existentes(ruta: Path) -> set[str]:
    ids: set[str] = set()
    if not ruta.is_file():
        return ids
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        try:
            obj = json.loads(linea)
            if "id" in obj:
                ids.add(str(obj["id"]))
        except json.JSONDecodeError:
            continue
    return ids


def _anexar_dedup(ruta: Path, registros: list[dict[str, Any]]) -> int:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    existentes = _leer_ids_existentes(ruta)
    nuevos = 0
    with ruta.open("a", encoding="utf-8") as f:
        for reg in registros:
            rid = str(reg["id"])
            if rid in existentes:
                continue
            blob = json.dumps(reg, ensure_ascii=False)
            if _trae_reservado(blob):
                continue
            f.write(blob + "\n")
            existentes.add(rid)
            nuevos += 1
    return nuevos


def _recolectar_dbs(db_prod: Path, incluir_revision: bool) -> list[Path]:
    vistos: set[Path] = set()
    salida: list[Path] = []

    def add(p: Path) -> None:
        rp = p.resolve()
        if rp not in vistos and rp.is_file() and rp.stat().st_size > 4096:
            vistos.add(rp)
            salida.append(rp)

    if db_prod.is_file():
        add(db_prod)
    if incluir_revision:
        rev_root = Path.home() / ".cache/harness-vivo/revision"
        if rev_root.is_dir():
            for sqlite in sorted(rev_root.glob("*/*/estado.sqlite")):
                if not _es_reservada(sqlite.parent.name):
                    add(sqlite)
    return salida


def cosechar_correcciones_de_db(
    db_path: Path, privadas: list[Path]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Devuelve (correcciones_revisor, autocorrecciones_herramientas, perfiles_publicos)."""
    corr_rev: list[dict[str, Any]] = []
    auto_herr: list[dict[str, Any]] = []
    perfiles_publicos: list[str] = []

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        perfiles = con.execute("SELECT id, datos FROM perfiles").fetchall()
        proyectos_perfil: dict[str, tuple[str, str]] = {}
        for pid, datos_raw in perfiles:
            try:
                d = json.loads(datos_raw)
            except json.JSONDecodeError:
                continue
            proy = str(d.get("proyecto", ""))
            motor = d.get("motor") or {}
            modelo = str(motor.get("modelo") or motor.get("tipo") or "desconocido")
            if _es_privada(proy, privadas) or _es_reservada(proy):
                continue
            proyectos_perfil[pid] = (proy, modelo)
            perfiles_publicos.append(pid)

        tareas = con.execute(
            """
            SELECT t.id, t.sesion, s.perfil, t.objetivo, t.estado, coalesce(t.resultado,'')
            FROM tareas t
            JOIN sesiones s ON s.id = t.sesion
            WHERE t.estado = 'completa'
              AND NOT EXISTS (
                  SELECT 1 FROM eventos e
                  WHERE e.tarea = t.id AND e.tipo = 'anomalia_silenciosa'
                    AND json_extract(e.contenido, '$.bloquea_verde') = 1
              )
            """
        ).fetchall()

        for tid, _ses, pid, objetivo, _est, resultado in tareas:
            if pid not in proyectos_perfil or _es_reservada(objetivo):
                continue
            proy, modelo = proyectos_perfil[pid]
            eventos = [
                (eid, tipo, contenido)
                for eid, tipo, contenido in con.execute(
                    "SELECT id, tipo, contenido FROM eventos WHERE tarea=? ORDER BY id ASC", (tid,)
                ).fetchall()
            ]

            # 1) Correcciones disparadas por el revisor (OpenRouter o local) y luego aprobadas.
            revisor_usado = "local"
            for idx, (eid, tipo, contenido) in enumerate(eventos):
                if tipo == "revision":
                    try:
                        rv = json.loads(contenido)
                        if rv.get("quien"):
                            revisor_usado = str(rv["quien"])
                    except json.JSONDecodeError:
                        pass
                if tipo == "cierre_sin_comprobar":
                    try:
                        cv = json.loads(contenido)
                    except json.JSONDecodeError:
                        continue
                    if not cv.get("revision"):
                        continue
                    motivo = str(cv.get("motivo") or "")
                    acciones: list[dict[str, Any]] = []
                    paso_limpio = False
                    for _e2, t2, c2 in eventos[idx + 1 :]:
                        if t2 == "herramienta":
                            try:
                                hv = json.loads(c2)
                                acciones.append({"nombre": hv.get("nombre"), "argumentos": hv.get("argumentos")})
                            except json.JSONDecodeError:
                                pass
                        elif t2 == "revision":
                            try:
                                rv2 = json.loads(c2)
                                if rv2.get("fallas") in (False, 0) or rv2.get("aprobada") is True:
                                    paso_limpio = True
                                    break
                            except json.JSONDecodeError:
                                pass
                    if acciones and (paso_limpio or resultado):
                        clave = hashlib.sha256(f"{tid}:{eid}:{motivo[:120]}".encode()).hexdigest()[:20]
                        corr_rev.append(
                            {
                                "id": f"rev-{clave}",
                                "fuente": str(db_path.name),
                                "tarea_id": tid,
                                "modelo": modelo,
                                "revisor": revisor_usado,
                                "verificado_sin_fallas": paso_limpio,
                                "objetivo": objetivo[:1200],
                                "fallas_revisor": motivo[:2000],
                                "acciones_correccion": acciones[:20],
                                "respuesta_final": resultado[:1500],
                                "messages": [
                                    {"role": "user", "content": f"Objetivo:\n{objetivo[:1200]}\n\nEl revisor ({revisor_usado}) encontró estas fallas:\n{motivo[:2000]}\n\nAplica las correcciones exactas y verifica."},
                                    {"role": "assistant", "content": json.dumps(acciones[:12], ensure_ascii=False)},
                                ],
                            }
                        )

            # 2) Auto-correcciones de llamadas a herramientas (fallo_herramienta -> llamada exitosa o alias reparado).
            for idx, (eid, tipo, contenido) in enumerate(eventos):
                try:
                    v = json.loads(contenido)
                except json.JSONDecodeError:
                    continue
                if tipo == "herramienta":
                    ints = v.get("intervenciones") or []
                    sal = str(v.get("salida") or "")
                    if "alias_argumentos" in ints or "coincidencia única ajustando espacios" in sal:
                        clave = hashlib.sha256(f"rep:{tid}:{eid}".encode()).hexdigest()[:20]
                        auto_herr.append(
                            {
                                "id": f"rep-{clave}",
                                "tipo": "auto_reparacion_harness",
                                "modelo": modelo,
                                "herramienta": v.get("nombre"),
                                "argumentos_canonicos": v.get("argumentos"),
                                "objetivo": objetivo[:400],
                            }
                        )
                elif tipo == "fallo_herramienta":
                    nom = str(v.get("nombre") or "")
                    if not nom or nom == "respuesta_cortada":
                        continue
                    err = str(v.get("error") or "")[:400]
                    # Busca la siguiente llamada exitosa a la misma herramienta dentro de los próximos 4 eventos.
                    for _e2, t2, c2 in eventos[idx + 1 : idx + 6]:
                        if t2 != "herramienta":
                            continue
                        try:
                            v2 = json.loads(c2)
                        except json.JSONDecodeError:
                            continue
                        if v2.get("nombre") == nom:
                            clave = hashlib.sha256(f"fix:{tid}:{eid}".encode()).hexdigest()[:20]
                            auto_herr.append(
                                {
                                    "id": f"fix-{clave}",
                                    "tipo": "autocorreccion_modelo",
                                    "modelo": modelo,
                                    "herramienta": nom,
                                    "argumentos_fallidos": v.get("argumentos"),
                                    "error": err,
                                    "argumentos_corregidos": v2.get("argumentos"),
                                    "objetivo": objetivo[:400],
                                }
                            )
                            break

    return corr_rev, auto_herr, sorted(set(perfiles_publicos))


def _cargar_pesos_politica(db_prod: Path) -> tuple[dict[str, float], dict[str, str]]:
    """Lee pesos RL y directivas desde la Meta-Caja `conductas/caja_conductas.json` si existe."""
    ruta_caja = db_prod.parent / "conductas" / "caja_conductas.json"
    pesos = {
        "exito_verificado": 0.35,
        "conducta_herramientas_limpias": 0.25,
        "conducta_verificacion_honesta": 0.25,
        "conducta_razonamiento_productivo": 0.18,
        "conducta_alineacion_juez": 0.20,
        "eficiencia_pasos": 0.10,
    }
    directivas = {
        "conducta_herramientas_limpias": "Verifica nombres exactos y tipos del esquema antes de llamar herramientas; no repitas una llamada fallida sin diagnosticar.",
        "conducta_verificacion_honesta": "Ejecuta pruebas directas sin pipes que enmascaren el código de salida y confirma casos > 0 antes de cerrar.",
        "conducta_razonamiento_productivo": "Resume la causa raíz en 2 líneas y ejecuta una edición o prueba mínima en vez de repetir razonamiento.",
        "conducta_alineacion_juez": "Autoverifica requisitos, casos borde y hallazgos del juez antes de declarar la tarea completa.",
    }
    if ruta_caja.is_file():
        try:
            caja = json.loads(ruta_caja.read_text(encoding="utf-8"))
            for c in caja.get("conductas", []):
                try:
                    cid = str(c.get("id", ""))
                    if not cid:
                        continue
                    w = sum(
                        float(p.get("peso_politica", 0.0) or 0.0)
                        for p in c.get("propiedades", [])
                        if p.get("activa", True)
                    )
                    if cid in pesos:
                        pesos[cid] = max(0.0, w)
                    if c.get("directiva_razonamiento"):
                        directivas[cid] = str(c["directiva_razonamiento"])
                except (TypeError, ValueError):
                    continue
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    suma = sum(pesos.values()) or 1.0
    return {k: v / suma for k, v in pesos.items()}, directivas


def _puntuar_trayectorias_rl(
    dbs: list[Path],
    privadas: list[Path],
    pesos: dict[str, float],
    directivas: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Calcula recompensas RL, ventajas GRPO y pares DPO conductuales filtrando privacidad/secretos."""
    import math

    recompensas: list[dict[str, Any]] = []
    for dbp in dbs:
        try:
            con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
        except sqlite3.Error:
            continue
        try:
            tablas = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"tareas", "eventos", "sesiones", "perfiles"}.issubset(tablas):
                continue
            filas = con.execute(
                """
                SELECT t.id, t.estado, t.objetivo, t.paso, p.datos
                FROM tareas t
                JOIN sesiones s ON s.id = t.sesion
                JOIN perfiles p ON p.id = s.perfil
                WHERE t.estado IN ('completa', 'fallida', 'agotada')
                ORDER BY t.rowid DESC LIMIT 60
                """
            ).fetchall()
            for f in filas:
                try:
                    pdatos = json.loads(f["datos"] or "{}")
                except json.JSONDecodeError:
                    pdatos = {}
                proy = str(pdatos.get("proyecto") or "")
                motor_d = pdatos.get("motor") or {}
                modelo_nom = str(motor_d.get("modelo") or motor_d.get("tipo") or "desconocido")
                obj = str(f["objetivo"] or "")
                if _es_privada(proy, privadas) or _es_reservada(proy) or _es_reservada(obj) or _trae_reservado(obj):
                    continue
                tid = str(f["id"])
                completa = f["estado"] == "completa"
                pasos = max(1, int(f["paso"] or 1))
                evs = con.execute(
                    "SELECT tipo, contenido FROM eventos WHERE tarea=? ORDER BY id ASC",
                    (tid,),
                ).fetchall()
                fallos_herr = 0
                anomalias = 0
                hallazgos_juez = 0
                juez_ok = False
                razones_vistas: set[str] = set()
                desvios_razon = 0
                ultimo_razon = ""
                for ev in evs:
                    tipo = str(ev["tipo"] or "")
                    cont = str(ev["contenido"] or "")
                    if tipo == "fallo_herramienta":
                        fallos_herr += 1
                    elif tipo == "anomalia_silenciosa":
                        anomalias += 1
                    elif tipo in ("revision_hallazgo", "revision"):
                        try:
                            rv = json.loads(cont) if cont.startswith("{") else {}
                        except json.JSONDecodeError:
                            rv = {}
                        resp_rv = str(rv.get("respuesta") or rv.get("hallazgo") or "")
                        err_rv = str(rv.get("error") or "")
                        if err_rv and err_rv != "None" and not resp_rv.strip():
                            continue
                        if rv.get("fallas") in (False, 0) or rv.get("aprobada") is True or "sin fallas" in resp_rv.lower():
                            juez_ok = True
                        elif rv.get("fallas") is True or resp_rv.strip():
                            hallazgos_juez += 1
                    elif tipo == "decision":
                        try:
                            d = json.loads(cont)
                            rp = d.get("razonamiento_paso")
                            r = str(rp if isinstance(rp, str) else (d.get("razonamiento") if isinstance(d.get("razonamiento"), str) else "")).strip()
                        except json.JSONDecodeError:
                            r = ""
                        if r:
                            ultimo_razon = r[:360]
                            clave_r = " ".join(r.lower().split()[:24])
                            if len(clave_r) >= 40:
                                if clave_r in razones_vistas:
                                    desvios_razon += 1
                                razones_vistas.add(clave_r)
                            if r.endswith("I have thought about this long enough; time to give my answer."):
                                desvios_razon += 1

                s_exito = 1.0 if completa else -1.0
                s_herr = max(-1.0, min(1.0, 1.0 - 0.35 * fallos_herr))
                s_verif = max(-1.0, min(1.0, 1.0 - 0.65 * anomalias))
                s_razon = max(-1.0, min(1.0, 1.0 - 0.45 * desvios_razon))
                s_juez = (1.0 if hallazgos_juez == 0 else 0.6) if juez_ok else (-0.8 if hallazgos_juez > 0 else 0.0)
                s_efic = max(-1.0, min(1.0, 1.0 - max(0.0, (pasos / 20.0) - 1.0) * 0.5))
                total = max(
                    -1.0,
                    min(
                        1.0,
                        pesos["exito_verificado"] * s_exito
                        + pesos["conducta_herramientas_limpias"] * s_herr
                        + pesos["conducta_verificacion_honesta"] * s_verif
                        + pesos["conducta_razonamiento_productivo"] * s_razon
                        + pesos["conducta_alineacion_juez"] * s_juez
                        + pesos["eficiencia_pasos"] * s_efic,
                    ),
                )
                desglose = {
                    "exito_verificado": round(s_exito, 4),
                    "conducta_herramientas_limpias": round(s_herr, 4),
                    "conducta_verificacion_honesta": round(s_verif, 4),
                    "conducta_razonamiento_productivo": round(s_razon, 4),
                    "conducta_alineacion_juez": round(s_juez, 4),
                    "eficiencia_pasos": round(s_efic, 4),
                }
                if completa and total >= 0.65 and fallos_herr == 0 and anomalias == 0:
                    etiqueta = "elegida"
                elif completa and (hallazgos_juez > 0 or fallos_herr > 0) and total >= 0.20:
                    etiqueta = "par_corregido"
                elif total < 0.0 or not completa:
                    etiqueta = "rechazada"
                else:
                    etiqueta = "neutra"

                peor_conducta = min(
                    (
                        "conducta_herramientas_limpias",
                        "conducta_verificacion_honesta",
                        "conducta_razonamiento_productivo",
                        "conducta_alineacion_juez",
                    ),
                    key=lambda k: desglose[k],
                )
                rid = "rl-" + hashlib.sha256(f"{dbp.name}:{tid}".encode()).hexdigest()[:20]
                recompensas.append(
                    {
                        "id": rid,
                        "tarea_id": tid,
                        "fuente_db": dbp.name,
                        "modelo": modelo_nom,
                        "objetivo": obj[:320],
                        "completa": completa,
                        "pasos": pasos,
                        "fallos_herramienta": fallos_herr,
                        "anomalias_silenciosas": anomalias,
                        "hallazgos_juez": hallazgos_juez,
                        "desvios_razonamiento": desvios_razon,
                        "puntaje_total": round(total, 4),
                        "desglose": desglose,
                        "etiqueta": etiqueta,
                        "conducta_debil": peor_conducta,
                        "razonamiento_muestra": ultimo_razon,
                        "razonamiento_inyectado": directivas.get(peor_conducta, ""),
                    }
                )
        except sqlite3.Error:
            continue
        finally:
            con.close()

    # Ventajas GRPO sobre el grupo cosechado.
    if recompensas:
        media = sum(r["puntaje_total"] for r in recompensas) / len(recompensas)
        var = sum((r["puntaje_total"] - media) ** 2 for r in recompensas) / len(recompensas)
        std = math.sqrt(var)
        for r in recompensas:
            r["ventaja_grpo"] = round((r["puntaje_total"] - media) / (std + 1e-6), 4) if std > 1e-6 else 0.0

    # Pares DPO/ORPO: empareja trayectorias elegidas/corregidas con rechazadas (margen >= 0.40).
    elegidas = [r for r in recompensas if r["etiqueta"] in ("elegida", "par_corregido")]
    rechazadas = [r for r in recompensas if r["etiqueta"] == "rechazada"]
    pares_dpo: list[dict[str, Any]] = []
    if elegidas:
        for idx, rej in enumerate(rechazadas):
            cd = rej["conducta_debil"]
            cands = [e for e in elegidas if e["desglose"].get(cd, 0.0) > rej["desglose"].get(cd, 0.0)] or elegidas
            elig = cands[idx % len(cands)]
            margen = round(elig["puntaje_total"] - rej["puntaje_total"], 4)
            if margen < 0.40:
                continue
            pid = "dpo-" + hashlib.sha256(f"{elig['id']}:{rej['id']}".encode()).hexdigest()[:20]
            pares_dpo.append(
                {
                    "id": pid,
                    "tipo": "dpo_politica",
                    "conducta_id": rej["conducta_debil"],
                    "margen_recompensa": margen,
                    "tarea_elegida": elig["tarea_id"],
                    "tarea_rechazada": rej["tarea_id"],
                    "puntaje_elegida": elig["puntaje_total"],
                    "puntaje_rechazada": rej["puntaje_total"],
                    "prompt": rej["objetivo"],
                    "chosen_reasoning": f"{rej['razonamiento_inyectado']}\n{elig['razonamiento_muestra']}".strip(),
                    "rejected_reasoning": rej["razonamiento_muestra"],
                    "desglose_elegida": elig["desglose"],
                    "desglose_rechazada": rej["desglose"],
                }
            )
    return recompensas, pares_dpo


def cosechar_todo(
    *,
    binario: Path = DEFAULT_BIN,
    db_prod: Path = DEFAULT_DB,
    out_dir: Path = DEFAULT_OUT,
    rev_cfg: Path = DEFAULT_REV_CFG,
    incluir_revision: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    privadas = _cargar_privadas(rev_cfg)
    dbs = _recolectar_dbs(db_prod, incluir_revision=incluir_revision)

    todas_rev: list[dict[str, Any]] = []
    todas_herr: list[dict[str, Any]] = []
    perfiles_prod_publicos: list[str] = []

    for dbp in dbs:
        try:
            r, h, perfs = cosechar_correcciones_de_db(dbp, privadas)
            todas_rev.extend(r)
            todas_herr.extend(h)
            if dbp.resolve() == db_prod.resolve():
                perfiles_prod_publicos = perfs
        except sqlite3.Error:
            continue

    pesos_rl, directivas_rl = _cargar_pesos_politica(db_prod)
    recompensas_rl, pares_dpo = _puntuar_trayectorias_rl(dbs, privadas, pesos_rl, directivas_rl)

    ruta_rev = out_dir / "correcciones_revisor.jsonl"
    ruta_herr = out_dir / "autocorreccion_herramientas.jsonl"
    ruta_hpd = out_dir / "hpd_verificadas.jsonl"
    ruta_rl = out_dir / "rl_recompensas.jsonl"
    ruta_dpo = out_dir / "rl_pares_dpo.jsonl"

    nuevas_rev = _anexar_dedup(ruta_rev, todas_rev)
    nuevas_herr = _anexar_dedup(ruta_herr, todas_herr)
    nuevas_rl = _anexar_dedup(ruta_rl, recompensas_rl)
    nuevas_dpo = _anexar_dedup(ruta_dpo, pares_dpo)

    # Exporta trayectorias HPD completas (--con-control) solo de perfiles públicos de producción.
    nuevas_hpd = 0
    if binario.is_file() and db_prod.is_file():
        with tempfile.TemporaryDirectory(prefix="hv-hpd-") as tmp:
            for pid in perfiles_prod_publicos:
                tmp_jsonl = Path(tmp) / f"{pid}.jsonl"
                res = subprocess.run(
                    [
                        str(binario),
                        "--estado",
                        str(db_prod),
                        "exportar-trayectorias",
                        pid,
                        str(tmp_jsonl),
                        "--con-control",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if res.returncode == 0 and tmp_jsonl.is_file():
                    regs: list[dict[str, Any]] = []
                    for linea in tmp_jsonl.read_text(encoding="utf-8").splitlines():
                        if not linea.strip():
                            continue
                        try:
                            obj = json.loads(linea)
                        except json.JSONDecodeError:
                            continue
                        if _es_reservada(json.dumps(obj, ensure_ascii=False)):
                            continue
                        obj.setdefault("id", "hpd-" + hashlib.sha256(linea.encode()).hexdigest()[:20])
                        regs.append(obj)
                    nuevas_hpd += _anexar_dedup(ruta_hpd, regs)

    tot_rev = len(_leer_ids_existentes(ruta_rev))
    tot_herr = len(_leer_ids_existentes(ruta_herr))
    tot_hpd = len(_leer_ids_existentes(ruta_hpd))
    tot_rl = len(_leer_ids_existentes(ruta_rl))
    tot_dpo = len(_leer_ids_existentes(ruta_dpo))

    # Receta auto-calibrada de entrenamiento (lista para GPU cuando el usuario apruebe; nunca corre GPU sola).
    frecuencia_debil: dict[str, int] = {}
    for p in pares_dpo:
        cid = str(p.get("conducta_id", ""))
        frecuencia_debil[cid] = frecuencia_debil.get(cid, 0) + 1
    prioridad_conductas = sorted(frecuencia_debil.items(), key=lambda kv: -kv[1])
    receta_auto = {
        "requiere_confirmacion_gpu": True,
        "politica_rl_pesos": pesos_rl,
        "conductas_prioritarias": [
            {"conducta_id": k, "pares_dpo_recientes": v, "directiva": directivas_rl.get(k, "")}
            for k, v in prioridad_conductas
        ],
        "datasets": {
            "sft_juez": {"ruta": str(ruta_rev), "ejemplos": tot_rev},
            "sft_herramientas": {"ruta": str(ruta_herr), "ejemplos": tot_herr},
            "sft_hpd": {"ruta": str(ruta_hpd), "ejemplos": tot_hpd},
            "rl_grpo": {"ruta": str(ruta_rl), "ejemplos": tot_rl},
            "rl_dpo": {"ruta": str(ruta_dpo), "ejemplos": tot_dpo},
        },
        "fases_sugeridas": [
            {"fase": 1, "tipo": "SFT/HPD LoRA", "fuentes": ["sft_juez", "sft_herramientas", "sft_hpd"], "lr": 1e-4, "epocas": 2},
            {"fase": 2, "tipo": "DPO/GRPO Conductual", "fuentes": ["rl_dpo", "rl_grpo"], "lr": 2e-5, "beta": 0.1},
        ],
        "listo_para_lora": (tot_rev + tot_hpd + tot_herr) >= 50,
        "listo_para_rl_dpo": tot_dpo >= 10 and tot_rl >= 25,
    }
    (out_dir / "receta_entrenamiento_auto.json").write_text(
        json.dumps(receta_auto, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    estado = {
        "dbs_analizadas": len(dbs),
        "nuevas": {
            "correcciones_revisor": nuevas_rev,
            "autocorreccion_herramientas": nuevas_herr,
            "hpd_verificadas": nuevas_hpd,
            "rl_recompensas": nuevas_rl,
            "rl_pares_dpo": nuevas_dpo,
        },
        "acumulado": {
            "correcciones_revisor": tot_rev,
            "autocorreccion_herramientas": tot_herr,
            "hpd_verificadas": tot_hpd,
            "rl_recompensas": tot_rl,
            "rl_pares_dpo": tot_dpo,
        },
        "listo_para_lora": receta_auto["listo_para_lora"],
        "listo_para_rl_dpo": receta_auto["listo_para_rl_dpo"],
        "receta_auto": str(out_dir / "receta_entrenamiento_auto.json"),
        "carpeta": str(out_dir),
    }
    (out_dir / "estado_cosecha.json").write_text(
        json.dumps(estado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return estado


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cosechador de correcciones verificadas para LoRA / HPD")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--estado", type=Path, default=DEFAULT_DB)
    ap.add_argument("--salida", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--solo-prod", action="store_true")
    args = ap.parse_args(argv)
    res = cosechar_todo(
        binario=args.bin,
        db_prod=args.estado,
        out_dir=args.salida,
        incluir_revision=not args.solo_prod,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
