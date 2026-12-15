#!/usr/bin/env python3
"""Preparador de dataset HPD (Harness Policy Distillation — 3 vistas) para Caveling 2 Mini.

A partir de trayectorias exportadas por `harness-vivo exportar-trayectorias --con-control`
(o trayectorias multi-turno OpenAI/tools estándar), genera ejemplos etiquetados en 3 vistas:
  1. `nativa`: historial sin `documento_control` -> acción verificada del asistente.
  2. `con_control`: historial + `documento_control` al final de la observación -> acción verificada.
  3. `predecir_control`: historial nativo + pregunta breve de control -> `documento_control`.

Garantías:
  - Partición `entrenamiento` / `reserva` estrictamente por tarea (cero fuga entre las 3 vistas).
  - `ignore_prefix` preciso para que la pérdida solo supervise el último turno del asistente.
  - Filtrado de rutas/secretos sensibles antes de escribir el JSONL.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

PROMPT_PREDECIR_CONTROL = (
    "Resume el estado de control actual del proyecto "
    "(compila, pruebas, cambios sin comprobar y si el cierre está listo o bloqueado)."
)

RUTAS_SENSIBLES_DEFECTO = (
    "/.ssh/",
    "/.gnupg/",
    "/.aws/credentials",
    "/.kube/config",
    "id_rsa",
    "id_ed25519",
    "BEGIN PRIVATE KEY",
    "BEGIN OPENSSH PRIVATE KEY",
)

_RE_RUST_ERR = re.compile(r"^error(?:\[(E\d+)\])?:\s*(.+)$", re.MULTILINE)
_RE_RUST_ARROW = re.compile(r"^\s*-->\s*(.+)$", re.MULTILINE)
_RE_RUST_TEST = re.compile(r"^test result:.*?(\d+)\s+passed;\s*(\d+)\s+failed", re.MULTILINE)
_RE_PYTEST = re.compile(r"(?:^|=+\s*)(?:(\d+)\s+passed)?(?:,\s*)?(?:(\d+)\s+failed)?.*?\sin\s+[\d.]+s", re.MULTILINE)
_RE_UNITTEST = re.compile(r"^Ran\s+(\d+)\s+tests?\s+in\s+", re.MULTILINE)
_RE_PY_ERR = re.compile(r"^(SyntaxError|IndentationError|ImportError|ModuleNotFoundError|NameError|TypeError):", re.MULTILINE)

_COMANDOS_COMPROBACION = (
    "cargo check",
    "cargo test",
    "cargo build",
    "cargo clippy",
    "pytest",
    "python3 -m pytest",
    "python -m pytest",
    "python3 -m unittest",
    "python -m unittest",
    "python3 -m py_compile",
    "go test",
    "npm test",
)


def _es_codigo(ruta: str) -> bool:
    return ruta.endswith((".rs", ".py", ".go", ".ts", ".tsx", ".js", ".c", ".cc", ".cpp", ".cu", ".h", ".hpp", "Cargo.toml"))


def _es_comprobacion(comando: str) -> bool:
    low = comando.lower()
    return any(tok in low for tok in _COMANDOS_COMPROBACION)


# Regla del usuario: cero datos personales en datos de entrenamiento (sin rutas de la máquina, nombre de usuario
# ni correos) y TinyQuery es la tarea retenida: nunca entra a un dataset.
_RE_RUTA_CASA = re.compile(r"/home/[^/\s\"'`]+(?:/[^\s\"'`)]*)?")
_RE_CORREO = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_RE_USUARIO = re.compile(r"\b(edo|evc4707)\b")


def _anonimizar(texto: str) -> str:
    texto = _RE_RUTA_CASA.sub("<ruta>", texto)
    texto = _RE_CORREO.sub("<correo>", texto)
    return _RE_USUARIO.sub("<usuario>", texto)


def _anonimizar_obj(valor: Any) -> Any:
    if isinstance(valor, str):
        return _anonimizar(valor)
    if isinstance(valor, list):
        return [_anonimizar_obj(v) for v in valor]
    if isinstance(valor, dict):
        return {k: _anonimizar_obj(v) for k, v in valor.items()}
    return valor


def es_tarea_retenida(trayectoria: dict[str, Any]) -> bool:
    """TinyQuery (y cualquier trayectoria que la mencione) queda fuera de todo dataset."""
    return "tinyquery" in json.dumps(trayectoria, ensure_ascii=False).lower()


def _contiene_secreto(texto: str, patrones_extra: tuple[str, ...] = ()) -> bool:
    for p in (*RUTAS_SENSIBLES_DEFECTO, *patrones_extra):
        if p and p in texto:
            return True
    return False


def _analizar_salida_comprobacion(salida: str) -> dict[str, Any]:
    errores = 0
    primero: tuple[str, str | None] | None = None
    corrio_pruebas = False
    pasan = 0
    fallan = 0
    advertencias = 0

    for line in salida.splitlines():
        ls = line.strip()
        if ls.startswith("warning:") and "generated" not in ls and "emitted" not in ls:
            advertencias += 1

    rust_errs = list(_RE_RUST_ERR.finditer(salida))
    rust_errs = [m for m in rust_errs if not m.group(2).startswith(("could not compile", "aborting due to", "test failed"))]
    if rust_errs:
        errores += len(rust_errs)
        m0 = rust_errs[0]
        codigo = m0.group(1) or "error"
        resto = salida[m0.end():m0.end() + 240]
        flecha = _RE_RUST_ARROW.search(resto)
        primero = (codigo, flecha.group(1).strip()[:80] if flecha else None)

    py_err = _RE_PY_ERR.search(salida)
    if py_err:
        errores += 1
        if primero is None:
            primero = (py_err.group(1), None)

    for m in _RE_RUST_TEST.finditer(salida):
        corrio_pruebas = True
        pasan += int(m.group(1))
        fallan += int(m.group(2))

    if not corrio_pruebas:
        for m in _RE_PYTEST.finditer(salida):
            if m.group(1) or m.group(2):
                corrio_pruebas = True
                pasan += int(m.group(1) or 0)
                fallan += int(m.group(2) or 0)

    if not corrio_pruebas:
        m_u = _RE_UNITTEST.search(salida)
        if m_u:
            corrio_pruebas = True
            total = int(m_u.group(1))
            malas = 0
            if "FAILED (" in salida:
                for num in re.findall(r"(?:failures|errors)=(\d+)", salida):
                    malas += int(num)
            pasan = max(0, total - malas)
            fallan = malas

    return {
        "errores": errores,
        "primero": primero,
        "corrio_pruebas": corrio_pruebas,
        "pasan": pasan,
        "fallan": fallan,
        "advertencias": advertencias,
    }


def reconstruir_documento_control(messages_prefijo: list[dict[str, Any]], paso: int, max_pasos: int = 256) -> str | None:
    """Reconstruye un `documento_control` compatible con `src/contexto.rs` si no viene precalculado."""
    comprobaciones: list[dict[str, Any]] = []
    cambios_sin_compilar = 0

    # Empareja cada assistant tool_call con su respuesta tool inmediatamente posterior.
    pares: list[tuple[str, dict[str, Any], str]] = []
    for i, msg in enumerate(messages_prefijo):
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        for c_idx, call in enumerate(calls):
            fn = call.get("function") or {}
            nombre = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            salida = ""
            if i + 1 + c_idx < len(messages_prefijo) and messages_prefijo[i + 1 + c_idx].get("role") == "tool":
                salida = str(messages_prefijo[i + 1 + c_idx].get("content") or "")
            pares.append((nombre, args, salida))

    for nombre, args, salida in reversed(pares):
        cmd = str(args.get("comando") or args.get("command") or "")
        if nombre == "bash" and _es_comprobacion(cmd):
            comprobaciones.append(_analizar_salida_comprobacion(salida))
            if len(comprobaciones) >= 12:
                break

    for nombre, args, _ in reversed(pares):
        cmd = str(args.get("comando") or args.get("command") or "")
        if nombre == "bash" and _es_comprobacion(cmd):
            break
        if nombre in ("escribir_archivo", "editar_archivo"):
            ruta = str(args.get("ruta") or args.get("path") or "")
            if _es_codigo(ruta):
                cambios_sin_compilar += 1

    if not comprobaciones and cambios_sin_compilar == 0:
        return None

    doc = ["Estado de control (lo mide el harness en cada paso):"]
    bloqueos: list[str] = []
    if not comprobaciones:
        doc.append("- compila: sin comprobar todavía")
        bloqueos.append("nunca compilaste")
    elif comprobaciones[0]["errores"] > 0:
        c0 = comprobaciones[0]
        codigo, lugar = c0["primero"] or ("error", None)
        suf = "" if c0["errores"] == 1 else "es"
        en = f" en {lugar}" if lugar else ""
        doc.append(f"- compila: NO ({c0['errores']} error{suf}; primero `{codigo}`{en})")
        bloqueos.append("no compila")
    else:
        c0 = comprobaciones[0]
        doc.append("- compila: sí")
        idx_t = next((i for i, x in enumerate(comprobaciones) if x["corrio_pruebas"]), None)
        if idx_t is not None:
            t = comprobaciones[idx_t]
            linea = f"- pruebas: {t['pasan']} pasan · {t['fallan']} fallan"
            if idx_t > 0:
                linea += " — de antes de tus últimas compilaciones: vuelve a correrlas"
                bloqueos.append("las pruebas no se corrieron tras los últimos cambios")
            doc.append(linea)
            if t["fallan"] > 0:
                bloqueos.append("hay pruebas fallando")
            elif t["pasan"] == 0:
                doc.append("- el proyecto no tiene pruebas: escríbelas para lo que pide SPEC.md")
                bloqueos.append("no hay pruebas")
        else:
            doc.append("- pruebas: no las has corrido")
            bloqueos.append("faltan las pruebas")
        if c0["advertencias"] > 0:
            doc.append(f"- advertencias: {c0['advertencias']}")
            bloqueos.append("hay advertencias")

    if cambios_sin_compilar > 0:
        doc.append(f"- cambios de código después de la última comprobación: {cambios_sin_compilar}")
        bloqueos.append("hay cambios sin comprobar")

    if not bloqueos:
        doc.append("- cierre: LISTO si ya verificaste cada requisito de SPEC.md; cita solo la salida de la última comprobación")
    else:
        doc.append(f"- cierre: BLOQUEADO ({'; '.join(bloqueos)})")
    doc.append(f"- pasos: {paso + 1} de {max_pasos}")
    return "\n".join(doc)


def _inyectar_control_al_final(prefijo: list[dict[str, Any]], doc: str) -> list[dict[str, Any]]:
    """Adjunta `documento_control` al último mensaje `tool`/`user` sin alterar el prefijo del sistema."""
    nuevo = copy.deepcopy(prefijo)
    for msg in reversed(nuevo):
        if msg.get("role") in ("tool", "user"):
            base = str(msg.get("content") or "").rstrip()
            msg["content"] = f"{base}\n\n{doc}" if base else doc
            return nuevo
    nuevo.append({"role": "user", "content": doc})
    return nuevo


def _firma_tarea(trayectoria: dict[str, Any]) -> str:
    if tarea := trayectoria.get("tarea"):
        return str(tarea)
    for msg in trayectoria.get("messages") or []:
        if msg.get("role") == "user":
            texto = " ".join(str(msg.get("content") or "").lower().split())
            return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:16]
    return hashlib.sha256(json.dumps(trayectoria, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def expandir_trayectoria_hpd(
    trayectoria: dict[str, Any],
    *,
    peso_nativa: float = 1.0,
    peso_con_control: float = 0.5,
    peso_predecir_control: float = 0.35,
    max_turnos_por_tarea: int = 24,
    esfuerzo: str = "high",
    peso_cierre: float = 1.0,
    patrones_sensibles_extra: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Convierte una trayectoria multi-turno en ejemplos de las 3 vistas HPD."""
    if es_tarea_retenida(trayectoria):
        return []
    # Primero se descarta lo que tenga secretos (sobre el texto original) y después se anonimiza el resto.
    if _contiene_secreto(json.dumps(trayectoria.get("messages") or [], ensure_ascii=False), patrones_sensibles_extra):
        return []
    trayectoria = _anonimizar_obj(trayectoria)
    messages = trayectoria.get("messages") or []
    tools = trayectoria.get("tools") or []
    if not messages:
        return []

    texto_completo = json.dumps(messages, ensure_ascii=False)
    if _contiene_secreto(texto_completo, patrones_sensibles_extra):
        return []

    tarea_id = _firma_tarea(trayectoria)
    familia = str(trayectoria.get("family") or trayectoria.get("perfil") or "harness_vivo")
    particion = trayectoria.get("particion")
    controles_por_idx: dict[int, str] = {}
    for c in trayectoria.get("controles") or []:
        if isinstance(c, dict) and "indice_mensaje" in c and c.get("documento"):
            controles_por_idx[int(c["indice_mensaje"])] = str(c["documento"])

    indices_asistente = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not indices_asistente:
        return []

    # Si hay más turnos que el tope, conserva el inicio, los pasos con documento_control y el cierre.
    if len(indices_asistente) > max_turnos_por_tarea:
        # Antes: inicio | cierre | controles y luego `sorted(...)[:tope]`, que cortaba por el final y botaba el
        # cierre cuando había documento_control en casi todos los pasos (HPD v2: 8 cierres en 1022 ejemplos).
        # Ahora inicio y cierre son obligatorios y el resto se reparte parejo a lo largo de la trayectoria.
        obligatorios = set(indices_asistente[:2]) | set(indices_asistente[-4:])
        resto = [i for i in indices_asistente if i not in obligatorios]
        cupo = max(0, max_turnos_por_tarea - len(obligatorios))
        if cupo and resto:
            paso_sel = len(resto) / cupo
            elegidos = {resto[min(len(resto) - 1, int(k * paso_sel))] for k in range(min(cupo, len(resto)))}
        else:
            elegidos = set()
        indices_asistente = sorted(obligatorios | elegidos)

    ejemplos: list[dict[str, Any]] = []
    for paso_num, idx in enumerate(indices_asistente):
        prefijo = messages[:idx]
        objetivo_msg = messages[idx]
        if not prefijo:
            continue
        tiene_contenido = bool(str(objetivo_msg.get("content") or "").strip())
        tiene_tool_calls = bool(objetivo_msg.get("tool_calls"))
        if not tiene_contenido and not tiene_tool_calls:
            continue

        doc = controles_por_idx.get(idx)
        if doc is None:
            doc = reconstruir_documento_control(prefijo, paso_num)

        base_meta = {
            "tarea": tarea_id,
            "family": familia,
            "paso": paso_num,
            "par_id": f"{tarea_id}:{paso_num}",
            "effort": str(trayectoria.get("effort") or esfuerzo),
            "tools": tools,
        }
        if particion in ("entrenamiento", "reserva"):
            base_meta["particion"] = particion

        # Cierre = último turno asistente, sin llamadas: se le puede dar más peso (v3; en v2 casi no había).
        es_cierre = idx == indices_asistente[-1] and not tiene_tool_calls
        base_meta["cierre"] = es_cierre
        # Vista 1: Nativa (sin documento de control -> acción verificada).
        ejemplos.append({
            **base_meta,
            "vista": "nativa",
            "peso_vista": float(peso_nativa) * (float(peso_cierre) if es_cierre else 1.0),
            "ignore_prefix": len(prefijo),
            "messages": copy.deepcopy(prefijo) + [copy.deepcopy(objetivo_msg)],
        })

        if doc and peso_con_control > 0:
            # Vista 2: Con documento de control -> acción verificada.
            prefijo_control = _inyectar_control_al_final(prefijo, doc)
            ejemplos.append({
                **base_meta,
                "vista": "con_control",
                "peso_vista": float(peso_con_control),
                "ignore_prefix": len(prefijo_control),
                "messages": prefijo_control + [copy.deepcopy(objetivo_msg)],
            })

        if doc and peso_predecir_control > 0:
            # Vista 3: Entrada nativa + pregunta de estado -> predice documento_control.
            prefijo_pred = copy.deepcopy(prefijo) + [{"role": "user", "content": PROMPT_PREDECIR_CONTROL}]
            ejemplos.append({
                **base_meta,
                "vista": "predecir_control",
                "peso_vista": float(peso_predecir_control),
                "ignore_prefix": len(prefijo_pred),
                "messages": prefijo_pred + [{"role": "assistant", "content": doc}],
            })

    return ejemplos


def particionar_por_tarea(
    ejemplos: list[dict[str, Any]],
    eval_ratio: float = 0.15,
    seed: int = 3407,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Divide en entrenamiento y evaluación agrupando por `tarea` (cero fuga entre las 3 vistas)."""
    por_tarea: dict[str, list[dict[str, Any]]] = {}
    for ej in ejemplos:
        por_tarea.setdefault(str(ej["tarea"]), []).append(ej)

    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    sin_particion: list[str] = []

    for tarea_id in sorted(por_tarea):
        grupo = por_tarea[tarea_id]
        particiones = {g.get("particion") for g in grupo if g.get("particion") in ("entrenamiento", "reserva")}
        if particiones == {"reserva"}:
            eval_.extend(grupo)
        elif particiones == {"entrenamiento"}:
            train.extend(grupo)
        else:
            sin_particion.append(tarea_id)

    if sin_particion:
        rng = random.Random(seed)
        rng.shuffle(sin_particion)
        n_eval = 0
        if eval_ratio > 0.0 and len(sin_particion) >= 2:
            n_eval = max(1, int(round(len(sin_particion) * eval_ratio)))
            if n_eval >= len(sin_particion):
                n_eval = len(sin_particion) - 1
        eval_ids = set(sin_particion[:n_eval])
        for tid in sin_particion:
            destino = eval_ if tid in eval_ids else train
            part = "reserva" if tid in eval_ids else "entrenamiento"
            for ej in por_tarea[tid]:
                copia = dict(ej)
                copia["particion"] = part
                destino.append(copia)

    # Si todo venía marcado como entrenamiento pero se pidió eval_ratio > 0, reserva tareas completas.
    if not eval_ and eval_ratio > 0.0 and len(por_tarea) >= 2:
        rng = random.Random(seed)
        tids = sorted(por_tarea)
        rng.shuffle(tids)
        n_eval = max(1, int(round(len(tids) * eval_ratio)))
        if n_eval >= len(tids):
            n_eval = len(tids) - 1
        eval_ids = set(tids[:n_eval])
        train, eval_ = [], []
        for tid in tids:
            destino = eval_ if tid in eval_ids else train
            part = "reserva" if tid in eval_ids else "entrenamiento"
            for ej in por_tarea[tid]:
                copia = dict(ej)
                copia["particion"] = part
                destino.append(copia)

    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(eval_)
    return train, eval_


def preparar_desde_archivos(
    entradas: list[Path],
    salida_jsonl: Path,
    *,
    solo_completas: bool = True,
    peso_nativa: float = 1.0,
    peso_con_control: float = 0.5,
    peso_predecir_control: float = 0.35,
    max_turnos_por_tarea: int = 24,
    eval_ratio: float = 0.15,
    seed: int = 3407,
    patrones_sensibles_extra: tuple[str, ...] = (),
    peso_cierre: float = 1.0,
    max_turnos_trayectoria: int = 0,
) -> dict[str, Any]:
    ejemplos: list[dict[str, Any]] = []
    trayectorias_leidas = 0
    trayectorias_descartadas = 0

    for ruta in entradas:
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            linea = linea.strip()
            if not linea:
                continue
            tray = json.loads(linea)
            trayectorias_leidas += 1
            estado = tray.get("estado")
            if solo_completas and estado is not None and estado != "completa":
                trayectorias_descartadas += 1
                continue
            n_asis = sum(1 for m in tray.get("messages") or [] if m.get("role") == "assistant")
            if max_turnos_trayectoria and n_asis > max_turnos_trayectoria:
                trayectorias_descartadas += 1  # llegó (casi) al tope de pasos: enseña a alargar
                continue
            generados = expandir_trayectoria_hpd(
                tray,
                peso_nativa=peso_nativa,
                peso_con_control=peso_con_control,
                peso_predecir_control=peso_predecir_control,
                max_turnos_por_tarea=max_turnos_por_tarea,
                patrones_sensibles_extra=patrones_sensibles_extra,
                peso_cierre=peso_cierre,
            )
            if not generados:
                trayectorias_descartadas += 1
            else:
                ejemplos.extend(generados)

    if not ejemplos:
        raise ValueError("No se generó ningún ejemplo HPD válido desde las entradas proporcionadas.")

    train, eval_ = particionar_por_tarea(ejemplos, eval_ratio=eval_ratio, seed=seed)
    train_tasks = {e["tarea"] for e in train}
    eval_tasks = {e["tarea"] for e in eval_}
    if not train_tasks.isdisjoint(eval_tasks):
        raise RuntimeError("Fuga detectada: una misma tarea apareció en entrenamiento y reserva.")

    combinados = train + eval_
    salida_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with salida_jsonl.open("w", encoding="utf-8") as f:
        for fila in combinados:
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")

    conteo_vistas: dict[str, int] = {}
    for fila in combinados:
        v = str(fila["vista"])
        conteo_vistas[v] = conteo_vistas.get(v, 0) + 1

    resumen = {
        "salida": str(salida_jsonl),
        "trayectorias_leidas": trayectorias_leidas,
        "trayectorias_descartadas": trayectorias_descartadas,
        "ejemplos_total": len(combinados),
        "ejemplos_entrenamiento": len(train),
        "ejemplos_reserva": len(eval_),
        "tareas_entrenamiento": len(train_tasks),
        "tareas_reserva": len(eval_tasks),
        "por_vista": conteo_vistas,
        "pesos": {
            "nativa": peso_nativa,
            "con_control": peso_con_control,
            "predecir_control": peso_predecir_control,
            "cierre": peso_cierre,
        },
        "ejemplos_cierre": sum(1 for f in combinados if f.get("cierre") and f["vista"] == "nativa"),
        "max_turnos_trayectoria": max_turnos_trayectoria,
    }
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepara dataset JSONL de 3 vistas HPD para LoRA de Caveling 2 Mini."
    )
    parser.add_argument("--entrada", type=Path, action="append", required=True, help="JSONL de trayectorias (repetible)")
    parser.add_argument("--salida", type=Path, required=True, help="JSONL de salida con las 3 vistas HPD")
    parser.add_argument("--resumen", type=Path, default=None, help="Archivo JSON opcional de resumen")
    parser.add_argument("--incluir-fallidas", action="store_true", help="Incluye trayectorias con estado != completa")
    parser.add_argument("--peso-nativa", type=float, default=1.0)
    parser.add_argument("--peso-con-control", type=float, default=0.5)
    parser.add_argument("--peso-predecir-control", type=float, default=0.35)
    parser.add_argument("--max-turnos-por-tarea", type=int, default=24)
    parser.add_argument("--peso-cierre", type=float, default=1.0, help="Multiplica el peso del turno de cierre")
    parser.add_argument("--max-turnos-trayectoria", type=int, default=0, help="Descarta trayectorias más largas (0 = sin filtro)")
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--excluir-patron", action="append", default=[], help="Patrón sensible adicional a filtrar")
    args = parser.parse_args()

    resumen = preparar_desde_archivos(
        args.entrada,
        args.salida,
        solo_completas=not args.incluir_fallidas,
        peso_nativa=args.peso_nativa,
        peso_con_control=args.peso_con_control,
        peso_predecir_control=args.peso_predecir_control,
        max_turnos_por_tarea=args.max_turnos_por_tarea,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        patrones_sensibles_extra=tuple(args.excluir_patron),
        peso_cierre=args.peso_cierre,
        max_turnos_trayectoria=args.max_turnos_trayectoria,
    )
    if args.resumen is not None:
        args.resumen.parent.mkdir(parents=True, exist_ok=True)
        args.resumen.write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
