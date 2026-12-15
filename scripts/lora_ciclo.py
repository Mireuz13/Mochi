"""Ciclo LoRA local con datos fijados, pasos reanudables y una puerta de evaluación."""
import argparse
from dataclasses import dataclass
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile

from lora import (carpeta_base, cargar, entrenar, exigir, fusionar, huella,
                  huella_base, huella_modelo, leer_particiones, publicar, tokens_usuario)


CONFIGURACION = ("epocas", "rango", "max_tokens", "tasa", "semilla", "modulos", "formato",
                 "dispositivo", "min_reserva", "max_generacion")


def sha(datos):
    return hashlib.sha256(datos).hexdigest()


def leer(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def json_atomico(ruta, datos):
    fd, temporal = tempfile.mkstemp(prefix=".registro-", dir=ruta.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporal, ruta)
        directorio = os.open(ruta.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directorio)
        finally:
            os.close(directorio)
    finally:
        Path(temporal).unlink(missing_ok=True)


def normalizar(texto):
    return " ".join(texto.lower().split())


@dataclass(frozen=True)
class Caso:
    entrada: str
    grupo: str
    exacta: str | None
    contiene: tuple
    objetivo: str | None = None

    @property
    def id(self):
        return sha(normalizar(self.entrada).encode())

    def acepta(self, respuesta):
        texto = respuesta.strip()
        if texto.startswith("```json") and texto.endswith("```"):
            texto = texto[7:-3]
        elif texto.startswith("```") and texto.endswith("```"):
            texto = texto[3:-3]
        try:
            decision = json.loads(texto)
        except json.JSONDecodeError:
            return False
        if not isinstance(decision, dict) or decision.keys() != {"accion", "respuesta"}:
            return False
        valor = decision["respuesta"]
        return (decision["accion"] == "finalizar" and isinstance(valor, str) and bool(valor.strip())
                and (self.exacta is None or valor.strip() == self.exacta.strip())
                and all(c in valor for c in self.contiene))


def conjuntos(entradas, minimo, formato):
    datos, objetivos = leer_particiones(entradas / "datos.jsonl", formato == "worker")
    entrenamiento = [(e, r) for p, e, r in datos if p == "entrenamiento"]
    reserva = [Caso(e, "reserva", r, ()) for p, e, r in datos if p == "reserva"]
    exigir(bool(entrenamiento) and len(reserva) >= minimo,
           f"se necesitan datos de entrenamiento y {minimo} casos de reserva separados")
    vistos = {normalizar(e) for _, e, _ in datos}
    return entrenamiento, reserva + controles(
        entradas / "control.jsonl", vistos, formato, objetivos if objetivos else None)


def controles(ruta, vistos, formato, objetivos=None):
    regresiones = []
    with ruta.open(encoding="utf-8") as f:
        for linea in f:
            if not linea.strip():
                continue
            item = json.loads(linea)
            exigir(isinstance(item, dict) and item.keys() <= {"entrada", "exacta", "contiene", "objetivo"},
                   "campos de caso de control inválidos")
            e, exacta, contiene = item.get("entrada"), item.get("exacta"), item.get("contiene", [])
            limite_entrada = 393_216 if formato == "worker" else 4096
            exigir(isinstance(e, str) and 0 < len(e.strip().encode()) <= limite_entrada, "entrada de control inválida")
            exigir(exacta is None or (isinstance(exacta, str) and bool(exacta.strip())), "criterio exacto inválido")
            exigir(isinstance(contiene, list) and all(isinstance(c, str) and c for c in contiene),
                   "criterio contiene inválido")
            exigir(exacta is not None or contiene, "cada caso de control necesita un criterio verificable")
            clave = normalizar(e)
            exigir(clave not in vistos, "el control duplica un caso de entrenamiento, reserva o control")
            vistos.add(clave)
            objetivo = item.get("objetivo")
            if objetivos is not None or objetivo is not None:
                exigir(isinstance(objetivo, str) and bool(objetivo.strip()) and objetivo in e,
                       "el control debe declarar su objetivo original dentro del prompt")
                exigir(objetivos is None or normalizar(objetivo) not in objetivos,
                       "una variante del objetivo de control ya figura en entrenamiento, reserva o control")
                if objetivos is not None:
                    objetivos.add(normalizar(objetivo))
            regresiones.append(Caso(e if formato == "worker" else e.strip(), "control", exacta, tuple(contiene), objetivo))
    return regresiones


def iniciar(args):
    exigir(args.min_reserva > 0 and 0 < args.max_generacion <= 2048,
           "reserva mínima o límite de generación inválidos")
    base = carpeta_base(args.base)
    datos = Path(args.datos).read_bytes()
    control = Path(args.casos).read_bytes() if args.casos else b""
    identidad = {"version": 1, "base_sha256": huella_modelo(base), "datos_sha256": sha(datos),
                 "control_sha256": sha(control), "configuracion": {k: getattr(args, k) for k in CONFIGURACION}}
    if args.formato == "worker":
        identidad["prompt_worker"] = "exacto-v1"
    nombre = sha(json.dumps(identidad, sort_keys=True).encode())
    ciclo = Path(args.salida).absolute() / nombre
    ciclo.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (ciclo / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        entradas = ciclo / "entradas"
        if not entradas.exists():
            def guardar(ruta):
                (ruta / "datos.jsonl").write_bytes(datos)
                (ruta / "control.jsonl").write_bytes(control)
                train, _ = conjuntos(ruta, args.min_reserva, args.formato)
                with (ruta / "entrenamiento.jsonl").open("w", encoding="utf-8") as f:
                    for entrada, respuesta in train:
                        print(json.dumps({"particion": "entrenamiento", "entrada": entrada,
                                          "respuesta": respuesta}, ensure_ascii=False), file=f)
                json_atomico(ruta / "plan.json", {"identidad": identidad, "base": str(base),
                    "entrenamiento_sha256": huella(ruta / "entrenamiento.jsonl")})
            publicar(entradas, guardar, informar=False)
        ejecutar(ciclo)


def reanudar(ciclo):
    ciclo = ciclo.resolve(strict=True)
    exigir((ciclo / "entradas/plan.json").is_file(), "el ciclo no tiene un plan publicado")
    with (ciclo / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        ejecutar(ciclo)


def ejecutar(ciclo, informar=True):
    entradas = ciclo / "entradas"
    plan = leer(entradas / "plan.json")
    identidad = plan["identidad"]
    exigir(identidad["version"] == 1 and ciclo.name == sha(json.dumps(identidad, sort_keys=True).encode()),
           "identidad de ciclo inválida")
    base = carpeta_base(plan["base"])
    a = argparse.Namespace(**identidad["configuracion"])
    exigir(a.formato != "worker" or identidad.get("prompt_worker") == "exacto-v1",
           "el formato del prompt del worker cambió; inicia un ciclo nuevo")
    a.base = base
    a.base_sha = huella_base(base)
    a.datos = entradas / "entrenamiento.jsonl"
    exigir(huella_modelo(base) == identidad["base_sha256"] and huella(a.datos) == plan["entrenamiento_sha256"]
           and huella(entradas / "datos.jsonl") == identidad["datos_sha256"]
           and huella(entradas / "control.jsonl") == identidad["control_sha256"],
           "la base o los datos fijados cambiaron desde que se creó el ciclo")
    _, casos = conjuntos(entradas, a.min_reserva, a.formato)
    adaptador = ciclo / "adaptador"
    fusion = ciclo / "candidata"
    dictamen = ciclo / "dictamen.json"
    reutilizada = {"adaptador": adaptador.exists(), "candidata": fusion.exists(), "dictamen": dictamen.exists()}
    if not reutilizada["adaptador"]:
        entrenar(argparse.Namespace(**(vars(a) | {"salida": adaptador})))
    pesos, config = adaptador / "adapter_model.safetensors", adaptador / "adapter_config.json"
    entrenamiento = leer(adaptador / "entrenamiento.json")
    exigir(entrenamiento["huella_base"] == a.base_sha
           and entrenamiento["datos_sha256"] == plan["entrenamiento_sha256"]
           and entrenamiento["adapter_sha256"] == huella(pesos)
           and entrenamiento["adapter_config_sha256"] == huella(config), "adaptador del ciclo alterado")
    if not reutilizada["candidata"]:
        fusionar(argparse.Namespace(**(vars(a) | {"adaptador": adaptador, "salida": fusion})))
    info = leer(fusion / "fusion.json")
    exigir(info["base_sha256"] == a.base_sha and info["adapter_sha256"] == entrenamiento["adapter_sha256"]
           and info["candidata_sha256"] == huella_modelo(fusion), "candidata del ciclo alterada")
    modelos = {"base": (base, identidad["base_sha256"]), "candidata": (fusion, info["candidata_sha256"])}
    if not reutilizada["dictamen"]:
        medidas = {rol: medir(modelo, huella_pesos, casos, a, ciclo / "mediciones" / rol)
                  for rol, (modelo, huella_pesos) in modelos.items()}
        exigir(all(huella_modelo(m) == h for m, h in modelos.values()), "los pesos cambiaron durante la evaluación")
        json_atomico(dictamen, comparar(ciclo.name, modelos, casos, medidas))
    resultado = leer(dictamen)
    exigir(resultado["ciclo"] == ciclo.name
           and all(resultado["modelos"][rol] == h for rol, (_, h) in modelos.items()),
           "dictamen incompatible con los pesos del ciclo")
    if informar:
        print(json.dumps({"ciclo": str(ciclo), "candidata": str(fusion), "dictamen": str(dictamen),
                          "aprobada": resultado["aprobada"], "reutilizada": reutilizada}, ensure_ascii=False), flush=True)
    return a, modelos, casos


def reevaluar(ciclo, adicionales):
    ciclo = ciclo.resolve(strict=True)
    datos = adicionales.read_bytes()
    prueba = ciclo / "evaluaciones" / sha(datos)
    with (ciclo / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        exigir(all((ciclo / ruta).is_file() for ruta in (
            "dictamen.json", "adaptador/entrenamiento.json", "candidata/fusion.json",
        )), "el ciclo necesita el dictamen y los artefactos publicados")
        a, modelos, casos = ejecutar(ciclo, informar=False)
        datos_originales, familias = leer_particiones(ciclo / "entradas/datos.jsonl", a.formato == "worker")
        vistos = {normalizar(e) for _, e, _ in datos_originales}
        vistos.update(normalizar(c.entrada) for c in casos)
        objetivos = familias if familias else None
        if objetivos is not None:
            objetivos.update(normalizar(c.objetivo) for c in casos if c.objetivo)
        if not prueba.exists():
            def fijar(ruta):
                control = ruta / "control.jsonl"
                control.write_bytes(datos)
                copia = objetivos.copy() if objetivos is not None else None
                exigir(bool(controles(control, vistos.copy(), a.formato, copia)), "faltan casos de control adicionales")
            publicar(prueba, fijar, informar=False)
        control = prueba / "control.jsonl"
        exigir(huella(control) == prueba.name, "los nuevos casos fijados cambiaron")
        nuevos = controles(control, vistos, a.formato, objetivos)
        dictamen = prueba / "dictamen.json"
        if not dictamen.exists():
            medidas = {}
            for rol, (modelo, firma) in modelos.items():
                anteriores = medir(modelo, firma, casos, a, ciclo / "mediciones" / rol)
                actuales = medir(modelo, firma, nuevos, a, prueba / "mediciones" / rol)
                medidas[rol] = anteriores | actuales
            exigir(all(huella_modelo(m) == h for m, h in modelos.values()), "los pesos cambiaron durante la evaluación")
            resultado = comparar(ciclo.name, modelos, casos + nuevos, medidas)
            resultado["control_adicional_sha256"] = prueba.name
            resultado["control_adicional"] = {"casos": len(nuevos),
                **{rol: sum(medidas[rol][c.id] for c in nuevos) for rol in modelos}}
            json_atomico(dictamen, resultado)
        resultado = leer(dictamen)
        exigir(resultado["ciclo"] == ciclo.name and resultado["control_adicional_sha256"] == prueba.name
               and all(resultado["modelos"][rol] == h for rol, (_, h) in modelos.items()),
               "el nuevo dictamen no corresponde a los casos o pesos fijados")
        print(json.dumps({"dictamen": str(dictamen), "aprobada": resultado["aprobada"],
                          "control_adicional": resultado["control_adicional"]}, ensure_ascii=False), flush=True)


def medir(ruta, identidad, casos, args, directorio):
    directorio.mkdir(parents=True, exist_ok=True)
    resultados = {}
    pendientes = []
    for caso in casos:
        archivo = directorio / f"{caso.id}.json"
        if archivo.exists():
            medida = leer(archivo)
            exigir(medida["modelo"] == identidad and medida["caso"] == caso.id and isinstance(medida["acierto"], bool),
                   "medición guardada incompatible con el ciclo")
            resultados[caso.id] = medida["acierto"]
        else:
            pendientes.append(caso)
    if pendientes:
        torch, modelo, tokenizer = cargar(ruta, args.dispositivo)
        if args.dispositivo == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        modelo.eval()
        contexto = getattr(modelo.config, "max_position_embeddings", args.max_tokens) or args.max_tokens
        with torch.inference_mode():
            for caso in pendientes:
                prompt = tokens_usuario(tokenizer, caso.entrada, args.formato)
                exigir(bool(prompt) and len(prompt) + args.max_generacion <= contexto,
                       "caso de evaluación mayor que la ventana del modelo")
                ids = torch.tensor([prompt], device=args.dispositivo)
                # Ambos modelos reciben el mismo prompt y un decodificador voraz.
                salida = modelo.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    do_sample=False, max_new_tokens=args.max_generacion,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
                texto = tokenizer.decode(salida[0, len(prompt):].tolist(), skip_special_tokens=True)
                acierto = caso.acepta(texto)
                json_atomico(directorio / f"{caso.id}.json", {"modelo": identidad, "caso": caso.id,
                             "acierto": acierto, "respuesta_sha256": sha(texto.encode())})
                resultados[caso.id] = acierto
        del modelo
        gc.collect()
        if args.dispositivo == "cuda":
            torch.cuda.empty_cache()
    return resultados


def comparar(id_ciclo, modelos, casos, medidas):
    detalle = [{"caso": c.id, "grupo": c.grupo,
                **{rol: resultados[c.id] for rol, resultados in medidas.items()}}
               for c in casos]
    totales = {}
    for grupo in ("reserva", "control"):
        elementos = [r for r in detalle if r["grupo"] == grupo]
        totales[grupo] = {"casos": len(elementos), "base": sum(r["base"] for r in elementos),
                          "candidata": sum(r["candidata"] for r in elementos)}
    regresiones = sum(r["base"] and not r["candidata"] for r in detalle)
    r = totales["reserva"]
    return {"ciclo": id_ciclo, "modelos": {rol: h for rol, (_, h) in modelos.items()},
            "aprobada": regresiones == 0 and r["candidata"] > r["base"], "regresiones": regresiones,
            **totales, "detalle": detalle}
