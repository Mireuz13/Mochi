#!/usr/bin/env python3
"""Entrenamiento supervisado y fusión local de un adaptador PEFT LoRA."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def exigir(condicion, mensaje):
    if not condicion:
        raise ValueError(mensaje)


def huella(ruta):
    with ruta.open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def carpeta_base(ruta):
    base = Path(ruta).resolve(strict=True)
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    exigir(not config.get("quantization_config"),
           "usa el modelo base HF en precisión normal para fusionar o entrenar este LoRA")
    exigir(any(base.glob("*.safetensors")), "la base local debe tener pesos safetensors")
    return base


def huella_base(base):
    archivos = [base / "config.json", *sorted(base.glob("*.safetensors"))]
    archivo_tokenizador = base / "tokenizer.json"
    if archivo_tokenizador.is_file():
        archivos.append(archivo_tokenizador)
    manifiesto = [(archivo.name, huella(archivo)) for archivo in archivos]
    return hashlib.sha256(json.dumps(manifiesto).encode()).hexdigest()


def huella_modelo(base):
    configuracion = ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
                     "tokenizer.model", "spiece.model", "tokenizer_config.json", "special_tokens_map.json",
                     "added_tokens.json", "vocab.txt", "vocab.json", "merges.txt", "chat_template.jinja")
    fuentes = [*(base / n for n in configuracion), *base.glob("*.safetensors"),
               *base.glob("chat_templates/*.jinja")]
    archivos = [(p.relative_to(base).as_posix(), huella(p)) for p in sorted(fuentes) if p.is_file()]
    return hashlib.sha256(json.dumps(archivos).encode()).hexdigest()


def cargar(base, dispositivo):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    exigir(dispositivo == "cpu" or torch.cuda.is_available(), "CUDA no está disponible")
    dtype = torch.float32
    if dispositivo == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    modelo = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=dtype,
    ).to(dispositivo)
    return torch, modelo, tokenizer


def publicar(salida, guardar, informar=True):
    """Construye en un hermano privado y renombra sin reemplazar un artefacto previo."""
    salida = Path(salida).absolute()
    exigir(not salida.exists() and not salida.is_symlink(), "la salida ya existe")
    salida.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lora-", dir=salida.parent) as temp:
        artefacto = Path(temp) / "artefacto"
        artefacto.mkdir(mode=0o700)
        guardar(artefacto)
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(artefacto), -100, os.fsencode(salida), 1) != 0:
            codigo = ctypes.get_errno()
            raise OSError(codigo, os.strerror(codigo), str(salida))
    if informar:
        print(json.dumps({"artefacto": str(salida)}, ensure_ascii=False), flush=True)


def leer_particiones(ruta, preservar_entrada=False):
    ejemplos = {}
    objetivos = {}
    sin_objetivo = False
    with Path(ruta).open(encoding="utf-8") as archivo:
        for linea in archivo:
            if not linea.strip():
                continue
            item = json.loads(linea)
            particion = item["particion"]
            exigir(particion in ("entrenamiento", "reserva"), "partición desconocida")
            entrada = item["entrada"] if preservar_entrada else item["entrada"].strip()
            respuesta = item["respuesta"].strip()
            exigir(bool(entrada.strip() and respuesta), "hay un ejemplo vacío")
            if "objetivo" in item:
                objetivo = item["objetivo"]
                exigir(isinstance(objetivo, str) and bool(objetivo.strip()), "objetivo original inválido")
                exigir(objetivo in entrada, "el objetivo original debe estar dentro del prompt")
                firma = " ".join(objetivo.lower().split())
                previo = objetivos.setdefault(firma, (particion, respuesta))
                exigir(previo == (particion, respuesta),
                       "las variantes de un objetivo deben compartir partición y corrección")
                exigir(item.get("variante") in ("worker", "directa"), "variante desconocida")
                exigir(item["variante"] != "directa" or particion == "entrenamiento",
                       "la variante directa se reserva para entrenamiento en esta exportación")
            else:
                sin_objetivo = True
            clave = " ".join(entrada.lower().split())
            previo = ejemplos.get(clave)
            exigir(previo is None or previo == (particion, entrada, respuesta),
                   "un objetivo tiene correcciones contradictorias o dos particiones")
            ejemplos[clave] = (particion, entrada, respuesta)
    exigir(not (objetivos and sin_objetivo), "todos los ejemplos de un corpus mixto deben declarar su objetivo")
    return list(ejemplos.values()), set(objetivos)


def particiones(ruta, preservar_entrada=False):
    return leer_particiones(ruta, preservar_entrada)[0]


def conjunto(ruta, formato):
    entrenamiento = [(e, r) for p, e, r in particiones(ruta, formato == "worker") if p == "entrenamiento"]
    exigir(bool(entrenamiento), "el archivo no contiene ejemplos de entrenamiento")
    return entrenamiento


def tokens_usuario(tokenizer, entrada, formato):
    prefijo = entrada if formato == "worker" else (
        'Devuelve un objeto JSON con accion=finalizar y una respuesta correcta.\n\n'
        + entrada + '\n\nRespuesta JSON:\n'
    )
    if formato in ("chat", "worker"):
        exigir(bool(tokenizer.chat_template), "el modelo base necesita una plantilla de chat local")
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prefijo}], tokenize=True,
            add_generation_prompt=True, return_dict=True,
        )["input_ids"]
    return tokenizer.encode(prefijo, add_special_tokens=False)


def tokens(tokenizer, entrada, respuesta, max_tokens, formato="plano"):
    esperado = json.dumps({"accion": "finalizar", "respuesta": respuesta}, ensure_ascii=False)
    a = tokens_usuario(tokenizer, entrada, formato)
    b = tokenizer.encode(esperado, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        b.append(tokenizer.eos_token_id)
    exigir(bool(a and b) and len(a) + len(b) <= max_tokens,
           "el ejemplo supera la ventana configurada o el tokenizador devolvió un tramo vacío")
    return a + b, [-100] * len(a) + b


def entrenar(args):
    from peft import LoraConfig, TaskType, get_peft_model

    base = carpeta_base(args.base)
    fuente = Path(args.datos).resolve(strict=True)
    base_sha = getattr(args, "base_sha", None) or huella_base(base)
    ejemplos = conjunto(fuente, args.formato)
    torch, modelo, tokenizer = cargar(base, args.dispositivo)
    torch.manual_seed(args.semilla)
    if args.dispositivo == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    modelo.config.use_cache = False
    max_modelo = getattr(modelo.config, "max_position_embeddings", args.max_tokens)
    max_tokens = min(args.max_tokens, max_modelo or args.max_tokens)
    dataset = [tokens(tokenizer, e, r, max_tokens, args.formato) for e, r in ejemplos]
    configuracion = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.rango, lora_alpha=2 * args.rango,
        lora_dropout=0.05, bias="none", target_modules=args.modulos,
    )
    modelo = get_peft_model(modelo, configuracion)
    optim = torch.optim.AdamW((p for p in modelo.parameters() if p.requires_grad), lr=args.tasa)
    modelo.train()
    perdida_final = None
    for epoca in range(args.epocas):
        sumatoria = 0.0
        for indice in torch.randperm(len(dataset)).tolist():
            ids, labels = dataset[indice]
            entrada = torch.tensor([ids], device=args.dispositivo)
            objetivo = torch.tensor([labels], device=args.dispositivo)
            optim.zero_grad(set_to_none=True)
            perdida = modelo(input_ids=entrada, labels=objetivo).loss
            exigir(bool(torch.isfinite(perdida)), "pérdida no finita")
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optim.step()
            sumatoria += perdida.item()
        perdida_final = sumatoria / len(dataset)
        print(json.dumps({"epoca": epoca + 1, "perdida": perdida_final}), flush=True)

    def guardar(ruta):
        modelo.save_pretrained(ruta, safe_serialization=True)
        (ruta / "entrenamiento.json").write_text(json.dumps({
            "base": str(base),
            "huella_base": base_sha,
            "datos_sha256": huella(fuente),
            "ejemplos_entrenamiento": len(dataset),
            "epocas": args.epocas,
            "pasos": args.epocas * len(dataset),
            "perdida_final": perdida_final,
            "semilla": args.semilla,
            "formato": args.formato,
            "adapter_sha256": huella(ruta / "adapter_model.safetensors"),
            "adapter_config_sha256": huella(ruta / "adapter_config.json"),
        }, indent=2), encoding="utf-8")

    publicar(args.salida, guardar)


def fusionar(args):
    from peft import PeftModel

    base = carpeta_base(args.base)
    adaptador = Path(args.adaptador).resolve(strict=True)
    pesos = adaptador / "adapter_model.safetensors"
    config = json.loads((adaptador / "adapter_config.json").read_text(encoding="utf-8"))
    exigir(pesos.is_file() and config.get("peft_type") == "LORA", "adaptador LoRA safetensors incompatible")
    base_sha = getattr(args, "base_sha", None) or huella_base(base)
    manifest = adaptador / "entrenamiento.json"
    if manifest.is_file():
        datos = json.loads(manifest.read_text(encoding="utf-8"))
        exigir(datos["huella_base"] == base_sha, "los pesos o la configuración base difieren del LoRA entrenado")
    _, modelo, tokenizer = cargar(base, args.dispositivo)
    modelo = PeftModel.from_pretrained(modelo, adaptador, local_files_only=True)
    fusionado = modelo.merge_and_unload(safe_merge=True)
    fusionado.config.use_cache = True

    def guardar(ruta):
        fusionado.save_pretrained(ruta, safe_serialization=True)
        tokenizer.save_pretrained(ruta)
        (ruta / "fusion.json").write_text(json.dumps({
            "base": str(base),
            "base_sha256": base_sha,
            "adapter_sha256": huella(pesos),
            "candidata_sha256": huella_modelo(ruta),
            "metodo": "peft.merge_and_unload(safe_merge=True)",
        }, indent=2), encoding="utf-8")

    publicar(args.salida, guardar)



def ciclo(args):
    if args.evaluar_reserva:
        from lora_ciclo import iniciar
        return iniciar(args)
    exigir(args.casos is None, "--casos requiere --evaluar-reserva")
    base = carpeta_base(args.base)
    fuente = Path(args.datos).resolve(strict=True)
    base_sha = huella_base(base)
    identidad = {
        "version": 1,
        "dataset": huella(fuente),
        "base": base_sha,
        "epocas": args.epocas,
        "modulos": args.modulos,
        "semilla": args.semilla,
        "rango": args.rango,
        "tasa": args.tasa,
        "max_tokens": args.max_tokens,
        "dispositivo": args.dispositivo,
    }
    if args.formato != "plano":
        identidad["formato"] = args.formato
    identificador = hashlib.sha256(json.dumps(identidad, sort_keys=True).encode()).hexdigest()
    carpeta = Path(args.salida).absolute() / identificador
    carpeta.mkdir(parents=True, exist_ok=True, mode=0o700)
    adaptador, candidato = carpeta / "adaptador", carpeta / "candidato"
    with (carpeta / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existente = (candidato / "fusion.json").is_file()
        if not (adaptador / "entrenamiento.json").is_file():
            entrenar(argparse.Namespace(**(vars(args) | {"salida": adaptador, "base_sha": base_sha})))
        if not existente:
            fusionar(argparse.Namespace(**(vars(args) | {
                "adaptador": adaptador, "salida": candidato, "base_sha": base_sha,
            })))
        info = json.loads((candidato / "fusion.json").read_text(encoding="utf-8"))
        exigir(info["base_sha256"] == base_sha and info["adapter_sha256"] == huella(adaptador / "adapter_model.safetensors"),
               "el candidato existente difiere del ciclo")
    print(json.dumps({"ciclo": identificador, "candidata": str(candidato), "reutilizada": existente}))


def opciones_entrenamiento(cli):
    cli.add_argument("--datos", required=True)
    cli.add_argument("--epocas", type=int, default=2)
    cli.add_argument("--rango", type=int, default=8)
    cli.add_argument("--max-tokens", type=int, default=2048)
    cli.add_argument("--tasa", type=float, default=0.0002)
    cli.add_argument("--semilla", type=int, default=42)
    cli.add_argument("--modulos", nargs="+")
    cli.add_argument("--formato", choices=("plano", "chat", "worker"), default="plano")

def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    opciones = cli.add_subparsers(dest="accion", required=True)
    training = opciones.add_parser("entrenar")
    opciones_entrenamiento(training)
    training.set_defaults(func=entrenar)
    merger = opciones.add_parser("fusionar")
    merger.add_argument("--adaptador", required=True)
    merger.set_defaults(func=fusionar)
    pipeline = opciones.add_parser("ciclo")
    opciones_entrenamiento(pipeline)
    pipeline.add_argument("--evaluar-reserva", action="store_true")
    pipeline.add_argument("--casos", help="JSONL opcional de regresiones independientes")
    pipeline.add_argument("--min-reserva", type=int, default=3)
    pipeline.add_argument("--max-generacion", type=int, default=96)
    pipeline.set_defaults(func=ciclo)
    reanudar = opciones.add_parser("reanudar-ciclo")
    reanudar.add_argument("--ciclo", required=True)
    reanudar.set_defaults(func=reanudar_ciclo)
    reevaluar = opciones.add_parser("reevaluar-ciclo")
    reevaluar.add_argument("--ciclo", required=True)
    reevaluar.add_argument("--casos", required=True)
    reevaluar.set_defaults(func=reevaluar_ciclo)
    for comando in (training, merger, pipeline):
        comando.add_argument("--base", required=True)
        comando.add_argument("--salida", required=True)
        comando.add_argument("--dispositivo", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    if args.accion in ("entrenar", "ciclo"):
        exigir(args.epocas > 0 and args.rango > 0 and args.tasa > 0 and args.max_tokens > 0,
               "los parámetros de entrenamiento deben ser positivos")
    args.func(args)


def reanudar_ciclo(args):
    from lora_ciclo import reanudar
    reanudar(Path(args.ciclo))


def reevaluar_ciclo(args):
    from lora_ciclo import reevaluar
    reevaluar(Path(args.ciclo), Path(args.casos))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"LoRA: {error}", file=sys.stderr)
        sys.exit(1)
