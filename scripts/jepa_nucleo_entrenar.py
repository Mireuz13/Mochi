#!/usr/bin/env python3
"""Entrenador offline en CPU para `nucleo_jepa` (LeJEPA / SIGReg + cabeza clasificadora Laplace).

Lee las 18 señales numéricas de trayectoria que exporta el propio harness (`harness-vivo jepa-exportar`:
cero texto crudo y exclusión estricta de `TinyQuery` y las tareas reservadas), entrena:
  1. Encoder temporal E_theta: [B, 6, 18] -> z_t in R^32
  2. Predictor de mundo P_phi: z_t -> z_hat_{t+Delta} in R^32
  3. Regularización anti-colapso SIGReg (Cramér-Wold + Epps-Pulley -> N(0, I))
  4. Cabeza clasificadora lineal de 4 regímenes + precisión diagonal de Laplace

Exporta en `<salida>` lo que lee `NucleoJepa::leer` (`src/oop/jepa.rs`):
  - `pesos_mundo.json` (la red) y `cabeza_laplace.json` (la cabeza, sellada con el SHA-256 de su red)
  - `resumen_jepa.json` (pérdidas, colapso y acierto en familias reservadas)

El binario trae los pesos de `assets/jepa-base`; para probar otros sin compilar: `HARNESS_VIVO_JEPA_ONNX=<salida>`.
Las señales salen del harness compilado (`HARNESS_VIVO_BIN` o el de producción).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

VENTANA_JEPA = 6
DIM_OBSERVACION = 18
DIM_LATENTE = 32
NUM_REGIMENES = 4

NOMBRES_OBSERVACION = [
    "errores_abiertos",
    "intentos_mismo_error",
    "pruebas_fallan",
    "cambios_sin_comprobar",
    "repeticiones_6",
    "cortes_6",
    "rechazos_cierre",
    "fraccion_pasos",
    "ultima_fallo",
    "nunca_comprobo",
    "pasos_sin_editar",
    "kv_hit_ratio",
    "tok_salida_norm",
    "tok_entrada_norm",
    "delta_retiros",
    "es_lectura",
    "es_edicion",
    "es_compilacion",
]

REGIMENES = [
    "avance_sano",
    "paralisis_lectura",
    "bucle_cortes",
    "atascado_compilacion",
]


TAREAS_RESERVADAS = (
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
)


def es_traza_excluida(ruta: Path, objetivo: str = "") -> bool:
    """Excluye estrictamente `TinyQuery` y las 14 tareas `RESERVADA=True` (anti-contaminación)."""
    low = f"{ruta.name} {objetivo}".lower()
    return any(tok in low for tok in TAREAS_RESERVADAS)


BINARIO = Path(os.environ.get("HARNESS_VIVO_BIN") or Path(__file__).resolve().parent.parent / "target/release/harness-vivo")


def exportar_senales(rutas: list[Path], *, permitir_excluidas: bool = False) -> list[dict[str, Any]]:
    """Señales por tarea, calculadas por el propio harness (`harness-vivo jepa-exportar`).

    Este archivo tuvo su propia copia de las reglas hasta 2026-12-12 y se había separado de la de producción
    ("cambios sin comprobar" difería en 19,7 % de los pasos). No volver a escribirlas aquí.
    """
    if not rutas:
        return []
    excluir = [] if permitir_excluidas else [x for t in TAREAS_RESERVADAS for x in ("--excluir", t)]
    with tempfile.TemporaryDirectory(prefix="jepa-senales-") as td:
        lista, salida = Path(td) / "lista.txt", Path(td) / "senales.jsonl"
        lista.write_text("\n".join(str(r) for r in rutas), encoding="utf-8")
        subprocess.run(
            [str(BINARIO), "jepa-exportar", "--lista", str(lista), "--salida", str(salida), *excluir],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        # La misma tarea puede estar en varias copias de la base: se queda la más larga.
        tareas: dict[str, dict[str, Any]] = {}
        for linea in salida.read_text(encoding="utf-8").splitlines():
            t = json.loads(linea)
            if t["tarea"] not in tareas or len(t["rasgos"]) > len(tareas[t["tarea"]]["rasgos"]):
                tareas[t["tarea"]] = t
    return sorted(tareas.values(), key=lambda t: t["inicio"])


def _secuencia(t: dict[str, Any]) -> list[dict[str, Any]]:
    avisos = t.get("avisos") or []
    return [
        {"rasgos": r["rasgos"], **b, "aviso": k in avisos}
        for k, (r, b) in enumerate(zip(t["rasgos"], t["banderas"]))
    ]


def extraer_secuencias_traza(db_path: Path, *, permitir_excluidas: bool = False) -> list[tuple[str, list[dict[str, Any]]]]:
    """Todas las tareas de un SQLite de `harness-vivo`."""
    tareas = exportar_senales([db_path], permitir_excluidas=permitir_excluidas)
    return [(f"{t['archivo']}:{t['tarea'][:12]}", _secuencia(t)) for t in tareas]


def extraer_secuencia_traza(db_path: Path) -> list[dict[str, Any]]:
    """Compatibilidad: extrae la secuencia de la primera tarea no excluida de un SQLite."""
    pares = extraer_secuencias_traza(db_path)
    return pares[0][1] if pares else []


def etiquetar_regimen_futuro(seq: list[dict[str, Any]], idx: int, horizonte: int = 6) -> int:
    """Etiqueta el régimen observado en la ventana futura `(idx+1 .. idx+horizonte]`."""
    futuro = seq[idx + 1 : idx + 1 + horizonte]
    if not futuro:
        return 0
    cortes = sum(1 for p in futuro if p["es_corte"])
    if cortes >= 2:
        return 2  # bucle_cortes
    ediciones = sum(1 for p in futuro if p["es_edicion"])
    lecturas = sum(1 for p in futuro if p["es_lectura"])
    if ediciones == 0 and lecturas >= max(4, len(futuro) - 1):
        return 1  # paralisis_lectura
    errores_persistentes = sum(1 for p in futuro if p["errores_abiertos"] > 0 or (p["es_comp"] and p["es_fallo"]))
    if errores_persistentes >= 3:
        return 3  # atascado_compilacion
    return 0  # avance_sano


def construir_muestras(
    secuencias: list[tuple[str, list[dict[str, Any]]]],
    *,
    ventana: int = VENTANA_JEPA,
    delta: int = 3,
    horizonte_etiqueta: int = 6,
) -> list[dict[str, Any]]:
    """Genera pares `(ventana_t, ventana_{t+delta}, etiqueta_futura, grupo_traza)`."""
    muestras: list[dict[str, Any]] = []
    for grupo, seq in secuencias:
        if len(seq) < ventana + delta + 1:
            continue
        for t in range(ventana - 1, len(seq) - delta):
            # JEPA intervino y pudo cambiar ese futuro: aprender de él enseñaría que lo evitado era sano.
            if any(p.get("aviso") for p in seq[t + 1 : t + 1 + horizonte_etiqueta]):
                continue
            x_t = [seq[k]["rasgos"] for k in range(t - ventana + 1, t + 1)]
            x_f = [seq[k]["rasgos"] for k in range(t + delta - ventana + 1, t + delta + 1)]
            etiqueta = etiquetar_regimen_futuro(seq, t, horizonte=horizonte_etiqueta)
            muestras.append({"grupo": grupo, "x_t": x_t, "x_f": x_f, "y": etiqueta})
    return muestras


def sigreg_loss(z: Any, *, n_slices: int = 128, n_t: int = 17, t_max: float = 3.0) -> Any:
    """Sketched Isotropic Gaussian Regularization (LeJEPA, Balestriero & LeCun).

    Usa proyecciones aleatorias 1D (Cramér-Wold) y el estadístico de Epps-Pulley sobre la función
    característica empírica frente a N(0, 1): phi_target(t) = exp(-0.5 * t^2).
    """
    import torch

    if z.ndim != 2 or z.shape[0] < 2:
        return z.new_zeros(())
    n, d = z.shape
    u = torch.randn(d, n_slices, device=z.device, dtype=z.dtype)
    u = u / (u.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ u  # [N, S]

    t = torch.linspace(-t_max, t_max, n_t, device=z.device, dtype=z.dtype)
    # [N, S, T]
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    phi_re = torch.cos(ang).mean(dim=0)  # [S, T]
    phi_im = torch.sin(ang).mean(dim=0)  # [S, T]
    phi_target = torch.exp(-0.5 * t * t).view(1, -1)  # [1, T]
    peso = phi_target  # núcleo gaussiano de integración Epps-Pulley
    diff2 = (phi_re - phi_target).pow(2) + phi_im.pow(2)
    dt = (2.0 * t_max) / max(n_t - 1, 1)
    return (diff2 * peso).sum(dim=-1).mean() * dt


def construir_modelo_torch(
    ventana: int = VENTANA_JEPA,
    dim_obs: int = DIM_OBSERVACION,
    dim_lat: int = DIM_LATENTE,
    num_clases: int = NUM_REGIMENES,
) -> Any:
    import torch
    import torch.nn as nn

    class MundoJepaNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(dim_obs, 48, kernel_size=3, padding=1)
            self.enc = nn.Sequential(
                nn.Linear(48 * 2, 64),
                nn.ReLU(),
                nn.Linear(64, dim_lat),
            )
            self.pred = nn.Sequential(
                nn.Linear(dim_lat, 64),
                nn.ReLU(),
                nn.Linear(64, dim_lat),
            )
            self.cabeza = nn.Linear(dim_lat, num_clases)

        def codificar(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, W, D]
            h = torch.relu(self.conv(x.transpose(1, 2)))  # [B, 48, W]
            ultimo = h[:, :, -1]
            media = h.mean(dim=-1)
            return self.enc(torch.cat([ultimo, media], dim=-1))

        def predecir_latente(self, z: torch.Tensor) -> torch.Tensor:
            return z + self.pred(z)

        def forward(self, ventana_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z_actual = self.codificar(ventana_in)
            z_futuro = self.predecir_latente(z_actual)
            return z_actual, z_futuro

    return MundoJepaNet()


def cargar_red(carpeta: Path) -> Any:
    """La red ya exportada en `carpeta`, para seguir entrenándola en vez de partir de cero."""
    import torch

    mundo = json.loads((carpeta / "pesos_mundo.json").read_text(encoding="utf-8"))
    cabeza = json.loads((carpeta / "cabeza_laplace.json").read_text(encoding="utf-8"))["pesos"]
    capas = {"conv": "conv", "enc.0": "enc1", "enc.2": "enc2", "pred.0": "pred1", "pred.2": "pred2"}
    estado = {f"{c}.{q}": torch.tensor(mundo[f"{n}_{q}"]) for c, n in capas.items() for q in ("weight", "bias")}
    estado["cabeza.weight"] = torch.tensor([f[:-1] for f in cabeza])
    estado["cabeza.bias"] = torch.tensor([f[-1] for f in cabeza])
    modelo = construir_modelo_torch()
    modelo.load_state_dict(estado)
    return modelo


def entrenar_red(
    muestras: list[dict[str, Any]],
    *,
    epocas: int,
    lote: int,
    lr: float,
    lambda_sigreg: float,
    lambda_cls: float,
    dropout: float,
    dropout_senal: float,
    ema: float,
    seed: int,
    inicial: Any = None,
    ancla: float = 0.0,
    peso_bucle: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    """Entrena y devuelve el promedio móvil (EMA) de los pesos y las pérdidas de la última época.

    Receta 2026-12-12, elegida con familias de tareas enteras fuera del entrenamiento: con 30 épocas y sin
    regularizar, la red perdía contra una regresión logística (entropía 0,90 contra 0,62); así queda en 0,63.
    """
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    modelo = copy.deepcopy(inicial) if inicial is not None else construir_modelo_torch()
    modelo.train()
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-3)
    promedio = copy.deepcopy(modelo)
    x_t = torch.tensor([m["x_t"] for m in muestras], dtype=torch.float32)
    x_f = torch.tensor([m["x_f"] for m in muestras], dtype=torch.float32)
    y = torch.tensor([m["y"] for m in muestras], dtype=torch.long)
    n = len(muestras)
    # `ancla`: no alejarse de lo que ya predecía la red inicial (lo aprendido de bases que ya no están).
    previa = None
    if ancla and inicial is not None:
        with torch.no_grad():
            previa = F.softmax(inicial.cabeza(inicial(x_t)[1]), dim=-1)
    pesos_clase = torch.ones(NUM_REGIMENES)
    pesos_clase[2] = peso_bucle
    perdidas = {}
    paso = 0
    for ep in range(epocas):
        perm = torch.randperm(n)
        suma = [0.0, 0.0, 0.0]
        lotes = 0
        for i in range(0, n - 1, lote):
            idx = perm[i : i + lote]
            if len(idx) < 2:
                continue
            x = x_t[idx]
            if dropout_senal:
                x = x * (torch.rand(len(idx), 1, DIM_OBSERVACION) > dropout_senal)
            h = torch.relu(modelo.conv(x.transpose(1, 2)))
            h = F.dropout(torch.cat([h[:, :, -1], h.mean(dim=-1)], dim=-1), dropout)
            z_t = modelo.enc[2](F.dropout(modelo.enc[1](modelo.enc[0](h)), dropout))
            z_hat = modelo.predecir_latente(z_t)
            z_target = modelo.codificar(x_f[idx])
            # Por omisión sin pesos por clase: conservar la frecuencia real deja probabilidades calibradas.
            logits = modelo.cabeza(z_hat)
            l_cls = F.cross_entropy(logits, y[idx], weight=pesos_clase)
            if previa is not None:
                l_cls = l_cls + ancla * F.kl_div(F.log_softmax(logits, dim=-1), previa[idx], reduction="batchmean")
            l_pred = F.mse_loss(z_hat, z_target)
            l_sig = 0.5 * (sigreg_loss(z_t) + sigreg_loss(z_target))
            opt.zero_grad()
            (l_pred + lambda_sigreg * l_sig + lambda_cls * l_cls).backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                # Con pocos pasos, un promedio fijo de 0,999 todavía arrastra los pesos iniciales al azar.
                paso += 1
                decae = min(ema, (1 + paso) / (10 + paso))
                for q, r in zip(promedio.parameters(), modelo.parameters()):
                    q.lerp_(r, 1.0 - decae)
            suma = [s + v.item() for s, v in zip(suma, (l_pred, l_sig, l_cls))]
            lotes += 1
        perdidas = {
            "epoca": ep + 1,
            **{k: round(v / max(lotes, 1), 5) for k, v in zip(("l_pred", "l_sigreg", "l_cls"), suma)},
        }
    return promedio.eval(), perdidas


def exportar_red(modelo: Any, muestras: list[dict[str, Any]], salida_dir: Path) -> dict[str, Any]:
    """Calcula la precisión de Laplace con `muestras` y escribe `pesos_mundo.json` y `cabeza_laplace.json`."""
    import torch
    import torch.nn.functional as F

    x_t_tr = torch.tensor([m["x_t"] for m in muestras], dtype=torch.float32)
    y_tr = torch.tensor([m["y"] for m in muestras], dtype=torch.long)
    modelo.eval()
    with torch.no_grad():
        z_t_all, z_hat_all = modelo(x_t_tr)
        probs_all = F.softmax(modelo.cabeza(z_hat_all), dim=-1)
        pred_tr = probs_all.argmax(dim=-1)
        acc_tr = float((pred_tr == y_tr).float().mean().item())
        std_latente = float(z_t_all.std(dim=0).mean().item())

        # Precisión diagonal de Laplace: Lambda_{c,j} = prior + sum_i p_{i,c}(1 - p_{i,c}) z_{i,j}^2
        w_mat = modelo.cabeza.weight.detach().cpu().numpy()  # [4, 32]
        b_vec = modelo.cabeza.bias.detach().cpu().numpy()  # [4]
        z_np = z_hat_all.detach().cpu().numpy()  # [N, 32]
        p_np = probs_all.detach().cpu().numpy()  # [N, 4]
        pesos_json = []
        prec_json = []
        prior_prec = 4.0
        for c in range(NUM_REGIMENES):
            fila_w = [float(v) for v in w_mat[c]] + [float(b_vec[c])]
            curv = p_np[:, c] * (1.0 - p_np[:, c])  # [N]
            hess_diag = prior_prec + (curv[:, None] * (z_np ** 2)).sum(axis=0)
            hess_b = prior_prec + float(curv.sum())
            fila_prec = [float(min(v, 1e5)) for v in hess_diag] + [float(min(hess_b, 1e5))]
            pesos_json.append(fila_w)
            prec_json.append(fila_prec)

    salida_dir.mkdir(parents=True, exist_ok=True)
    # Exportar pesos puros JSON primero para sellar su SHA-256 en `cabeza_laplace.json`
    # (evita mezclar cabezas de espacios latentes incompatibles en Rust).
    pesos_mundo_path = salida_dir / "pesos_mundo.json"
    pesos_mundo = {
        "conv_weight": modelo.conv.weight.detach().cpu().tolist(),
        "conv_bias": modelo.conv.bias.detach().cpu().tolist(),
        "enc1_weight": modelo.enc[0].weight.detach().cpu().tolist(),
        "enc1_bias": modelo.enc[0].bias.detach().cpu().tolist(),
        "enc2_weight": modelo.enc[2].weight.detach().cpu().tolist(),
        "enc2_bias": modelo.enc[2].bias.detach().cpu().tolist(),
        "pred1_weight": modelo.pred[0].weight.detach().cpu().tolist(),
        "pred1_bias": modelo.pred[0].bias.detach().cpu().tolist(),
        "pred2_weight": modelo.pred[2].weight.detach().cpu().tolist(),
        "pred2_bias": modelo.pred[2].bias.detach().cpu().tolist(),
    }
    pesos_mundo_bytes = json.dumps(pesos_mundo).encode("utf-8")
    pesos_mundo_path.write_bytes(pesos_mundo_bytes)
    world_sha256 = hashlib.sha256(pesos_mundo_bytes).hexdigest()

    cabeza_path = salida_dir / "cabeza_laplace.json"
    cabeza_data = {
        "pesos": pesos_json,
        "precision_diag": prec_json,
        "kappa_laplace": math.pi / 8.0,
        "world_sha256": world_sha256,
    }
    cabeza_path.write_text(json.dumps(cabeza_data, indent=2), encoding="utf-8")
    return {"acc": acc_tr, "std_latente": std_latente, "cabeza": cabeza_path, "mundo": pesos_mundo_path, "sha256": world_sha256}


def entrenar_y_exportar(
    muestras: list[dict[str, Any]],
    salida_dir: Path,
    *,
    epocas: int = 12,
    lote: int = 64,
    lr: float = 2e-3,
    lambda_sigreg: float = 0.25,
    lambda_cls: float = 0.5,
    dropout: float = 0.3,
    dropout_senal: float = 0.15,
    ema: float = 0.999,
    seed: int = 0,
) -> dict[str, Any]:
    """Mide en grupos reservados (20 %), reentrena con todo y exporta los pesos y la cabeza Laplace."""
    import torch
    import torch.nn.functional as F

    if len(muestras) < 8:
        raise ValueError(f"Se requieren al menos 8 muestras para entrenar JEPA (recibidas: {len(muestras)})")

    receta = dict(
        epocas=epocas, lote=lote, lr=lr, lambda_sigreg=lambda_sigreg, lambda_cls=lambda_cls,
        dropout=dropout, dropout_senal=dropout_senal, ema=ema, seed=seed,
    )
    grupos = sorted({m["grupo"] for m in muestras})
    n_val = max(1, round(len(grupos) * 0.20)) if len(grupos) >= 3 else 0
    grupos_val = set(grupos[-n_val:]) if n_val else set()
    val_m = [m for m in muestras if m["grupo"] in grupos_val]
    acc_val = ce_val = None
    if val_m:
        parcial, _ = entrenar_red([m for m in muestras if m["grupo"] not in grupos_val], **receta)
        with torch.no_grad():
            logits = parcial.cabeza(parcial(torch.tensor([m["x_t"] for m in val_m], dtype=torch.float32))[1])
            y_val = torch.tensor([m["y"] for m in val_m], dtype=torch.long)
            acc_val = float((logits.argmax(dim=-1) == y_val).float().mean())
            ce_val = float(F.cross_entropy(logits, y_val))

    train_m = muestras
    y_tr = torch.tensor([m["y"] for m in train_m], dtype=torch.long)
    conteos = torch.bincount(y_tr, minlength=NUM_REGIMENES)
    modelo, perdidas = entrenar_red(train_m, **receta)

    red = exportar_red(modelo, train_m, salida_dir)
    resumen = {
        "muestras_entrenamiento": len(train_m),
        "muestras_validacion": len(val_m),
        "grupos_entrenamiento": len(grupos),
        "grupos_validacion": len(grupos_val),
        "distribucion_clases_train": {REGIMENES[i]: int(conteos[i].item()) for i in range(NUM_REGIMENES)},
        "acc_train": round(red["acc"], 4),
        "acc_val": round(acc_val, 4) if acc_val is not None else None,
        "entropia_val": round(ce_val, 4) if ce_val is not None else None,
        "std_latente_media": round(red["std_latente"], 4),
        "ultima_epoca": perdidas,
        "cabeza_laplace": str(red["cabeza"]),
        "pesos_mundo": str(red["mundo"]),
        "world_sha256": red["sha256"],
    }
    (salida_dir / "resumen_jepa.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    return resumen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trazas", nargs="+", required=True, help="Carpetas, archivos .sqlite o un .txt con una ruta por línea")
    ap.add_argument("--salida", required=True, help="Carpeta destino de pesos_mundo.json y cabeza_laplace.json")
    ap.add_argument("--epocas", type=int, default=12)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lambda-sigreg", type=float, default=0.25)
    ap.add_argument("--delta", type=int, default=3)
    args = ap.parse_args()

    archivos: list[Path] = []
    for item in args.trazas:
        p = Path(item)
        if p.suffix == ".txt":  # una ruta por línea
            archivos.extend(Path(x) for x in p.read_text().splitlines() if x.strip())
            continue
        if p.is_dir():
            archivos.extend(sorted(p.rglob("*.sqlite")))
        elif p.is_file():
            archivos.append(p)

    usables = [f for f in archivos if not es_traza_excluida(f)]
    omitidos_tiny = len(archivos) - len(usables)
    secuencias = [(t["encargo"], _secuencia(t)) for t in exportar_senales(usables)]
    muestras = construir_muestras(secuencias, delta=args.delta)
    resumen = entrenar_y_exportar(
        muestras,
        Path(args.salida),
        epocas=args.epocas,
        lote=args.lote,
        lr=args.lr,
        lambda_sigreg=args.lambda_sigreg,
    )
    resumen["trazas_usadas"] = len(secuencias)
    resumen["trazas_excluidas_tinyquery"] = omitidos_tiny
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
