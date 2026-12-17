"""¿Hace falta una cabeza aprendida para predecir si un bloque de ediciones arregla un grupo de casos?

Compara, en tareas que no vio (corte temporal 70/30), lo que ya usa la memoria del mundo (`src/oop/mundo.rs`:
prior por tipo de falla + creencia del grupo con olvido, Raj & Kalyani 2017) contra una regresión logística con el
contexto del intento. La cabeza solo vale la pena si gana en log-loss *y* AUC con margen.

    harness-vivo mundo-priors --traza estado.sqlite --exportar intentos.jsonl
    python3 scripts/medir_cabeza_mundo.py intentos.jsonl

Medido el 17-dic-2026 en la traza L4 de 10 h (402 intentos, 19 tareas; prueba 81 intentos de 6 tareas):
prior + grupo log-loss 0,470 / AUC 0,791; logística + creencia 0,502 / 0,829. Con tan pocos datos no se agrega
la cabeza: hay que repetirlo con más trazas (la de la A100, por ejemplo).
"""

from __future__ import annotations

import json
import sys

import numpy as np

GAMMA = 0.95  # el mismo de src/oop/credito.rs
KAPPA = 4.0


def cargar(ruta: str) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def medir(filas: list[dict], fraccion: float = 0.7, lam: float = 1.0) -> dict[str, dict[str, float]]:
    tareas: list[str] = []
    for r in filas:
        if r["tarea"] not in tareas:
            tareas.append(r["tarea"])
    entrena = set(tareas[: max(1, int(len(tareas) * fraccion))])
    firmas = sorted({r["intento"]["firma"] for r in filas})
    A = [r for r in filas if r["tarea"] in entrena]
    B = [r for r in filas if r["tarea"] not in entrena]
    ya = np.array([r["intento"]["gano"] for r in A], float)
    yb = np.array([r["intento"]["gano"] for r in B], float)
    tasa = {}
    for f in firmas:
        de_f = [r["intento"]["gano"] for r in A if r["intento"]["firma"] == f]
        tasa[f] = (sum(de_f) + 1) / (len(de_f) + 2)
    # Creencia del grupo en línea: la de producción, antes de ver el resultado del intento.
    cuentas: dict[str, tuple[float, float]] = {}
    creencia = []
    for r in filas:
        i = r["intento"]
        n, k = cuentas.get(i["grupo"], (0.0, 0.0))
        creencia.append((tasa[i["firma"]] * KAPPA + k) / (KAPPA + n))
        cuentas[i["grupo"]] = (GAMMA * n + 1, GAMMA * k + float(i["gano"]))
    cree = {id(r): c for r, c in zip(filas, creencia)}

    def rasgos(r: dict) -> list[float]:
        i = r["intento"]
        c = cree[id(r)]
        return [float(i["firma"] == f) for f in firmas] + [
            np.log1p(i["casos"]),
            min(i["sin_ganar"], 10) / 10,
            np.log1p(i["ediciones"]),
            np.log1p(i["bloque"]) / 5,
            np.log(c / (1 - c)),
        ]

    Xa = np.array([rasgos(r) for r in A])
    Xb = np.array([rasgos(r) for r in B])
    w = np.zeros(Xa.shape[1])
    b = 0.0
    for _ in range(4000):
        q = 1 / (1 + np.exp(-(Xa @ w + b)))
        w -= 0.5 * (Xa.T @ (q - ya) / len(ya) + lam * w / len(ya))
        b -= 0.5 * float(np.mean(q - ya))
    pred = {
        "constante": np.full(len(yb), (ya.sum() + 1) / (len(ya) + 2)),
        "prior por firma": np.array([tasa[r["intento"]["firma"]] for r in B]),
        "prior + grupo (producción)": np.array([cree[id(r)] for r in B]),
        "logística + creencia": 1 / (1 + np.exp(-(Xb @ w + b))),
    }
    return {k: {"log_loss": log_loss(p, yb), "brier": float(np.mean((p - yb) ** 2)), "auc": auc(p, yb)} for k, p in pred.items()}


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(a > c) + 0.5 * (a == c) for a in pos for c in neg]))


if __name__ == "__main__":
    filas = cargar(sys.argv[1])
    for nombre, m in medir(filas).items():
        print(f"{nombre:28s} log-loss {m['log_loss']:.3f}  Brier {m['brier']:.3f}  AUC {m['auc']:.3f}")
