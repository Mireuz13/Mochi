#!/usr/bin/env python3
"""A/B secuencial pareada con e-values (meta-harness Nivel 3, 2026-12-06).

Para cada par i = (tarea, rep) con puntaje base X_i, candidato Y_i y máximo M_i:
    d_i = (Y_i - X_i) / M_i ∈ [-1, 1]
Dos procesos de apuestas, válidos en cualquier momento de parada (no inflan falsos positivos al mirar tras cada par):
    E_gana  = Π (1 + λ_i d_i)       E_pierde = Π (1 - λ'_i d_i)
con λ_i, λ'_i ∈ [0, 0,5] PREDECIBLES (solo usan d_1..d_{i-1}; Kelly truncado):
    λ_i  = clamp( media(d_<i) / (var(d_<i) + 0,05), 0,1, 0,5)     (y λ'_i con -media)
Decisión: promover si E_gana ≥ 10 y min d ≥ -0,15 (ninguna catástrofe); abortar por futilidad si E_pierde ≥ 10;
si no, seguir. Cota: cada par multiplica por ≤ 1,5, así que hacen falta ≥ 6 pares a favor para llegar a 10.

P_evol (objetivo asimétrico): ninguna mejora de velocidad rescata una pérdida de calidad y el inflado de llamadas paga:
    P = LCB(S) · exp(-0,25 · max(0, ln r_T) - 0,20 · max(0, ln r_K)) + 0,04 · 1[S ≥ S_base] · min(0,5, max(0, -ln r_T))
con r_T = T_cand / T_base, r_K = llamadas_cand / llamadas_base, LCB(S) = media - z · desv / √n.
"""
from __future__ import annotations

import math
import statistics

UMBRAL = 10.0
LAMBDA_MIN, LAMBDA_MAX = 0.1, 0.5
CATASTROFE = -0.15


def _lambda(previas: list[float], signo: float) -> float:
    if not previas:
        return 0.25
    m = signo * statistics.fmean(previas)
    v = statistics.pvariance(previas) if len(previas) > 1 else 0.0
    return min(LAMBDA_MAX, max(LAMBDA_MIN, m / (v + 0.05)))


def evalores(pares: list[tuple[float, float, float]]) -> dict:
    """pares = [(X base, Y candidato, M máximo), ...] en el orden en que se observaron."""
    d = []
    e_gana = e_pierde = 1.0
    traza = []
    for x, y, m in pares:
        di = max(-1.0, min(1.0, (y - x) / m))
        lg, lp = _lambda(d, +1.0), _lambda(d, -1.0)
        e_gana *= 1 + lg * di
        e_pierde *= 1 - lp * di
        d.append(di)
        traza.append((round(di, 4), round(e_gana, 4), round(e_pierde, 4)))
        if e_pierde >= UMBRAL:
            break
    if e_pierde >= UMBRAL:
        decision = "abortar_futilidad"
    elif e_gana >= UMBRAL and min(d) >= CATASTROFE:
        decision = "promover"
    else:
        decision = "seguir"
    return {"decision": decision, "e_gana": round(e_gana, 4), "e_pierde": round(e_pierde, 4), "n": len(d),
            "media_d": round(statistics.fmean(d), 4) if d else 0.0, "min_d": round(min(d), 4) if d else 0.0,
            "traza": traza}


def p_evol(puntajes: list[float], s_base: float, t_cand: float, t_base: float, k_cand: float, k_base: float,
           z: float = 1.0) -> float:
    n = len(puntajes)
    media = statistics.fmean(puntajes)
    lcb = media - (z * statistics.stdev(puntajes) / math.sqrt(n) if n > 1 else 0.0)
    r_t, r_k = t_cand / t_base, k_cand / k_base
    castigo = math.exp(-0.25 * max(0.0, math.log(r_t)) - 0.20 * max(0.0, math.log(r_k)))
    bono = 0.04 * (media >= s_base) * min(0.5, max(0.0, -math.log(r_t)))
    return lcb * castigo + bono


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(evalores(json.load(open(sys.argv[1]))), indent=1))
