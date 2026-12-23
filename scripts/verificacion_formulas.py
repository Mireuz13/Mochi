#!/usr/bin/env python3
"""Verificación matemática de fórmulas ANTES de implementarlas (regla del 2026-12-06).

Cada función comprueba lo que la fórmula afirma con un cálculo independiente o una simulación, y devuelve
(veredicto, detalle). Correr: venv-lora-qwen4/bin/python scripts/verificacion_formulas.py
  A. Factor de Bayes Beta-Binomial unilateral con conteos descontados (memoria_mdl v2)
  B. Ley de SNR de la fusión en Q8_0 (y si concentrar el delta sube el coseno)
  C. CUSUM / SPRT de atasco frente a freno_lectura_v2 (retardo y falsas alarmas, modelo sintético)
  D. Potencia de los e-values pareados (cuántos pares hacen falta)
  E. Desbloqueo de habilidades y exploración en memoria_mdl / memoria_bf (sin deadlock ni zona muerta)
  F. Capa adaptativa Solomonoff/MDL; G. adaptador de régimen por modelo; H. grupo de control de la memoria
  I. Margen de la ventana chica (umbral_retiro_tokens con 32K) sobre las corridas largas de Glimmer
"""
from __future__ import annotations

import re as _re_tipo
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ---------------------------------------------------------------- A. Factor de Bayes descontado
def bf_bits(k: float, n: float, p0: float = 0.5, puntos: int = 16) -> float:
    """log2 de [ (1/(1-p0)) ∫_{p0}^{1} p^k (1-p)^(n-k) dp ] / [ p0^k (1-p0)^(n-k) ], Simpson con `puntos` (par)."""
    h = (1 - p0) / puntos
    f = lambda p: p ** k * (1 - p) ** (n - k)
    s = f(p0) + f(1.0) + sum((4 if i % 2 else 2) * f(p0 + i * h) for i in range(1, puntos))
    integral = s * h / 3
    return math.log2(integral / (1 - p0) / (p0 ** k * (1 - p0) ** (n - k)))


def tipo_tarea(etiqueta: str) -> str:
    """Tipo de tarea de una etiqueta `<tarea>_<modelo>-<corrida>`: todo lo anterior al modelo (las tareas pueden llevar
    '_' en el nombre, p. ej. cusum_atasco; cortar en el primer '_' dejaba pasar reservadas)."""
    return _re_tipo.split(r"_(?:qwen|gemma|minicpm|inkling|base|caveling)", etiqueta, maxsplit=1)[0].lower()


def bf_exacto(k: float, n: float, p0: float = 0.5) -> float:
    m = 200_000
    h = (1 - p0) / m
    xs = p0 + (np.arange(m) + 0.5) * h
    integral = float(np.sum(xs ** k * (1 - xs) ** (n - k)) * h)
    return math.log2(integral / (1 - p0) / (p0 ** k * (1 - p0) ** (n - k)))


def mdl_actual(n, k, l_tok, p0=0.5):  # fórmula implementada hoy en memoria_mdl
    p_hat = (k + 2 * p0) / (n + 2)
    return n * math.log2(p_hat / p0) - 0.25 * math.log2(1 + l_tok)


def verificar_A():
    det = []
    # A1: Simpson-16 frente a la integral fina, en conteos enteros y reales
    peor = max(abs(bf_bits(k, n) - bf_exacto(k, n))
               for n in (1, 2, 4, 6, 10, 20) for k in np.linspace(0, n, 5))
    det.append(f"A1 error máx. Simpson-16 vs integral fina: {peor:.4f} bits")
    a1 = peor < 0.05
    # A2: monotonía en k (más aciertos → más evidencia) y n=0 → 0 bits
    mono = all(bf_bits(k + 0.5, 10) > bf_bits(k, 10) for k in np.arange(0, 9.5, 0.5))
    cero = abs(bf_bits(0, 0)) < 1e-9
    det.append(f"A2 monótono en k: {mono}; sin evidencia = 0 bits: {cero}")
    # A3: n_eff acotado por 1/(1-γ)
    n_eff = 0.0
    for _ in range(1000):
        n_eff = 0.95 * n_eff + 1
    det.append(f"A3 n_eff tras 1000 usos: {n_eff:.2f} (cota 20)")
    a3 = n_eff <= 20 + 1e-9
    # A4: obsolescencia — lección con n=50, k=40 que empieza a fallar siempre: ¿cuántos fallos hasta salir?
    def fallos_hasta_salir(descontada: bool, l_tok=40):
        n, k = (0.0, 0.0)
        if descontada:
            for i in range(50):   # los aciertos son los RECIENTES (lección buena que deja de servir)
                n, k = 0.95 * n + 1, 0.95 * k + (1 if i >= 10 else 0)
        else:
            n, k = 50, 40
        for f in range(1, 500):
            if descontada:
                n, k = 0.95 * n + 1, 0.95 * k
                s = bf_bits(k, n) - 0.25 * math.log2(1 + l_tok)
            else:
                n += 1
                s = mdl_actual(n, k, l_tok)
            if s <= 0:
                return f
        return 999
    fa, fd = fallos_hasta_salir(False), fallos_hasta_salir(True)
    det.append(f"A4 fallos seguidos para sacar una lección buena que deja de servir (50 usos, los últimos 40 aciertos): "
               f"actual {fa}, descontada {fd}")
    # A5: tampoco debe salir por un solo fallo aislado (agilidad sin nerviosismo)
    n, k = 0.0, 0.0
    for i in range(50):
        n, k = 0.95 * n + 1, 0.95 * k + (1 if i >= 10 else 0)
    n, k = 0.95 * n + 1, 0.95 * k
    sigue = bf_bits(k, n) - 0.25 * math.log2(1 + 40) > 0
    det.append(f"A5 tras 1 fallo aislado la lección buena sigue entrando: {sigue}")
    a4 = fd < fa and fd >= 2 and sigue
    return (a1 and mono and cero and a3 and a4), det


# ---------------------------------------------------------------- B. SNR de la fusión Q8_0
def q8_0(x: np.ndarray) -> np.ndarray:
    b = x.reshape(-1, 32)
    d = np.abs(b).max(axis=1, keepdims=True) / 127.0
    d[d == 0] = 1.0
    return (np.round(b / d) * d).reshape(x.shape)


def verificar_B(seed=0):
    rng = np.random.default_rng(seed)
    det = []
    filas, cols, r = 1024, 2048, 16
    W0 = rng.standard_t(df=5, size=(filas, cols)).astype(np.float64) * 0.02   # colas pesadas, como pesos reales

    def medir(escala):
        A = rng.normal(size=(r, cols)); B = rng.normal(size=(filas, r))
        D = B @ A
        D *= escala * np.linalg.norm(W0) / np.linalg.norm(D)
        real = q8_0(W0 + D) - W0          # lo que queda en el modelo fusionado (base ya descuantizada)
        cos = float(np.sum(real * D) / (np.linalg.norm(real) * np.linalg.norm(D)))
        # predicción: SNR por bloque = mean(D_b^2) / (δ_b^2 / 12)
        bW = (W0 + D).reshape(-1, 32)
        delta = np.abs(bW).max(axis=1) / 127.0
        snr = float(np.mean((D.reshape(-1, 32) ** 2).mean(axis=1)) / np.mean(delta ** 2 / 12))
        pred = math.sqrt(snr / (1 + snr))
        return cos, pred, snr

    c1, p1, s1 = medir(0.0075)
    c2, p2, s2 = medir(0.015)
    det.append(f"B1 |Δ|=0,75 %|W|: coseno simulado {c1:.3f}, predicho por la ley {p1:.3f} (SNR {s1:.2f}); medido real 0,74")
    det.append(f"B2 |Δ|=1,5 %|W| (delta concentrado ×2): coseno {c2:.3f}, predicho {p2:.3f} (SNR {s2:.2f})")
    ley_ok = abs(c1 - p1) < 0.05 and abs(c2 - p2) < 0.05
    concentra = c2 > c1 + 0.08
    return (ley_ok and concentra), det


# ---------------------------------------------------------------- C. CUSUM de atasco vs freno_lectura_v2
def simular_trayectoria(rng, pasos, atasco_desde=None):
    """Pasos: (es_lectura, es_edicion, progreso, p_sano). Sana: 40 % lecturas, 35 % ediciones, progreso a veces.
    Atascada: 70 % lecturas o checks repetidos, sin progreso, p_sano del JEPA más bajo (ruidoso)."""
    out = []
    for t in range(pasos):
        atasco = atasco_desde is not None and t >= atasco_desde
        u = rng.random()
        if atasco:
            lect, edic, prog = u < 0.70, 0.70 <= u < 0.80, False
            p_sano = min(0.99, max(0.01, rng.gauss(0.55, 0.15)))
        else:
            lect, edic = u < 0.40, 0.40 <= u < 0.75
            prog = edic and rng.random() < 0.5
            p_sano = min(0.99, max(0.01, rng.gauss(0.85, 0.10)))
        out.append((lect, edic, prog, p_sano))
    return out


def cusum(tray, h=4.0, pi0=0.85, kr=0.45):
    L, base = 0.0, math.log((1 - pi0) / pi0)
    for t, (lect, edic, prog, ps) in enumerate(tray):
        L = max(0.0, L + math.log((1 - ps) / ps) - base + kr * (1.0 if lect else 0.0))
        if prog:
            L = 0.0
        if L > h:
            return t
    return None


def freno_v2(tray):
    for t in range(len(tray)):
        v10, v15 = tray[max(0, t - 9):t + 1], tray[max(0, t - 14):t + 1]
        l10, e10 = sum(x[0] for x in v10), sum(x[1] for x in v10)
        if len(v10) >= 10 and l10 >= 7 and e10 == 0:
            return t
        if len(v15) >= 15 and sum(x[0] for x in v15) * 10 > 6 * 15:
            return t
    return None


def verificar_C(seed=1, n=3000):
    rng = random.Random(seed)
    det = []
    res = {}
    for nombre, regla in (("cusum", cusum), ("freno_v2", freno_v2)):
        fa = sum(regla(simular_trayectoria(rng, 90)) is not None for _ in range(n)) / n
        demoras, perdidos = [], 0
        for _ in range(n):
            t0 = rng.randrange(20, 60)
            d = regla(simular_trayectoria(rng, 90, t0))
            if d is None or d < t0:
                perdidos += d is None
                continue
            demoras.append(d - t0)
        res[nombre] = (fa, float(np.median(demoras)) if demoras else None, perdidos / n)
        det.append(f"C {nombre}: falsas alarmas en tareas sanas {fa:.3f}; retardo mediano {res[nombre][1]} pasos; "
                   f"atascos no detectados {res[nombre][2]:.3f}")
    det.append("C supuesto: modelo sintético de pasos (40/35 % sano, 70 % lecturas atascado, JEPA ruidoso); "
               "falta validarlo con trazas reales")
    c, f = res["cusum"], res["freno_v2"]
    mejor = c[0] <= f[0] + 0.01 and (c[1] or 99) <= (f[1] or 99) and c[2] <= f[2] + 0.01
    return mejor, det


# ---------------------------------------------------------------- D. Potencia de los e-values
def verificar_D(seed=2, sims=400, max_pares=150):
    """Pares hasta promover, con el e-value calculado de forma incremental (mismo λ predecible que ab_secuencial)."""
    import ab_secuencial as A
    rng = random.Random(seed)
    det = []
    for efecto in (0.05, 0.10, 0.20):
        necesarios, nunca = [], 0
        for _ in range(sims):
            d, e = [], 1.0
            for i in range(max_pares):
                x = rng.choice(range(8, 13))
                y = min(12, max(0, x + round(rng.gauss(efecto * 12, 1.5))))
                di = (y - x) / 12
                e *= 1 + A._lambda(d, 1.0) * di
                d.append(di)
                if e >= A.UMBRAL and min(d) >= A.CATASTROFE:
                    necesarios.append(i + 1)
                    break
            else:
                nunca += 1
        med = int(np.median(necesarios)) if necesarios else None
        p90 = int(np.percentile(necesarios, 90)) if necesarios else None
        det.append(f"D efecto medio {efecto:.0%} del puntaje: promueve en mediana {med} pares (p90 {p90}); "
                   f"sin decidir en {max_pares} pares: {nunca / sims:.0%}")
    return True, det


# ---------------------------------------------------------------- C (real). Reglas sobre trazas reales
def _pasos_reales(db_path):
    import json as _j
    import re as _re
    import sqlite3 as _s
    rojo = _re.compile(r"error(\[E\d+\])?:|could not compile|test result: FAILED|panicked at")
    out = []
    for tipo, cont in _s.connect(f"file:{db_path}?mode=ro", uri=True).execute(
            "select tipo, contenido from eventos where tipo in ('herramienta','fallo_herramienta') order by id"):
        try:
            v = _j.loads(cont)
        except ValueError:
            v = {}
        n = v.get("nombre", "")
        a = v.get("argumentos") if isinstance(v.get("argumentos"), dict) else {}
        cmd = a.get("comando", "") if n == "bash" else ""
        es_comp = bool(_re.search(r"\bcargo\s+(build|test|check)\b", cmd))
        verde = es_comp and tipo == "herramienta" and not rojo.search(str(v.get("salida", "")))
        out.append({"lect": n in ("leer_archivo", "listar", "buscar"), "edic": tipo == "herramienta" and n in (
            "escribir_archivo", "editar_archivo"), "comp": es_comp, "verde": verde})
    return out


def regla_freno_v2(pasos):
    for t in range(len(pasos)):
        v10, v15 = pasos[max(0, t - 9):t + 1], pasos[max(0, t - 14):t + 1]
        if len(v10) >= 10 and sum(p["lect"] for p in v10) >= 7 and not any(p["edic"] for p in v10):
            return t
        if len(v15) >= 15 and sum(p["lect"] for p in v15) * 10 > 6 * 15:
            return t
    return None


def regla_cusum(pasos, h):
    L, edito = 0.0, False
    for t, p in enumerate(pasos):
        L = max(0.0, L + (1.0 if p["lect"] else 0.0) + (0.4 if p["comp"] and not p["verde"] else 0.0) - 0.5)
        edito |= p["edic"]
        if p["verde"] and edito:     # progreso verificado: editó y la comprobación pasó
            L, edito = 0.0, False
        if L > h:
            return t
    return None


def verificar_C_real():
    import fnmatch
    import autopsia as AU
    B = Path.home() / "ai/flint-ft/mejora-codigo-modelos/inkling-brevedad"
    jueces = AU.resultados_eval(B / "vivo_v5_2")
    prohibidas = AU.reservadas(B / "tareas_diversas")
    sanas, atascadas = [], []
    for f in sorted((B / "resultados/vivo-v5_2").glob("estado-*.sqlite")):
        et = f.stem.removeprefix("estado-")
        if tipo_tarea(et).lower() in prohibidas:
            continue
        j = jueces.get(et) or {}
        p = j.get("puntaje")
        if not p:
            continue
        a, b = map(int, p.split("/"))
        pasos = _pasos_reales(f)
        if len(pasos) < 10:
            continue
        if a == b and j.get("estado") == "completa":
            sanas.append(pasos)
        elif tipo_tarea(et) in ("ledger", "socionet") and AU.ficha(f, j)["cubeta"] == "atasco_pasos":
            atascadas.append(pasos)
    det = [f"C-real trazas: {len(sanas)} sanas (puntaje completo), {len(atascadas)} largas atascadas"]
    fa_f = sum(regla_freno_v2(p) is not None for p in sanas) / len(sanas)
    tp_f = sum(regla_freno_v2(p) is not None for p in atascadas) / max(1, len(atascadas))
    det.append(f"C-real freno_v2: dispara en {fa_f:.0%} de las sanas (falsa alarma) y en {tp_f:.0%} de las atascadas")
    mejor = None
    for h in np.arange(2.0, 15.01, 0.5):
        fa = sum(regla_cusum(p, h) is not None for p in sanas) / len(sanas)
        tp = sum(regla_cusum(p, h) is not None for p in atascadas) / max(1, len(atascadas))
        if fa <= fa_f and (mejor is None or tp > mejor[2]):
            mejor = (h, fa, tp)
    if mejor:
        det.append(f"C-real CUSUM con h={mejor[0]:.1f}: falsas alarmas {mejor[1]:.0%} (≤ freno_v2) y detecta {mejor[2]:.0%} "
                   f"de las atascadas")
    ok = bool(mejor) and mejor[2] >= tp_f and mejor[1] <= fa_f
    det.append("C-real límite: sin la probabilidad del JEPA por paso (no se guarda en la traza) y con pocas atascadas")
    return ok, det


# ---------------------------------------------------------------- E. Compuerta MDL / BF: habilidades y exploración
def _n_eff_perfecto(n: int, gamma: float = 0.95) -> float:
    x = 0.0
    for _ in range(n):
        x = gamma * x + 1.0
    return x


def verificar_E():
    """Verifica el arreglo de `habilidad_pasa_mdl` y `MDL_EXPLORA_MAX_TOK` (2026-12-07):
      E1. Demuestra el deadlock anterior: toda habilidad (150..2000 B → 38..500 tok) tiene score < 0 en (n=1, k=1).
      E2. La regla nueva en `CompuertaMemoria::pasa_habilidad` (`score > 0` o `n == 0` o `k == n`, 0 fallos) evita
          el deadlock en todo 150..2000 B para p0 ∈ {0.5, 0.7, 0.8} tanto en MDL v1 como en Bayes (γ=0.95), cruza
          score > 0 de forma monótona, expulsa al 1er fallo y tolera 1 fallo aislado tras prueba sólida (8/8 → 9/8).
      E3. Con MDL_EXPLORA_MAX_TOK = 98 (392 B), las 5 clases destiladas entran en exploración (n < 3) y a n = 3, k = 3
          tanto MDL v1 como BF ya tienen score > 0 (cero zona muerta con p0 = 0.5).
    """
    det = []
    largos_hab = (38, 100, 150, 400, 500)  # 150 B .. 2000 B
    # E1: deadlock actual en n=1, k=1
    deadlock_mdl = all(mdl_actual(1, 1, l, 0.5) <= 0.0 for l in largos_hab)
    deadlock_bf = all(bf_bits(1.0, 1.0, 0.5) - 0.25 * math.log2(1 + l) <= 0.0 for l in largos_hab)
    det.append(
        f"E1 deadlock anterior en (1/1) para 38..500 tok: MDL={deadlock_mdl} "
        f"(máx {max(mdl_actual(1, 1, l, 0.5) for l in largos_hab):.3f}), "
        f"BF={deadlock_bf} (máx {max(bf_bits(1.0, 1.0, 0.5) - 0.25 * math.log2(1 + l) for l in largos_hab):.3f})"
    )

    def pasa_nueva(n: int, k: int, l_tok: int, p0: float, bayes: bool) -> bool:
        if bayes:
            ne = _n_eff_perfecto(n) if k == n else n * 0.95
            ke = ne if k == n else (k / n) * ne if n > 0 else 0.0
            sc = bf_bits(ke, ne, p0) - 0.25 * math.log2(1 + l_tok)
            sin_fallos = k >= n and (ne <= 0.0 or ke + 1e-9 >= ne)
        else:
            sc = mdl_actual(n, k, l_tok, p0)
            sin_fallos = k >= n
        return sc > 0.0 or n == 0 or sin_fallos

    # E2: sin zona muerta hasta cruzar score > 0 en todo largo y p0 ∈ {0.5, 0.7, 0.8}; 1er fallo expulsa; 8/8→9/8 sobrevive
    sin_deadlock = True
    peor_n_min = 0
    for p0 in (0.5, 0.7, 0.8):
        for bayes in (False, True):
            for l_tok in largos_hab:
                n_min = None
                for n in range(1, 30):
                    ne = _n_eff_perfecto(n)
                    sc = (bf_bits(ne, ne, p0) - 0.25 * math.log2(1 + l_tok)) if bayes else mdl_actual(n, n, l_tok, p0)
                    if sc > 0.0:
                        n_min = n
                        break
                    if not pasa_nueva(n, n, l_tok, p0, bayes):
                        sin_deadlock = False
                if n_min is None:
                    sin_deadlock = False
                else:
                    peor_n_min = max(peor_n_min, n_min)

    expulsa_fallo = all(
        not pasa_nueva(n, k, l_tok, 0.5, bayes)
        for bayes in (False, True)
        for l_tok in largos_hab
        for (n, k) in ((1, 0), (2, 1), (3, 2))
    )
    # 8 éxitos seguidos + 1 fallo aislado en l_tok=150 (600 B) debe sobrevivir en MDL y BF
    ne8 = _n_eff_perfecto(8)
    ne9, ke9 = 0.95 * ne8 + 1.0, 0.95 * ne8
    sobrevive_aislado = (
        mdl_actual(9, 8, 150, 0.5) > 0.0
        and (bf_bits(ke9, ne9, 0.5) - 0.25 * math.log2(1 + 150)) > 0.0
    )
    det.append(
        f"E2 sin deadlock (peor n_min={peor_n_min} en p0≤0.8): {sin_deadlock}; "
        f"1er fallo expulsa: {expulsa_fallo}; 8/8→9/8 sobrevive: {sobrevive_aislado}"
    )

    # E3: MDL_EXPLORA_MAX_TOK = 98 cubre todas las clases destiladas y en (3/3) ya supera 0 bits en MDL y BF
    l_max = 98
    ne3 = _n_eff_perfecto(3)
    s3_mdl = mdl_actual(3, 3, l_max, 0.5)
    s3_bf = bf_bits(ne3, ne3, 0.5) - 0.25 * math.log2(1 + l_max)
    cubre_clases = all(tok <= l_max for tok in (31, 42, 43, 75, 90, 98))
    cero_zona_muerta = s3_mdl > 0.0 and s3_bf > 0.0
    det.append(
        f"E3 MDL_EXPLORA_MAX_TOK={l_max} cubre las 5 clases destiladas: {cubre_clases}; "
        f"score en (3/3, {l_max} tok): MDL={s3_mdl:+.3f}, BF={s3_bf:+.3f}"
    )

    ok = deadlock_mdl and deadlock_bf and sin_deadlock and expulsa_fallo and sobrevive_aislado and cubre_clases and cero_zona_muerta
    return ok, det


# ---------------------------------------------------------------- F. Capa adaptativa Solomonoff/MDL por (usuario, modelo)
def _proyectar_frobenius(M: np.ndarray, r_max: float) -> np.ndarray:
    n = float(np.linalg.norm(M))
    return M * (r_max / n) if n > r_max and n > 0 else M


class _MemoriaSolomonoffSim:
    """Simulador de referencia de la regla delta de dos relojes + compuerta MDL prequencial."""

    def __init__(
        self,
        d_in: int = 8,
        d_out: int = 4,
        tau_rap_h: float = 24.0,
        tau_len_h: float = 24.0 * 30.0,
        eta_rap: float = 0.35,
        eta_len: float = 0.08,
        r_rap: float = 4.0,
        r_len: float = 4.0,
        sigma: float = 0.5,
        tau_sorpresa: float = 0.25,
        gamma_l: float = 0.95,
        lambda_k: float = 0.35,
        max_bits_exceso: float = 10.0,
    ):
        self.m_rap = np.zeros((d_out, d_in), dtype=np.float64)
        self.m_len = np.zeros((d_out, d_in), dtype=np.float64)
        self.tau_rap_h = tau_rap_h
        self.tau_len_h = tau_len_h
        self.eta_rap = eta_rap
        self.eta_len = eta_len
        self.r_rap = r_rap
        self.r_len = r_len
        self.sigma2 = sigma * sigma
        self.tau_s2 = tau_sorpresa * tau_sorpresa
        self.gamma_l = gamma_l
        self.lambda_k = lambda_k
        self.max_bits_exceso = max_bits_exceso
        self.delta_l = 0.0  # ventaja acumulada descontada en bits (L_prior - L_adap)

    def _complejidad_bits(self) -> float:
        nf2 = float(np.sum(self.m_rap * self.m_rap) + np.sum(self.m_len * self.m_len))
        return self.lambda_k * nf2 / (2.0 * math.log(2.0))

    def peso_mdl(self) -> float:
        b = self.delta_l - self._complejidad_bits()
        return 0.0 if b <= 0.0 else math.tanh(0.5 * math.log(2.0) * b)

    def decaer(self, dt_horas: float) -> None:
        if dt_horas > 0.0:
            e_antes = float(np.sum(self.m_rap * self.m_rap) + np.sum(self.m_len * self.m_len))
            f_rap = 2.0 ** (-dt_horas / self.tau_rap_h) if self.tau_rap_h > 0.0 else 0.0
            f_len = 2.0 ** (-dt_horas / self.tau_len_h) if self.tau_len_h > 0.0 else 0.0
            self.m_rap *= f_rap
            self.m_len *= f_len
            e_desp = float(np.sum(self.m_rap * self.m_rap) + np.sum(self.m_len * self.m_len))
            razon = min(1.0, max(0.0, e_desp / e_antes)) if e_antes > 1e-18 else min(1.0, f_len * f_len)
            self.delta_l *= razon

    def paso(self, k: np.ndarray, y: np.ndarray, dt_horas: float = 0.5) -> tuple[np.ndarray, float, float]:
        self.decaer(dt_horas)
        kn = float(np.linalg.norm(k))
        k = k / kn if kn > 1e-12 else k
        m_tot = self.m_len + self.m_rap
        y_raw = m_tot @ k
        w_antes = self.peso_mdl()
        y_hat = w_antes * y_raw

        # Evaluación prequencial estricta (antes de actualizar con y)
        err0 = float(np.sum(y * y))
        err_a = float(np.sum((y - y_raw) ** 2))
        l0 = err0 / (2.0 * self.sigma2 * math.log(2.0))
        la = err_a / (2.0 * self.sigma2 * math.log(2.0))
        techo = self._complejidad_bits() + self.max_bits_exceso
        self.delta_l = min(techo, max(-self.max_bits_exceso, self.gamma_l * self.delta_l + (l0 - la)))

        # Compuerta de sorpresa + actualización delta acotada
        err_vec = y - y_raw
        s = err_a / (err_a + self.tau_s2)
        delta_w = np.outer(err_vec, k)
        self.m_rap = _proyectar_frobenius(self.m_rap + self.eta_rap * s * delta_w, self.r_rap)
        self.m_len = _proyectar_frobenius(self.m_len + self.eta_len * s * delta_w, self.r_len)
        return y_hat, w_antes, err_a


def verificar_F(seed: int = 7):
    """Verifica matemáticamente la capa adaptativa Solomonoff/MDL de dos relojes (`src/oop/adaptacion.rs`):
      F1. Bajo ruido puro (sin señal real), la compuerta MDL mantiene w_t ≈ 0 (no inventa patrones).
      F2. Bajo una preferencia real del usuario, w_t sube > 0.70 y reduce MSE > 50 % frente al prior M0.
      F3. Ante un cambio brusco de estilo (M* → -M*), w_t revierte automáticamente y se readapta sin quedar atrapado.
      F4. Separación de dos relojes tras Δt = 5 días: M_rap < 4 % y M_len > 85 %.
      F5. Estabilidad bajo outliers extremos (100×): normas acotadas y cero NaN/Inf.
    """
    rng = np.random.default_rng(seed)
    det = []

    # F1: ruido puro
    mem_r = _MemoriaSolomonoffSim()
    ws_ruido = []
    for _ in range(200):
        k = rng.normal(size=8)
        y = rng.normal(scale=0.35, size=4)
        _, w, _ = mem_r.paso(k, y, dt_horas=1.0)
        ws_ruido.append(w)
    f1_med = float(np.median(ws_ruido))
    f1_mean = float(np.mean(ws_ruido))
    f1_ok = f1_med == 0.0 and f1_mean < 0.02
    det.append(f"F1 ruido puro (200 pasos): mediana w={f1_med:.4f}, media w={f1_mean:.4f}")

    # F2: preferencia real constante
    W_true = rng.normal(scale=0.7, size=(4, 8))
    mem_u = _MemoriaSolomonoffSim()
    mse0_cola, msea_cola, ws_u = [], [], []
    for t in range(80):
        k = rng.normal(size=8)
        k /= np.linalg.norm(k)
        y = W_true @ k + rng.normal(scale=0.1, size=4)
        y_hat, w, _ = mem_u.paso(k, y, dt_horas=0.5)
        ws_u.append(w)
        if t >= 30:
            mse0_cola.append(float(np.mean(y ** 2)))
            msea_cola.append(float(np.mean((y - y_hat) ** 2)))
    red_mse = 1.0 - (np.mean(msea_cola) / np.mean(mse0_cola))
    f2_ok = ws_u[-1] > 0.70 and red_mse > 0.50
    det.append(f"F2 señal real: w_final={ws_u[-1]:.3f}, reducción MSE cola={red_mse:.1%}")

    # F3: cambio brusco de estilo M* → -M* en t=60 (verificado en d_out=4 y d_out=2 sin windup)
    w_min_peor = 0.0
    red_post_peor = 1.0
    w_antes_peor = 1.0
    for d_in_c, d_out_c in ((8, 4), (4, 2)):
        W_c = rng.normal(scale=0.75, size=(d_out_c, d_in_c))
        mem_d = _MemoriaSolomonoffSim(d_in=d_in_c, d_out=d_out_c)
        w_pre, w_min = 0.0, 1.0
        m0_p, ma_p = [], []
        for t in range(160):
            k = rng.normal(size=d_in_c)
            k /= np.linalg.norm(k)
            W_act = W_c if t < 60 else -W_c
            y = W_act @ k + rng.normal(scale=0.08, size=d_out_c)
            y_hat, w, _ = mem_d.paso(k, y, dt_horas=0.5)
            if t == 59:
                w_pre = w
            if 60 <= t < 75:
                w_min = min(w_min, w)
            if t >= 120:
                m0_p.append(float(np.mean(y ** 2)))
                ma_p.append(float(np.mean((y - y_hat) ** 2)))
        w_antes_peor = min(w_antes_peor, w_pre)
        w_min_peor = max(w_min_peor, w_min)
        red_post_peor = min(red_post_peor, 1.0 - (np.mean(ma_p) / np.mean(m0_p)))
    f3_ok = w_antes_peor > 0.70 and w_min_peor < 0.15 and red_post_peor > 0.40
    det.append(
        f"F3 drift brusco (M*→-M*, d=8×4 y 4×2): w_pre≥{w_antes_peor:.3f}, w_min_post≤{w_min_peor:.3f}, "
        f"reducción MSE tras readaptar≥{red_post_peor:.1%}"
    )

    # F4: separación de dos relojes tras 5 días (120 h)
    mem_t = _MemoriaSolomonoffSim()
    mem_t.m_rap[:] = 1.0
    mem_t.m_len[:] = 1.0
    mem_t.decaer(120.0)
    frac_rap = float(mem_t.m_rap[0, 0])
    frac_len = float(mem_t.m_len[0, 0])
    f4_ok = frac_rap < 0.04 and frac_len > 0.85
    det.append(f"F4 decaimiento Δt=5 días: M_rap={frac_rap:.4f} (<4%), M_len={frac_len:.4f} (>85%)")

    # F5: estabilidad ante outliers extremos (100×)
    mem_o = _MemoriaSolomonoffSim()
    for _ in range(20):
        k = rng.normal(size=8)
        y = rng.normal(scale=100.0, size=4)
        mem_o.paso(k, y, dt_horas=0.1)
    nr = float(np.linalg.norm(mem_o.m_rap))
    nl = float(np.linalg.norm(mem_o.m_len))
    finito = bool(np.isfinite(mem_o.m_rap).all() and np.isfinite(mem_o.m_len).all() and math.isfinite(mem_o.peso_mdl()))
    f5_ok = finito and nr <= mem_o.r_rap + 1e-9 and nl <= mem_o.r_len + 1e-9
    det.append(f"F5 outliers 100×: ||M_rap||={nr:.3f}≤{mem_o.r_rap}, ||M_len||={nl:.3f}≤{mem_o.r_len}, finito={finito}")

    # F6: inactividad jamás activa espontáneamente w_t > 0 desde B_t <= 0 (O6)
    mem_in = _MemoriaSolomonoffSim()
    mem_in.m_rap[:] = 0.5
    mem_in.delta_l = mem_in._complejidad_bits() - 0.5
    w_antes_in = mem_in.peso_mdl()
    mem_in.decaer(48.0)
    w_desp_in = mem_in.peso_mdl()
    f6_ok = w_antes_in == 0.0 and w_desp_in == 0.0
    det.append(f"F6 inactividad 48h (O6): w_antes={w_antes_in:.4f}, w_después={w_desp_in:.4f}")

    ok = f1_ok and f2_ok and f3_ok and f4_ok and f5_ok and f6_ok
    return ok, det


# ---------------------------------------------------------------- G. Adaptador de régimen por modelo (FiLM sobre JEPA)
class AdaptadorRegimenSim:
    """Misma aritmética que `src/oop/adaptador_regimen.rs`."""

    def __init__(self, clases: int = 4, rasgos: int = 18):
        self.sesgo, self.evidencia = np.zeros((clases, rasgos + 1)), 0.0

    @staticmethod
    def _softmax(l: np.ndarray) -> np.ndarray:
        e = np.exp(l - l.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def peso(self) -> float:
        return 1.0 / (1.0 + math.exp(-self.evidencia))

    def adaptada(self, base: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self._softmax(np.log(np.maximum(base, 1e-12)) + np.c_[x, np.ones(len(x))] @ self.sesgo.T)

    def mezclar(self, base: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self.peso() * self.adaptada(base, x) + (1 - self.peso()) * base

    def aprender(self, base: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
        i, a = np.arange(len(y)), self.adaptada(base, x)
        self.evidencia += (np.log(np.maximum(a[i, y], 1e-6)) - np.log(np.maximum(base[i, y], 1e-6))).sum() / 6.0
        w = 0.98 * self.peso() + 0.02 * 0.5
        self.evidencia = math.log(w / (1 - w))
        grad = (np.eye(a.shape[1])[y] - a).T @ np.c_[x, np.ones(len(x))]
        self.sesgo = np.clip(self.sesgo * 0.98 + 0.05 / math.sqrt(len(y)) * grad, -2, 2)


def verificar_G(seed: int = 3, tareas: int = 200):
    """G1 identidad exacta sin aprender; G2 gana si el modelo tiene un sesgo propio; G3 no pierde si la red ya es
    exacta; G4 no pierde contra un adversario que invierte el sesgo en cada tarea (sin la mezcla sí pierde);
    G5 la mezcla nunca pierde más que el promedio ponderado de sus dos partes (Jensen)."""
    rng = np.random.default_rng(seed)
    det, jensen = [], True

    def corre(sesgo_de):
        nonlocal jensen
        m, pb, pa, pm = AdaptadorRegimenSim(), 0.0, 0.0, 0.0
        for q in range(tareas):
            x, l = rng.random((30, 18)), rng.normal(size=(30, 4))
            base, real = m._softmax(l), m._softmax(l + sesgo_de(q))
            y = np.array([rng.choice(4, p=p) for p in real])
            i, a, mez, w = np.arange(30), m.adaptada(base, x), m.mezclar(base, x), m.peso()
            if q == 0:
                assert np.allclose(mez, base, atol=1e-12)  # G1
            lb, la, lm = (-np.log(p[i, y]).sum() for p in (base, a, mez))
            jensen &= lm <= w * la + (1 - w) * lb + 1e-9
            pb, pa, pm = pb + lb / tareas, pa + la / tareas, pm + lm / tareas
            m.aprender(base, x, y)
        return pb, pa, pm

    for nombre, f, limite in (
        ("G2 sesgo propio", lambda q: np.array([-1.0, 0, 0, 1.0]), -2.0),
        ("G3 red exacta", lambda q: np.zeros(4), 0.1),
        ("G4 adversario", lambda q: np.array([-3.0, 0, 0, 3.0]) * (1 if q % 2 else -1), 0.1),
    ):
        b, a, m = corre(f)
        ok = m - b <= limite
        det.append(f"{nombre}: red {b:.2f}, solo adaptada {a:.2f}, mezcla {m:.2f} (exceso {m - b:+.2f}) {'ok' if ok else 'MAL'}")
        jensen &= ok
    det.append("G5 cota de Jensen en cada tarea")
    return bool(jensen), det


# ---------------------------------------------------------------- H. Grupo de control de la memoria de experiencia
def _exposicion(pc: float, ps: float, tareas: int, corridas: int, seed: int, piso: float = 0.1,
                margen: float = 0.02, gamma: float = 0.95, cambio: float | None = None):
    """Misma regla que `src/oop/control_memoria.rs`: fracción de tareas que ven la lección en las últimas 50.
    `pc` y `ps`: tasa de tareas bien con y sin ella. Con `cambio`, a mitad de camino `pc` pasa a ese valor."""
    r = np.random.default_rng(seed)
    n, k = np.zeros((2, corridas)), np.zeros((2, corridas))
    visto = np.zeros(tareas)
    for t in range(tareas):
        p_con = cambio if cambio is not None and t >= tareas // 2 else pc
        u = r.random(corridas)
        a, b = (r.beta(1 + k[i], 1 + np.maximum(n[i] - k[i], 0)) for i in (0, 1))
        s = np.where(u < piso, True, np.where(u < 2 * piso, False, a > b + margen))
        y = r.random(corridas) < np.where(s, p_con, ps)
        for i, rama in enumerate((s, ~s)):
            n[i] = np.where(rama, gamma * n[i] + 1, n[i])
            k[i] = np.where(rama, gamma * k[i] + y, k[i])
        visto[t] = s.mean()
    return float(visto[-50:].mean())


def verificar_H(seed: int = 11, tareas: int = 150, corridas: int = 1500):
    """H1 lo que ayuda se muestra casi siempre; H2 lo que estorba casi nunca; H3 acertar mucho sin mejorar la base no
    basta; H4 nunca cuesta más de 5 puntos frente a mostrar siempre, y rinde más cuando la lección estorba;
    H5 si una lección deja de servir, sale."""
    ok, det = True, []
    for nombre, pc, ps, bajo, alto in (("H1 ayuda (0,86 / 0,60)", .86, .60, .75, .91), ("H2 estorba (0,60 / 0,86)", .60, .86, .09, .20),
                                       ("H3 da igual (0,86 / 0,86)", .86, .86, .25, .50)):
        e = _exposicion(pc, ps, tareas, corridas, seed)
        con, siempre = e * pc + (1 - e) * ps, pc
        bien = bajo <= e <= alto and con >= siempre - 0.05
        ok &= bien
        det.append(f"{nombre}: la ve el {e:.0%}; tareas bien {con:.3f} contra {siempre:.3f} mostrándola siempre {'ok' if bien else 'MAL'}")
    e = _exposicion(.86, .60, 2 * tareas, corridas, seed, cambio=.35)
    ok &= e < 0.35
    det.append(f"H5 deja de servir a mitad de camino: al final la ve el {e:.0%} {'ok' if e < 0.35 else 'MAL'}")
    return bool(ok), det


# ---------------------------------------------------------------- I. Margen de la ventana chica (32K)
def _turnos_reales(db_path):
    """Por pedido al motor: tokens de entrada, tokens escritos y lo que suman a la conversación sus pasos."""
    import json as _j
    import sqlite3 as _s
    turnos = []
    for tipo, cont in _s.connect(f"file:{db_path}?mode=ro", uri=True).execute(
            "select tipo, contenido from eventos where tipo in ('decision','herramienta','fallo_herramienta') order by id"):
        v = _j.loads(cont)
        if tipo == "decision":
            a = v.get("ajuste_modelo") or {}
            if a.get("entrada_reportada") is not None:
                turnos.append({"entrada": a["entrada_reportada"], "salida": a.get("salida_reportada") or 0, "pasos": []})
        elif turnos:
            args = len(_j.dumps(v.get("argumentos") or {}, ensure_ascii=False).encode())
            res = len(str(v.get("salida") or v.get("error") or "").encode())
            # Ajuste por mínimos cuadrados sobre estas mismas corridas: R² 0,975 contra lo que midió el motor.
            turnos[-1]["pasos"].append(.257 * args + .278 * res + 131)
    return turnos


def _con_umbral(turnos, umbral):
    """Repite la corrida retirando tres cuartos al pasar `umbral`: (retiros, pasos a la vista, entrada más grande)."""
    base = turnos[0]["entrada"]
    pasos = [(t + 63 / len(x["pasos"]), k) for k, x in enumerate(turnos) for t in x["pasos"]]
    inicio, previa, retiros, vista, mayor = 0, base, 0, [], 0
    for k in range(len(turnos)):
        hechos = sum(1 for _, turno in pasos if turno < k)
        if hechos - inicio >= 4 and previa > umbral:
            inicio += max(1, (hechos - inicio) * 3 // 4)
            retiros += 1
        # La especificación (primer paso) queda fijada, y lo retirado deja un resumen de una línea por paso.
        resumen = pasos[0][0] + 138 + 26 * inicio if inicio else 0
        previa = base + resumen + sum(t for t, _ in pasos[inicio:hechos])
        mayor = max(mayor, previa)
        vista.append(hechos - inicio)
    return retiros, sum(vista) / len(vista), mayor


def verificar_I():
    """I1 el umbral nuevo deja la reserva completa de salida tras un turno del p95; I2 el turno más grande y la salida más
    larga caben juntos; I3 sobre las corridas reales hay al menos un tercio menos de retiros, más pasos a la vista y
    espacio para la salida más larga."""
    ventana, salida, crece = 32_768, 8_700, 4_000
    umbral = lambda margen: max(4_000, min(ventana * 75 // 100, ventana - margen))  # noqa: E731
    viejo, nuevo = umbral(10_000 + salida), umbral(crece + salida)
    ok, det = (viejo, nuevo) == (14_068, 20_068), [f"I0 umbral con 32K: {viejo} antes, {nuevo} ahora"]
    corridas = [_turnos_reales(f) for f in sorted((Path.home() / "ai/flint-ft/mejora-codigo-modelos/inkling-brevedad/resultados"
                                                   / "vivo-v5_2").glob("estado-*_glimmer-largas-?.sqlite"))]
    if not corridas:
        return bool(ok), det + ["sin las trazas en este equipo: solo se comprobó el umbral"]
    crecen = [sum(t["pasos"]) + 63 for c in corridas for t in c if t["pasos"]]
    p95, mayor = float(np.percentile(crecen, 95)), max(crecen)
    larga = max(t["salida"] for c in corridas for t in c if t["entrada"] >= 12_000)
    ok &= p95 <= crece and nuevo + mayor + larga <= ventana
    det.append(f"I1 un turno suma {p95:.0f} tokens en el p95 (reserva {crece}); I2 el mayor, {mayor:.0f}, y la salida más larga, "
               f"{larga}, dan {nuevo + mayor + larga:.0f} de {ventana}")
    antes, ahora = ([_con_umbral(c, u) for c in corridas] for u in (viejo, nuevo))
    suma = lambda r: (sum(x[0] for x in r), sum(x[1] for x in r) / len(r), max(x[2] for x in r))  # noqa: E731
    (r0, v0, _), (r1, v1, m1) = suma(antes), suma(ahora)
    ok &= r1 <= r0 * 2 / 3 and v1 > v0 and m1 + larga <= ventana
    det.append(f"I3 retiros {r0} -> {r1}; pasos a la vista {v0:.1f} -> {v1:.1f}; entrada más grande {m1:.0f}")
    return bool(ok), det


if __name__ == "__main__":
    total = True
    for nombre, f in (("A factor de Bayes descontado", verificar_A), ("B ley SNR Q8_0", verificar_B),
                      ("C CUSUM vs freno_v2 (sintético)", verificar_C),
                      ("C CUSUM vs freno_v2 (trazas reales)", verificar_C_real), ("D potencia e-values", verificar_D),
                      ("E compuerta MDL/BF habilidades y exploración", verificar_E),
                      ("F capa adaptativa Solomonoff/MDL dos relojes", verificar_F),
                      ("G adaptador de régimen por modelo", verificar_G),
                      ("H grupo de control de la memoria", verificar_H),
                      ("I margen de la ventana chica", verificar_I)):
        ok, det = f()
        total &= ok
        print(f"== {nombre}: {'VERIFICADO' if ok else 'NO VERIFICADO'}", flush=True)
        for d in det:
            print("   ", d, flush=True)
    sys.exit(0 if total else 1)
