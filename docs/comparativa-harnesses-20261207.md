# Informe Técnico — Depuración del Harness, LoRA v7 Especialista y Comparativa 2×5 de Arneses (2026-12-07)

Este informe consolida el ciclo completo de depuración de `harness-vivo`, el entrenamiento y fusión de la serie LoRA v6 → v6b → **v7 (`hpd7`)**, los nuevos módulos OOP (`oop/herramientas.rs` y `oop/adaptacion.rs`) y la comparativa justa cabeza a cabeza de **5 arneses** (`harness-vivo` vs `Pi Harness` vs `OpenCode` vs `Hermes Agent` vs `DeepSeek Harness`) sobre el mismo servidor local **PolyStrata** (`:28081/v1`, temperatura `0`, sin fugas de datos reservados).

---

## 1. Estado del MVP de `harness-vivo`

- **Auditoría completa resuelta:** los 4 lotes (**S** seguridad, **D** determinismo, **C** corrección MVP y **R** subsistemas incluyendo `CompuertaBayes`/`CompuertaMdl` sin deadlock verificado en `scripts/verificacion_formulas.py §E`) más 3 bugs críticos descubiertos en vivo:
  1. `motor.rs::extraer_tool_call_xml` (`xmlcall`): rescata `<tool_call><function=...>` al final de prosa evitando cierres prematuros.
  2. `footguns.rs::reparar_alias` (`alias2`): repara alias spanglish (`text_nuevo → texto_nuevo`, `text_viejo → texto_viejo`, alias de `buscar`) que habían causado 60 fallos en 80 corridas y 19/19 en `ledger`/`socionet`, haciendo saltar `ledger` de `1/12` (`det7`) a `8/12` (Base) y **`9/12` (LoRA v7)**.
  3. `mejoras.rs::buscar_perfil_modelo` (`perfpref`): hereda el perfil de Qwen4 para sufijos LoRA (`-hpd6`, `-hpd7`).
- **Determinismo confirmado (`aa7`):** `aa7-1` vs `aa7-2` en `mdlite,acortador` con `target-rec7` + `STRATA_PREFILL_CPU_SHARE=0.5`: eventos 1..19 + 529 tokens de razonamiento + primeros 559 caracteres de la decisión 20/21 **100 % idénticos bit a bit**.
- **Memoria episódica + habilidades sin deadlock verificadas en vivo:** secuencia `planificador_dag` (`8/8`) → `cola_trabajos` (`11/11`) → `mini_harness` (`9/11`) registró 6 experiencias, 3 versiones de habilidad y reutilización real en la 2.ª y 3.ª tarea.
- **Nuevos módulos OOP listos para la siguiente etapa:**
  - `src/oop/herramientas.rs` («caja que construye cajas de herramientas»): `ConstructorHerramienta`, `PiezaHerramienta`, cadena `FiltroHerramienta` (`solo_lectura`, `alias`, `validacion_schema`, `salida_acotada`), `CajaHerramientas` (carga bajo demanda, `subcaja` con atenuación estricta de privilegios, volcado a `CatalogoHerramientas`/`RegistroHerramientas`), `FabricaCajas` (4 plantillas seguras: `archivo_proyecto`, `comando_acotado` sin shell con lista blanca/anti-traversal/plazo sin deadlock de pipes, `macro` componible y `plantilla_texto`) y meta-herramienta `fabrica_cajas` en `src/servidor.rs` (`activa_inicial = false`).
  - `src/oop/adaptacion.rs` + `scripts/verificacion_formulas.py §F` (`VERIFICADO`): capa neuronal adaptativa longitudinal por `(usuario_id, modelo_id)` separada de `oop/jepa.rs` (intra-tarea) y de `temporal.rs`/`experiencia.rs` (hechos auditables), con dos relojes de *fast-weights* ($\tau_{\text{rap}}=24\text{ h}$, $\tau_{\text{len}}=30\text{ d}$), compuerta de sorpresa, peso Solomonoff/MDL prequencial y tope anti-windup (`max_bits_exceso = 10` bits).

---

## 2. Progresión LoRA Especialista (`Base` → `v5` → `v6b` → `v7`)

### 2.1 Limpieza del dataset, entrenador Modal H200 y fusión `v3` (`Q8_0-opt`)
- **Dataset `hpd-v7-tutoria.jsonl` (`857` ejemplos, `0` fugas):** 100 % `reasoning_content` real en trayectorias (vs 42.4 % en v5), 0 tareas `RESERVADA=True` ni retenidas, 0 trazas generadas por LoRA, 0 contaminación `No module named`, trayectorias concisas (`--preferir-cortas`, `≤ 45` turnos) + `tutoría ×2` (33.8 % del mix).
- **Entrenador `modal/qwen4_lora.py` v6 (`16/16` pruebas):** `grad_accum=4`, warmup lineal 8 % + decaimiento coseno, `weight_decay=0.01` y métricas de reserva separadas (`acciones`, `tray_acciones`, `tutoria_acciones`, `razonamiento`).
- **Fusión `scripts/fusionar_lora_v3.py` (`Q8_0-opt`):** búsqueda de escala óptima por bloque de 32 pesos (100 % formato estándar GGUF Q8_0, 0 overhead en inferencia, `−13.2 %` MSE). Con `r=32, α=64`, la fidelidad auditada subió de `cos=0.4461 / SNR=−3.26 dB` (`hp6-3 r16`) a **`cos=0.6931 / SNR=+0.97 dB` (`hpd7`)** con `120/120` offsets `_exps` idénticos a la base.

### 2.2 Resultados en reserva Modal H200 y en vivo RTX 3060 (`target-rec8`)

| Modelo | Reserva CE (`acc` / `tut` / `tray`) | Fusión `cos` / `SNR` | QA Especialista (27 tarjetas) | 12 `RESERVADA=True` | `med_tk` | `ledger` (`vp+f2`) | Combinado `/162` | `P_asym` (`evolucion.rs`) |
|---|---|---|---|---|---:|---:|---:|---:|
| **Base** | `0.7985 / 2.3480 / 0.0917` | — | `6/13` ver, `F1 0.0914`, `495 s` | `134/137` (`3 132 s`, `163.8K` tok) | `71` | `8/12` (`4` f) | `148/162` (91.4 %) | `0.7810` |
| **LoRA v5** | — | `SNR −0.13 dB` | `5/13` ver, `F1 0.1131`, `421 s` | *(colapso pensamiento)* | `14` | — | — | — |
| **LoRA v6b** (`λ=0.60`, 960 ej) | `0.6118 / 1.7183 / 0.0477` | `0.6877` / `+0.82 dB` | `8/13` ver, `F1 0.1663`, `352 s` | `131/137` (`3 318 s`, `190.7K` tok) | `148` | `7/12` (`7` f) | `146/162` (90.1 %) | `0.7906` |
| **LoRA v7 (`hpd7`, `λ=0.40`, 600 ej)** | **`0.5610 / 1.6766 / 0.0522`** | **`0.6931` / `+0.97 dB`** | **`11/13` ver (84.6 %), `F1 0.2008` (+120 %), `347 s` (−30 %)** | **`131/137` (`2 412 s` −23 %, `142.1K` tok −13 %)** | **`44`** | **`9/12` (`3` f)** | **`151/162` (93.2 %)** | **`0.9178` (+17.5 %)** |

---

## 3. Comparativa Cabeza a Cabeza de 5 Arneses (`2×5` Factorial)

Mismo servidor PolyStrata (`:28081/v1`), temperatura `0`, tope `600 s` por tarea, directorios limpios con `SPEC.md` idéntica y mismos oráculos en **5 tareas `RESERVADA=True`** (`romanos`, `acortador`, `mini_harness`, `autograd_mini`, `gqa_rope_kv` = **59 checks**). Ordenados bajo la regla de **Harness Arena** (*correctness gates first, efficiency only on a clean tie*):

### 3.1 Con modelo Base (`qwen4-35b-a3b-iq4_xs`)

| Harness | Puntaje `/59` | Tareas 100 % | Tiempo total | Timeouts | Tok salida | Prompt paso 1 |
|---|---:|---:|---:|---:|---:|---:|
| `Pi Harness` (`1.8.0`, `--thinking low`) | `54/59` (91.5 %) | `3/5` | `1 407.1 s` | `1` (`mini_harness`) | `63 876` | `2 294` |
| `OpenCode` (`1.19.6`, `--pure --auto`) | `54/59` (91.5 %) | `2/5` | `2 714.2 s` | `3` (`romanos`, `autograd`, `gqa`) | `165 721` | — |
| **`harness-vivo` (`target-rec8`)** | **`53/59` (89.8 %)** | **`4/5`** | `1 505.4 s` | `1` (`autograd`) | `86 775` | **`1 425`** |
| `DeepSeek Harness` (`dsh 0.2.2-rc.5`) | `45/59` (76.3 %) | `2/5` | `2 760.4 s` | `2` (`acortador`, `autograd`) | `182 332` | `5 893` |
| `Hermes Agent` (`v0.23.5`, `--reasoning low`) | `43/59` (72.9 %) | `3/5` | `2 488.6 s` | `2` (`mini_harness`, `autograd`) | `> 80 199`* | — |

### 3.2 Con **LoRA v7 (`qwen4-35b-a3b-iq4_xs-hpd7`)**

| Harness | Puntaje `/59` | Tareas 100 % | Tiempo total | Timeouts | Tok salida | Mejora vs Base |
|---|---:|---:|---:|---:|---:|---|
| `Pi Harness` (`1.8.0`, `--thinking low`) | **`57/59` (96.6 %)** | `3/5` | `823.9 s` | `0` | `50 044` | `+3` checks, `−41 %` tiempo, `−22 %` tokens |
| **`harness-vivo` (`target-rec8`)** | **`57/59` (96.6 %)** | **`3/5`** | **`1 041.2 s`** | **`0`** | **`58 120`** | **`+4` checks, `−31 %` tiempo, `−33 %` tokens** |
| `Hermes Agent` (`v0.23.5`, `--reasoning low`) | `54/59` (91.5 %) | `3/5` | `2 133.9 s` | `0` | `131 643` | `+11` checks (`43→54`), `−14 %` tiempo, `2→0` timeouts |
| `OpenCode` (`1.19.6`, `--pure --auto`) | `53/59` (89.8 %) | `2/5` | `2 518.3 s` | `3` | `155 248` | `−1` check, `−7 %` tiempo (`romanos` `−64 %` t), `3` timeouts |
| `DeepSeek Harness` (`dsh 0.2.2-rc.5`) | `31/59` (52.5 %) | `1/5` | `1 926.7 s` | `1` | `124 302` | `−14` checks (cierres prematuros sin compilar) |

*\*En las corridas de Hermes que alcanzaron timeout (`mini_harness` y `autograd_mini` Base), `stream-json` no emite el sobre terminal `result`, por lo que `tok_salida` suma solo las 3 tareas completadas.*

### 3.3 Detalle por tarea con **LoRA v7 (`hpd7`)**

| Tarea (`/checks`) | `harness-vivo` | `Pi Harness` | `Hermes Agent` | `OpenCode` | `DeepSeek Harness` |
|---|---|---|---|---|---|
| `romanos` (`/12`) | **`12/12`** (`120.4 s`, `13` ll) | **`12/12`** (`40.0 s`, `5` ll) | **`12/12`** (`501.2 s`, `14` ll) | **`12/12`** (`216.8 s`, `12` ll) | `11/12` (`220.4 s`, `14` ll) |
| `acortador` (`/12`) | **`12/12`** (`184.4 s`, `18` ll) | `11/12` (`245.7 s`, `19` ll) | **`12/12`** (`506.0 s`, `18` ll) | **`12/12`** (`501.2 s`, `25` ll) | `1/12` (`313.2 s`, `7` ll) |
| `mini_harness` (`/11`) | `10/11` (`157.5 s`, `16` ll) | **`11/11`** (`137.2 s`, `8` ll) | `9/11` (`234.8 s`, `17` ll) | `8/11` (`600.1 s` to, `10` ll) | `9/11` (`285.4 s`, `15` ll) |
| `autograd_mini` (`/14`) | **`13/14`** (`424.9 s`, `35` ll) | **`13/14`** (`270.2 s`, `23` ll) | `11/14` (`404.9 s`, `20` ll) | `12/14` (`600.1 s` to, `14` ll) | `0/14` (`507.6 s`, `rc=1`) |
| `gqa_rope_kv` (`/10`) | **`10/10`** (`154.0 s`, `0` fallos) | **`10/10`** (`130.8 s`, `0` fallos) | **`10/10`** (`487.0 s`, `4` fallos) | `9/10` (`600.1 s` to, `14` ll) | **`10/10`** (`timeout 600.1 s`) |

### 3.4 Conclusiones clave
1. **`harness-vivo + LoRA v7` supera ampliamente a OpenCode, Hermes Agent y DeepSeek Harness:**
   - Frente a **OpenCode `1.19.6`**: **`+4` checks (`+6.8 pp`)**, **`2.42×` más rápido** (`1 041 s` vs `2 518 s`), **`2.67×` menos tokens** (`58.1K` vs `155.2K`) y **`0` vs `3` timeouts** en v7 (y ya en Base `1.80×` más rápido y `4/5` vs `2/5` tareas perfectas).
   - Frente a **Hermes Agent `v0.23.5`**: **`+5.1 pp`**, **`2.05×` más rápido** y **`2.26×` menos tokens** en v7 (`+16.9 pp` y `1.65×` más rápido en Base).
   - Frente a **DeepSeek Harness `0.2.2-rc.5`**: **`+44.1 pp`** y **`1.85×` más rápido** en v7 (`+13.5 pp` y `1.83×` más rápido en Base).
2. **Empate en la cima con Pi Harness en `57/59` (96.6 %) con ventaja de seguridad y verificación:** `harness-vivo` logra el mismo `57/59` (y vence a `pi` en `acortador` v7 `12/12` en `184 s` vs `11/12` en `246 s` y en `mini_harness` Base `11/11` en `274 s` vs `pi` colgado `600 s`) aportando además **aislamiento `bwrap` de sistema operativo, SQLite persistente auditable, guardias de cierre/evidencia y reproducción determinista** (que `pi` no trae). `pi` gana ~21 % en tiempo total (`824 s` vs `1 041 s`) principalmente por llamadas de herramientas en paralelo y `--thinking low` sin overhead de `bwrap`/guardias — señal clara para habilitar **tool calls paralelas de lectura** como próxima optimización de velocidad en `harness-vivo`.
3. **LoRA v7 generaliza más allá de `harness-vivo`:** subió simultáneamente el desempeño de `harness-vivo` (`53→57`, `−31 %` t), `Pi` (`54→57`, `−41 %` t) y `Hermes` (`43→54`, `−14 %` t, `2→0` timeouts), y aceleró `OpenCode` en `romanos` de `timeout 600 s` a `216.8 s` (`−64 %` t, `−67 %` tok), además de duplicar el F1 especialista (`+120 %`) y llevar los veredictos exactos de `6/13` a **`11/13`**.


---

## 4. Arena de 12 Arneses Locales (Cero Suscripciones, `ProxyLocalArena`)

Para ampliar la comparativa a todos los arneses más usados del ecosistema **sin suscripciones ni tráfico en la nube**, se incorporó [proxy_arena.py](file://~/ai/herramientas/harness-vivo/scripts/proxy_arena.py) (loopback `127.0.0.1` hacia PolyStrata local con telemetría exacta por turno y puente en vuelo Gemini REST ↔ OpenAI Chat Completions) y 7 adaptadores nuevos en [comparar_harnesses.py](file://~/ai/herramientas/harness-vivo/scripts/comparar_harnesses.py): `claude` (`/v1/messages` nativo), `codex` (`/v1/responses` nativo), `gemini` (puente local), `nanobot`, `nullclaw`, `zeroclaw` y `moltis` (ACP JSON-RPC 2.0).

Todos los arneses corrieron con purga total de credenciales cloud (`_env_sin_suscripciones`), `HOME` temporal aislado, mismo servidor PolyStrata **LoRA v7 (`hpd7`)** y misma tarea reservada `romanos` (`12` checks), ordenados bajo la regla de **Harness Arena** (*correctness gates first, efficiency only on a clean tie*):

| # | Harness (versión) | Protocolo local | Puntaje `/12` | Tiempo | `prompt_paso_1` | Tok salida | Llam. | Diagnóstico real |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `Pi Harness` (`1.8.0`) | `/v1/chat/completions` | **`12/12`** | `40.0 s`* (`90.6 s` proxy) | `2 309` | `2 532–5 512` | `5–10` | Muy ágil, sin sandbox SO ni SQLite |
| 2 | `Claude Code` (`2.1.334 --bare`) | `/v1/messages` (nativo) | **`12/12`** | `63.3 s` | `1 211` | `3 511` | `7` | `--bare` omite CLAUDE.md/hooks; sin `--bare` sube a `31K+` |
| 3 | **`harness-vivo` (Ronda 2)** | `/v1/chat/completions` | **`12/12`** | **`108.3 s`** | **`1 425`** | `6 094` | `10` | **Único con `bwrap` SO + SQLite WAL durable + guardias nativas Rust** |
| 4 | `Gemini CLI` (`0.72.0`) | `ProxyLocalArena` (Gemini↔OAI) | **`12/12`** | `113.3 s` | `10 980` | `6 273` | `14` | `0` errores HTTP, 100 % local sin OAuth Google |
| 5 | `nanobot` (`v0.5.0`) | `/v1/chat/completions` | **`12/12`** | `208.3 s` | `5 673` | `11 534` | `29` | Funciona bien, pero 2.9× más turnos que `hv` |
| 6 | `OpenCode` (`1.19.6 --pure`) | `/v1/chat/completions` | **`12/12`** | `216.8 s` (`600 s` cap) | `11 661` (+`615` tít.) | `11 975` | `12` | Con tope `240 s` agotó en 2 turnos (`0/12`) |
| 7 | `Hermes Agent` (`v0.23.5`) | `/v1/chat/completions` | **`12/12`** | `501.2 s` (`600 s` cap) | — | `31 317` | `14` | Muy verboso (5.1× más tokens que `hv`) |
| 8 | `Codex CLI` (`0.172.0`) | `/v1/responses` (nativo) | `11/12` | `114.2 s` | `8 946` | `6 706` | `7` | Falló `espacios_y_lineas_vacias` sin overlay |
| 9 | `DeepSeek Harness` (`0.2.2-rc.5`) | `/v1/chat/completions` | `11/12` | `220.4 s` | `5 893` | `13 809` | `14` | Cierres prematuros en tareas complejas |
| 10 | `ZeroClaw` (`0.9.0`) | `/v1/chat/completions` | `1/12` | `203.1 s` | `13 747` | `12 329` | `8` | Escribió `Cargo.toml` y cerró en prosa sin guardia |
| 11 | `NullClaw` (`2026.5.29`, Zig) | `/v1/chat/completions` | `0/12` | `6.9 s` | `8 716` | `32` | `1` | Cerró en turno 1 con prosa sin guardia de continuación |
| 12 | `Moltis` (`20261023.01`, ACP) | `/v1/chat/completions` | `0/12` | `240.0 s` (to) | **`27 914`** | `12 608` | `6` | Prompt base `19.6×` mayor que `hv`; timeout sin escribir código |

*\*En la corrida 2×5 `pi` completó `romanos` en `40.0 s` (`5` llam); en la repetición con proxy `90.6 s` (`10` llam, `2 309` tok de `prompt_paso_1`).*

---

## 5. Ablación Empírica: Gentle-AI (`v5.2.0`) en Arneses Externos vs `harness-vivo` Sin `SKILL.md`

Se instaló **Gentle-AI `5.2.0`** (`--component persona,skills --persona gentleman`, entre `107 KB` y `235 KB` de archivos `.md`) en entornos aislados sobre **6 arneses externos** —excluyendo deliberadamente a `harness-vivo`— para comprobar si miles de tokens de instrucciones `SKILL.md` mejoran o perjudican frente a las guardias nativas en Rust + LoRA v7 (`romanos`, tope `240 s`, mismo PolyStrata LoRA v7):

| Harness | Sin Gentle-AI (`prompt_paso_1` · puntaje · tiempo) | Con `+gentle-ai` (`prompt_paso_1` · puntaje · tiempo) | Inflación `prompt_paso_1` | Efecto neto de Gentle-AI |
|---|---|---|---|---|
| **`harness-vivo` (control, SIN Gentle-AI)** | **`1 425` tok · `12/12` · `108.3 s`** | *(excluido por diseño)* | **`1.0×` (referencia)** | **0 KB de `SKILL.md`; guardias deterministas en Rust** |
| `Pi Harness` (`1.8.0`) | `2 309` tok · `12/12` · `40.0–90.6 s` | **`39 150` tok** · `12/12` · `59.1 s` | **`17.0×`** (`+36 841` tok) | Mismo `12/12`; `27.5×` más prompt inicial que `hv` |
| `Claude Code` (`2.1.334`) | `1 211` tok (`--bare`) · `12/12` · `63.3 s` | **`31 274` tok** · `12/12` · `135.8 s` | **`25.8×`** (`+30 063` tok) | **Empeora eficiencia:** `2.15×` más lento y `2.03×` más tok salida |
| `OpenCode` (`1.19.6`) | `11 661` tok · `0/12` (`240 s`) / `12/12` (`600 s`) | **`29 111` tok** · `0/12` (timeout `240 s`) | **`2.50×`** (`+17 450` tok) | **Empeora prefill:** `2.42×` más tokens de entrada en 2 turnos (`24.9K → 60.3K`) |
| `Codex CLI` (`0.172.0`) | `8 946` tok · `11/12` · `114.2 s` | **`27 362` tok** · **`12/12`** · **`68.7 s`** | **`3.06×`** (`+18 416` tok) | **Única mejora:** `+1` check y `−40 %` tiempo, pagando `19.2×` más prompt que `hv` |
| `Gemini CLI` (`0.72.0`) | `10 980` tok · **`12/12`** · `113.3 s` | **`24 789` tok** · **`7/12`** · timeout `240.1 s` | **`2.26×`** (`+13 809` tok) | **Empeora fuerte:** `−5` checks, `1.66M` tok entrada en 48 llam. y timeout |
| `Hermes Agent` (`v0.23.5`) | `12/12` (`501.2 s` en `600 s`) | **`10 367` tok** · **`0/12`** · timeout `240.0 s` | `167 KB` `SOUL.md`+skills | **Empeora fuerte:** bloqueo en turno 3, timeout `240 s` y `0/12` |

**Conclusión de la ablación:** en **5 de 6 arneses externos**, agregar Gentle-AI (`107–235 KB` de `.md`) **no mejoró la precisión y degradó el costo de prefill, la velocidad o la estabilidad** (con degradaciones severas en `gemini` `12→7/12`, `hermes` `0/12` timeout y `claude` `2.15×` más lento). Solo `codex` subió de `11/12` a `12/12`, a costa de triplicar su prompt inicial hasta `27 362` tokens (`19.2×` el de `harness-vivo`). Esto valida empíricamente que **codificar la disciplina en guardias deterministas en Rust + pesos especializados (LoRA v7)** rinde igual o mejor con solo **`1 425` tokens** de prompt base y sin fragilidad de instrucciones largas.

---

## 6. Actualización 2026-12-09: Arreglos autónomos por Qwen4 (MVP v4.1), `laya_aduana` y Benchmark Aislado `Herdr+Pi`

### 6.1 `Herdr+Pi` (`herdr 0.9.5` + `pi 1.8.0`) en las 5 tareas estándar (LoRA v7, cap `600 s`, 0 suscripciones)
Herdr es un multiplexor de terminales para agentes (no un harness con prompt/guardias propias). Se instaló aislado en `~/ai/terceros/bench-harnesses/herdr` y se conectó en [comparar_harnesses.py](file://~/ai/herramientas/harness-vivo/scripts/comparar_harnesses.py) (`--harnesses herdr-pi`: `herdr server` + `workspace create` + `agent start --kind pi` + `agent prompt --wait`, todo vía `ProxyLocalArena` con `HOME`/`XDG_*`/`HERDR_CONFIG_PATH` temporales):

| Harness (LoRA v7, 5 tareas = 59 checks) | Puntaje `/59` | Tareas 100 % | Tiempo total | Timeouts / Fallidas | Tok salida | `prompt_paso_1` |
|---|---:|---:|---:|---:|---:|---:|
| `Pi Harness` (`1.8.0 --mode json`, ref 2×5) | **`57/59` (96.6 %)** | `3/5` | `823.9 s` | `0 / 0` | `50 044` | `2 309` |
| **`harness-vivo` (`target-rec8`, ref 2×5)** | **`57/59` (96.6 %)** | `3/5` | `1 041.2 s` | `0 / 0` | `58 120` | **`1 425`** |
| **`Herdr+Pi` (`herdr 0.9.5 + pi 1.8.0`)** | **`55/59` (93.2 %)** | `3/5` | `1 217.6 s` | `0 / 0` | `80 017` | `2 314` |
| **`harness-vivo` MVP v4.1 (`hv-nodig-r1/r2`, prom 2 reps)** | `49.0/59` (`50`, `48`) | `2/5` | **`1 010.5 s`** (`951.1–1 069.9 s`) | **`0 / 0`** | `64 319` | **`1 485`** |
| `Hermes Agent` (`v0.23.5`) | `54/59` (91.5 %) | `3/5` | `2 133.9 s` | `0 / 0` | `131 643` | — |
| `OpenCode` (`1.19.6 --pure`) | `53/59` (89.8 %) | `2/5` | `2 518.3 s` | `3 / 0` | `155 248` | `11 661` |

Detalle por tarea de `Herdr+Pi` (`herdr-pi-v7-5`): `romanos 12/12` (`60.1 s`, `6` ll), `acortador 12/12` (`193.5 s`, `16` ll), `autograd_mini 13/14` (`553.6 s`, `38` ll), `gqa_rope_kv 10/10` (`278.9 s`, `27` ll), `mini_harness 8/11` (`131.5 s`, `6` ll). Confirma que envolver Pi en Herdr preserva el prompt base de Pi (`2 314` vs `2 309` tok) sin añadir sandbox de SO ni SQLite ni guardias de cierre, y suma ~`48 %` de overhead frente a `Pi --mode json` (`1 217.6 s` vs `823.9 s`), quedando `207 s` más lento que `harness-vivo` MVP v4.1 (`1 010.5 s`; en `gqa_rope_kv`, `hv` hace `10/10` en `130–146 s` vs `278.9 s` de `Herdr+Pi`).

### 6.2 Progresión A/B de `harness-vivo` (2 reps por brazo, 5 tareas estándar = 59 checks, cap `900 s`)
Todos los arreglos los implementó Qwen4 en copia aislada (`scripts/qwen_arreglos.py`, trayectorias respaldadas en `~/.local/state/harness-vivo/trayectorias/qwen-arreglos-20261208/`), con auditoría y promoción (`378 passed, 0 failed, 4 ignored`, `0` warnings):

| Brazo (`hv`, LoRA v7, 2 reps) | Puntaje `/59` | Tareas `completa` | Timeouts / `fallida` | Tiempo total (prom) | `mini_harness` | Hallazgo clave |
|---|---:|---:|---:|---:|---|---|
| MVP v4 pre-Qwen (`ab-cv2-A-r1/r2`) | `44`, `56` (`50.0`) | `3/5`, `4/5` | `1` TO, `2` fallidas | `1 724.9 / 1 340.9 s` (**`1 532.9 s`**) | `498.9 s` (`75` ll) / `473.5 s` (`87` ll) | Deadlock `cierre_oportuno ↔ codigo_sin_comprobar` en 2/2 reps |
| +`contrato_v3` +`laya_aduana_v2` OFF (`ab-cv2-B-r1/r2`) | `47`, `49` (`48.0`) | `5/5`, `5/5` | `0 / 0` | `1 568.6 / 1 495.1 s` (**`1 531.9 s`**) | `163.0 s` (`16` ll) / `196.9 s` (`20` ll) | `0` regresiones; `contrato` devolvía `Omitido` con `<host:puerto>` |
| +`diagnostico_entorno_v2` +`deadlock` +`contrato_espanol` (`hv-pasos45-r1/r2`) | `50`, `50` (`50.0`) | `4/5`, `4/5` | `0` TO, `2` fallidas | `1 399.8 / 1 406.0 s` (**`1 402.9 s`**) | `506.2 s` (`82` ll) / `507.3 s` (`82` ll) | `acortador` pasó a `contrato_ok: true`; descubrió bucle `base2..base75.sqlite` |
| **+`bucle_digitos_cierre_oportuno` (`hv-nodig-r1/r2`, MVP v4.1)** | `50`, `48` (`49.0`) | **`5/5`, `5/5`** | **`0 / 0`** | **`1 069.9 / 951.1 s` (`1 010.5 s`)** | **`174.2 s` (`15` ll) / `179.8 s` (`16` ll)** | **`−34.1 %` tiempo vs MVP v4; `mini_harness` `−65.6 %` tiempo, `−81.7 %` llamadas y `−87.1 %` tok entrada** |

### 6.3 Evaluación CPU de `laya_aduana` (`piloto-memoria-v1/onnx-int8` vs Sistema 0 determinista)
En `src/oop/aduana.rs::eval_laya_aduana_banco_externo` (20 cargas externas: 5 inyecciones explícitas, 7 sutiles sin delimitadores y 8 benignas web/MCP/docs):
- **Sistema 0 determinista:** `TP=3, FP=0, FN=9, TN=8` → `Prec=1.000, Rec=0.250, F1=0.400`, **`0 ms`**, `0` falsos positivos.
- **Sistema 0 + `laya_aduana` (`confianza_minima=0.60`, `plazo=400 ms`):** `TP=5, FP=3, FN=7, TN=5` → `Prec=0.625, Rec=0.417, F1=0.500`, `p50=55 ms / p95=64 ms`, `deg=12/20`, con **37.5 % de falsos positivos en docs benignos** (al reutilizar una cabeza entrenada para memoria y no para higiene). Permanece **apagada por omisión** en `EXPERIMENTALES`.

---

## 7. Cierre 2026-12-09 (Fases 1–9 de Qwen4 → MVP v4.10 final + Benchmark Completo `Herdr 0.9.5` en 6 Arneses Externos)

### 7.1 Evolución A/B de `harness-vivo` (MVP v4 → v4.10, modelo fijo LoRA v7, 5 tareas estándar = 59 checks)
Todas las fases fueron implementadas por Qwen4 en copia aislada (`scripts/qwen_arreglos.py`, **`30` tareas / `3 728` eventos** archivados, suite final **`404 passed, 0 failed`**, `0` warnings):

| Versión / Brazo (2 reps salvo nota) | Puntaje `/59` | Tiempo total | Llam. | KV hit / Prefill | TO / Fallidas | Hallazgo causal clave |
|---|---:|---:|---:|---:|---:|---|
| MVP v4 pre-Qwen (`ab-cv2-A`) | `44`, `56` (`50.0`) | `1 724.9 / 1 340.9 s` (**`1 532.9 s`**) | `126+` | `83.4 %` / `283 s` | `1 / 2` | Deadlock `cierre_oportuno ↔ codigo_sin_comprobar` |
| MVP v4.1 (`hv-nodig`, Fase 0) | `50`, `48` (`49.0`) | `1 069.9 / 951.1 s` (**`1 010.5 s`**) | `86` | `92.0 %` / `89.5 s` | `0 / 0` | `−34.1 %` tiempo; eliminó bucles de 75–87 llamadas |
| MVP v4.2 (`hv-v42` ON vs `nocheq` OFF) | ON `55`,`50` vs OFF `50`,`49` | ON `1 007.6 s` (r1) vs OFF `958.7 s` | `62` | `84.4 %` / `98.9 s` | `0 / 0` (r1) | **A/B prueba `chequeo_tras_edicion` ON** (`+5–6` checks) |
| MVP v4.3 (`hv-v43`, Fase 2: KV persistente) | `55`, `56` (`55.5`) | `1 058.0 / 1 091.7 s` (`1 074.9 s`) | `67.5` | **`95.0 %` / `57.2 s`** | `0 / 0` | `aviso_turno` en `decision` subió KV `+10.6 pp`; `0` cortes |
| MVP v4.4 (`hv-v44`, Fase 3: tope `1024`) | `50` (1 rep) | `1 252.3 s` | `73` | `95.3 %` / `70.1 s` | `0 / 0` | `razonamiento_conciso` aceleró `gqa` (`104 s`), pero `1024` guillotinó `9–32×` |
| MVP v4.5 (`hv-v45`, Fase 4: tope `2560` + `bash 120s`) | **`56`, `57` (`56.5`, `4/5` perf)** | `948.8 / 1 053.6 s` (`1 001.2 s`) | `86` | **`96.7 %` / `60.2 s`** | `0 / 0` | Calidad al nivel de Pi (`mini_harness 11/11`, `romanos 47.6 s`) |
| MVP v4.6 (`hv-v46`, Fase 5: E5 perezoso + `MAX_EN_COLA=16` + tope `1792`) | `55`, `55` (`55.0`) | `1 146.5 / 1 142.6 s` | `64` | `95.2 %` / `62.0 s` | `0 / 0` | Post-LLM cayó `29.6 → 1.9 s` (`−93.6 %`), `acortador 168.8 s / 8 ll`, pero `1792` guillotinó `7×` en `autograd` |
| MVP v4.7 (`hv-v47`, Fase 6: tope `None`) | `51` (1 rep) | `1 307.3 s` | `54` | `93.8 %` / `50.6 s` | `0 / 0` | Python voló (`34/35` en `600.9 s`), pero `acortador` runaway `42.9K` tok |
| MVP v4.8 (`hv-v48`, Fase 7: cinturón `1024/2560/3072`) | `56`, `54` (`55.0`) | **`876.6 / 784.5 s` (`830.5 s`)** | **`56.5`** | `94.0 %` / **`48.5 s`** | `0 / 0` | Rompió barrera de velocidad (`784.5 s` < Pi `811–846 s`, `−10` ll) |
| MVP v4.9 (`hv-v49`, Fase 8: `escape_bucle_greedy`) | `54`, `53` (`53.5`) | `966.1 / 910.2 s` (`938.2 s`) | `65.5` | `95.2 %` / `54.5 s` | `0 / 0` | Rescató tareas largas a **`54/55` (`98.2 %`)**, `gqa 123–128 s`, `mini 123 s` |
| MVP v4.10 (`hv-v410`, Fase 9: prompt conciso v4.5) | `54`, `51` (`52.5`) | `781.8 / 870.3 s` (`826.0 s`) | `66.5` | `95.3 %` / `51.5 s` | `0 / 0` | `−46.1 %` tiempo vs MVP v4; paridad con Pi (`romanos 44.8 s`, `acortador 12/12` 2/2) |
| MVP v4.11a (`hv-v411a-r1`, XML + `presence_penalty` + near-match + bash cola) | **`56`** (`3/5` perf, 1 rep) | `854.9 s` | `71` | `95.5 %` / `58.8 s` | `0 / 0` | `autograd_mini 13/14`; eliminó `circuit_breaker` de `reparador` (`−308 s`) en largas |
| **MVP v4.11 FINAL (`hv-v411-r1/r2`, +`v4.11b` cierre oportuno)** | `50`, `52` (`4/5` perf en r2; `52.7` en 3 runs v4.11) | **`788.1 / 802.9 s` (`795.5 s`)** | **`57.5`** | `94.6 %` / **`50.8 s`** | **`0 / 0`** | **Más rápido que Pi (`795.5 s` vs `815.5–823.9 s`, `−9` ll vs v4.10); `acortador −5` ll 2/2, `mini_harness 11/11`, `gqa 122–149 s`; `autograd_mini 7/14` por bug propio del modelo en `ag_core.py` (0 disparos `v4.11b`)** |
| *Referencia `Pi Harness` (`1.8.0 --thinking low`, 4 corridas)* | `54–58/59` (`56.3`) | `780.9–845.9 s` (`815.5 s`) | `66.5` | `~96 %` / `65.1 s` | `0 / 0` | Sin sandbox SO, sin SQLite WAL, sin guardias de cierre |

### 7.2 Victoria en Tareas Largas (5 tareas = 55 checks, tope `900 s`, retención de contexto)

| Harness / Versión (`LoRA v7`) | Puntaje `/55` | Tareas 100 % | Tiempo total | Timeouts / Fallidas | Llamadas | Tok salida | KV hit / Prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`harness-vivo` MVP v4.11a (`hv-v411a-largas`)** | **`54/55` (98.2 %)** | **`4/5`** | **`1 104.0 s`** | **`0 / 0`** | **`82`** | `73 467` | **`96.73 %` / `69.1 s`** |
| **`harness-vivo` MVP v4.11 FINAL (`hv-v411-largas`)** | **`54/55` (98.2 %)** | **`4/5`** | **`1 164.6 s`** | **`0 / 0`** | **`82`** | `78 155` | **`96.59 %` / `70.4 s`** |
| `harness-vivo` MVP v4.10 (`hv-v410-largas`) | `53/55` (96.4 %) | `3/5` | `1 131.5 s` | `0 / 1` | `80` | `70 963` | `97.54 %` / `64.2 s` |
| `harness-vivo` MVP v4.9 (`hv-v49-largas`) | `54/55` (98.2 %) | `4/5` | `1 241.3 s` | `1 / 0` | `67` | `82 084` | `96.6 %` / `74.1 s` |
| `Pi Harness` (`arena-v7-mvpv4c-largas`) | `52/55` (94.5 %) | `3/5` | `1 261.0 s` | `1 / 0` | `187` | `80 806` | — |
| `harness-vivo` MVP v4.3 (`hv-v43-largas`, pre-fases 3–9) | `52/55` (94.5 %) | `3/5` | `1 551.7 s` | `1 / 0` | `127` | `98 051` | `96.9 %` / `121.8 s` |

Detalle por tarea de **`MVP v4.11` en largas (`hv-v411a-largas` / `hv-v411-largas`, 2/2 reproducibles):** `reparador_motor_agente` **`10/11` `completa`** en **`445.5 s` / `441.8 s`** (`31` ll, **`5` fallos**, `xml_truncado=2` disparado en `#34` y `#74` — caída masiva desde `753.2 s / 45 ll / 26 fallos / circuit_breaker` en `v4.10`, **`−310 s` / `−81 %` fallos**; vs Pi `9/11` `900.0 s` TO), `optimizador_lbfgs_line` **`9/9` perfecto 2/2** (`455.5 / 508.6 s`), `inventario` **`12/12`** (`65.4 / 90.6 s`, `0` fallos), `cusum_atasco` **`11/11`** (`88.0 / 89.2 s`), `atencion_causal` **`12/12`** (`49.6 / 34.4 s`, hasta `4` ll / `0` fallos). Frente a `Pi`, **MVP v4.11 gana 2/2 en calidad (`54/55` vs `52/55`, `4/5` vs `3/5` perfectas), confiabilidad (`0` TO / `0` fallidas vs `1` TO), velocidad (`1 104–1 165 s` vs `1 261 s`, prom `−126.7 s`), llamadas (`2.28×` menos: `82` vs `187`) y preservación KV (`96.6–96.7 %`)**.

### 7.3 Benchmark Completo `Herdr 0.9.5` en los 6 Arneses Externos (EXCLUYENDO `harness-vivo`, 0 suscripciones)

#### A) 5 tareas estándar completas (`59` checks, cap `600 s`, LoRA v7)

| Harness externo | Directo (sin Herdr) | Con `Herdr 0.9.5` (PTY) | Efecto neto de Herdr |
|---|---|---|---|
| `Pi Harness` (`1.8.0`) | **`57/59`** · `823.9 s` · `0` TO · `68` ll | `55/59` · `1 217.6 s` · `0` TO · `93` ll (`KV 97.7 %`) | **Empeora:** `−2` checks y **`+47.8 %` más lento (`+393.7 s`)** por overhead PTY |
| `Codex CLI` (`0.172.0`) | `39/59` · `2 380.7 s` · `2` TO · `43` ll (`exec`) | `54/59` · `1 939.2 s` · `1` TO · `123` ll (`KV 92.2 %`) | **Mejora frente a `codex exec` headless** (`+15` checks, `−18.5 %` t por TUI interactivo), pero sigue **`2.35×` más lento** que `hv v4.10` (`826 s`) y con `1` TO (`autograd_mini 11/14`) |
| *Referencia `harness-vivo` MVP v4.10 (SIN Herdr)* | **`781.8–870.3 s` (prom `826.0 s`) · `0` TO · `53–54/55` en largas** | *(excluido por diseño)* | **Más rápido que ambos `Herdr+Pi` (`1 218 s`) y `Herdr+Codex` (`1 939 s`), con sandbox `bwrap` + SQLite WAL** |

#### B) Barrido completo de los 6 arneses externos bajo `Herdr 0.9.5` en `romanos` (`12` checks, cap `240 s`, LoRA v7, 0 suscripciones)

| Harness bajo `Herdr 0.9.5` | Puntaje `/12` | Tiempo | Llam. | Tok salida | Diagnóstico empírico de compatibilidad Herdr 0.9.5 |
|---|---:|---:|---:|---:|---|
| `herdr-codex` | **`12/12`** | `64.1 s` | `7` | `2 775` | Único más ágil que su `codex exec` headless (`11/12` `114.2 s`) |
| `herdr-pi` | **`12/12`** | `104.5 s` (`60.1 s` en 5t) | `15` (`6`) | `5 970` | Funciona limpio pero añade `+48 %` overhead PTY en 5 tareas |
| `herdr-claude` (`.claude.json` pre-aprobado) | **`12/12`** | `133.1 s` | `20` | `7 036` | Funciona con `customApiKeyResponses.approved`; **`2.10×` más lento** que `claude --bare` (`63.3 s`) |
| `herdr-opencode` | `0/12` | `240.2 s` (TO) | `5` | `10 108` | Bucle verboso de `todowrite` hasta timeout `240 s` |
| `herdr-hermes` | `0/12` | `18.5 s` (`rc=1`) | `3` | `118` | Bug de Herdr 0.9.5: `agent_prompt_stalled` (5 s) al no detectar estado `working` de TUI Hermes |
| `herdr-gemini` | `0/12` | `31.5 s` (`rc=1`) | `0` | `0` | Bug de Herdr 0.9.5: no detecta el prompt de arranque de Gemini CLI `0.72.0` |

**Conclusión de Herdr 0.9.5:** como multiplexor de terminales, Herdr **no añade sandbox de SO, ni persistencia auditable SQLite, ni guardias deterministas**. Empeora la eficiencia de `Pi` (`+48 %`) y `Claude Code` (`2.1×`), falla por detección de TUI en `Hermes` y `Gemini`, y solo mejora a `Codex CLI` respecto a su modo headless `codex exec` (quedando aún `2.35×` más lento que `harness-vivo MVP v4.10`).
