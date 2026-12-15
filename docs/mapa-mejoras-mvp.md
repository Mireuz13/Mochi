# Mapa de mejoras del harness por modelo y propuesta de MVP (2026-12-04)

Fuente: cribados con KvLite y MdLite (12 comprobaciones cada una, tope 20 min), N = MVP v2 de `target-dev`
(`documento_control`, `guia_corte_honesta`, `contrato_http`, `nucleo_jepa`, `circuit_breaker`,
`escritura_validada`). Tabla viva: `python3 ~/.cache/harness-vivo/resumir_multimodelo.py <rep>`.

## 1. Datos

### Inkling 2 Mini IQ3_XXS base y Gemma 4 26B-A4B (fase B acumulativa, 3 reps; `~/.cache/harness-vivo/fase-b-resumen.md`)

| Paso | Inkling (kvlite · mdlite, 3 reps) | Gemma 4 | Lectura |
|---|---|---|---|
| N0 = 3 mejoras base | 35/36 · 32/36 = 67/72 | 17/72 | referencia |
| + `nucleo_jepa` | 36/36 · 36/36 = 72/72 | 18/72 | aporta en Inkling (+5, 6/6 perfectas); neutro en Gemma |
| + `circuit_breaker` (aborto a 6) | 26/36 · 36/36 = 62/72 | 18/72 | neutro; el aborto a 6 mató SocioNet → umbral 12 |
| + `escritura_validada` | sin 3 reps | — | sin efecto medible dentro de una tarea (no dispara) |
| + `footguns` (fase A) | 23/24 | 2/24 | descartada entonces; corregida después |

### Qwen4-35B-A3B IQ4_XS (fase A multimodelo, 1 rep; reps 2-3 en curso)

| Variante | kvlite | mdlite | total | pasos (kv · md) |
|---|---|---|---|---|
| N | 10/12 | 11/12 | 21/24 | 36 · 37 |
| N + `footguns` | 12/12 | 12/12 | 24/24 | 28 · 34 |
| N − `documento_control` | 12/12 | 12/12 | 24/24 | **18 · 21** (~4 min) |
| N − `guia_corte_honesta` | 12/12 | 12/12 | 24/24 | 31 · 32 |
| N − `escritura_validada` | 12/12 | 11/12 | 23/24 | 33 · 42 |
| N − `nucleo_jepa` | 12/12 | 11/12 | 23/24 | 35 · 27 |
| N − `contrato_http` | 12/12 | 10/12 | 22/24 | 51 · 36 |
| N − `circuit_breaker` | 12/12 | 9/12 | 21/24 | 29 · 35 |

### MiniCPM5-15B-A2.5B

Integración arreglada el 2026-12-04 (stop ids del servidor). Primer dato: KvLite 1/12 en 20 min, 64 llamadas:
el modelo queda en el piso de estas tareas, así que su señal para elegir mejoras será débil. Fase A en curso.

## 2. Lectura provisoria (se confirma con las reps 2-3 de Qwen4)

| Mejora | Inkling | Gemma | Qwen4-35B | Estado provisorio |
|---|---|---|---|---|
| `contrato_http` | 12/12 solo (cribado viejo) | — | quitarla baja MdLite | **mantener** |
| `circuit_breaker` (aviso 3/5, aborto 12/10) | neutro | neutro | quitarla baja MdLite | **mantener** (aborto suave) |
| `nucleo_jepa` | **+5** | neutro | quitarla: −1 | **mantener** |
| `guia_corte_honesta` | 12/12 solo | — | sin efecto | mantener (sin costo visible) |
| `escritura_validada` | no dispara | no dispara | sin efecto | **neutra**: decidir con tareas multi-tarea |
| `documento_control` | 12/12 solo | — | **duplica los pasos**, sin mejora | **por modelo**: apagar en Qwen4 si las reps lo confirman |
| `footguns` (corregido) | — | — | 24/24 | candidata a entrar si las reps lo confirman |

Hallazgo transversal: Gemma 4 y MiniCPM5 fallan por razones del modelo (declarar la tarea terminada sin estarlo,
`editar_archivo` con texto viejo inexistente, `cargo init` con nombre equivocado), no por las mejoras. Lo que más les
ayudaría está fuera de los interruptores actuales: freno mecánico a la parálisis de lectura, compuerta de cierre que
no acepte "listo" con comprobaciones en rojo, y reparación de `editar_archivo` (backlog).

## 3. Propuesta de MVP (pendiente de las reps 2-3)

- Núcleo para todos los modelos: `contrato_http`, `circuit_breaker` (umbral 12), `nucleo_jepa`, `guia_corte_honesta`.
- Por modelo (perfil del harness, `harness-adaptacion-por-modelo`): `documento_control` encendido en Inkling, apagado
  en Qwen4-35B si se confirma el ahorro de pasos sin pérdida.
- Neutras fuera del núcleo hasta tener una medición que las distinga: `escritura_validada`.
- Candidata: `footguns` corregido.

## 4. Siguiente etapa: entrenar harness y modelo juntos

Plan (no se lanza GPU sin confirmación del usuario):
1. Datos: las trazas SQLite de todos los cribados (cuatro modelos, todas las variantes) → tripletas
   (contexto, documento de control, acción verificada) con su resultado del juez. Excluir TinyQuery.
2. Harness: reentrenar las cabezas (`nucleo_jepa`, cabeza Laplace) con trazas de los cuatro modelos y validar en
   trazas no vistas, contra la línea base de la clase mayoritaria.
3. Modelo: LoRA estilo Harness Policy Distillation sobre las acciones verificadas, en Modal (A100/H100, costo
   estimado antes de lanzar), empezando por el modelo que más gane con el harness.
4. Ciclo: cribado corto antes y después, mismo N, 3 reps.

## 5. Qwen4-35B con 3 repeticiones (2026-12-04, 09:42)

| Variante | rep 1 | rep 2 | rep 3 | total /72 | vs N |
|---|---|---|---|---|---|
| N | 21 | 22 | 24 | 67 | — |
| N − `documento_control` | 24 | 23 | 23 | **70** | +3 |
| N − `contrato_http` | 22 | 23 | 21 | 66 | −1 |
| N + `footguns` | 24 | 23 | 18 | 65 | −2 |
| N − `circuit_breaker` | 21 | 22 | 20 | **63** | −4 |

Lectura: en Qwen4-35B `circuit_breaker` es la que más aporta (quitarla cuesta 4 puntos y nunca supera a N);
`documento_control` no aporta (sin ella +3, y la rep 1 con la mitad de pasos; la rep 2 de KvLite usó 77 pasos, así
que el ahorro de pasos no es estable); `contrato_http` neutra a levemente positiva; `footguns` irregular (24, 23, 18:
una rep mala arrastra el total), no entra. Diferencias de 1-3 puntos sobre 72 están dentro del ruido de una rep;
la de `circuit_breaker` es la más clara.

## 6. Qwen4-35B con cabeza JEPA propia (2026-12-04, 12:16-13:20)

Cabeza Laplace de Qwen4 armada por reproducción online de sus 36 trazas (F1 en reserva 0,77 vs base 0,35).
3 reps: 23, 24, 21 = **68/72** vs N 67/72 y N − `documento_control` 70/72. En puntaje es neutra (+1, dentro del
ruido): clasificar mejor el régimen no se traduce aún en más comprobaciones aprobadas en tareas cortas donde Qwen4
ya rinde 93%. Se mantiene como infraestructura (cabeza por modelo + `jepa_online`, apagado) sin promover; su prueba
justa es en tareas largas o en modelos donde el aviso dispara más.

## 7. MVP v3 aplicado y entrenamiento conjunto preparado (2026-12-04, 13:50)

**MVP v3 en código (`target-dev`):** núcleo = MVP v2 (`documento_control`, `guia_corte_honesta`, `contrato_http`,
`nucleo_jepa` con cabeza base, `circuit_breaker`, `escritura_validada`) + **perfiles por modelo**
(`src/mejoras.rs` `PERFILES_MODELO`; el worker anota el modelo con `mejoras::fijar_modelo`). Perfil inicial:
Qwen4-35B sin `documento_control`. `HARNESS_VIVO_ACTIVAR/DESACTIVAR` mandan sobre el perfil;
`HARNESS_VIVO_PERFILES_MODELO=0` = MVP v2 puro, `=<json>` = otra tabla.
Validación en tareas largas (LedgerPulse + SocioNet, Qwen4, v2 vs v3) lanzada 13:48 (`~/.cache/harness-vivo/largas-qwen4.out`).

**Entrenamiento conjunto, mitad harness (hecha, apagada):** cabeza JEPA por modelo + `jepa_online` (sección 6).
**Mitad modelo (preparada, NO lanzada — requiere confirmación):** dataset HPD 3 vistas de las 22 trayectorias
12/12 de Qwen4 (`~/.cache/harness-vivo/hpd/hpd-qwen4.jsonl`: 1376 ejemplos, 1179 train / 197 reserva por tarea;
nativa 494, con_control 441, predecir_control 441). Límite: solo KvLite/MdLite → riesgo de aprender las dos tareas;
antes de un LoRA conviene sumar trazas de tareas largas y de otros proyectos.

## 8. Tareas largas: la ventana y la reserva de razonamiento (2026-12-04, 14:00-16:15)

Qwen4-35B corría con `--max-context 32768` (Inkling 65536): en tareas largas la entrada llenaba la ventana y la
reserva fija de salida (~640 tokens) dejaba 650-800 → 1 de cada 4 pasos cortado.

| Qwen4-35B, 90 pasos | LedgerPulse | SocioNet | total /23 |
|---|---|---|---|
| 32K, MVP v2 | 2/12 | 1/11 | 3 |
| 32K, MVP v3 | 1/12 | 2/11 | 3 |
| **64K, MVP v3 + `HARNESS_VIVO_ESFUERZO=max` + `reserva_razonamiento`** | 1/12 | **9/11 (completa, 19 min)** | **10** |
| Inkling IQ4_NL 64K, MVP v2 (3 reps) | 5 / 6 / 9 | 1 / 9 / 9 | 6 / 15 / 18 |

SocioNet pasa de 1-2/11 a 9/11 (el típico de Inkling). LedgerPulse sigue en 1/12: ya sin cortes (salida ≥10.240,
2 fallos de herramienta) pero 41 de 87 pasos fueron lecturas → parálisis de lectura + 90 pasos insuficientes.
Candidatas MVP para tareas largas: `reserva_razonamiento` (falta A/B aislado), presupuesto de pasos por modelo,
freno mecánico de parálisis de lectura. MiniCPM5: alias de argumentos siempre activo + 64K, reprueba en curso.

## 9. MiniCPM5 con la integración arreglada (2026-12-04, 16:14-16:58)

Alias de argumentos siempre activo (`footguns::reparar_alias`), ventana 64K, razonamiento máximo +
`reserva_razonamiento`: KvLite 1/12, MdLite 2/12 (antes 1/12 y 3/12). Cero herramientas fallidas, salida ≥10.240,
pero ~22 s por paso razonando al máximo (46 pasos en 20 min). Con la integración limpia, el techo es el modelo:
MiniCPM5-15B-A2.5B no sirve para elegir mejoras del harness en estas tareas. Queda como modelo rápido (92 tok/s)
para tareas simples.

## 10. Camino al 12/12 en LedgerPulse con Qwen4-35B (implementado, sin medir)

Diagnóstico a mano del proyecto de Qwen4 (64K + máx): 1/12 por una edición final que rompió el build; con ese
arreglo 3/12; con `/healthz` (ruta comparada con barra inicial) 4/12; el resto se cuelga. Nunca levantó el servidor.
Interruptores nuevos (apagados): `contrato_intermedio` (prueba el contrato al 50% y 75% de los pasos tras una
comprobación verde), `contrato_get` (GET sin parámetros que prometen 200), `guardia_final` (revierte ediciones
posteriores a la última comprobación verde si el build quedó roto; probado: 2 archivos, vuelve a compilar).

## 11. A/B en tareas largas, Qwen4-35B a 64K (2026-12-04, 16:58-19:46)

| Rama (90 pasos) | LedgerPulse | SocioNet | /23 |
|---|---|---|---|
| base (Laya normal) | 1 | **11** | 12 |
| + `reserva_razonamiento` | 3 | 1 | 4 |
| razonamiento máximo sin reserva | 1 | 2 | 3 |
| razonamiento máximo + reserva, rep 1 | 1 | 9 | 10 |
| razonamiento máximo + reserva, rep 2 | 2 | 2 | 4 |

Ni `reserva_razonamiento` ni el razonamiento máximo muestran ventaja a 64K; el cambio real fue la ventana
(32K → 64K). La varianza es de todo o nada: SocioNet 1-2 cuando el proyecto queda sin compilar al agotar los pasos,
9-11 cuando compila. Decisión: ventana 64K entra al MVP (config del modelo); `reserva_razonamiento` y
`HARNESS_VIVO_ESFUERZO=max` quedan disponibles pero fuera del MVP. Lo siguiente que apunta a la varianza es
`guardia_final` (corrida camino12 desde 19:46).

## 12. Camino al 12/12, primera tanda (2026-12-04, 19:46-21:00)

64K + `guardia_final` + `contrato_intermedio` + `contrato_get`: rep 1 = 10/12 + 9/11 = **19/23**; rep 2 = 3/12 + 1/11
= 4/23. En ninguna tarea intervinieron (contrato sin fallas al 50%/75%, guardia sin revertir): el 19 fue una buena
trayectoria del modelo. Fallas de la rep 2: SocioNet 48 de 89 pasos leyendo (54%); LedgerPulse con `--data` en vez de
`--data-dir` y conexiones cortadas que la sonda (arranque + GET) no ve. Nuevo `freno_lectura` (6+ lecturas sin
editar en 8 pasos → rechaza una lectura). Pendiente: sonda de contrato con los requests de ejemplo de la
especificación y con los flags que pide.

## MVP v3 — definición (2026-12-04, noche)

**Por defecto (todos los modelos):** `documento_control`, `guia_corte_honesta`, `contrato_http`, `nucleo_jepa`
(cabeza base), `circuit_breaker` (aborto 12/10), `escritura_validada` + alias de argumentos siempre activo.
**Por modelo (`PERFILES_MODELO`):** Qwen4-35B sin `documento_control`.
**Config del motor:** ventana ≥64K para tareas largas en todos los modelos (Qwen4 y MiniCPM5 subidos a 65536);
Qwen4 con MTP `--spec 2`.
**Experimentales en medición:** `freno_lectura`, `guardia_final`, `contrato_intermedio`, `contrato_get`
(tanda de noche, 3 reps vs base), `reserva_razonamiento` y `HARNESS_VIVO_ESFUERZO` (sin ventaja), cabeza JEPA por
modelo + `jepa_online` (neutras en cortas).
**Entrenamiento conjunto:** lado harness listo (JEPA por modelo + online); lado modelo con dataset HPD de Qwen4
(22 trayectorias 12/12 de tareas cortas, `~/.cache/harness-vivo/hpd/`) — falta sumar trazas largas buenas (Qwen4
camino12-1 19/23, Caveling 12/12) y confirmación del usuario para el LoRA en Modal.

Corrección 2026-12-04 21:50: `guardia_final` volvía a ejecutar "la última comprobación verde" del modelo, y en la
tanda de noche esa fue un `python3 - <<EOF` que editaba src/ (sin daño: restauró). Ahora usa una comprobación fija
del tipo de proyecto (`cargo build --release && cargo test`) y nunca un comando del modelo; sin tipo conocido no actúa.

## 13. Tanda de noche: base vs mejoras nuevas, Qwen4-35B 64K, 3 reps (2026-12-04 21:02 → 12-05 01:03)

Mejoras = `freno_lectura` + `guardia_final` + `contrato_intermedio` + `contrato_get` (rep 3 con la guardia por
instantánea; reps 1-2 con checkpoints).

| | rep 1 | rep 2 | rep 3 | total /69 | media /23 |
|---|---|---|---|---|---|
| base | 12 (1+11) | 3 (1+2) | 13 (2+11) | 28 | 9,3 |
| mejoras | 20 (9+11) | 9 (1+8) | 6 (3+3) | 35 | 11,7 |

+2,3 de media a favor de las mejoras, dentro de la varianza (SocioNet salta de 2 a 11 según termine compilando).
Lo que sí está verificado mecánicamente: `guardia_final` restauró el build en LedgerPulse rep 3 (instantánea);
`freno_lectura` disparó 1 vez por tarea en la rep 2; el contrato intermedio nunca encontró fallas (la sonda no ve
los errores reales: flags mal nombrados, conexiones cortadas). Con n=3 y esta varianza no se puede afirmar una
ganancia; harían falta ~8-10 reps por brazo o tareas menos de todo o nada.
Decisión MVP v3: `guardia_final` entra (seguro, mejora el piso cuando actúa, sin costo cuando no); las otras tres
quedan experimentales. Pendiente de mayor impacto: sonda de contrato con los requests de ejemplo de SPEC y los
flags pedidos; `cierre_oportuno` sin medir.

## 14. Bajar el ruido entre repeticiones (2026-12-05, 01:10-02:40)

Muestreo ya era greedy (`temperature: 0`). Línea base: dos corridas de la misma tarea divergen en el paso 2-3
(p. ej. un `\n` final en Cargo.toml) y desde ahí son trayectorias independientes (36 vs 17 pasos).
Fuentes encontradas y medidas (mismo turno de agente, 14K tokens, temp 0):
1. **Motor, borradores por sufijo** (`--suffix-draft`): dependen de la historia del servidor → ventanas de
   verificación distintas → otro orden de sumas → empates que cambian. Mismo servidor 3 envíos: 3 respuestas
   distintas; con `--suffix-draft 0`: 3/3 idénticas. Sin costo de velocidad visible (~80 tok/s con MTP).
2. **Motor, caché adaptativa de expertos**: el tier mueve expertos a VRAM en segundo plano → un experto se calcula
   a veces en CPU, a veces en GPU. Servidor fresco por envío: 1/3 idénticas; con `--adapt-min-gain 1e9` (residencia
   fija del perfil): 3/3. `--expert-cache-cpu-order` empeora (no usar).
3. **Harness**: `HARNESS_VIVO_DETERMINISTA=1` quita minutos restantes, fecha, ruta absoluta del proyecto (lleva la
   etiqueta de la corrida), tiempos de cargo, orden de las líneas `test ... ok` y el tope de salida por velocidad.
Con 1+3, KvLite ×2: ambas 12/12 pero divergen en el paso 3 por el razonamiento del paso 2 (la fuente 2).
Config Qwen4 ahora con `--suffix-draft 0 --adapt-min-gain 1000000000`; prueba de punta a punta en curso.

Resultados de punta a punta (KvLite ×2, harness determinista):

| Motor | pasos idénticos | velocidad | puntajes |
|---|---|---|---|
| original | 2-3 | ~75 tok/s | — |
| `--suffix-draft 0` | 3 | ~80 | 12, 12 |
| + expertos fijos (`--adapt-min-gain 1e9`) | 3 | ~65 | 12, 12 |
| **`--suffix-draft 0 --pcie-frac 0.55`** (caché adaptativa) | **6** | **74, 93% aciertos** | 12, 12 |
| + expertos fijos | 4 | 53, 65% aciertos | 12, 5 |

Hallazgo clave: el arranque mide el ancho de banda PCIe (distinto en cada inicio) y `PcieAuto` ajusta el reparto
CPU/GPU de los expertos que faltan según la velocidad de la CPU → otro reparto en cada corrida. `--pcie-frac` fijo lo
apaga. Queda una fuente de bajo ritmo dentro del motor (probablemente sumas del pool de CPU en orden de llegada): el
bit-determinismo total es trabajo de PolyStrata, no del harness. Config de Qwen4 queda con `--suffix-draft 0
--pcie-frac 0.55` (determinista en pruebas de 3-4 arranques, sin perder velocidad). `EVAL_QWEN4_CFG` en evaluar_vivo
permite otra config; `strata-qwen4-35b-eval-exacta.json` existe pero no conviene (más lenta y no más estable).

## 15. Dataset HPD v2 para el entrenamiento del modelo (2026-12-05, 03:45)

`~/.cache/harness-vivo/hpd/hpd-v2.jsonl`: 44 trayectorias verificadas (22 cortas 12/12 de Qwen4 + 22 largas ≥80%:
Qwen4 64K y Caveling 12/12), 2.872 ejemplos (2.403 entrenamiento / 469 reserva, partición por tarea; nativa 1.022,
con_control 925, predecir_control 925). TinyQuery excluida. Listo para LoRA HPD; falta confirmación del usuario y
costo en Modal.

## 16. Tanda de madrugada, bajo ruido, 4 reps pareadas (2026-12-05 03:27-10:21) y MVP DEFINITIVO

Motor `--suffix-draft 0 --pcie-frac 0.55`, `HARNESS_VIVO_DETERMINISTA=1`, juez arreglado (timeout de cargo = fallo).

| | rep1 | rep2 | rep3 | rep4 | total /92 | LedgerPulse /48 | SocioNet /44 |
|---|---|---|---|---|---|---|---|
| A = MVP v3 | 12 | 12 | 13 | 12 | 49 | 11 (2,3,3,3) | 38 (10,9,10,9) |
| B = A + freno_lectura + cierre_oportuno + contrato_intermedio + contrato_get | 12 | 15 | 7 | 12 | 46 | **22** (2,6,6,8) | 24 (10,9,1,4) |

- El método funciona: A da 12,12,13,12 (antes 3-20).
- LedgerPulse ×2 con B, 4/4 ≥ A; el contrato intermedio encontró fallas reales en B-1 y B-4 (la mejor, 8/12).
- La caída de SocioNet en B no viene de las mejoras: en B-3 (1/11) no disparó ninguna, así que debió repetir A-3
  (10/11) → queda no determinismo del motor en tareas largas. freno/cierre casi no dispararon.

**MVP DEFINITIVO (harness-vivo target-dev, 2026-12-05):** por defecto `documento_control`, `guia_corte_honesta`,
`contrato_http`, `nucleo_jepa` (cabeza base), `circuit_breaker`, `escritura_validada`, `guardia_final` (instantánea solo
con `cargo test` verde completo, timeout 180 s), `contrato_intermedio`, `contrato_get` + alias de argumentos siempre.
Perfil por modelo: Qwen4-35B sin `documento_control`. Motor Qwen4: 64K, MTP `--spec 2`, `--suffix-draft 0
--pcie-frac 0.55`. Experimentales: `freno_lectura`, `cierre_oportuno`, `reserva_razonamiento`, `jepa_online`, cabeza
JEPA por modelo. Evaluación: `HARNESS_VIVO_DETERMINISTA=1`.

## 17. Entrenamiento conjunto, lado modelo: preparado (2026-12-05 ~11:30)

- Modal: pesos `Qwen/Qwen4-35B-A3B` (114 GB) en Volume `qwen4-hf`; dataset `hpd-v2.jsonl` + plantilla de chat del
  GGUF en Volume `qwen4-lora:/datos/`. transformers 5.26 soporta `qwen4_moe` nativo.
- `~/ai/herramientas/modal/qwen4_lora.py`: bf16 completo en H200 (en A100-80GB no entra: bitsandbytes no cuantiza los
  expertos fusionados), LoRA r=16 sobre q/k/v/o + in_proj_qkv/out_proj, expertos congelados, pérdida solo en el
  último turno, recorte a 6.144 tokens. Prueba: ~9 s/paso, 132 GiB pico. `entrenar --pasos 300` ≈ 4 USD (timeout 75 min).
  Gasto previo en pruebas ≈ 2 USD. Lanzamiento bloqueado por el modo automático: lo lanza el usuario.
- Después: `qwen4-35b-port/fusionar_lora.py` (convert_lora_to_gguf.py de llama.cpp-flint aplica los reordenamientos
  de cabezas V; la fusión recuantiza cada tensor en su tipo Q8_0/Q5_K). Ojo: convert_lora necesita transformers con
  qwen4_moe; la versión local es vieja (pide código remoto) → correrlo en Modal CPU o actualizar el venv.
- Listo para después: venv `~/ai/herramientas/venv-lora-qwen4` (transformers 5.26 + torch CPU) para
  convert_lora_to_gguf.py; config `qwen4-35b-port/strata-qwen4-35b-hpd.json` (shard 1 fusionado en
  `PolyStrata-data/models/qwen4-35b-a3b-40-hpd/`, shard 2 PLE sin cambios) → A/B con `EVAL_QWEN4_CFG`.

## 18. LoRA HPD entrenado y fusionado (2026-12-05 ~11:15-12:00)

Entrenamiento en Modal H200 lanzado por el usuario: 300 pasos, pérdida 0,28 → ~0,05-0,13, ~1,7-2 s/paso tras
la carga (más rápido que la prueba), app detenida al terminar. Adaptador r=16 α=32, 100 módulos (30× in_proj_qkv +
out_proj de atención lineal, 10× q/k/v/o de atención completa).
Conversión: convert_lora_to_gguf.py de llama.cpp-flint con `config.json` oficial renombrado a
`Qwen4ExpForConditionalGeneration` (el fork usa el nombre experimental) → 200 tensores. Fusión con
`fusionar_lora.py` (Q5_K por ggml en C vía ctypes; gguf-py no lo implementa en Python; Q8_0 C == Python) → 100
tensores, 43 s. Modelo en `PolyStrata-data/models/qwen4-35b-a3b-40-hpd/` (shard 2 por enlace duro), config
`strata-qwen4-35b-hpd.json`. Prueba: código Rust correcto, 75 tok/s. A/B base vs HPD en curso (`ab_lora_qwen4.sh`).

## 19. Higiene de señal (2026-12-05, compilado en `target-det`, sin tocar la A/B en curso)

- **B15 agotada:** un cierre en el último paso permitido queda `fallida` con resultado `[agotada: límite de N pasos;
  resumen del modelo]` + evento `agotada` (sin migrar el CHECK del esquema). Ya no cuenta como completa ni entra en la
  memoria validada. Test de integración actualizado.
- **`contrato_ejemplos` (experimental):** manda los `POST` de ejemplo de SPEC (Request + Éxito) en orden; reporta el
  primero si el código difiere y cualquiera sin respuesta o 5xx; si la spec pide un flag de directorio y algún ejemplo
  sale 2xx pero el directorio queda vacío → "¿lee el flag con otro nombre?"; 409 en el primer ejemplo sobre un
  directorio vacío → misma pista. Probado: detecta `--data` vs `--data-dir` (con y sin datos viejos); 12/12 de
  Caveling sin falsas alarmas.
- **Determinismo del motor:** el pool de CPU ya combina en orden fijo (cada experto en su fila, `moe_combine` en orden
  k). La deriva restante encontrada: `--expert-cache auto` elige 3.942-4.115 expertos según la VRAM libre al arrancar
  → otro reparto GPU/CPU por corrida. Configs de evaluación con `--expert-cache 3900`:
  `strata-qwen4-35b-eval.json` y `strata-qwen4-35b-hpd-eval.json` (`EVAL_QWEN4_CFG`).

## 20. La fusión v1 del LoRA estaba dañada (2026-12-05 ~12:40)

Medido sobre el GGUF fusionado: en los 30 `attn_qkv` Q5_K el cambio aplicado tenía coseno **0,08** con el delta
entrenado y **2×** su norma (|ΔW| ≈ 0,8 % de |W|; recuantizar Q5_K sin imatrix ≈ 4 % de error → el delta se pierde
y entra ruido). En Q8_0 el delta se conservaba (coseno 0,76). La A/B v1 (base 23,22/24 vs HPD 20/24 en cortas)
medía ese artefacto roto → detenida. Fusión v2 (`fusionar_lora_v2.py`): esos 30 tensores pasan a Q8_0 con
deq(W)+ΔW (coseno 0,735; +0,19 GB). Modelo en `qwen4-35b-a3b-40-hpd2/`. `--expert-cache 3900` aún dependía de la
VRAM (cargó 3.864) → configs de evaluación a **3.700** fijo en ambas ramas. A/B v2 en curso (`ab_lora2_qwen4.sh`).
Lección: verificar SIEMPRE coseno(delta aplicado, delta entrenado) tras fusionar sobre pesos cuantizados.

## 21. LoRA v2: 3d + 3a y banco de tareas diversas (2026-12-05 ~13:00)

- `qwen4_lora.py` v2: recorte anclado en **fronteras de mensaje** (cabecera = 4 primeros mensajes ≤ 2.560 tokens, o
  solo sistema+objetivo si la SPEC no cabe; el medio se rellena con mensajes enteros desde el final, siempre empezando
  en un turno del asistente → nunca un tool_result huérfano); peso ×2,5 solo a las etiquetas XML de la llamada
  (`<tool_call>`, `<function=…>`, `<parameter=…>`, cierres), no a los valores; currículo coseno por vista. Validado con
  tokenizador simulado: ≤6.144, SPEC en la cabecera en 336/336 ejemplos largos, ~19 tokens estructurales de ~389.
- `juez_generico.py` + `tareas_diversas/<t>/{spec.md, oraculo.py[, base/]}`: casos simples, `secuencia` (estado entre
  invocaciones), `http` (servidor real, errores comparados solo por la clave `error`) y `base/` (brownfield, copiado por
  `tarea_larga(preparar=…)`). `evaluar_vivo.py --tareas calcx,csvq,…` las corre.
- Tareas (cada una validada: oráculo como programa 9/9):
  - calcx (expresiones, `^` derecha, unario, variables, errores por línea, 50.000 líneas < 3 s)
  - csvq (CSV RFC 4180, where/sort estable/limit/select, 100.000 filas < 3 s)
  - wordfreq (Unicode, empates por bytes, stopwords, varios archivos, 2 MB < 3 s)
  - colas (CLI persistente `--data-dir`, ids globales, aislamiento entre directorios)
  - flags (HTTP std::net, PUT/GET/DELETE/POST sin cuerpo, 400/404/405, FNV-1a por usuario)
  - agenda (brownfield: semilla compila con 2 bugs —bisiestos, empates— y sin `dia-semana`; la semilla saca 5/12)
  - **romanos: RESERVADA** (solo evaluación de generalización).
- Pendiente: decisión del usuario sobre temperatura de recolección (rechazó el cambio en motor.rs).

## 22. Compuerta MDL de memoria y temperatura de recolección (2026-12-05)

- `memoria_mdl` (experimental): Score = n·log2(p̂/p0) − 0,25·log2(1+L_tok), p̂ = (k+2·p0)/(n+2); máximo 2 con Score > 0
  más una corta de exploración (n < 3, ≤ 40 tokens); habilidad solo con n = 0 o Score > 0. Filtra las candidatas antes
  del núcleo en `contexto.rs`. Pruebas: `experiencia::pruebas_mdl` (3) y `tests/memoria_mdl.rs` (de punta a punta; falla
  con la compuerta apagada). A/B pendiente: `experiencia,habilidad` frente a `experiencia,habilidad,memoria_mdl`.
- `HARNESS_VIVO_TEMPERATURA`: solo para recolectar; `motor::temperatura_recoleccion` la fuerza a 0 bajo
  `HARNESS_VIVO_DETERMINISTA=1`. Binario congelado de recolección: `target-rec/`.
- `tope_adaptativo` (F2): r_{t+1} = max(elegido, min(2·r_t, 2048)) si el paso anterior agotó su tope
  (razonamiento ≥ r_t − 16); min(elegido, max(r_t/2, 256, piso)) si los 3 anteriores usaron < 25 %. Los tokens de
  razonamiento vienen de `usage.completion_tokens_details.reasoning_tokens`, que PolyStrata ahora informa
  (`serve/server.py`, prueba en `test_server.test_openai_stream`). Pruebas: fórmula, lectura desde eventos `decision`
  y SSE del motor.
- `reserva_observada` (F1): min_salida = clamp(p90(salida_reportada de los últimos 8 pasos) + 256, min_respuesta + 256,
  ventana/2); con menos de 3 observaciones, la fórmula anterior. Pruebas: p90, reserva y lectura desde eventos.
- `freno_lectura_v2` (F5): 7+ lecturas sin edición en 10 pasos, o > 60 % lecturas en 15; sin freno en los últimos 10.
  La regla v1 (6 de 8) quedó como función pura con prueba de que no cambió.
- `contrato_por_cambio` (F5): contrato intermedio en la primera comprobación verde tras editar código, ≥ 6 pasos entre
  pruebas, máx. 4 por tarea. La regla fija (50 % / 75 %) quedó igual, con prueba.
- `umbrales_por_modelo` (F3): `cabeza_laplace.json` puede traer `umbral_confianza`/`max_incertidumbre` calibrados por
  `jepa_cabeza_por_modelo.py` (máxima precisión con ≥ max(3, 10 %) avisos). Qwen4 (reserva de 30 trazas): precisión
  0,46 → 0,62 con (0,68; 0,25), optimista porque se calibra y mide en la misma reserva. Prueba cruzada Rust↔Python de la
  predicción de Laplace (`tests/fixtures/laplace_cruzado.json`). Cabeza calibrada en `~/.cache/harness-vivo/jepa-modelos-v2`
  (la del MVP no se tocó).
- A/B encadenada (`~/.cache/harness-vivo/ab_formulas.sh`, binario `target-ab`): MVP, tope, reserva, freno2, contrato,
  cabeza2 y cabeza2+umbrales; KvLite + MdLite, 2 reps intercaladas, bajo ruido.

## 23. A/B de fórmulas (2026-12-05 17:46–20:15, Qwen4 base, KvLite + MdLite, 2 reps, bajo ruido)

| Brazo | KvLite | MdLite | Total | Llamadas | Minutos |
|---|---|---|---|---|---|
| MVP | 12, 12 | 11, 11 | 46/48 | 117 | 19,7 |
| `tope_adaptativo` (F2) | 12, 12 | 11, 11 | 46/48 | 111 | 26,4 |
| `reserva_observada` (F1) | 12, 12 | 10, 12 | 46/48 | 107 | 22,2 |
| **`freno_lectura_v2` (F5)** | 12, 12 | **12, 12** | **48/48** | 125 | **14,5** |
| `contrato_por_cambio` (F5) | 12, 12 | 12, 10 | 46/48 | 95 | 24,2 |
| cabeza JEPA v2 | 12, 12 | 12, 11 | 47/48 | 115 | 18,8 |
| cabeza v2 + `umbrales_por_modelo` (F3) | 12, 12 | 11, 10 | 45/48 | 102 | 15,1 |

Solo `freno_lectura_v2` mejora (+2 y −26 % de tiempo); el resto empata dentro del ruido. Antes de promoverlo se
confirma en tareas largas (`ab_freno2_largas.sh`, LedgerPulse + SocioNet, 2 reps). Las comprobaciones exactas que
fallaron no quedaron: el log cortaba cada línea a 600 caracteres (`evaluar_vivo.linea` ya no corta comprobaciones).

## 24. LoRA HPD v3 → v4 (2026-12-05 noche)

- v3: 74 trayectorias / 10 tipos / 1.374 ejemplos; 73 % recortados a 6.144 (tokenizador real). Fusión 1 rechazada por
  el motor (marca en metadatos corrió los expertos 64 B) → marca en `<shard>.lora.json` + verificación de offsets.
  Con la fusión corregida, v3 escribe código correcto pero **no cierra ninguna tarea** (90 llamadas; MdLite 0/12).
- Causa (v2 y v3): trayectorias sin razonamiento → objetivo con `</think>` inmediato → el LoRA aprende a no pensar.
- v4: `</think>` vacío sin pérdida. Cierra todas las tareas. Rep 1: 62/72 vs base 70/72 (acortador 3/12, romanos 84
  llamadas). Rep 2 en curso. Pendiente de raíz: persistir el razonamiento por paso en el harness.
- Detalle completo y tablas: `~/Downloads/prompt-harness-vivo-completo.md` §13.11–13.12.
- Final v4 (2 reps): 62 y 70/72 frente a 70 y 70/72 de la base, con más del doble de llamadas → **no se adopta**.

## 25. Razonamiento por paso en las trayectorias (2026-12-05 noche)

- `motor::texto_razonamiento` toma `reasoning_content` (o `reasoning`) de la respuesta, recortado a 32 KB en límite de
  carácter; el trabajador lo guarda en `Contexto.razonamiento_paso`, que se persiste en el evento `decision` del paso
  (ese evento va ANTES de sus acciones). No vuelve a entrar al prompt ni a la conversación nativa.
- `exportar_trayectorias*`: la primera acción de cada turno (y la respuesta final) lleva `reasoning_content`; las
  lecturas en cola del mismo turno no lo repiten. Sin cambios de esquema SQLite.
- Pruebas: `texto_razonamiento_recorta_y_descarta_vacio`, el SSE del motor, y
  `el_razonamiento_se_guarda_y_exporta_pero_no_vuelve_al_motor` (falla con la exportación anterior).
- Binario de recolección con razonamiento: `target-rec2/`.

## 26. Bug: eventos de más de 32 KB con JSON roto tumbaban el worker (2026-12-05 23:50)

- Síntoma: en la A/B larga, LedgerPulse con `freno_lectura_v2` quedó "activa" en el paso 43 de 90 (t = 677 s, sin
  error visible): el worker salió justo después de un `escribir_archivo` grande.
- Causa (reproducida sin GPU con la base de la corrida): `persistencia::registrar` cortaba el contenido de cada evento a
  `MAX_SALIDA` (32.768 B) como texto crudo → el evento quedó con JSON inválido → una lectura estricta en el paso siguiente
  falló (`EOF while parsing a string at line 1 column 32768`) y el worker terminó. Afecta a cualquier brazo (MVP incluido)
  cuando el modelo escribe más de 32 KB en una llamada (bajo el tope de 64 KB de la decisión).
- Arreglo: `acotar_evento` recorta los textos más largos dentro del JSON (con marca `[… recortado por el harness …]`)
  hasta que entra en 32 KB y sigue siendo JSON válido; lo que no es JSON se corta como antes. Pruebas unitarias y
  `escribir_un_archivo_de_mas_de_32kb_no_tumba_el_paso_siguiente` (falla con el corte viejo).
- La A/B larga de `freno2` con el binario viejo se invalidó (`fl-*`); se relanzó entera con `target-ab2` (`fl2-*`).
  `evaluar_vivo` ahora guarda `worker-<etiqueta>.log` en `resultados/`.

## 27. Meta-harness del Nivel 3 (2026-12-06): primeras piezas

Hoja de ruta acordada (capas: 0 determinista, 1 Laya/JEPA, 2 Qwen4, 3 meta-nivel externo):
- **Hueco B — encerrar al Nivel 3** (hecho en parte):
  - `scripts/autopsia.py`: ficha causal por corrida (dónde murió, comprobaciones fallidas, lecturas/ediciones/
    compilaciones en rojo, motivos de fallo, contratos, rollback, cubeta probable); salta las tareas reservadas y
    TinyQuery. Primera lectura de las largas: LedgerPulse 3/3 "atasco" con 7–8 de 8–10 compilaciones en rojo.
  - `docs/experimentos.jsonl`: registro de hipótesis (refutadas, sin efecto, pendientes) para no re-proponer lo ya
    descartado.
  - `scripts/compuerta_gpu.py`: binario más nuevo que `src/`, offsets de expertos si hay fusión, batería completa en
    verde (reporta pruebas intermitentes) + prueba de regresión nombrada, y arranque real del servidor con pedido corto
    (se niega si hay una evaluación corriendo).
- **Hueco A — metacognición episódica** (pendiente): intervención con contexto limpio (SPEC + archivos + error exacto)
  cuando contrato/freno/JEPA disparan dos veces; como interruptor experimental con A/B.
- `scripts/ab_secuencial.py` (+ `test_ab_secuencial.py`, 6 pruebas incl. validez de Ville bajo H0): e-values pareados
  con λ predecible (Kelly truncado a [0,1; 0,5]), promover si E_gana ≥ 10 y min d ≥ −0,15, abortar si E_pierde ≥ 10;
  y `P_evol` asimétrico (LCB de S, castigo por tiempo y llamadas, bono de velocidad solo sin caída de calidad).
  Sobre los datos reales ninguna A/B decide (LoRA v2 E_pierde 1,67; v4 1,06; freno2 cortas 1,05/0,98).
- `HARNESS_VIVO_PYTHON_VENV`: el sandbox monta ese venv en solo lectura y lo pone primero en el PATH (tareas de
  Python / deep learning con torch). Prueba propia `tests/aislamiento_venv.rs`.
- `memoria_bf` (experimental, con `memoria_mdl`): factor de Bayes unilateral (Simpson-16) sobre conteos descontados
  `n_eff`/`k_eff` (γ = 0,95) en el almacén de experiencias (migración propia; `user_version` del estado principal
  intacto). Verificado antes en `verificacion_formulas.py §A`; en Rust: valores idénticos a Python (1e-9), migración
  desde el esquema viejo, crédito por uso y selección (sale tras 6 fallos seguidos, no por 1; con v1 seguiría entrando).

## 28. A/B larga de freno_lectura_v2 con el binario corregido (2026-12-06 00:00–03:05)

| Tarea | MVP rep 1 · rep 2 | freno2 rep 1 · rep 2 |
|---|---|---|
| LedgerPulse | 5 · 11 | 6 · 3 |
| SocioNet | 1 · 9 | 10 · 10 |
| Total | 26/46 | 29/46 |

e-values pareados: 0,98 a favor / 0,95 en contra → sin evidencia. **freno_lectura_v2 no entra al MVP.** La varianza
del propio MVP (5↔11, 1↔9) hace inútiles las largas para decidir con 2 reps. Autopsia: 4/8 atasco con la compilación,
1 sin compilar, 3 requisitos/lógica, con y sin freno → el cuello de botella es compilar, no leer de más.

## 29. Especialista (2026-12-06): 128K, chequeo_tras_edicion y primeras tareas

- **128K por defecto** (`strata-qwen4-35b.json` y `-eval.json`; eval con `--expert-cache 3400` fijo, bajo los 3.449 que
  entran con la KV de 128K). Medido: decode −0 a −7 % (ruido), expertos 3.959 → 3.449, aciertos de caché −1,5 pt;
  prompts de 91K a 66,6 tok/s. Compuerta de GPU: arranque OK.
- **`chequeo_tras_edicion`** (experimental): tras editar un `.rs` de un proyecto Cargo, `cargo check` en el aislamiento
  (~0,1 s incremental medido) y hasta 6 errores pegados a la edición. Verificado antes con trazas reales: 5,0 % de los
  pasos son edición→compilación roja (techo 7,8 %), 35 % de las ediciones van seguidas de otra (de ahí la nota de
  "termina el cambio"). Pruebas: análisis de salida y de punta a punta con cargo real (falla con el interruptor apagado).
  A/B secuencial con e-values en curso (`ab_chequeo.sh`, 8 tareas cortas por ronda, hasta 5 rondas).
- **Banco del especialista**: el juez acepta proyectos Python (`LENGUAJE`, `PERMITIDOS`, `unittest`, comprobaciones
  `script` ocultas) y el evaluador da la instrucción y el venv con torch según el lenguaje. Tareas nuevas con solución
  de referencia (`solucion/`, nunca se copia al proyecto) validada por el juez y caso negativo que baja el puntaje:
  `ab_secuencial` (harness, 11/11; dependencia prohibida → 0), `lora_torch` (deep learning, 9/9; `scale=alpha` → 7/9),
  `bayes_mdl` (matemática, 8/8; Simpson-8 → 4/8).

## 30. Hiperparámetros del LoRA: lo que la matemática ya descarta (2026-12-06)

- Medido en v3/v4: |Δ|/|W| ≈ 0,7 % y coseno Q8_0 ≈ 0,74 igual en atención completa y lineal → entrenar solo q/k/v/o no
  concentra el delta.
- Simulación con Adam: lr×2 o pasos×2 sube |Δ| solo ×1,31 y α×2 ×1,04 (el delta converge a lo que pide el objetivo).
- QAT con Q8_0 simulado (STE) no mejora el error servido (1,72e-5 vs 1,56e-5): el piso es el redondeo de W+Δ.
- Fusionar igual vale la pena (error servido 3,24e-5 → 1,56e-5). La compuerta SNR por tensor queda en duda.
- Consecuencia para la búsqueda: la palanca es la **calidad y forma de los datos** (razonamiento real, tareas del
  especialista, tutoría, largo de secuencia), y la búsqueda de hiperparámetros se centra en lr × pasos × rango con la
  **pérdida en la reserva por tipo** como objetivo; prueba de memoria 8K/12K/16K en H200 antes de fijar el largo.
- `scripts/armar_tutoria.py`: 61 ejemplos de tutoría (cambios con diff + prueba, decisiones con evidencia).
- Refactor OOP: `CompuertaMemoria` (CompuertaMdl, CompuertaBayes) y `DiagnosticoTrasEdicion` (DiagnosticoCargo,
  CadenaDiagnosticos); batería completa sin cambios.

## 31. Señal del Nivel 1 en la traza y telemetría fuera del prompt (2026-12-06)

- `oop::jepa::SenalJepa` (clase, 4 probabilidades, confianza, σ Laplace, sorpresa, si avisó) y
  `diagnostico_observacional_jepa`; `avisos_de_avance` registra un evento `senal_jepa` por paso (para verificar el
  CUSUM offline con la probabilidad real del JEPA). La ventana del JEPA ignora ese tipo.
- Bug encontrado por `con_muchos_pasos_el_primer_mensaje_no_cambia_entre_retiros_de_bloque`: los eventos internos
  entraban a "Eventos recientes" del prompt y cambiaban el primer mensaje en cada paso (rompe la caché KV). Afectaba
  también a `aviso_jepa` (duplicaba el aviso que ya va al final). Arreglo: `contexto::TIPOS_SOLO_TRAZA`.
- Trainer (`qwen4_lora.py`): razonamiento real marcado y pesado con λ_think, `_perdida_reserva`, `buscar_hp` (un
  adaptador por configuración con el modelo cargado una vez) y `prueba_memoria` (8K/12K/16K). 10 pruebas locales.
- `evolucion::ObjetivoEvolucion` (trait) con `ObjetivoLegado` (fórmula original) y `ObjetivoAsimetrico`
  (P = S·exp(−λT·max(0, ln rT) − λC·max(0, ln rC)) + β·1[S ≥ S_base]·min(0,5, max(0, −ln rT))). Propiedad demostrada y
  probada en 2.000 casos: con S < S_base, P < P(base). La prueba confirma el defecto del legado (0,88 vs 0,90 pero 10×
  más rápido puntúa por encima de la base).
- **A/B `chequeo_tras_edicion` (ch, 2 rondas, 16 pares):** MVP 190/192, 445 llamadas, 71 min · chequeo 186/192, 341
  llamadas (−23 %), 59 min (−17 %). Auditoría: el 12 % de las notas eran `can't find bin` (proyecto a medio armar;
  100 % en MdLite, donde el modelo cerraba en 21 pasos en vez de 31 y perdía 2 comprobaciones). Arreglo: sin nota en
  ese caso. A/B relanzada desde cero con `target-ab4` (`ck2-*`), recolección v5 encadenada detrás.

## 32. Veredicto: chequeo_tras_edicion no entra al MVP (2026-12-06 10:22)

A/B secuencial ck2 (corregido, 5 rondas × 8 tareas cortas, 128K): MVP 455/480 · chequeo 429/480. Sin `flags`
(falla de la spec ambigua, corregida en 9 specs) 407 vs 394 (−3 %), llamadas −6 %, tiempo −11 %; e-values sin decidir;
`P_evol` asimétrico 0,938 < 0,969 → **no se adopta** (la velocidad no compensa calidad). Variante a verificar: chequeo
solo tras 2 compilaciones rojas seguidas, para atacar el atasco de las largas sin tocar las cortas. Recolección v5
arrancó a las 10:22.

## 33. Recolección v5 y borrador de HPD v5 (2026-12-06 12:34)

- v5: 44 corridas (11 tareas × T 0,2/0,35 × 2), 122/113/112/≈ de 124; las 3 del especialista perfectas al primer intento.
  El razonamiento se guarda en ~40-50 % de los pasos (los de R0 no piensan) y la exportación lo conserva, incluido el
  cierre. `flags` 12/12 con la spec corregida.
- Bug de fuga corregido en `armar_hpd3.py`, `autopsia.py` y `verificacion_formulas.py`: el tipo de tarea se cortaba en el
  primer `_` (cusum_atasco → cusum) y las reservadas con `_` no se excluían. Ahora `tipo_tarea()` corta en el modelo.
- `armar_hpd3.py --reserva-tipos`: la reserva al azar había elegido justo las 3 tareas del especialista; ahora se fija
  (wordfreq, colas). Borrador `hpd-v5-pre-tutoria.jsonl`: 997 ejemplos (840 entrenamiento / 157 reserva), 40 % con
  razonamiento real en el objetivo, 48 cierres, tutoría incluida.
- Auditoría de Laya (871 decisiones): R2 en 97 %, reutilizada en 70 % (política casi constante); el razonamiento cortado
  no daña (fallo siguiente 6,5 % vs 14,8 %); la necesidad es predecible por el paso anterior (lectura 39 % vs verde 9 %)
  pero no mueve el resultado → A/B Laya vs constante y reorientar Laya a verificación/atasco/contexto.

## 34. v5d, bug del venv y preparación del LoRA v5 (2026-12-06 tarde)

- **Bug del sandbox**: `con_toolchains` reemplazaba el PATH del aislamiento y borraba el venv (`HARNESS_VIVO_PYTHON_VENV`):
  numpy/torch nunca estuvieron dentro del sandbox. `path_con_cargo` + 2 tests (uno falla con el código viejo);
  binario `target-rec4`. Con el arreglo: lora_torch 7 llamadas (antes 21+), entrenador_roto 11 (antes 23–45).
  Las 7 trayectorias contaminadas se excluyen (`armar_hpd3.py --excluir`).
- **Techo del especialista en Python**: Qwen4 base saca puntaje completo en las 9 tareas Python (3 construir, 3 brownfield,
  3 reservadas) y en `mini_harness` (multiarchivo, reservada) 11/11 ×2. Las reservadas quedan como no-regresión; la vara
  de mejora son los proyectos Rust largos.
- **HPD v5**: 1100 ejemplos (943/157), 42 % con razonamiento real, 60 cierres, tutoría 72 h.
- **Entrenador Modal** (`qwen4_lora.py`):
  - `prueba_memoria` no llamaba a `m.train()` → sin gradient checkpointing, OOM falso en 8K. `_paso_memoria` + test.
  - Memoria H200 medida: 16K de contexto con 4096 supervisados = 130,5 GiB; 6748 supervisados → OOM aun a 12K
    (los logits de vocabulario ~248K son el cuello). `MAX_TOK = 16384`, `MAX_SUP = 4096` (descarta 1,2 %).
    Recortados: 64 % → 34 %. `expandable_segments`.
  - Métrica de `buscar_hp` corregida: comparar con la pérdida ponderada por el λ_think de cada config no es válido
    (contraejemplo numérico: la mezcla elige al peor en acciones). Selección fija = pérdida de **acciones** en la
    reserva; se reportan también razonamiento y total. Tests del contraejemplo.
  - Test viejo `test_no_se_entrena_think_vacio` ajustado a su intención (bloque vacío), porque v5 trae razonamiento
    real corto.
- **Búsqueda HP v5** lanzada: r16/lr1e-4/λ0,3 · r16/lr2e-4 · r32/lr1e-4 · r16/λ1,0; 300 pasos; 2 H200 en paralelo.

## 35. A/B LoRA v5, Laya y guardia de plazo (2026-12-06 noche)

- **A/B LoRA v5 vs base** (determinista, 10 tareas: 4 reservadas Rust, kvlite/mdlite, 4 reservadas del especialista):
  tras 4 rondas, puntaje 448 = 448; tiempo −25 % (155 → 116 min); llamadas −13 % (830 → 719). Las caídas (acortador,
  mdlite) aparecen al azar en ambos brazos. El LoRA razona menos (mediana 14 vs 50 tokens). Ronda 5 y P_evol pendientes.
- **Laya vs constante**: `oop::razonamiento::PoliticaRazonamiento` (SegunSelector, EsfuerzoMaximo, Constante) en
  `Politica`; `HARNESS_VIVO_ESFUERZO=fijo:2:512`. Test e2e de `preparar()`. A/B encadenada (`ab_laya.sh`).
- **`aviso_plazo`** (experimental): `GuardiaPlazoAgotado` guía al modelo tras un bash que agota el plazo
  (stdin/bucle/cuadrático, `timeout 20 … </dev/null`). Falta A/B con una tarea que tenga un cuelgue por stdin.
- Modelos fusionados viejos (hpd, hpd2–4) borrados a pedido del usuario: disco 93 % → 87 %; adaptadores conservados.
