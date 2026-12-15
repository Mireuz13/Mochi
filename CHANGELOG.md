# Changelog

Versiones internas del harness (la versión del crate sigue en `0.1.0`). Mediciones y reglas de aprobación en `docs/mvp.md`.

## N38 — Conductas a erradicar y contraste entre LoRAs
- `PolaridadConducta::{Construir, Erradicar}` y 4 anti-conductas (`erradicar_sobrediagnostico_auditoria`, `erradicar_pipe_enmascarador`, `erradicar_edicion_ciega`, `erradicar_paralisis_relectura`).
- `harness-vivo conductas --contrastar <DB>` / `--contrastar-modelos`.
- `corregida` se calcula por evento (antes marcaba todo como corregido si la tarea cerraba).
- Scripts de A/B pareado y de mapeo/ablación de circuitos de Qwen4-35B-A3B.
- 501 pruebas pasan, 0 fallan, 4 ignoradas.

## N37 — Hallazgos de la auto-auditoría de Qwen4
- 7 bugs silenciosos corregidos en `cosechar_lora.py`, `oop/conductas.rs` y `diagnostico.rs` (privacidad por defecto, prefijo de ruta con separador, filtro de reservadas sin truncar, `fallas: 0`, pesos `0.0`, emparejado DPO por conducta, mapa de último fallo por herramienta, ejecutor de pruebas por segmento).

## N36 — Auditoría extremo a extremo
- Lectura correcta de `razonamiento_paso`, `revision.fallas` booleano y marcas de anomalía en minúsculas.
- `CodificadorConCache` y caché de la caja de conductas: `contexto_ms` de 46–167 ms a ~1 ms.

## N35 — Meta-Caja de Conductas, ergonomía de herramientas y cosecha RL
- `FabricaConductas → CajaConductas → Conducta` con skills editables, inyección de razonamiento agnóstica al modelo, política RL (GRPO/DPO).
- `FiltroCoercionTipos`, alias y tolerancias de edición; juez OpenRouter `:free` con respaldos y ZDR.

## N34 — Memoria acotada y detector de falsos verdes
- Límites SQLite/WAL, atlas de pasos retirados, `auditar_verde_silencioso`, `diagnostico`, JEPA con atención adaptativa y `ciclo-diario`.

## N33 — Revisión al cerrar, tramos y endurecimiento
- Revisión con ojos frescos, pasos por tramos, turno de cierre fiable, corte por fallos con resumen, sandbox y consola endurecidos.
