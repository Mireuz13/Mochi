# Harness Vivo

Harness de agente en Rust, por CLI y por HTTP. Guarda sesiones, tareas y memoria en SQLite y arma para cada paso un contexto acotado: objetivo, último hito, instrucciones del proyecto y los recuerdos que aplican a ese turno. Las herramientas corren dentro de Bubblewrap.

- Versión interna: **N39** (crate `0.1.0`). Historial y mediciones: [CHANGELOG.md](CHANGELOG.md), [docs/mvp.md](docs/mvp.md).
- Cómo funciona cada mecanismo (ventana, Laya, herencia, memoria, LoRA), con sus mediciones: [docs/detalle.md](docs/detalle.md).

## Requisitos

Rust (edición 2024), SQLite con FTS5 y Bubblewrap (`bwrap`) para ejecutar comandos. El sandbox no arranca si falta `bwrap` y exige que el proyecto esté dentro de `$HOME`.

La compilación por defecto incluye Laya y la memoria E5 (ONNX Runtime, que se descarga al compilar). Con `--no-default-features` compila sin ONNX: selector adaptativo y búsqueda por palabras.

## Uso rápido

```bash
cargo install --path . --locked          # o: cargo build --release --locked [--no-default-features]

hv=harness-vivo
"$hv" iniciar taller --proyecto /ruta/al/proyecto --motor demo --crear-hijos
"$hv" recordar taller validacion "Las entregas se verifican con los casos de regresión."
sesion=$("$hv" sesion taller | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
tarea=$("$hv" encolar "$sesion" "Resume el flujo de validación" --horas 72 | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
"$hv" worker
"$hv" estado "$tarea"
```

El motor `demo` responde un acuse fijo y sirve para probar la instalación. La base por defecto es `~/.local/state/harness-vivo/estado.sqlite`; `--estado` o `HARNESS_VIVO_ESTADO` la cambian.

| Motor | `--motor` |
|---|---|
| PolyStrata local | `'{"tipo":"polystrata","url":"http://127.0.0.1:8080/v1","modelo":"qwen4-35b-a3b-gsq-iq3xxs-abl-hpd8-auto"}'` |
| API compatible con Chat Completions | `'{"tipo":"local","url":"http://127.0.0.1:8080/v1","modelo":"mi-modelo"}'` |
| Codex CLI | `codex` o `'{"tipo":"codex","modelo":"..."}'` |
| Claude Code | `claude` o `'{"tipo":"claude","modelo":"..."}'` |

Usa el identificador que publica tu servidor de modelos. Codex y Claude procesan el contexto del perfil en su servicio.

## Servicio HTTP

```bash
harness-vivo servir --bind 127.0.0.1:8787 --estado estado.sqlite --proyecto /ruta --token-archivo token
```

Expone `/health` y la API AG-UI (`/api/sesiones/{id}/mensajes`, `/api/tareas`, `/api/confirmaciones`, `/api/diagnostico`, …) con token Bearer. Las unidades systemd están en [`deploy/`](deploy/): el servicio y el `ciclo-diario` con su timer.

## Subcomandos y scripts principales

| Subcomando / script | Para qué sirve |
|---|---|
| `harness-vivo diagnostico [--ultimas N] [--json]` | Salud de RAM/SQLite, anomalías silenciosas («verdes» que fallan), JEPA y memoria. También `GET /api/diagnostico`. |
| `harness-vivo conductas [--ultimas N] [--json]` | Meta-Caja de Conductas: conductas a **construir** y a **erradicar**, política RL, ventajas GRPO y pares DPO. |
| `harness-vivo conductas --contrastar <DB>` / `--contrastar-modelos` | Contrasta las conductas a erradicar entre dos LoRAs/modelos (estados: erradicada, en descenso, persistente, empeoró, ausente). |
| `harness-vivo ciclo-diario` | Mantenimiento SQLite/WAL, compactación int8, informe diario y reentrenamiento JEPA condicionado (timer systemd en `deploy/`). |
| `scripts/cosechar_lora.py` | Cosecha diaria de correcciones del juez, trayectorias y pares RL/DPO para reentrenar LoRA (filtra datos privados y secretos). |
| `scripts/experimento_100x10.py`, `scripts/mision_qwen4_automejora.py` | Barrido 100 tareas × 10 intentos y misiones autónomas del modelo local. |
| `scripts/eval_ab_hpd7_vs_hpd8.py`, `scripts/eval_ab_estres_duro.py` | A/B pareado entre dos LoRAs contra un motor local. |
| `scripts/mapear_circuitos_qwen4.py`, `scripts/ablar_circuitos_qwen4.py` | Mapa de capas/expertos MoE y ablación causal con vectores de control (requiere un build de PolyStrata con sonda). |
| `scripts/fusionar_lora_v3.py` | Fusión de LoRA sobre base limpia en `Q8_0` con compensación de proyección. |

`harness-vivo --help` lista el resto (aprendizaje, lecciones, corregir, exportar, evaluar, revertir, lora, heredar, rollback, …). El flujo de aprendizaje y LoRA está en [docs/detalle.md](docs/detalle.md#aprendizaje-y-lora).

## Evaluaciones A/B

`scripts/eval_ab_hpd7_vs_hpd8.py` (16 tareas pareadas) y `scripts/eval_ab_estres_duro.py` (8 de estrés) levantan `harness-vivo servir` por cada modelo contra PolyStrata en `:8080`. Sus valores por defecto son los de tu equipo; en otra máquina se cambian por entorno:

| Variable | Por defecto |
|---|---|
| `HARNESS_VIVO_BIN` | `~/ai/herramientas/harness-vivo/target/release/harness-vivo` |
| `HARNESS_VIVO_EVAL_MOTOR` | `http://127.0.0.1:8080` |
| `HARNESS_VIVO_EVAL_SALIDA` | `~/.cache/harness-vivo` |
| `HARNESS_VIVO_MEMORIA_ONNX` | `~/.cache/harness-vivo/e5-small-761b726` (si no existe, corre sin memoria E5) |
| `HARNESS_VIVO_EVAL_CARGA_S` | `240` segundos para cambiar de modelo |

Ambos aceptan `--modelo-a` (hpd7) y `--modelo-b` (hpd8-auto). Para correrlos en Google Colab con una L4, abre [`notebooks/colab_l4_eval_ab.ipynb`](notebooks/colab_l4_eval_ab.ipynb).

## Verificar

```bash
cargo test --locked --all-features   # o --no-default-features si no hay acceso a la descarga de ONNX Runtime
cargo fmt --check
```
