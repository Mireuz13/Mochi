# N33: completada e instalada (2026-12-14)

**Instalada: N33 (`776401a69b39`)**, con `OOMPolicy=continue` en `harness-vivo.service` y la consola parchada (`aplicar_consola.py`).
Respaldo íntegro de N16 (`116c3f3ee47b`) y la consola previa en `respaldos/revision-20261214/produccion/`.
Vuelta atrás inmediata: `respaldos/revision-20261214/instalar.sh --volver`.

## Verificación completada (todas las compuertas en verde)
1. **Pruebas unitarias e integración (`construir.sh N33`):** **481 pasan, 0 fallan, 4 ignoradas** (actualizadas las 2 pruebas de aviso de cierre y agregadas las 5 nuevas pruebas de N33 en `tests/harness.rs`). Rutas `/tmp` corregidas en `construir.sh` y `bateria.sh`.
2. **Escenarios de falla (`probar.py`):** **40/40 verificados**, incluidos los 2 nuevos (`turno_de_cierre` y `corte_por_fallos`).
3. **Tramos (`seguir_tramos.py N33`, 12 corridas):** **9/12 `completa`, 9 suben, 0 bajan** (`9878 s`) → **PASA** (regla ≥ 7/12 y `s > b`; las 3 corridas cortadas por `circuit_breaker` en N27 cerraron `completa` con puntaje perfecto).
4. **Las 6 que repiten (`seguir_tramos.py N33 --repiten`):** **0 tramos abiertos** en las 6 → **PASA** (regla ≤ 1).
5. **Candidata final (`N33-piloto`, `--piloto 6 --sin-reservadas` vs `N27-local`):** **6/6 `completa`**, recupera **9/10 puntos**, solo **1 menor** que `N27-local` (`bayes_mdl` `7/8` vs `8/8`) → **PASA**.
6. **Conversación real con consola parchada (`conversar.py`, 4 turnos):** **4/4 `completa`**, **0 anomalías**.
7. **Instalación:** `instalar.sh harness-vivo-N33` ejecutado con 0 tareas activas y consola cerrada; servicio `active` con `OOMPolicy=continue`. `recordar_fallas` permanece apagado.

---

*(Registro histórico original del cierre parcial abajo)*

**Instalado: N16 (116c3f3ee47b), sin cambios.** Última versión construida y con su batería aprobada: N32 (c5cb23180561).
`src/` = N32 + lo de abajo. Compila junto con las pruebas, pero **no se corrió la batería ni se construyó N33**.
Volver a N32: copiar `~/.cache/harness-vivo/gigante/src-N32/*.rs` (y `aprendizaje/`) sobre `src/`.

## Ya escrito en `src/`, sin probar
1. **Falla tomada por buena** (`contexto.rs`, `salida_fallo_comprobacion`, `prueba_fallida`, `cuenta_de_node`, `error_de_go`): con `| head` o `| grep` se
   perdía el resumen y las pruebas rojas pasaban por verdes. Simulado en 10.259 salidas: cambian 175; las revisadas eran fallas reales.
2. **Turno de cierre** (`motor.rs` campo `cerrar`, `contexto.rs::toca_cerrar`): en el último paso, o tras 3 negativas seguidas de la misma prueba ya aprobada, el
   pedido nombra la herramienta `continuar` y su `hito` es la respuesta final. Con el motor real: 3 de 3.
3. **Corte por fallos** (`trabajador.rs::completar_fallo`): a los 10 fallos seguidos (12 respuestas cortadas) ya no mata la tarea; el paso que viene es el último
   y el modelo resume. `abortar_circuit_breaker` desapareció. `mover_tope` lleva motivo.
4. **Depurar no es estar pegado** (`contexto.rs::fallo_que_avanza`): editar y probar en la misma llamada no suma a la racha. De 35 tareas que llegaban a diez
   fallos, 16 trabajaban así y 12 terminaron completas.
5. **Acusación falsa de la compuerta** (`contrato.rs`, `@@DENUEVO`): repetía un POST que crea y tomaba el 409 por un error de lectura.
6. Límites del sandbox blandos (`ulimit -S`, para AddressSanitizer) y el revisor nombra todos los archivos que no le caben.

## Falta, en orden
1. `tests/harness.rs`: dos pruebas (líneas 2385 y 2710) esperan «Este es tu último paso»; ahora el aviso empieza con «Este turno es para cerrar».
2. Pruebas nuevas: 3 negativas cierran y un cierre rechazado reinicia la cuenta; 10 fallos terminan con resumen; 12 ediciones con la prueba en rojo no cortan; archivos que
   no caben; límites blandos dentro del sandbox.
3. `respaldos/revision-20261214/herramientas/n28/construir.sh N33` (batería + binario, 5–8 min). Llama a `bateria.sh` por su ruta en `/tmp`: si ya no está, corregirla.
4. `~/.cache/harness-vivo/fallas/probar.py <binario>`: escenarios de falla, más uno de cierre y uno de corte.
5. Anotar en `REGLA.md` (revision_adaptativa) lo que se va a medir, antes de medir. Tramos con la misma regla: al menos 7 de 12 completas y más que suben que bajan; los 6
   que repiten, 1 tramo como máximo. Son unas 2 h de PC.
6. Candidata final: 6 tareas con revisor local (`--piloto 6 --sin-reservadas`) contra N27-local y una conversación corta con la consola parchada.
7. Si pasa: `respaldos/revision-20261214/instalar.sh <binario>` con la consola y producción sin tareas. Vuelta atrás: `--volver`.
8. Después: `docs/mvp.md`, el .md de Descargas y la memoria.

## Resultados de N27 (12:20)
Revisión con modelo local: PASA (suben 16 de 25, baja 1, 41 de 87 puntos; reservadas 17 de 30, baja 1). Los que repiten: PASA.
Tramos: NO PASA (5 de 12 completas; suben 9, bajan 0); a 3 de las 7 que no cerraron las cortó el harness con las pruebas en verde.
Recordatorios de fallas: NO PASA (100 % con y sin ellos): `recordar_fallas` queda apagado.

## También está en la versión instalada
Puntos 1, 3, 4 y 5 de arriba, y `OOMPolicy=stop`: si el sistema mata por memoria un comando del modelo, systemd detiene todo el harness (lo corrige `instalar.sh`).
