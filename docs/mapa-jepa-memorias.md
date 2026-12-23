# Qué aprende el harness y cómo le llega al modelo (2026-12-22)

Medido sobre la base local de la consola (140 tareas, 11 al 20-12, casi todas con Qwen4 hpd8-auto) y su almacén de
experiencia. Sin GPU. El repaso de JEPA usa el binario de esta rama sobre una copia.

## Mapa

| Pieza | Qué aprende | Cómo le llega al modelo | Qué se midió |
|---|---|---|---|
| `nucleo_jepa` | nada (pesos fijos) | desde que ve un bucle, resume los razonamientos viejos | frenó en 14 de 128 tareas |
| `adaptacion_film` (v1), `jepa_adaptador_v2` | el sesgo de cada modelo frente a la red | solo cambia el pronóstico de JEPA | pérdida 0,721 → 0,542 (v1) y 0,529 (v2); climatología 0,583 |
| `atencion_jepa` | nada | una línea al final del turno | 0 avisos en la base: ninguna propuesta en las 2.240 señales que ya la incluían |
| `experiencia` | lecciones y su crédito | primer mensaje, fijo toda la tarea | ver abajo |
| `mundo_jepa` | qué casos pasan y cuáles se rompieron | tras cada corrida de pruebas | apagada en la consola; medida solo en Pampa |

Por modelo, con hpd8-auto (106 de las 119 tareas repasadas) el adaptador no le gana a la climatología: −9 % (v1) y −5 %
(v2) en log loss. Con hpd4 y hpd7 sí gana (+38 a +41 %), con 4 y 9 tareas. Mejorar más el pronóstico no cambia lo que
recibe el modelo mientras la única salida activa sea resumir razonamientos.

## Problema de la experiencia

El crédito contaba las tareas que salieron bien después de ver la lección, sin tareas que no la vieran:

| Lección | Tareas que la vieron | «Ayudó» | Lectura |
|---|---|---|---|
| flujo de Python | 104 | 84 % | el modelo completa el 86 % de sus tareas |
| pasos agotados | 108 | 84 % | igual |
| no cerrar sin comprobar | 115 | 30 % | el problema volvió en 77 tareas y se seguía mostrando |

`memoria_mdl` tampoco lo resuelve con su base fija de 0,5: el flujo puntúa +74,9 bits con 0,5 y −5,2 con 0,86.

## Cambio: `memoria_con_control` (apagada hasta su A/B)

Cada lección elegida se sortea por tarea entre mostrarla y guardarla, y las dos ramas se juzgan con la misma regla. La
probabilidad de mostrarla es 0,1 + 0,8·P(con > sin + 0,02), con creencias Beta y olvido 0,95. Fórmula y simulación en
`scripts/verificacion_formulas.py §H`: si la lección estorba (0,60 contra 0,86) la ve el 15 % de las tareas; si da igual,
el 45 %; si ayuda (0,86 contra 0,60), el 83 %, a costa de 4 puntos frente a mostrarla siempre.

`HARNESS_VIVO_EXPERIENCIA=… harness-vivo experiencia-efecto` lista cada lección con sus dos ramas.

Límites: el resultado es sí o no por tarea, así que una lección que solo ahorra pasos se ve como neutra; y con pocas
tareas al día la comparación tarda. Falta la A/B con modelo real (≥ 3 repeticiones, tareas largas).

## JEPA: de predecir a comprobar que sirve

Repaso de 403 tareas distintas (6.842 ventanas, 161 bases, sin la tarea retenida), con el adaptador v2:

| Aviso | Con qué frecuencia pasa | Desde 0,65: acierta / cubre | Desde 0,5: acierta / cubre |
|---|---|---|---|
| atasco | 13 % | 80 % / 49 % | 77 % / 61 % |
| parálisis de lectura | 12 % | 70 % / 18 % | 73 % / 41 % |
| bucle (freno, ya desde 0,5) | 9 % | 81 % / 15 % | 80 % / 26 % |

El pronóstico es bueno, pero acertar no prueba que el aviso ayude: de eso se ocupa `atencion_con_control`. Con hpd8-auto en
la base local no hubo atascos y ninguno de los dos umbrales habría dado un aviso útil; el cambio importa con otros modelos
y tareas más difíciles.

Probado y descartado: que JEPA reconozca también `tsc`, `make`, `node --test`, `jest` o `python3 tests/x.py` como
comprobación. La red no se entrenó con eso y su pérdida sube (0,742 → 0,746). Queda para cuando se reentrene.

Reentrenar la red (2026-12-22, primer intento sobre 6.044 ventanas posteriores a los pesos vigentes, encargos no vistos):

| Red | Pérdida | Bucles vistos (≥ 0,5) | Atascos (≥ 0,65): acierta / cubre |
|---|---|---|---|
| vigente | 0,679 | 12 % | 81 % / 53 % |
| continuada | 0,645 | 0,4 % | 79 % / 59 % |
| continuada con ancla 1 | 0,659 | 0 % | 80 % / 56 % |

En ese intento se conservó la vigente porque dejaba de ver bucles. El diagnóstico posterior (2026-12-23) encontró dos
causas: (1) `huella_encargo` agrupaba solo por los primeros 120 caracteres de `objetivo`, haciendo que el 82 % de las
muestras (16 familias de pruebas con `SPEC.md`) colisionara en un solo pliegue, y (2) `jepa_ve_chequeos` corregía
4.237 pasos mal etiquetados (1.801 donde ya compilaba tras editar y 2.436 donde había errores tras editar).

Segundo reentrenamiento (2026-12-23) con `huella_encargo` separado por familia de proyecto, exclusión también por
`perfil["proyecto"]` (sin tareas reservadas ni `tinyquery`), `jepa_ve_chequeos` y continuación desde los pesos vigentes
(`lr=3e-4`, 4 épocas, `peso_bucle=1,8`, 1.906 tareas únicas / 25.509 muestras). Medido en las **7.176 ventanas
posteriores al 2026-12-13** (nunca vistas por la red vigente, validación cruzada 5-fold por encargo, adaptador v2):

| Variante | Red (loss) | v2 (loss) | Acierto v2 | Bucle ≥ 0,5 (p/c) | Atasco ≥ 0,65 (p/c) | Parálisis ≥ 0,65 (p/c) |
|---|---|---|---|---|---|---|
| vigente (`jepa_ve_chequeos` apagado) | 0,7876 | 0,7579 | 73,6 % | 0,738 / 0,197 | 0,742 / 0,315 | 0,797 / 0,155 |
| vigente (`jepa_ve_chequeos` encendido) | 0,7661 | 0,7217 | 76,4 % | 0,738 / 0,197 | 0,779 / 0,436 | 0,797 / 0,159 |
| **reentrenada (`jepa_ve_chequeos` encendido)** | **0,7205** | **0,6936** | **77,2 %** | 0,725 / 0,188 | **0,789** / 0,422 | **0,802 / 0,174** |
| **reentrenada (`jepa_ve_chequeos` apagado)** | **0,7635** | **0,7469** | **74,6 %** | **0,740** / 0,188 | **0,759** / 0,304 | **0,799 / 0,161** |

Por modelo (v2, post-13-12): `hpd7` 0,7656 → 0,7346, `hpd8-auto` 0,6269 → 0,6077 y `Glimmer` 0,7495 → 0,7072. En las
27.111 ventanas totales (5-fold CV) las 3/3 semillas pasan el criterio de adopción (`v2` 0,6004 → 0,5984, cobertura de
bucles 0,234 → 0,240). **Adoptada** en `assets/jepa-base/`. Al cambiar los pesos (nuevo `world_sha256`) y separar la
clave del adaptador (`clave_adaptador`, sufijo `:chequeos` cuando `jepa_ve_chequeos` está encendido), el adaptador de
cada modelo parte limpio sin arrastrar estados viejos.

## Adaptador v2: corrección de AdaGrad y evidencia por tarea (2026-12-23)

Al medir la red reentrenada en `jepa-repasar`, `jepa_adaptador_v2` perdía contra `v1` en los tres conjuntos porque el
experto 2 (`prior + temperatura + FiLM`) quedaba peor que la red sola (`0,6888` vs `0,6812` post-13-12): sin
amortiguación `ε` en AdaGrad, cualquier gradiente inicial chico saltaba el paso completo (`±0,25` en cada coordenada),
sumar `prior` móvil hacía a FiLM perseguir un blanco cambiante y una sola tarea larga volcaba Hedge.

Con tres ajustes (`EPS_ADAGRAD = 2,0`, `PASO_FILM = 0,15`, experto 2 sin `prior` duplicado y `EVIDENCIA_MAX_TAREA = 3,0`,
conservando el formato JSON de estado), `v2` pasa a superar tanto al `v2` anterior como a `v1` en los tres conjuntos:

| Conjunto | Red | `v1` | `v2` antes | **`v2` corregido** | Acierto `v2` |
|---|---:|---:|---:|---:|---:|
| Consola local (119 tareas, 2.397 ventanas) | 0,6054 | 0,4949 | 0,4959 | **0,4839** | **86,3 %** |
| Post-13-12 (415 tareas, 7.497 ventanas) | 0,6695 | 0,6268 | 0,6360 | **0,6242** | **79,1 %** |
| Total (1.035 tareas, 27.111 ventanas) | 0,5969 | 0,5744 | 0,5786 | **0,5734** | **79,4 %** |

En la base local, `hpd8-auto` queda en `0,4539` (+22,2 % sobre la climatología `0,5834`, antes perdía por −5 %).

## Siguiente

1. A/B con modelo real (≥ 3 repeticiones, tareas largas), una mejora a la vez: `memoria_con_control`,
   `atencion_con_control`, `atencion_sensible`, `jepa_ve_chequeos`, `mundo_con_control`.
2. Evaluar si el detector ampliado (`tsc`, `make`, `node --test`, `jest`, `python3 tests/x.py`) suma valor al volver a
   entrenar.
