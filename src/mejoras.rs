//! Interruptores de las mejoras del harness, para medir cada una por separado (ablación).
//!
//! `HARNESS_VIVO_DESACTIVAR=constantes,llaves` apaga esas mejoras en el worker; `todas` apaga todas.
//! El mismo binario sirve para la corrida completa y para cada variante, así la comparación es justa.
use anyhow::{Result, bail};
use std::sync::OnceLock;

/// Nombre y qué hace cada mejora que se puede apagar.
pub const MEJORAS: &[(&str, &str)] = &[
    (
        "repeticion",
        "nota cuando una llamada repite el mismo resultado en 12 pasos",
    ),
    (
        "repeticion_fallos",
        "la nota de repetición también para llamadas que fallan igual",
    ),
    (
        "constantes",
        "nota cuando una edición repite otra cambiando solo números",
    ),
    ("llaves", "nota para `echo \"}\" >>` y `sed -i '$ d'`"),
    (
        "corte_sin_ruta",
        "guía propia para un corte que llega antes de la llamada",
    ),
    (
        "sin_orientacion_tras_corte",
        "no agregar la orientación genérica de Laya después de un corte",
    ),
    (
        "aviso_codigo",
        "aviso tras 4 archivos de código sin compilar",
    ),
    (
        "aviso_presupuesto",
        "aviso de presupuesto desde el 60 % de pasos o tiempo",
    ),
    (
        "cierre_comprobado",
        "no cerrar código que no pasó una compilación o prueba",
    ),
    (
        "requisitos",
        "rechazar una vez el cierre con la lista de requisitos de la especificación",
    ),
    (
        "revision",
        "antes de cerrar, el modelo sin la conversación compara el pedido con los archivos (`revision.rs`)",
    ),
    (
        "revision_con_codigo",
        "junto con las observaciones del revisor, entrega el código actual alrededor de las líneas que cita, para ahorrar las relecturas antes de corregir (~156 s por revisión en las corridas de Glimmer)",
    ),
    (
        "tramos",
        "el tope de pasos se corre mientras la tarea avanza y se adelanta si el tiempo se acaba",
    ),
    (
        "lecciones_historial",
        "historial de cada lección y límite a las que no ayudan por parecido",
    ),
    (
        "contexto_error",
        "agregar el código alrededor de los errores del compilador o del traceback",
    ),
    (
        "resumen_archivos",
        "archivos cambiados y última comprobación en el resumen de pasos retirados",
    ),
    (
        "paso_gracia",
        "en el último paso, pedir un cierre con resumen y aceptarlo sin compuertas",
    ),
    (
        "checkpoints",
        "guardar copia previa de archivos antes de editar o escribir para permitir rollback",
    ),
    (
        "cuaderno",
        "inyectar el cuaderno persistente acotado y congelado por tramo en el contexto",
    ),
    (
        "contrato",
        "antes del cierre, correr el programa con los flags, ejemplos y JSON literales de la especificación",
    ),
    (
        "evidencia",
        "rechazar una vez el cierre que cita comandos no ejecutados tras el último cambio",
    ),
    (
        "ventana_tokens",
        "retirar la mitad más antigua de la conversación nativa solo cuando pasa ~36.000 tokens",
    ),
    (
        "rechazo_al_final",
        "el rechazo de cierre va solo como aviso final, no en el primer mensaje (conserva la caché)",
    ),
    (
        "cierre_compila",
        "sin tope de rechazos mientras la última compilación falle",
    ),
    (
        "compilar_auto",
        "tras 6 cambios de código sin compilar (o un ciclo de repeticiones), el harness compila y muestra los errores",
    ),
    (
        "recordar_fallas",
        "las fallas que una revisión confirmó dejan una regla general, y las clases que el modelo repite se le recuerdan al empezar otra tarea",
    ),
    (
        "experiencia",
        "experiencia entre tareas: el harness destila errores resueltos, rechazos y flujos y los muestra al mismo modelo después",
    ),
    (
        "habilidad",
        "al cerrar una tarea, el modelo reescribe su habilidad (procedimiento + trampas) a partir de un resumen del harness, como el ciclo de aprendizaje de Hermes Agent",
    ),
    (
        "bucle_razonamiento",
        "el harness lee la respuesta en streaming y corta un razonamiento que entró en bucle, con una guía para salir",
    ),
    (
        "nucleo_tope",
        "capa de aprendizaje, cabeza acciones.tope: el tope de razonamiento {256,512,1024,2048} sale del estado del paso (reglas v0 o modelo en HARNESS_VIVO_NUCLEO) con exploración registrada",
    ),
    (
        "nucleo_capa",
        "capa de aprendizaje, cabezas restantes (acciones.estrategia, memoria.escribir, memoria.recuperar, contexto.retirar, contexto.componer): usa modelos promovidos cuando existen y mantiene reglas v0 si no",
    ),
    (
        "contrato_http",
        "el contrato también manda un POST vacío a los endpoints que la especificación define sin cuerpo; falla si responden 400 por JSON",
    ),
    (
        "documento_control",
        "cada paso, al final del mensaje, el estado de control explícito: compila, pruebas, advertencias, cambios sin comprobar, contrato y si el cierre está bloqueado (idea de Harness Policy Distillation, sin entrenar)",
    ),
    (
        "repeticion_escalada",
        "el rechazo de una llamada repetida cuenta los rechazos y trae la compilación del proyecto",
    ),
    (
        "fijar_spec",
        "conservar hasta 2 lecturas de SPEC.md (<= 16 KiB) al principio de la ventana nativa cuando se retira un bloque",
    ),
    (
        "orquestador_plan",
        "triaje automático Sistema 1 hacia /plan iterativo y cambio de modos .slh en el Modelo Principal",
    ),
    (
        "departamentos_profundos",
        "despacho de subtareas del plan congelado hacia especialistas profundos (subagentes LoRA/API) y ensamblaje final",
    ),
    (
        "rag_reranker",
        "herramienta agéntica buscar_conocimiento, reranking en dos etapas (ONNX/léxico) y atribución verificada de PDFs/fuentes al cierre",
    ),
    (
        "guia_corte_honesta",
        "si una respuesta se corta sin producir llamada de herramienta, avisar sin inventar escribir_archivo ni tramos de 100 líneas",
    ),
    (
        "circuit_breaker",
        "corte mecánico de ráfagas: tras 3 cortes o 5 fallos seguidos fuerza diagnóstico corto y si persiste (2x umbral) aborta limpio",
    ),
    (
        "escritura_validada",
        "condiciona indexación y recuperación episódica (FTS5/E5) a trayectorias verificadas, excluyendo tareas fallidas o sin compilar",
    ),
    (
        "nucleo_jepa",
        "red chica (LeJEPA/SIGReg + cabeza de Laplace) que mira los últimos 6 pasos y anticipa si viene un bucle; desde que avisa, de cada razonamiento anterior de más de 1.000 caracteres vuelve al modelo solo el final (hasta 800), donde está lo que decidió",
    ),
    (
        "cierre_oportuno",
        "rechaza repetir una comprobación que ya pasó sin cambios de código, y con cargo test en verde + contrato sin fallas le dice al modelo que finalice",
    ),
    (
        "contrato_ejemplos",
        "las pruebas de contrato también mandan los POST de ejemplo de la especificación y revisan que el flag de directorio de datos se use",
    ),
    (
        "guardia_final",
        "al terminar la tarea, si la última comprobación verde ahora falla, revierte solo las ediciones posteriores a ella y se queda con eso si vuelve a pasar",
    ),
    (
        "contrato_get",
        "las pruebas de contrato también piden los GET sin parámetros que la especificación responde con 200 (/healthz, /metrics) y avisan si no responden",
    ),
    (
        "contrato_intermedio",
        "al cruzar el 50% y el 75% de los pasos, tras una comprobación que pasa, prueba el programa contra la especificación y le muestra las fallas al modelo",
    ),
    (
        "freno_lectura_v2",
        "tras 7+ lecturas y ningún cambio en los últimos 10 pasos, el turno pide la primera edición (hasta el 2026-12-13 rechazaba la lectura)",
    ),
    (
        "memoria_bf",
        "con memoria_mdl: el puntaje de la compuerta pasa a factor de Bayes unilateral sobre conteos descontados (γ=0,95, n_eff≤20) menos 0,25·log2(1+tokens); verificado en verificacion_formulas §A",
    ),
    (
        "laya_aduana",
        "Laya sanitizadora: el modelo ONNX de Laya da riesgo/confianza a texto externo (web, MCP, salidas de herramientas) como Sistema 1 de la AduanaExterna, con plazo duro y degradación fail-safe a lo determinista",
    ),
    (
        "adaptacion_film",
        "al cerrar cada tarea nucleo_jepa aprende en qué se equivocó con el modelo en uso (un sesgo por régimen, mezclado según cuánto acierte)",
    ),
    (
        "jepa_adaptador_v2",
        "adaptacion_film v2: prior por modelo con olvido, temperatura, FiLM con AdaGrad y mezcla de tres expertos (estado aparte de la v1)",
    ),
    (
        "atencion_jepa",
        "cuando nucleo_jepa ve parálisis de lectura o un atasco de compilación (p ≥ 0,65), una línea al final del turno le dice al modelo qué hacer; como mucho una cada 6 pasos. Apagarla deja todo lo demás de JEPA igual, para medirla sola",
    ),
    (
        "jepa_ve_chequeos",
        "JEPA cuenta también los errores que el harness encuentra al compilar tras una edición, y sabe que compiló si las pruebas corrieron: en 1.511 tareas repasadas la pérdida baja de 0,645 a 0,609, y los avisos de atasco aciertan más (79 % contra 77 %) y ven más (62 % contra 55 %)",
    ),
    (
        "atencion_sensible",
        "con atencion_jepa, avisa desde p ≥ 0,5 en vez de 0,65: en 403 tareas repasadas acierta parecido (77 % contra 80 % en atascos, 73 % contra 70 % en parálisis) y ve más (61 % contra 49 %, 41 % contra 18 %)",
    ),
    (
        "atencion_con_control",
        "sortea cada aviso de atencion_jepa entre darlo y guardarlo, mira si el problema previsto llegó en los 6 pasos siguientes y, por modelo, deja de dar los avisos que no lo evitan",
    ),
    (
        "razonamiento_cortado_fuera",
        "no devolver al modelo un razonamiento que el motor cortó sin que escribiera nada, ni uno copiado de un paso anterior",
    ),
    (
        "ventana_proporcional",
        "el umbral de retiro de la mitad más antigua de la conversación escala con la ventana del modelo: mín(0,75·V, V − 18.700); a 128K retira a los ~98K en vez de los 36K fijos calibrados para 64K",
    ),
    (
        "aviso_plazo",
        "cuando un bash se detiene por plazo o por quedarse quieto, dice al modelo qué suele causarlo y cómo evitarlo, en vez de que lo repita igual (A/B LoRA v5: 3 plazos de 300 s seguidos = 15 min perdidos)",
    ),
    (
        "chequeo_tras_edicion",
        "tras editar un .rs de un proyecto Cargo corre cargo check (~0,1 s) y pega hasta 6 errores a la salida de la edición; ahorra el turno de compilar (5-8 % de los pasos en trazas reales)",
    ),
    (
        "memoria_mdl",
        "compuerta MDL de experiencias: solo entra un recuerdo si n·log2(p̂/p0) − 0,25·log2(1+tokens) > 0 (p̂ Beta-Binomial, α0=2), máximo 2 y uno corto en exploración",
    ),
    (
        "memoria_con_control",
        "cada lección de experiencia que iba a entrar se sortea por tarea entre mostrarla y guardarla, y se compara cómo salen las tareas con ella y sin ella; la que no mejora nada deja de mostrarse casi siempre. Sin esto «ayudó en 87 de 104» no dice si la tarea habría salido bien igual (base local 2026-12-22: 86 % de las tareas se completan)",
    ),
    (
        "mundo_jepa",
        "memoria del mundo: lleva qué casos pasan, cuáles se rompieron y el mejor resultado de un turno a otro (foto como evento al cerrar cada tarea) y, tras cada corrida de pruebas, dice esos hechos y en qué grupo seguir; nunca el pronóstico (PreVision, arXiv 2612.04946). Si ningún archivo cambió desde la última corrida de la misma prueba, reutiliza su salida en vez de correrla (Build Systems à la Carte, ICFP 2018)",
    ),
    (
        "mundo_con_control",
        "sortea cada aviso de mundo_jepa (`rotos` o `foco`) entre mostrarlo y guardarlo con GrupoDeControl, y al cerrar la tarea mide si la siguiente corrida tras editar arregló casos; por modelo, los avisos que no ayudan dejan de mostrarse casi siempre",
    ),
    (
        "resumen_tras_fijados",
        "el resumen de los pasos retirados va después de la especificación fijada y no en el primer mensaje: así un retiro no obliga al motor a releerla (en Pampa, 19-12, ~3.500 tokens por retiro, uno cada ~5 pasos con 32K)",
    ),
    (
        "sin_pensar_tras_corte",
        "si el paso anterior llegó al tope de razonamiento sin escribir nada, este va sin razonamiento: el modelo responde directo con su acción (NoThinking, Ma et al. 2025, arXiv 2504.09858: con poco presupuesto de tokens, no pensar rinde igual o mejor). En el turno 1 de Pampa (19-12) pasó 7 veces en «rama» y 12 en «mundo», a ~50 s cada una, casi siempre con el intérprete a medio escribir en el razonamiento",
    ),
    (
        "tope_razonamiento_adaptativo",
        "sin esfuerzo explícito, el tope de razonamiento de cada paso es media + 4 desviaciones del largo de los razonamientos que el modelo terminó solo en el tramo, entre 1.024 y 3.072 tokens (el estimador de plazos de TCP, RFC 6298). En Pampa (19-12) el 99 % terminó bajo 600 tokens y 21 de los 22 que pasaron de 2.000 no escribieron nada",
    ),
    (
        "recientes_sin_pasos_ajenos",
        "en modo nativo, «Eventos recientes» del primer mensaje no lleva herramientas de otra tarea (sí los mensajes y respuestas). En Pampa (19-12), desde el turno 2 llevaba las 11 últimas lecturas del turno anterior: ~4.000 de los ~10.800 tokens fijos de cada pedido, con lo que la ventana retiraba cada 2 a 4 pasos y dejaba 2 a la vista",
    ),
    (
        "rescatar_corte",
        "si un escribir_archivo se corta por el tope de salida, el harness guarda las líneas completas que alcanzó a escribir y el modelo sigue con anexar:true, en vez de mandar todo otra vez. En Pampa (19-12) «mundo» perdió así dos archivos enteros (~8.000 tokens, ~215 s)",
    ),
    (
        "python_es_python3",
        "donde no hay `python` pero sí `python3`, `python` y `pip` llaman a `python3` en los comandos del modelo. En las tareas largas del 18-12, 240 de 320 tareas perdieron su primer paso con «python: command not found»",
    ),
    (
        "errores_con_causa",
        "tras editar un .rs, cada error de cargo check va con las líneas que lo explican (dónde se usa `self` dentro del hilo, dónde se tomó el préstamo) y con el cambio que propone rustc; el formato corto solo da la línea del error. Con él, Glimmer dio 20 pasos alrededor de un `cannot move out of self` (22-12) y Qwen4 repitió siete veces el mismo chequeo por un `eprintln(` sin `!`",
    ),
    (
        "margen_ventana_chica",
        "con 32K de ventana, la conversación se recorta al pasar 20.068 tokens y no 14.068: el margen reservaba 10.000 tokens para la salida de una herramienta, que viene acotada a 8 KB (~2.700). En las seis corridas largas de Glimmer los recortes gastaron el 22 % del tiempo en releer; simulado sobre ellas, 27 recortes en vez de 45 y 11 pasos a la vista en vez de 7",
    ),
    (
        "escape_tras_repeticion",
        "si el paso anterior repitió una llamada que ya había dado exactamente el mismo resultado, el siguiente se muestrea con el escape de bucle más suave (temperatura 0,6) en vez de esperar al primer rechazo: con decodificación voraz el mismo contexto da la misma salida (Holtzman et al. 2020). En Pampa (20-12) «mundo» corrió 27 veces la misma llamada dos veces seguidas antes de que el rechazo del tercer intento subiera la temperatura",
    ),
    (
        "escape_tras_corte",
        "si los pasos anteriores se cortaron al tope de salida (`respuesta_cortada`), el siguiente usa la escalera de escape de bucle (temperatura 0,6/0,8/1,0 y penalización de presencia 0,4/0,8/1,2) sin tocar la caché KV: en LedgerPulse (22-12) Glimmer repitió 26 cortes en rachas de hasta 7 a T=0 (~1.500 s, 96 % de aceptación especulativa en bucle repetitivo)",
    ),
    (
        "jepa_aprende_en_tarea",
        "el adaptador de JEPA aprende de la tarea en curso cada 8 ventanas ya cerradas, en vez de solo al terminarla (retroalimentación demorada, Joulani et al. 2013). Repasando trazas: en Pampa (19-12) la habilidad del v2 pasa de −3,3 % a +2,9 %; en las tareas largas del 18-12 queda igual",
    ),
    (
        "copia_lecturas",
        "con mundo_jepa, vuelve a poner en el pedido, una vez cada línea, lo que mostraron las lecturas que la ventana retiró. Apagada: en Pampa (19-12) agrandó el pedido hasta 41 KB, el modelo respondió el triple de largo y «mundo» hizo 13 casos contra 103 de «rama»",
    ),
    (
        "conductas_vivas",
        "al cerrar cada tarea rehace la caja de conductas con las últimas 25 tareas (0,13 s medido sobre la base de la corrida de 10 h); sin esto la caja solo se arma con el comando `conductas`, así que en Colab las conductas nunca intervenían",
    ),
    (
        "laboratorio_efimero",
        "habilita `ensayar_en_laboratorio`: sub-contexto efímero (`lab.sqlite`) + clon aislado en `bwrap` para explorar y depurar sin manchar el contexto principal ni el proyecto real, con promoción atómica verificada",
    ),
];

/// Mejoras experimentales: fuera del MVP v4 (docs/mvp.md) hasta probarlas aisladas contra él.
/// Apagadas por omisión; se encienden una a una con `HARNESS_VIVO_ACTIVAR=nombre,...` (o `todas`).
/// Promovidas a MVP v2 (2026-12-03): `documento_control`, `guia_corte_honesta`, `contrato_http`,
/// `nucleo_jepa`, `circuit_breaker`, `escritura_validada`.
/// Promovidas a MVP v3 (2026-12-05): `guardia_final`, `contrato_intermedio`, `contrato_get`.
/// Promovidas a MVP v4 (2026-12-08, velocidad + KV cache 96–99% + retención de contexto en tareas largas):
/// `fijar_spec`, `ventana_proporcional`, `chequeo_tras_edicion`, `cierre_oportuno`,
/// `aviso_plazo`, `contrato_ejemplos`.
/// Promovidas el 2026-12-13: `freno_lectura_v2` y `razonamiento_cortado_fuera` (ya corrían en producción) y
/// `adaptacion_film`. Quitadas por perder su comparación: `footguns`, `freno_lectura` (v1), `reserva_razonamiento`,
/// `reserva_observada`, `contrato_por_cambio`, `tope_adaptativo`.
/// Retirada a opt-in en MVP v4: `documento_control` (un mensaje `user` efímero en cada paso
/// envenena el checkpoint `turn_at` de PolyStrata Qwen4 DeltaNet y desplomaba el KV hit de ~96%
/// a 35–51%; además `LoRA v7` HPD ya destiló el estado de control y `exportar-trayectorias --con-control`
/// sigue computándolo intacto).
pub const EXPERIMENTALES: &[&str] = &[
    "jepa_ve_chequeos",
    "recordar_fallas",
    "documento_control",
    "experiencia",
    "habilidad",
    "bucle_razonamiento",
    "nucleo_tope",
    "nucleo_capa",
    "orquestador_plan",
    "departamentos_profundos",
    "rag_reranker",
    "memoria_mdl",
    "laboratorio_efimero",
    "memoria_bf",
    "memoria_con_control",
    "atencion_sensible",
    "atencion_con_control",
    "laya_aduana",
    "jepa_adaptador_v2",
    "conductas_vivas",
    "mundo_jepa",
    "mundo_con_control",
    "copia_lecturas",
    "sin_pensar_tras_corte",
    "tope_razonamiento_adaptativo",
    "recientes_sin_pasos_ajenos",
    "rescatar_corte",
    "jepa_aprende_en_tarea",
    "escape_tras_repeticion",
    "escape_tras_corte",
    "errores_con_causa",
    "margen_ventana_chica",
    "revision_con_codigo",
];

fn lista(variable: &str) -> Vec<String> {
    std::env::var(variable)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

fn apagadas() -> &'static [String] {
    static APAGADAS: OnceLock<Vec<String>> = OnceLock::new();
    APAGADAS.get_or_init(|| lista("HARNESS_VIVO_DESACTIVAR"))
}

fn encendidas() -> &'static [String] {
    static ENCENDIDAS: OnceLock<Vec<String>> = OnceLock::new();
    ENCENDIDAS.get_or_init(|| lista("HARNESS_VIVO_ACTIVAR"))
}

/// Si la mejora está encendida. Las del MVP lo están salvo que `HARNESS_VIVO_DESACTIVAR` las nombre; las
/// experimentales solo si `HARNESS_VIVO_ACTIVAR` las nombra (y ninguna lista las apaga).
pub fn activa(mejora: &str) -> bool {
    debug_assert!(
        MEJORAS.iter().any(|(n, _)| *n == mejora),
        "mejora desconocida: {mejora}"
    );
    if apagadas().iter().any(|a| a == mejora || a == "todas") {
        return false;
    }
    if encendidas().iter().any(|a| a == mejora || a == "todas") {
        return true;
    }
    if let Some(perfil) = perfil_del_modelo() {
        if perfil.desactivar.iter().any(|a| a == mejora) {
            return false;
        }
        if perfil.activar.iter().any(|a| a == mejora) {
            return true;
        }
    }
    !EXPERIMENTALES.contains(&mejora)
}

/// MVP v3 (2026-12-04): interruptores según el modelo, medidos en el cribado N+1 multimodelo
/// (`docs/mapa-mejoras-mvp.md`).  Las variables explícitas `HARNESS_VIVO_ACTIVAR/DESACTIVAR` mandan sobre esto;
/// `HARNESS_VIVO_PERFILES_MODELO=<json>` reemplaza la tabla y `HARNESS_VIVO_PERFILES_MODELO=0` la apaga (MVP v2 puro).
const PERFILES_MODELO: &str = r#"{
  "qwen4_35b": {"desactivar": ["documento_control"]},
  "qwen4-35b-a3b-iq4_xs": {"desactivar": ["documento_control"]}
}"#;

#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct PerfilModelo {
    #[serde(default)]
    pub activar: Vec<String>,
    #[serde(default)]
    pub desactivar: Vec<String>,
}

fn modelo_actual() -> &'static std::sync::RwLock<Option<String>> {
    static M: OnceLock<std::sync::RwLock<Option<String>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

/// El worker anota el modelo de la tarea que va a ejecutar (`experiencia::modelo_de`).
pub fn fijar_modelo(modelo: &str) {
    if let Ok(mut m) = modelo_actual().write()
        && m.as_deref() != Some(modelo)
    {
        *m = Some(modelo.to_owned());
    }
}

fn perfiles() -> &'static std::collections::HashMap<String, PerfilModelo> {
    static P: OnceLock<std::collections::HashMap<String, PerfilModelo>> = OnceLock::new();
    P.get_or_init(|| {
        let texto = match std::env::var("HARNESS_VIVO_PERFILES_MODELO") {
            Ok(v) if v == "0" => return Default::default(),
            Ok(v) if !v.is_empty() => std::fs::read_to_string(&v).unwrap_or_default(),
            _ => PERFILES_MODELO.to_owned(),
        };
        serde_json::from_str(&texto).unwrap_or_default()
    })
}

/// Perfil de interruptores del modelo anotado, si tiene uno.
/// Busca coincidencia exacta y, si no existe, el prefijo más largo seguido de `-` o `_`
/// (así un LoRA fusionado `qwen4-35b-a3b-iq4_xs-hpd6` hereda el perfil de `qwen4-35b-a3b-iq4_xs`).
pub fn perfil_del_modelo() -> Option<PerfilModelo> {
    let m = modelo_actual().read().ok()?.clone()?;
    buscar_perfil_modelo(perfiles(), &m)
}

fn buscar_perfil_modelo(
    mapa: &std::collections::HashMap<String, PerfilModelo>,
    modelo: &str,
) -> Option<PerfilModelo> {
    if let Some(p) = mapa.get(modelo) {
        return Some(p.clone());
    }
    mapa.iter()
        .filter(|(k, _)| {
            modelo
                .strip_prefix(k.as_str())
                .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('_'))
        })
        .max_by_key(|(k, _)| k.len())
        .map(|(_, p)| p.clone())
}

/// Rechaza nombres que no existen, para que un error de tipeo no deje una mejora encendida o apagada sin
/// aviso. Devuelve las apagadas.
pub fn validar() -> Result<Vec<String>> {
    let nombres: Vec<&str> = MEJORAS.iter().map(|(n, _)| *n).collect();
    for (variable, valores) in [
        ("HARNESS_VIVO_DESACTIVAR", apagadas()),
        ("HARNESS_VIVO_ACTIVAR", encendidas()),
    ] {
        let desconocidas: Vec<&String> = valores
            .iter()
            .filter(|a| *a != "todas" && !nombres.contains(&a.as_str()))
            .collect();
        if !desconocidas.is_empty() {
            bail!(
                "{variable} nombra mejoras que no existen: {desconocidas:?}. Válidas: todas, {}",
                nombres.join(", ")
            );
        }
    }
    Ok(apagadas().to_vec())
}

/// `HARNESS_VIVO_DETERMINISTA=1` (2026-12-05): quita del prompt lo que cambia entre corridas idénticas sin que el modelo
/// haga nada distinto (minutos restantes, fecha, ruta absoluta del proyecto, tiempos de cargo) y el tope de salida
/// calculado por velocidad.  Para evaluar con menos ruido; junto al motor con `--suffix-draft 0`.
pub fn determinista() -> bool {
    static D: OnceLock<bool> = OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("HARNESS_VIVO_DETERMINISTA").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Reemplaza solo las rutas del proyecto por `.` (sin tocar duraciones literales ni reordenar líneas):
/// segura para salidas de lectura de archivos (`leer_archivo`, `buscar`, `listar`, comandos JSON).
pub fn normalizar_rutas_proyecto(salida: &str, proyecto: &std::path::Path) -> String {
    let mut s = salida.to_owned();
    let mut rutas = vec![proyecto.display().to_string()];
    if let Ok(c) = proyecto.canonicalize() {
        rutas.push(c.display().to_string());
    }
    rutas.sort_by_key(|r| std::cmp::Reverse(r.len()));
    for r in rutas.iter().filter(|r| r.len() > 1) {
        s = s.replace(r.as_str(), ".");
    }
    s
}

/// Normaliza una salida de comando/compilación/error para `determinista()`: ruta del proyecto → `.`,
/// rutas temporales `mktemp` → `/tmp/tmp.X`, tiempos → `Xs`, plazos `N s` → `X s`, TIDs de pánico → `(#)`
/// y orden determinista de líneas `test ...`.
/// NO debe aplicarse a `leer_archivo` ni a salidas JSON de comandos registrados (corrompería literales como `30s`/`500ms`).
pub fn normalizar_salida(salida: &str, proyecto: &std::path::Path) -> String {
    let s = normalizar_rutas_proyecto(salida, proyecto);
    static MKTEMP: OnceLock<regex::Regex> = OnceLock::new();
    let re_tmp = MKTEMP.get_or_init(|| regex::Regex::new(r"/tmp/tmp\.[A-Za-z0-9_.-]+").unwrap());
    let s = re_tmp.replace_all(&s, "/tmp/tmp.X");
    static TIEMPOS: OnceLock<regex::Regex> = OnceLock::new();
    let re = TIEMPOS.get_or_init(|| regex::Regex::new(r"\b\d+(?:\.\d+)?(?:ms|s)\b").unwrap());
    let s = re.replace_all(&s, "Xs");
    static PLAZO_S: OnceLock<regex::Regex> = OnceLock::new();
    let re_plazo = PLAZO_S.get_or_init(|| regex::Regex::new(r"\b(plazo de )\d+( s)\b").unwrap());
    let s = re_plazo.replace_all(&s, "${1}X${2}");
    static HILO_TID: OnceLock<regex::Regex> = OnceLock::new();
    let re_tid =
        HILO_TID.get_or_init(|| regex::Regex::new(r"(thread '[^']+' \()\d+(\) panicked)").unwrap());
    let s = re_tid.replace_all(&s, "${1}#${2}");
    // `cargo test` corre en paralelo: los bloques de líneas `test x ... ok` salen en otro orden cada vez.
    let mut out: Vec<String> = Vec::new();
    let mut bloque: Vec<String> = Vec::new();
    for l in s.lines() {
        if l.starts_with("test ") && l.contains(" ... ") {
            bloque.push(l.to_owned());
        } else {
            bloque.sort();
            out.append(&mut bloque);
            out.push(l.to_owned());
        }
    }
    bloque.sort();
    out.append(&mut bloque);
    let mut r = out.join("\n");
    if s.ends_with('\n') {
        r.push('\n');
    }
    r
}

#[cfg(test)]
mod pruebas_determinista {
    #[test]
    fn normaliza_rutas_tiempos_y_orden_de_pruebas() {
        let p = std::path::Path::new("/tmp/proy-xyz");
        let s =
            "error en /tmp/proy-xyz/src/a.rs\ntest b ... ok\ntest a ... ok\nfinished in 0.43s\n";
        assert_eq!(
            super::normalizar_salida(s, p),
            "error en ./src/a.rs\ntest a ... ok\ntest b ... ok\nfinished in Xs\n"
        );
    }

    #[test]
    fn normalizar_rutas_proyecto_no_corrompe_duraciones_literales() {
        let p = std::path::Path::new("/tmp/proy-aa-1");
        let spec = "TTL por defecto: 30s, timeout 500ms en /tmp/proy-aa-1/SPEC.md\n";
        assert_eq!(
            super::normalizar_rutas_proyecto(spec, p),
            "TTL por defecto: 30s, timeout 500ms en ./SPEC.md\n"
        );
    }

    #[test]
    fn normaliza_mktemp_plazo_y_tid_panico() {
        let p = std::path::Path::new("/tmp/proy-aa-1");
        let s = "proceso excedió el plazo de 297 s en /tmp/tmp.Ab12Cd\nthread 't::x' (296) panicked at src/lib.rs:1\n";
        assert_eq!(
            super::normalizar_salida(s, p),
            "proceso excedió el plazo de X s en /tmp/tmp.X\nthread 't::x' (#) panicked at src/lib.rs:1\n"
        );
    }

    #[test]
    fn perfil_del_modelo_hereda_prefijo_para_loras() {
        let mapa: std::collections::HashMap<String, super::PerfilModelo> =
            serde_json::from_str(super::PERFILES_MODELO).unwrap();
        let p_hpd6 = super::buscar_perfil_modelo(&mapa, "qwen4-35b-a3b-iq4_xs-hpd6")
            .expect("LoRA hpd6 debe heredar el perfil base de qwen4");
        assert!(p_hpd6.desactivar.iter().any(|x| x == "documento_control"));
        assert!(super::buscar_perfil_modelo(&mapa, "otro-modelo-7b").is_none());
        assert!(
            super::buscar_perfil_modelo(&mapa, "qwen4-35b-a3b-iq4_xs2").is_none(),
            "no debe coincidir sin delimitador '-' o '_'"
        );
    }
}
