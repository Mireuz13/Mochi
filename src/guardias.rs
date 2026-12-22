//! Cadenas OOP polimórficas de guardias de herramientas (`GuardiaHerramienta`) y compuertas de
//! cierre (`CompuertaCierre`) para `harness-vivo`.
//!
//! Extiende la filosofía de `crate::oop::Guardia` al runtime del worker: en lugar de cadenas
//! procedurales fijas, `Trabajador` compone objetos `Send + Sync` intercambiables y extensibles por
//! perfil o prueba.

use crate::{
    persistencia::Almacen,
    tipos::{Perfil, Tarea, cortar},
};
use anyhow::Result;
use regex::Regex;
use serde_json::{Map, Value, json};
use std::{
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, LazyLock},
};

pub type FuturoLocal<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

// ---------------------------------------------------------------------------
// Guardias sobre resultados de herramientas
// ---------------------------------------------------------------------------

pub struct ContextoGuardia<'a> {
    pub db: &'a Almacen,
    pub perfil: &'a Perfil,
    pub tarea: &'a Tarea,
    pub nombre: &'a str,
    pub argumentos: &'a Value,
    pub huella: &'a str,
    pub es_fallo: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Intervencion {
    pub etiqueta: &'static str,
    pub nota: String,
}

/// Contrato polimórfico de una guardia que inspecciona la salida o fallo de una herramienta.
pub trait GuardiaHerramienta: Send + Sync {
    fn nombre(&self) -> &'static str;

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        salida_actual: &str,
    ) -> Result<Option<Intervencion>>;

    /// `true` si su nota reemplaza la salida en vez de agregarse al final.
    fn reemplaza(&self) -> bool {
        false
    }
}

/// Cadena ordenada y componible de [`GuardiaHerramienta`].
#[derive(Clone, Default)]
pub struct CadenaGuardias {
    guardias: Vec<Arc<dyn GuardiaHerramienta>>,
}

impl CadenaGuardias {
    pub fn vacia() -> Self {
        Self {
            guardias: Vec::new(),
        }
    }

    pub fn estandar() -> Self {
        Self::vacia()
            .agregar(Arc::new(GuardiaRelectura))
            .agregar(Arc::new(GuardiaRepeticionSalida))
            .agregar(Arc::new(GuardiaLlavesOConstantes))
            .agregar(Arc::new(GuardiaContextoError))
            .agregar(Arc::new(GuardiaFaltante))
            .agregar(Arc::new(GuardiaExperienciaReactiva))
            .agregar(Arc::new(GuardiaCircuitBreaker::por_defecto()))
            .agregar(Arc::new(GuardiaPlazoAgotado))
    }

    pub fn agregar(mut self, guardia: Arc<dyn GuardiaHerramienta>) -> Self {
        self.guardias.push(guardia);
        self
    }

    pub fn nombres(&self) -> Vec<&'static str> {
        self.guardias.iter().map(|g| g.nombre()).collect()
    }

    pub fn aplicar(
        &self,
        ctx: &ContextoGuardia<'_>,
        texto: &mut String,
        intervenciones: &mut Vec<&'static str>,
    ) -> Result<()> {
        for g in &self.guardias {
            if let Some(inter) = g.evaluar(ctx, texto)? {
                if g.reemplaza() {
                    *texto = inter.nota;
                } else {
                    texto.push_str(&inter.nota);
                }
                intervenciones.push(inter.etiqueta);
            }
        }
        Ok(())
    }
}

/// Comienzo de la salida que reemplaza [`GuardiaRelectura`].
pub const MARCA_RELECTURA: &str = "[memoria] No te lo muestro otra vez";
/// Bytes de contenido (sin líneas vacías ni cortas) desde los que una lectura repetida se reemplaza; una más chica cuesta
/// menos que el aviso.
const RELECTURA_MIN_BYTES: usize = 1500;
/// Parte de la lectura que ya tiene que haberse visto, por bytes de contenido.
const RELECTURA_PARTE_VISTA: f64 = 0.85;
/// Bytes que se muestran, a lo más, de lo que no se había visto.
const RELECTURA_NUEVO_MAX: usize = 1500;

/// Memoria episódica de lo leído (`mundo_jepa`, experimental): una lectura cuyo contenido el modelo ya vio en esta tarea,
/// sin que cambiara ningún archivo después, se reemplaza por un aviso con solo lo que no había visto.
///
/// El problema que corta, medido en el proyecto continuo de Pampa (2026-12-17, brazo «mundo», turno 1): 60 pasos
/// leyendo con `cat` las mismas carpetas de casos en otras combinaciones, sin escribir una línea. Cada volcado pasaba de
/// 8 KB, el harness le dejaba ver el comienzo y el final, y la ventana de 32 K tokens soltaba lo leído a los pocos pasos;
/// el modelo volvía a pedirlo. Los avisos de texto («Llevas 10 lecturas…», la atención de JEPA) llegaron y no lo
/// frenaron, porque se agregaban a una salida de 8 KB que el modelo sí quería leer.
///
/// Es la memoria episódica de CoALA (Sumers et al. 2023, arXiv 2309.02427) usada para decidir la acción: el registro de
/// eventos ya sabe qué vio el modelo. Que la respuesta del entorno sea breve y diga qué hacer en vez de repetir lo mismo
/// sigue la interfaz agente-computadora de SWE-agent (Yang et al. 2024, arXiv 2405.15793), donde volcar archivos enteros
/// en el contexto empeoraba al agente. Sin fuente, decisiones de este harness: comparar por líneas, los umbrales
/// ([`RELECTURA_MIN_BYTES`], [`RELECTURA_PARTE_VISTA`]) y que cualquier escritura vuelva a empezar la cuenta.
pub struct GuardiaRelectura;

impl GuardiaHerramienta for GuardiaRelectura {
    fn nombre(&self) -> &'static str {
        "relectura"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        if ctx.es_fallo || !crate::mejoras::activa("mundo_jepa") {
            return Ok(None);
        }
        Ok(nota_relectura(
            ctx.db,
            &ctx.tarea.id,
            ctx.nombre,
            ctx.argumentos,
            salida_actual,
            crate::mejoras::activa("copia_lecturas"),
        )?
        .map(|nota| Intervencion {
            etiqueta: "relectura",
            nota,
        }))
    }

    fn reemplaza(&self) -> bool {
        true
    }
}

/// La línea como se compara: sin el número que antepone `leer_archivo` ni espacios en los bordes; `None` si es muy
/// corta para decir algo (vacía, `}`, `===`) o es una marca del harness.
fn linea_de_contenido(l: &str) -> Option<&str> {
    let sin_numero = l
        .trim_start()
        .split_once('\t')
        .filter(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        .map_or(l, |(_, resto)| resto);
    let t = sin_numero.trim();
    (t.len() >= 4 && !t.starts_with("[… ")).then_some(t)
}

/// Lectura que no cambia nada (`cat`, `sed -n`, `leer_archivo`…) y cuyo texto es contenido de archivos.
fn es_lectura_de_contenido(nombre: &str, argumentos: &Value) -> bool {
    matches!(nombre, "bash" | "leer_archivo")
        && crate::footguns::es_solo_lectura(nombre, argumentos)
}

/// Un paso que pudo cambiar archivos: escribir o editar, o un `bash` que no es lectura ni comprobación.
fn pudo_cambiar_archivos(nombre: &str, argumentos: &Value) -> bool {
    match nombre {
        "escribir_archivo" | "editar_archivo" => true,
        "bash" => {
            !crate::footguns::es_solo_lectura(nombre, argumentos)
                && !argumentos["comando"]
                    .as_str()
                    .is_some_and(crate::contexto::es_comprobacion_pub)
        }
        _ => crate::contexto::cambia_codigo(nombre, argumentos),
    }
}

/// Tope de la copia de lecturas retiradas (~10.000 tokens): con la ventana de 32.768 de Qwen deja lugar a la
/// especificación, las instrucciones y los pasos recientes. Decisión del harness, sin fuente.
pub(crate) const COPIA_LECTURAS_MAX_BYTES: usize = 36_000;

/// Copia de lo que mostraron las lecturas que la ventana ya retiró, con cada línea una sola vez, salvo las de
/// archivos (o carpetas) que se escribieron después, entre esos pasos o en `posteriores` (los que siguen a la vista). En Pampa (2026-12-17) el modelo leía los casos en combinaciones que se repetían y le
/// llegaban cortadas al medio, así que nunca los tenía todos a la vista aunque cabían (unos 13.000 tokens): la
/// repetición de ese turno daba un 31 % de los casos en el pedido. Es la memoria de trabajo de CoALA (Sumers et al.
/// 2023) armada con el registro, como la interfaz de SWE-agent (Yang et al. 2024) que le muestra al modelo lo justo.
///
/// Devuelve el texto (vacío si no hay nada), las líneas que incluye (para que la memoria de relecturas las cuente
/// como vistas) y cuántas lecturas aportaron. Donde se saltó algo ya incluido queda una línea «…».
pub(crate) fn copia_de_lecturas(
    pasos: &[crate::tipos::Evento],
    posteriores: &[crate::tipos::Evento],
) -> (String, std::collections::HashSet<String>, usize) {
    let registro = |e: &crate::tipos::Evento| {
        serde_json::from_str::<Value>(&e.contenido)
            .ok()
            .filter(|v| !crate::contexto::es_bloqueo_previo_sin_ejecutar(v))
    };
    // Lo escrito después de cada lectura: las rutas conocidas (escribir/editar) y si hubo un bash que pudo cambiar
    // cualquier cosa. Una lectura queda fuera si después se escribió lo que leyó; los casos de prueba siguen aunque el
    // modelo ya haya empezado a escribir su código.
    let todos: Vec<Value> = pasos
        .iter()
        .chain(posteriores)
        .filter_map(registro)
        .collect();
    let mut rutas_despues: Vec<std::collections::HashSet<String>> =
        vec![Default::default(); todos.len() + 1];
    let mut cualquiera_despues = vec![false; todos.len() + 1];
    for (k, v) in todos.iter().enumerate().rev() {
        rutas_despues[k] = rutas_despues[k + 1].clone();
        cualquiera_despues[k] = cualquiera_despues[k + 1];
        let (n, a) = (v["nombre"].as_str().unwrap_or_default(), &v["argumentos"]);
        if pudo_cambiar_archivos(n, a) {
            match a["ruta"].as_str() {
                Some(r) if matches!(n, "escribir_archivo" | "editar_archivo") => {
                    rutas_despues[k].insert(r.trim_start_matches("./").to_owned());
                }
                _ => cualquiera_despues[k] = true,
            }
        }
    }
    let leyo_lo_escrito = |a: &Value, escritas: &std::collections::HashSet<String>| {
        let objeto = a["ruta"]
            .as_str()
            .or(a["comando"].as_str())
            .unwrap_or_default();
        escritas.iter().any(|r| {
            let carpeta = r.rsplit_once('/').map(|(c, _)| format!("{c}/"));
            objeto.contains(r.as_str()) || carpeta.is_some_and(|c| objeto.contains(&c))
        })
    };
    let lecturas_validas: Vec<&Value> = todos[..pasos.iter().filter_map(registro).count()]
        .iter()
        .enumerate()
        .filter(|(k, v)| {
            es_lectura_de_contenido(v["nombre"].as_str().unwrap_or_default(), &v["argumentos"])
                && !cualquiera_despues[k + 1]
                && !leyo_lo_escrito(&v["argumentos"], &rutas_despues[k + 1])
        })
        .map(|(_, v)| v)
        .collect();
    // Se compara por tríos de líneas seguidas y no línea a línea: `imprimir x;` o `}` se repiten en casos distintos y
    // quitarlos desarmaría cada caso. Una línea se omite solo si ya se vio junto con sus vecinas.
    let mut trios = std::collections::HashSet::<[String; 3]>::new();
    let mut lineas: Vec<String> = Vec::new();
    let mut lecturas = 0;
    let mut cortas = std::collections::HashSet::<String>::new();
    for v in lecturas_validas {
        let texto = v["salida"].as_str().unwrap_or_default();
        if texto.starts_with(MARCA_RELECTURA) {
            continue;
        }
        let propias: Vec<&str> = texto
            .lines()
            .map(|l| {
                l.split_once('\t')
                    .filter(|(n, _)| {
                        let n = n.trim();
                        !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())
                    })
                    .map_or(l, |(_, resto)| resto)
                    .trim_end()
            })
            .filter(|l| !l.trim_start().starts_with("[… "))
            .collect();
        let trio =
            |k: usize| -> [String; 3] { [0, 1, 2].map(|d| propias[k + d].trim().to_owned()) };
        let n = propias.len();
        // Una salida de menos de tres líneas (un `ls`, un `wc`) se compara entera.
        if n < 3 && !cortas.insert(propias.join("\n")) {
            continue;
        }
        let vista = |i: usize| -> bool {
            (i.saturating_sub(2)..=i)
                .filter(|&k| k + 2 < n)
                .any(|k| trios.contains(&trio(k)))
        };
        let nuevas: Vec<usize> = (0..n).filter(|&i| !vista(i)).collect();
        for k in 0..n.saturating_sub(2) {
            trios.insert(trio(k));
        }
        if nuevas.is_empty() {
            continue;
        }
        lecturas += 1;
        let mut anterior: Option<usize> = None;
        for i in nuevas {
            if anterior.map_or(i > 0, |a| i > a + 1) {
                lineas.push("…".to_owned());
            }
            lineas.push(propias[i].to_owned());
            anterior = Some(i);
        }
    }
    // Si no cabe todo, quedan las más nuevas: son las que el modelo pidió último.
    let mut total = 0;
    let mut corte = lineas.len();
    for (i, l) in lineas.iter().enumerate().rev() {
        total += l.len() + 1;
        if total > COPIA_LECTURAS_MAX_BYTES {
            break;
        }
        corte = i;
    }
    let incluidas = &lineas[corte..];
    let vistas = incluidas
        .iter()
        .filter_map(|l| linea_de_contenido(l))
        .map(str::to_owned)
        .collect();
    (incluidas.join("\n"), vistas, lecturas)
}

/// Pasos que el modelo todavía tiene en su contexto: los del tramo actual (desde el último hito) que la ventana no
/// retiró, más los que quedaron fijados al retirar. Sale de la última `decision` del tramo, que guarda dónde empezaba
/// la ventana; es la misma cuenta que hace `contexto::preparar`, así que una lectura retirada deja de contar como vista.
fn pasos_a_la_vista(
    db: &Almacen,
    tarea: &str,
) -> Result<(
    std::collections::HashSet<i64>,
    Vec<crate::tipos::Evento>,
    Vec<crate::tipos::Evento>,
)> {
    let hito = db
        .recientes_tarea(tarea, "hito", 1)?
        .first()
        .map_or(0, |e| e.id);
    let decision = db
        .recientes_tarea(tarea, "decision", 1)?
        .into_iter()
        .find(|e| e.id > hito)
        .and_then(|e| serde_json::from_str::<Value>(&e.contenido).ok());
    let inicio = decision
        .as_ref()
        .and_then(|v| v["ventana_inicio"].as_u64())
        .unwrap_or(0) as usize;
    let mut tramo = db.pasos_tramo(tarea, hito)?;
    let visibles = tramo.split_off(inicio.min(tramo.len()));
    let mut ids: std::collections::HashSet<i64> = visibles.iter().map(|e| e.id).collect();
    if let Some(fijados) = decision
        .as_ref()
        .and_then(|v| v["fijados_retiro"].as_array())
    {
        ids.extend(fijados.iter().filter_map(Value::as_i64));
    }
    tramo.retain(|e| !ids.contains(&e.id));
    Ok((ids, tramo, visibles))
}

/// El aviso que reemplaza a `salida` si casi todo su contenido ya se vio en esta tarea desde la última escritura.
pub(crate) fn nota_relectura(
    db: &Almacen,
    tarea: &str,
    nombre: &str,
    argumentos: &Value,
    salida: &str,
    con_copia: bool,
) -> Result<Option<String>> {
    if !es_lectura_de_contenido(nombre, argumentos) {
        return Ok(None);
    }
    let lineas: Vec<(&str, Option<&str>)> =
        salida.lines().map(|l| (l, linea_de_contenido(l))).collect();
    let total: usize = lineas.iter().filter_map(|(_, c)| c.map(str::len)).sum();
    if total < RELECTURA_MIN_BYTES {
        return Ok(None);
    }
    // Lo visto desde la última escritura, en orden cronológico (`ultimos_pasos` viene del más nuevo al más viejo).
    let pasos = db.ultimos_pasos(tarea, 256)?;
    let (a_la_vista, retirados, visibles) = pasos_a_la_vista(db, tarea)?;
    // Lo retirado que va en la copia de lecturas sigue a la vista (ver `copia_de_lecturas`).
    // Con la copia en el pedido (`copia_lecturas`), lo que trae cuenta como visto.
    let (_, en_copia, lecturas_copia) = if con_copia {
        copia_de_lecturas(&retirados, &visibles)
    } else {
        Default::default()
    };
    let mut vistas = std::collections::HashSet::<String>::new();
    let mut lecturas = 0usize;
    for e in pasos.iter().rev() {
        let Ok(v) = serde_json::from_str::<Value>(&e.contenido) else {
            continue;
        };
        if crate::contexto::es_bloqueo_previo_sin_ejecutar(&v) {
            continue;
        }
        let (n, a) = (v["nombre"].as_str().unwrap_or_default(), &v["argumentos"]);
        if pudo_cambiar_archivos(n, a) {
            vistas.clear();
            lecturas = 0;
            continue;
        }
        if !es_lectura_de_contenido(n, a) {
            continue;
        }
        let texto = v["salida"]
            .as_str()
            .or(v["error"].as_str())
            .unwrap_or_default();
        // Lo que la ventana ya retiró no lo tiene delante: decirle «ya lo leíste» lo dejaría sin el contenido.
        if texto.starts_with(MARCA_RELECTURA) || !a_la_vista.contains(&e.id) {
            continue;
        }
        lecturas += 1;
        vistas.extend(
            texto
                .lines()
                .filter_map(linea_de_contenido)
                .map(str::to_owned),
        );
    }
    // La copia ya deja fuera lo que se escribió después, y va en el pedido: lo que trae está a la vista.
    if !en_copia.is_empty() {
        vistas.extend(en_copia);
        lecturas += lecturas_copia;
    }
    let vista: usize = lineas
        .iter()
        .filter_map(|(_, c)| c.filter(|c| vistas.contains(*c)).map(str::len))
        .sum();
    let parte = vista as f64 / total as f64;
    if parte < RELECTURA_PARTE_VISTA {
        return Ok(None);
    }
    let nuevas: Vec<&str> = lineas
        .iter()
        .filter(|(_, c)| c.is_some_and(|c| !vistas.contains(c)))
        .map(|(l, _)| *l)
        .collect();
    // Hacia abajo, para no decir «100 %» cuando todavía hay una línea nueva que mostrar.
    let mut pct = (parte * 100.0).floor() as u32;
    if !nuevas.is_empty() {
        pct = pct.min(99);
    }
    let resto = if nuevas.is_empty() {
        "así que no trae información nueva"
    } else {
        "y lo único nuevo va abajo"
    };
    let mut nota = format!(
        "{MARCA_RELECTURA}: el {pct} % de esto ya lo leíste en esta tarea ({lecturas} lecturas desde que se escribió el \
         último archivo) y nada cambió después, {resto}. Todo junto no cabe en tu contexto: trabaja por partes. \
         Escribe ahora el código de lo que ya entendiste, corre sus pruebas y lee después solo lo que esas pruebas pidan."
    );
    if !nuevas.is_empty() {
        nota.push_str(&format!(
            "\nLo que no habías visto ({} líneas):\n{}",
            nuevas.len(),
            cortar(&nuevas.join("\n"), RELECTURA_NUEVO_MAX)
        ));
    }
    Ok(Some(nota))
}

pub struct GuardiaRepeticionSalida;

impl GuardiaHerramienta for GuardiaRepeticionSalida {
    fn nombre(&self) -> &'static str {
        "repeticion"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        if !crate::mejoras::activa("repeticion") {
            return Ok(None);
        }
        if ctx.es_fallo && !crate::mejoras::activa("repeticion_fallos") {
            return Ok(None);
        }
        // La memoria ya dijo que esto se había leído: otra nota sobre lo mismo sobra.
        if salida_actual.starts_with(MARCA_RELECTURA) {
            return Ok(None);
        }
        let campo = if ctx.es_fallo { "error" } else { "salida" };
        let previas = ctx.db.repeticiones_iguales(
            &ctx.tarea.id,
            ctx.huella,
            salida_actual,
            campo,
            crate::trabajador::VENTANA_REPETICION,
        )?;
        Ok(crate::trabajador::nota_repeticion(
            &previas,
            crate::footguns::es_solo_lectura(ctx.nombre, ctx.argumentos),
        )
        .map(|nota| Intervencion {
            etiqueta: "repeticion",
            nota,
        }))
    }
}

pub struct GuardiaLlavesOConstantes;

impl GuardiaHerramienta for GuardiaLlavesOConstantes {
    fn nombre(&self) -> &'static str {
        "llaves_o_constantes"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        _salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        if let Some(nota) = crate::trabajador::nota_llaves(ctx.nombre, ctx.argumentos) {
            return Ok(Some(Intervencion {
                etiqueta: "llaves",
                nota: nota.to_owned(),
            }));
        }
        let recientes = ctx
            .db
            .ultimos_pasos(&ctx.tarea.id, crate::trabajador::VENTANA_REPETICION)?;
        Ok(
            crate::trabajador::nota_constantes(&recientes, ctx.nombre, ctx.argumentos).map(
                |nota| Intervencion {
                    etiqueta: "constantes",
                    nota,
                },
            ),
        )
    }
}

pub struct GuardiaContextoError;

impl GuardiaHerramienta for GuardiaContextoError {
    fn nombre(&self) -> &'static str {
        "contexto_error"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        if ctx.nombre != "bash" {
            return Ok(None);
        }
        Ok(
            crate::trabajador::contexto_de_errores(&ctx.perfil.proyecto, salida_actual).map(
                |nota| Intervencion {
                    etiqueta: "contexto_error",
                    nota,
                },
            ),
        )
    }
}

/// Lo que el aislamiento no tiene ni va a tener: la red, o un módulo o programa sin instalar. Buscarlo costó hasta 24
/// pasos de una tarea (2026-12-13). Lo dice una vez por cada cosa, y otra si insiste cuando ya quedó lejos.
pub struct GuardiaFaltante;

impl GuardiaFaltante {
    /// Pasos que dura dicho. Más atrás puede haberse ido con un recorte de la conversación.
    const MEMORIA: usize = 20;

    /// Un comando quiso salir a internet. Hablar con un servidor propio en `localhost` falla con otros textos.
    fn sin_red(salida: &str) -> bool {
        static RED: LazyLock<Regex> = LazyLock::new(|| {
            // Con mayúsculas exactas: sin eso, `ModuleNotFoundError` contiene `ENOTFOUND`.
            Regex::new(r"Could not resolve host|Network is unreachable|failure in name resolution|EAI_AGAIN|ENOTFOUND")
                .expect("patrón fijo")
        });
        RED.is_match(salida)
    }

    /// Los nombres que `salida` da por no instalados.
    fn faltan(salida: &str) -> impl Iterator<Item = &str> {
        static FALTA: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(
                r"No module named '?([A-Za-z_]\w*)|(?m:^)(?:/bin/)?bash: line \d+: ([\w.+-]+): command not found|no matching package named `([\w-]+)`",
            )
            .expect("patrón fijo")
        });
        FALTA
            .captures_iter(salida)
            .filter_map(|c| c.iter().skip(1).flatten().next().map(|m| m.as_str()))
    }

    /// Está en el proyecto, hasta dos carpetas adentro: ahí lo que falla es desde dónde se corre, no que falte.
    fn es_del_proyecto(proyecto: &Path, nombre: &str) -> bool {
        let subcarpetas = |d: &PathBuf| -> Vec<PathBuf> {
            let dentro = std::fs::read_dir(d).into_iter().flatten().flatten();
            dentro
                .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
                .map(|e| e.path())
                .collect()
        };
        let raiz = vec![proyecto.to_owned()];
        let uno: Vec<PathBuf> = raiz.iter().flat_map(subcarpetas).collect();
        let dos: Vec<PathBuf> = uno.iter().flat_map(subcarpetas).collect();
        [raiz, uno, dos]
            .iter()
            .flatten()
            .any(|d| d.join(nombre).is_dir() || d.join(format!("{nombre}.py")).is_file())
    }
}

impl GuardiaHerramienta for GuardiaFaltante {
    fn nombre(&self) -> &'static str {
        "faltante"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        if ctx.nombre != "bash" {
            return Ok(None);
        }
        let salida = crate::trabajador::sin_notas(salida_actual);
        let red = Self::sin_red(salida).then(|| {
            let sigue = "ningún comando va a salir a internet: no pruebes otra dirección ni otro programa. Haz lo que no \
                         la necesite y, al cerrar, di qué quedó pendiente por eso.";
            ("Aquí no hay red".to_owned(), format!(" y {sigue}"))
        });
        let instalables = Self::faltan(salida).filter(|n| !Self::es_del_proyecto(&ctx.perfil.proyecto, n)).map(|n| {
            let sigue = "no hay red para instalarlo: no lo busques en el disco. Comprueba lo que no lo necesite y, al \
                         cerrar, di qué quedó sin probar por eso.";
            (format!("`{n}` no está instalado aquí"), format!(" y {sigue}"))
        });
        let pasos = ctx.db.ultimos_pasos(&ctx.tarea.id, Self::MEMORIA)?;
        let nuevo = red
            .into_iter()
            .chain(instalables)
            .find(|(que, _)| !pasos.iter().any(|e| e.contenido.contains(que)));
        Ok(nuevo.map(|(que, sigue)| Intervencion {
            etiqueta: "faltante",
            nota: format!("\n[harness] {que}{sigue}"),
        }))
    }
}

/// `aviso_plazo` (experimental, 2026-12-06): un bash que agota el plazo casi siempre es un programa que espera stdin,
/// un bucle o algo cuadrático con una entrada grande. Sin el aviso el modelo repite el mismo comando (A/B LoRA v5,
/// acortador: 3 plazos de 300 s seguidos). Solo agrega la guía; no cambia el comando ni el plazo.
pub struct GuardiaPlazoAgotado;

pub(crate) const NOTA_PLAZO: &str = "\n[harness] El comando agotó el plazo sin terminar; arriba está lo que alcanzó a \
escribir. Seguía ocupado, así que suele ser el programa: un bucle que no termina o un cálculo demasiado lento con esa \
entrada. No lo repitas igual: prueba una entrada chica con `timeout 20`. Si eran muchas pruebas, corre solo las de tu cambio (un \
archivo o una clase). Si era una compilación, repítela: sigue donde quedó.";

pub(crate) const NOTA_QUIETO: &str = "\n[harness] Lo detuve porque no escribía ni usaba CPU: esperaba algo que no llegó, \
y arriba se ve hasta dónde alcanzó. Si hablaba con un servidor, se quedó en la petición que sigue a la última respuesta \
(`curl -m 5` o `timeout 5` la cortan). Suele ser una petición que anuncia más cuerpo del que manda, un servidor que no \
responde o no cierra la conexión (`cat <&3` espera ese cierre), o un bloqueo entre hilos.";

impl GuardiaHerramienta for GuardiaPlazoAgotado {
    fn nombre(&self) -> &'static str {
        "plazo_agotado"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        use crate::proceso::Motivo;
        if ctx.nombre != "bash" || !ctx.es_fallo || !crate::mejoras::activa("aviso_plazo") {
            return Ok(None);
        }
        let limpia = crate::trabajador::sin_notas(salida_actual).trim_start();
        let nota = if limpia.starts_with(Motivo::QUIETO) {
            NOTA_QUIETO
        } else if limpia.starts_with(Motivo::PLAZO) || limpia.starts_with("plazo de herramienta") {
            NOTA_PLAZO
        } else {
            return Ok(None);
        };
        Ok(Some(Intervencion {
            etiqueta: "plazo_agotado",
            nota: nota.to_owned(),
        }))
    }
}

pub struct GuardiaExperienciaReactiva;

impl GuardiaHerramienta for GuardiaExperienciaReactiva {
    fn nombre(&self) -> &'static str {
        "experiencia"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        if ctx.nombre != "bash" {
            return Ok(None);
        }
        Ok(
            crate::trabajador::nota_experiencia(ctx.db, ctx.perfil, &ctx.tarea.id, salida_actual)?
                .map(|nota| Intervencion {
                    etiqueta: "experiencia",
                    nota,
                }),
        )
    }
}

/// Estado del disyuntor mecánico (`circuit_breaker`) frente a ráfagas de cortes o fallos seguidos.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EstadoBreaker {
    Cerrado,
    SemiAbierto {
        motivo: &'static str,
        racha: usize,
        nota: String,
    },
    Abierto {
        motivo: &'static str,
        racha: usize,
        nota: String,
    },
}

/// Disyuntor mecánico polimórfico (`Send + Sync`, Bloque 1): evita quemar 25+ min de GPU en
/// ráfagas consecutivas de `respuesta_cortada` o `fallo_herramienta`.
#[derive(Debug, Clone, Copy)]
pub struct CircuitBreaker {
    pub umbral_cortes_aviso: usize,
    pub umbral_cortes_aborto: usize,
    pub umbral_fallos_aviso: usize,
    pub umbral_fallos_aborto: usize,
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self {
            umbral_cortes_aviso: 3,
            // 6 mató SocioNet/v5_2 en el paso 40 de 90 (2026-12-03): en tareas largas el modelo suele
            // salir de rachas de cortes. El aborto por cortes queda como último recurso.
            umbral_cortes_aborto: 12,
            umbral_fallos_aviso: 5,
            umbral_fallos_aborto: 10,
        }
    }
}

impl CircuitBreaker {
    pub fn evaluar(&self, cortes_seguidos: usize, fallos_seguidos: usize) -> EstadoBreaker {
        if cortes_seguidos >= self.umbral_cortes_aborto {
            return EstadoBreaker::Abierto {
                motivo: "cortes_consecutivos",
                racha: cortes_seguidos,
                nota: format!(
                    "{}Van {cortes_seguidos} respuestas cortadas seguidas: el turno que viene es el último, para que cuentes qué quedó hecho y qué falta.",
                    crate::trabajador::MARCA_NOTA
                ),
            };
        }
        // Si toda la racha son cortes puros (`cortes_seguidos == fallos_seguidos`), manda
        // `umbral_cortes_aborto` (12), evitando abortar en el corte 10 por `umbral_fallos_aborto`.
        if fallos_seguidos >= self.umbral_fallos_aborto
            && (cortes_seguidos == 0 || fallos_seguidos > cortes_seguidos)
        {
            return EstadoBreaker::Abierto {
                motivo: "fallos_consecutivos",
                racha: fallos_seguidos,
                nota: format!(
                    "{}Van {fallos_seguidos} llamadas seguidas sin resultado: el turno que viene es el último, para que cuentes qué quedó hecho, qué falló y qué falta.",
                    crate::trabajador::MARCA_NOTA
                ),
            };
        }
        if cortes_seguidos >= self.umbral_cortes_aviso {
            return EstadoBreaker::SemiAbierto {
                motivo: "cortes_consecutivos",
                racha: cortes_seguidos,
                nota: format!(
                    "{}CIRCUIT BREAKER ({cortes_seguidos} cortes seguidos): detén cualquier escritura larga ahora. Ejecuta una sola llamada muy corta de diagnóstico (<=20 palabras) o escribe un bloque pequeño de <=80 líneas.",
                    crate::trabajador::MARCA_NOTA
                ),
            };
        }
        if fallos_seguidos >= self.umbral_fallos_aviso {
            return EstadoBreaker::SemiAbierto {
                motivo: "fallos_consecutivos",
                racha: fallos_seguidos,
                nota: format!(
                    "{}CIRCUIT BREAKER ({fallos_seguidos} fallos seguidos): detén los reintentos ciegos. Haz una sola inspección corta del error o estado del archivo antes de volver a editar.",
                    crate::trabajador::MARCA_NOTA
                ),
            };
        }
        EstadoBreaker::Cerrado
    }
}

pub struct GuardiaCircuitBreaker {
    breaker: CircuitBreaker,
}

impl GuardiaCircuitBreaker {
    pub fn por_defecto() -> Self {
        Self {
            breaker: CircuitBreaker::default(),
        }
    }
}

impl GuardiaHerramienta for GuardiaCircuitBreaker {
    fn nombre(&self) -> &'static str {
        "circuit_breaker"
    }

    fn evaluar(
        &self,
        ctx: &ContextoGuardia<'_>,
        _salida_actual: &str,
    ) -> Result<Option<Intervencion>> {
        let avanza = crate::contexto::fallo_que_avanza(
            &json!({"nombre": ctx.nombre, "argumentos": ctx.argumentos}),
        );
        if !ctx.es_fallo || avanza || !crate::mejoras::activa("circuit_breaker") {
            return Ok(None);
        }
        // Este fallo es de herramienta normal (no un corte), así que la racha consecutiva de cortes es 0.
        let fallos = ctx.db.fallos_seguidos(&ctx.tarea.id)? + 1;
        match self.breaker.evaluar(0, fallos) {
            EstadoBreaker::SemiAbierto { nota, .. } => Ok(Some(Intervencion {
                etiqueta: "circuit_breaker",
                nota,
            })),
            EstadoBreaker::Cerrado | EstadoBreaker::Abierto { .. } => Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------
// Compuertas polimórficas de cierre (`Decision::Finalizar`)
// ---------------------------------------------------------------------------

pub struct ContextoCierre<'a> {
    pub db: &'a Almacen,
    pub perfil: &'a Perfil,
    pub tarea: &'a Tarea,
    pub respuesta: &'a str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RechazoCierre {
    pub motivo: String,
    pub extra: Map<String, Value>,
}

impl RechazoCierre {
    pub fn nuevo(motivo: impl Into<String>) -> Self {
        Self {
            motivo: motivo.into(),
            extra: Map::new(),
        }
    }

    pub fn con_campo(mut self, clave: &str, valor: Value) -> Self {
        self.extra.insert(clave.to_owned(), valor);
        self
    }

    pub fn a_registro(&self, respuesta: &str) -> Value {
        let mut obj = Map::new();
        obj.insert("motivo".to_owned(), json!(self.motivo));
        obj.insert("respuesta".to_owned(), json!(cortar(respuesta, 600)));
        for (k, v) in &self.extra {
            obj.insert(k.clone(), v.clone());
        }
        Value::Object(obj)
    }
}

/// Contrato polimórfico de una compuerta que decide si se puede aceptar un cierre de tarea.
pub trait CompuertaCierre: Send + Sync {
    fn nombre(&self) -> &'static str;

    fn evaluar<'a>(&'a self, ctx: &'a ContextoCierre<'a>)
    -> FuturoLocal<'a, Option<RechazoCierre>>;
}

/// Cadena ordenada y componible de [`CompuertaCierre`]: se detiene en el primer rechazo.
#[derive(Clone, Default)]
pub struct CadenaCierre {
    compuertas: Vec<Arc<dyn CompuertaCierre>>,
}

impl CadenaCierre {
    pub fn vacia() -> Self {
        Self {
            compuertas: Vec::new(),
        }
    }

    pub fn estandar() -> Self {
        Self::vacia()
            .agregar(Arc::new(CompuertaSinHacer))
            .agregar(Arc::new(CompuertaComprobado))
            .agregar(Arc::new(CompuertaRequisitos))
            .agregar(Arc::new(CompuertaContrato))
            .agregar(Arc::new(CompuertaEvidencia))
    }

    pub fn agregar(mut self, compuerta: Arc<dyn CompuertaCierre>) -> Self {
        self.compuertas.push(compuerta);
        self
    }

    pub fn nombres(&self) -> Vec<&'static str> {
        self.compuertas.iter().map(|c| c.nombre()).collect()
    }

    pub async fn evaluar(&self, ctx: &ContextoCierre<'_>) -> Result<Option<RechazoCierre>> {
        for c in &self.compuertas {
            if let Some(rechazo) = c.evaluar(ctx).await? {
                return Ok(Some(rechazo));
            }
        }
        Ok(None)
    }
}

/// El motor cortó el razonamiento por largo y el modelo respondió sin haber cambiado ningún archivo: el arreglo quedó
/// escrito en la respuesta y la tarea se daba por completa. En 765 tareas completadas pasó 2 veces, las dos sin hacer, y
/// en las otras 18 sin cambios, donde solo había que mirar, ninguna (2026-12-13). Se rechaza una vez, con la propuesta a la vista.
pub struct CompuertaSinHacer;

impl CompuertaCierre for CompuertaSinHacer {
    fn nombre(&self) -> &'static str {
        "sin_hacer"
    }

    fn evaluar<'a>(
        &'a self,
        ctx: &'a ContextoCierre<'a>,
    ) -> FuturoLocal<'a, Option<RechazoCierre>> {
        Box::pin(async move {
            let contenido = |e: &crate::tipos::Evento| {
                serde_json::from_str::<Value>(&e.contenido).unwrap_or_default()
            };
            let cortado = ctx
                .db
                .recientes_tarea(&ctx.tarea.id, "decision", 1)?
                .iter()
                .any(|d| {
                    contenido(d)["razonamiento_paso"]
                        .as_str()
                        .is_some_and(crate::oop::razonamiento_historial::cortado)
                });
            if !cortado
                || !ctx.perfil.bash
                || crate::contexto::rechazos_de(ctx.db, &ctx.tarea.id, "sin_hacer")? > 0
                || ctx.db.ultimos_pasos(&ctx.tarea.id, 500)?.iter().any(|e| {
                    let v = contenido(e);
                    let nombre = v["nombre"].as_str().unwrap_or_default();
                    e.tipo == "herramienta"
                        && (matches!(
                            nombre,
                            "escribir_archivo" | "editar_archivo" | "ensayar_en_laboratorio"
                        ) || crate::contexto::cambia_codigo(nombre, &v["argumentos"]))
                })
            {
                return Ok(None);
            }
            Ok(Some(
                RechazoCierre::nuevo(format!(
                    "tu razonamiento se cortó por largo y respondiste sin haber cambiado ningún archivo. Si te pidieron \
                     un cambio, todavía no está hecho: aplícalo ahora con `editar_archivo` o `escribir_archivo`, a partir \
                     de lo que propusiste. Si solo te pidieron buscar o explicar, repite tu respuesta.\n\nLo que \
                     propusiste:\n{}",
                    cortar(ctx.respuesta, 4000)
                ))
                .con_campo("sin_hacer", json!(true)),
            ))
        })
    }
}

pub struct CompuertaComprobado;

impl CompuertaCierre for CompuertaComprobado {
    fn nombre(&self) -> &'static str {
        "cierre_comprobado"
    }

    fn evaluar<'a>(
        &'a self,
        ctx: &'a ContextoCierre<'a>,
    ) -> FuturoLocal<'a, Option<RechazoCierre>> {
        Box::pin(async move {
            Ok(
                crate::contexto::cierre_sin_comprobar(ctx.db, &ctx.tarea.id)?
                    .map(RechazoCierre::nuevo),
            )
        })
    }
}

pub struct CompuertaRequisitos;

impl CompuertaCierre for CompuertaRequisitos {
    fn nombre(&self) -> &'static str {
        "requisitos"
    }

    fn evaluar<'a>(
        &'a self,
        ctx: &'a ContextoCierre<'a>,
    ) -> FuturoLocal<'a, Option<RechazoCierre>> {
        Box::pin(async move {
            Ok(
                crate::contexto::cierre_sin_requisitos(
                    ctx.db,
                    &ctx.tarea.id,
                    &ctx.perfil.proyecto,
                )?
                .map(|m| RechazoCierre::nuevo(m).con_campo("requisitos", json!(true))),
            )
        })
    }
}

pub struct CompuertaContrato;

impl CompuertaCierre for CompuertaContrato {
    fn nombre(&self) -> &'static str {
        "contrato"
    }

    fn evaluar<'a>(
        &'a self,
        ctx: &'a ContextoCierre<'a>,
    ) -> FuturoLocal<'a, Option<RechazoCierre>> {
        Box::pin(async move {
            Ok(
                crate::trabajador::contrato_incumplido(ctx.db, ctx.perfil, ctx.tarea)
                    .await?
                    .map(|(m, sin_cambios)| {
                        RechazoCierre::nuevo(m)
                            .con_campo("contrato", json!(true))
                            .con_campo("sin_cambios", json!(sin_cambios))
                    }),
            )
        })
    }
}

pub struct CompuertaEvidencia;

impl CompuertaCierre for CompuertaEvidencia {
    fn nombre(&self) -> &'static str {
        "evidencia"
    }

    fn evaluar<'a>(
        &'a self,
        ctx: &'a ContextoCierre<'a>,
    ) -> FuturoLocal<'a, Option<RechazoCierre>> {
        Box::pin(async move {
            if let Some(m) =
                crate::contexto::cierre_sin_evidencia(ctx.db, &ctx.tarea.id, ctx.respuesta)?
            {
                return Ok(Some(
                    RechazoCierre::nuevo(m).con_campo("evidencia", json!(true)),
                ));
            }
            if crate::mejoras::activa("rag_reranker")
                && let Some(rechazo) =
                    crate::cierre::verificar_citas_cierre(ctx.db, ctx.tarea, ctx.respuesta)?
            {
                return Ok(Some(rechazo));
            }
            Ok(None)
        })
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::tipos::{MotorConfig, ahora};
    use tempfile::tempdir;

    struct GuardiaPersonalizada;
    impl GuardiaHerramienta for GuardiaPersonalizada {
        fn nombre(&self) -> &'static str {
            "personalizada"
        }
        fn evaluar(
            &self,
            _ctx: &ContextoGuardia<'_>,
            salida_actual: &str,
        ) -> Result<Option<Intervencion>> {
            Ok(salida_actual.contains("ALERTA").then(|| Intervencion {
                etiqueta: "personalizada",
                nota: "\n[guardia] detectada".into(),
            }))
        }
    }

    struct CompuertaBloqueo(&'static str);
    impl CompuertaCierre for CompuertaBloqueo {
        fn nombre(&self) -> &'static str {
            self.0
        }
        fn evaluar<'a>(
            &'a self,
            _ctx: &'a ContextoCierre<'a>,
        ) -> FuturoLocal<'a, Option<RechazoCierre>> {
            let m = self.0;
            Box::pin(async move {
                Ok(Some(
                    RechazoCierre::nuevo(format!("bloqueo:{m}")).con_campo(m, json!(true)),
                ))
            })
        }
    }

    #[test]
    fn lo_que_el_aislamiento_no_tiene_se_dice_una_vez_y_nunca_de_algo_del_proyecto() -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir_all(proyecto.join("terminal/serve"))?;
        std::fs::write(proyecto.join("terminal/setup.py"), "")?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(&sesion.id, "probar", 10, 0, ahora(), ahora() + 3600)?;
        let argumentos = json!({"comando": "python3 -m unittest"});
        let dice = |nombre: &str, salida: &str| -> Result<Option<String>> {
            let ctx = ContextoGuardia {
                db: &db,
                perfil: &perfil,
                tarea: &tarea,
                nombre,
                argumentos: &argumentos,
                huella: "h",
                es_fallo: true,
            };
            let nota = GuardiaFaltante.evaluar(&ctx, salida)?.map(|i| i.nota);
            let registro = json!({"nombre": nombre, "error": format!("{salida}{}", nota.as_deref().unwrap_or_default())});
            db.registrar_evento_tarea(
                &sesion.id,
                &tarea.id,
                "fallo_herramienta",
                &registro.to_string(),
            )?;
            Ok(nota)
        };
        let falta = "Traceback\nModuleNotFoundError: No module named 'regex'";
        assert!(
            dice("bash", falta)?
                .expect("avisa la primera vez")
                .contains("`regex` no está instalado aquí")
        );
        assert!(dice("bash", falta)?.is_none(), "una sola vez por nombre");
        assert!(
            dice("bash", "/usr/bin/python: No module named pytest")?
                .expect("sin comillas")
                .contains("`pytest`")
        );
        assert!(
            dice("bash", "/bin/bash: line 1: nc: command not found")?
                .expect("programa")
                .contains("`nc`")
        );
        assert!(
            dice("bash", "error: no matching package named `actix-web` found")?
                .expect("crate")
                .contains("`actix-web`")
        );
        // Existen en el proyecto: lo que falla es la carpeta desde la que se corre.
        assert!(dice("bash", "ModuleNotFoundError: No module named 'serve'")?.is_none());
        assert!(dice("bash", "ModuleNotFoundError: No module named 'setup'")?.is_none());
        assert!(
            dice("leer_archivo", "No module named 'otro'")?.is_none(),
            "solo bash"
        );
        // La red también se dice una vez; un servidor propio que no responde no es falta de red.
        assert!(
            dice("bash", "curl: (6) Could not resolve host: www.ejemplo.org")?
                .expect("sin red")
                .contains("no hay red")
        );
        assert!(dice("bash", "/dev/tcp/1.1.1.1/443: Network is unreachable")?.is_none());
        assert!(
            dice(
                "bash",
                "curl: (7) Failed to connect to 127.0.0.1 port 3000: Could not connect to server"
            )?
            .is_none()
        );
        Ok(())
    }

    #[test]
    fn plazo_agotado_guia_al_modelo_solo_en_bash_que_agota_el_plazo() -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(&sesion.id, "probar", 10, 0, ahora(), ahora() + 3600)?;
        let args = json!({"comando": "cargo test"});
        let ctx = |nombre, es_fallo| ContextoGuardia {
            db: &db,
            perfil: &perfil,
            tarea: &tarea,
            nombre,
            argumentos: &args,
            huella: "h",
            es_fallo,
        };
        let g = GuardiaPlazoAgotado;
        let plazo = "proceso excedió el plazo de 297 s";
        let i = g
            .evaluar(&ctx("bash", true), plazo)?
            .expect("debe guiar tras el plazo");
        assert_eq!(i.etiqueta, "plazo_agotado");
        assert!(
            i.nota.contains("timeout 20") && i.nota.contains("Seguía ocupado"),
            "{}",
            i.nota
        );
        let quieto = "proceso detenido por estar quieto 20 s.\nstdout:\nHTTP/1.1 200 OK\nstderr:\n";
        let i = g
            .evaluar(&ctx("bash", true), quieto)?
            .expect("también guía si estaba quieto");
        assert!(
            i.nota.contains("curl -m 5") && !i.nota.contains("Seguía ocupado"),
            "{}",
            i.nota
        );
        assert!(
            g.evaluar(&ctx("bash", true), "exit status: 101")?.is_none(),
            "un fallo común no es un plazo"
        );
        assert!(
            g.evaluar(&ctx("bash", false), plazo)?.is_none(),
            "solo en fallos"
        );
        assert!(
            g.evaluar(&ctx("leer_archivo", true), plazo)?.is_none(),
            "solo bash"
        );
        // y llega al texto que ve el modelo a través de la cadena estándar
        let mut texto = plazo.to_owned();
        let mut et = Vec::new();
        CadenaGuardias::estandar().aplicar(&ctx("bash", true), &mut texto, &mut et)?;
        assert!(
            et.contains(&"plazo_agotado") && texto.contains("[harness] El comando agotó el plazo"),
            "{texto}"
        );
        // Una salida de código o prueba que contiene "excedió el plazo" en medio NO dispara plazo_agotado.
        assert!(
            g.evaluar(
                &ctx("bash", true),
                "error[E0308]: en src/guardias.rs: \"proceso excedió el plazo de 30 s\""
            )?
            .is_none()
        );
        Ok(())
    }

    #[test]
    fn circuit_breaker_alcanza_umbral_12_en_cortes_puros_y_no_repite_aviso_falso() {
        let cb = CircuitBreaker::default();
        // 11 cortes puros (donde fallos_seguidos == cortes_seguidos) NO abortan antes de 12 (quedan SemiAbierto).
        assert!(matches!(
            cb.evaluar(11, 11),
            EstadoBreaker::SemiAbierto { .. }
        ));
        // Al 12.º corte puro sí aborta.
        assert!(matches!(
            cb.evaluar(12, 12),
            EstadoBreaker::Abierto {
                motivo: "cortes_consecutivos",
                ..
            }
        ));
        // 10 fallos normales (0 cortes) sí abortan por umbral_fallos_aborto = 10.
        assert!(matches!(
            cb.evaluar(0, 10),
            EstadoBreaker::Abierto {
                motivo: "fallos_consecutivos",
                ..
            }
        ));
        // 4 fallos normales con 0 cortes NO disparan aviso de "3 cortes seguidos".
        assert_eq!(cb.evaluar(0, 4), EstadoBreaker::Cerrado);
    }

    #[tokio::test]
    async fn cadenas_oop_componen_guardias_y_compuertas_en_orden() -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(&sesion.id, "probar", 10, 0, ahora(), ahora() + 3600)?;

        let guardias = CadenaGuardias::vacia().agregar(Arc::new(GuardiaPersonalizada));
        let mut salida = "todo ok ALERTA".to_owned();
        let mut etiquetas = Vec::new();
        let ctx_g = ContextoGuardia {
            db: &db,
            perfil: &perfil,
            tarea: &tarea,
            nombre: "bash",
            argumentos: &json!({}),
            huella: "h",
            es_fallo: false,
        };
        guardias.aplicar(&ctx_g, &mut salida, &mut etiquetas)?;
        assert_eq!(etiquetas, vec!["personalizada"]);
        assert!(salida.contains("[guardia] detectada"));

        let cierre = CadenaCierre::vacia()
            .agregar(Arc::new(CompuertaBloqueo("primera")))
            .agregar(Arc::new(CompuertaBloqueo("segunda")));
        let ctx_c = ContextoCierre {
            db: &db,
            perfil: &perfil,
            tarea: &tarea,
            respuesta: "listo",
        };
        let r = cierre.evaluar(&ctx_c).await?.expect("debe rechazar");
        assert_eq!(r.motivo, "bloqueo:primera");
        let reg = r.a_registro("listo");
        assert_eq!(reg["primera"], json!(true));
        assert!(reg.get("segunda").is_none());

        assert_eq!(
            CadenaGuardias::estandar().nombres(),
            vec![
                "relectura",
                "repeticion",
                "llaves_o_constantes",
                "contexto_error",
                "faltante",
                "experiencia",
                "circuit_breaker",
                "plazo_agotado"
            ]
        );
        assert_eq!(
            CadenaCierre::estandar().nombres(),
            vec![
                "sin_hacer",
                "cierre_comprobado",
                "requisitos",
                "contrato",
                "evidencia"
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn responder_el_arreglo_sin_aplicarlo_no_cierra_la_tarea() -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let cortado = "Ya sé cuál es la falla. I have thought about this long enough; time to give my answer.";
        let rechaza = |pasos: Vec<(&'static str, Value)>| {
            let (db, perfil) = (&db, &perfil);
            async move {
                let sesion = db.crear_sesion(&perfil.id, None)?;
                let tarea = db.encolar(
                    &sesion.id,
                    "arregla la falla",
                    10,
                    0,
                    ahora(),
                    ahora() + 3600,
                )?;
                for (tipo, v) in pasos {
                    db.registrar_evento_tarea(&sesion.id, &tarea.id, tipo, &v.to_string())?;
                }
                let ctx = ContextoCierre {
                    db,
                    perfil,
                    tarea: &tarea,
                    respuesta: "```python\nx = 2\n```",
                };
                CompuertaSinHacer.evaluar(&ctx).await
            }
        };
        let pensado = |r: &str| ("decision", json!({"razonamiento_paso": r}));
        let leyo = (
            "herramienta",
            json!({"nombre": "leer_archivo", "argumentos": {"ruta": "a.py"}, "salida": "x = 1"}),
        );
        let edito = (
            "herramienta",
            json!({"nombre": "editar_archivo", "argumentos": {"ruta": "a.py"}, "salida": "listo"}),
        );

        let r = rechaza(vec![leyo.clone(), pensado(cortado)])
            .await?
            .expect("no hizo nada");
        assert!(
            r.motivo.contains("x = 2"),
            "la propuesta tiene que volver: {}",
            r.motivo
        );
        let ya_dicho = ("cierre_sin_comprobar", r.a_registro("listo"));
        assert_eq!(
            rechaza(vec![leyo.clone(), ya_dicho, pensado(cortado)]).await?,
            None,
            "se dice una vez"
        );
        assert_eq!(
            rechaza(vec![leyo.clone(), edito, pensado(cortado)]).await?,
            None,
            "sí cambió un archivo"
        );
        assert_eq!(
            rechaza(vec![leyo, pensado("Solo había que buscar.")]).await?,
            None,
            "respuesta normal"
        );
        Ok(())
    }

    #[test]
    fn la_memoria_de_lecturas_corta_la_relectura_sin_escribir_y_deja_pasar_lo_nuevo() -> Result<()>
    {
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(&sesion.id, "intérprete", 10, 0, ahora(), ahora() + 3600)?;
        let casos = |etapa: &str, n: usize| -> String {
            (1..=n)
                .map(|i| format!("imprimir {etapa}_{i} + 1; // imprime: {i}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let (lexico, control) = (casos("lexico", 60), casos("control", 60));
        let paso = |nombre: &str, args: Value, salida: &str| -> Result<()> {
            let registro = json!({"nombre": nombre, "argumentos": args, "salida": salida});
            db.registrar_evento_tarea(&sesion.id, &tarea.id, "herramienta", &registro.to_string())?;
            Ok(())
        };
        let cat = |c: &str| json!({"comando": c});
        let nota =
            |args: Value, salida: &str| nota_relectura(&db, &tarea.id, "bash", &args, salida, true);
        // Pampa, 2026-12-17: las mismas carpetas otra vez, en otra combinación.
        assert!(
            nota(cat("cat casos/01/*.pampa"), &lexico)?.is_none(),
            "lo primero que se lee pasa"
        );
        paso(
            "bash",
            cat("cat casos/01/*.pampa casos/04/*.pampa"),
            &format!("{lexico}\n{control}"),
        )?;
        assert!(
            nota(cat("cat casos/01/*.pampa"), &lexico)?.is_some(),
            "ya estaba en la lectura anterior"
        );
        paso("bash", cat("cat casos/01/*.pampa"), &lexico)?;
        let corta = nota(
            cat("cat casos/04/*.pampa casos/01/*.pampa"),
            &format!("{control}\n{lexico}"),
        )?
        .expect("ya lo vio todo y no escribió nada");
        assert!(corta.starts_with(MARCA_RELECTURA), "{corta}");
        assert!(
            corta.contains("el 100 %") && corta.contains("2 lecturas"),
            "{corta}"
        );
        assert!(!corta.contains("lexico_7 "), "no repite lo leído: {corta}");
        // Con algo nuevo mezclado se muestra solo lo nuevo.
        let otra = format!("{control}\nimprimir clase_nueva(); // imprime: una línea que no vio");
        let con_nuevo =
            nota(cat("cat casos/04/*.pampa casos/07/x.pampa"), &otra)?.expect("casi todo visto");
        assert!(
            con_nuevo.contains("Lo que no habías visto (1 líneas):\nimprimir clase_nueva()"),
            "{con_nuevo}"
        );
        assert!(
            con_nuevo.contains("lo único nuevo va abajo") && !con_nuevo.contains("el 100 %"),
            "{con_nuevo}"
        );
        // Lo que el recorte de la salida dejó fuera no cuenta como visto.
        assert!(nota(cat("cat casos/09/*.pampa"), &casos("listas", 60))?.is_none());
        // Una lectura chica cuesta menos que el aviso.
        assert!(nota(cat("cat casos/01/01.pampa"), &casos("lexico", 5))?.is_none());
        // Una prueba no es una lectura ni empieza la cuenta de nuevo.
        paso("bash", cat("python3 tests/correr.py"), "FALLA 01_lexico/01")?;
        assert!(nota(cat("cat casos/01/*.pampa"), &lexico)?.is_some());
        assert!(
            nota_relectura(
                &db,
                &tarea.id,
                "bash",
                &cat("python3 tests/correr.py"),
                &lexico,
                true
            )?
            .is_none(),
            "solo lecturas"
        );
        // Escribir cualquier archivo vuelve a empezar: lo leído puede servir distinto.
        paso(
            "escribir_archivo",
            json!({"ruta": "pampa/lexer.py", "contenido": "x"}),
            "ok",
        )?;
        assert!(nota(cat("cat casos/01/*.pampa"), &lexico)?.is_none());
        // `leer_archivo` antepone números de línea: se comparan sin ellos.
        paso("bash", cat("cat SPEC.md"), &lexico)?;
        let numerada = lexico
            .lines()
            .enumerate()
            .map(|(i, l)| format!("{:>6}\t{l}", i + 1))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            nota_relectura(
                &db,
                &tarea.id,
                "leer_archivo",
                &json!({"ruta": "SPEC.md"}),
                &numerada,
                true
            )?
            .is_some()
        );
        Ok(())
    }

    #[test]
    fn lo_retirado_vuelve_una_vez_en_la_copia_y_cuenta_como_visto() -> Result<()> {
        // Repetición del turno de Pampa (scripts/repeticion): sin copia, al retirar la ventana los volcados la memoria
        // seguía diciendo «ya lo leíste» y el modelo quedaba con un 11 % de los casos a la vista.
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(&sesion.id, "intérprete", 10, 0, ahora(), ahora() + 3600)?;
        let casos = |etapa: &str| {
            (1..=40)
                .map(|i| format!("si {etapa}_{i} > 1 {{\n    imprimir {i}; // imprime: {i}\n}}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let (clases, listas) = (casos("clases"), casos("listas"));
        let paso = |nombre: &str, args: Value, salida: &str| -> Result<()> {
            let r = json!({"nombre": nombre, "argumentos": args, "salida": salida});
            db.registrar_evento_tarea(&sesion.id, &tarea.id, "herramienta", &r.to_string())?;
            Ok(())
        };
        let ventana = |inicio: u64| -> Result<()> {
            let d = json!({"ventana_inicio": inicio});
            db.registrar_evento_tarea(&sesion.id, &tarea.id, "decision", &d.to_string())?;
            Ok(())
        };
        let cat = |c: &str| json!({"comando": c});
        paso("bash", cat("cat casos/07/*"), &clases)?;
        paso(
            "bash",
            cat("cat casos/07/* casos/09/*"),
            &format!("{clases}\n{listas}"),
        )?;
        paso("bash", cat("ls"), "SPEC.md")?;
        ventana(2)?;
        let (_, retirados, visibles) = pasos_a_la_vista(&db, &tarea.id)?;
        let (copia, vistas, lecturas) = copia_de_lecturas(&retirados, &visibles);
        assert_eq!(lecturas, 2, "las dos lecturas aportan");
        assert_eq!(
            copia.matches("imprimir 7;").count(),
            2,
            "un caso de clases y uno de listas: {copia}"
        );
        assert_eq!(
            copia.lines().filter(|l| *l == "}").count(),
            80,
            "cada caso conserva su cierre"
        );
        assert_eq!(
            copia.matches("si clases_3 > 1").count(),
            1,
            "lo releído no se repite"
        );
        assert!(vistas.contains("si clases_3 > 1 {"));
        // Lo que está en la copia sigue a la vista: releerlo se corta.
        // Sin la copia (`copia_lecturas` apagada) lo retirado no está a la vista: releerlo pasa entero.
        assert!(
            nota_relectura(
                &db,
                &tarea.id,
                "bash",
                &cat("cat casos/09/*"),
                &listas,
                false
            )?
            .is_none()
        );
        let nota = nota_relectura(
            &db,
            &tarea.id,
            "bash",
            &cat("cat casos/09/*"),
            &listas,
            true,
        )?;
        assert!(nota.is_some_and(|n| n.starts_with(MARCA_RELECTURA)));
        // Escribir su propio código no saca los casos de la copia: releerlos se sigue cortando.
        paso(
            "escribir_archivo",
            json!({"ruta": "pampa/interprete.py", "contenido": "x"}),
            "ok",
        )?;
        assert!(
            nota_relectura(
                &db,
                &tarea.id,
                "bash",
                &cat("cat casos/09/*"),
                &listas,
                true
            )?
            .is_some()
        );
        // Escribir en una carpeta que se leyó deja fuera esa lectura: releerla pasa entera.
        paso(
            "escribir_archivo",
            json!({"ruta": "casos/09/nuevo.pampa", "contenido": "x"}),
            "ok",
        )?;
        assert!(
            nota_relectura(
                &db,
                &tarea.id,
                "bash",
                &cat("cat casos/09/*"),
                &listas,
                true
            )?
            .is_none()
        );
        Ok(())
    }

    #[test]
    fn la_copia_de_lecturas_respeta_su_tope_y_se_queda_con_lo_nuevo() {
        let evento = |id: i64, salida: String| crate::tipos::Evento {
            id,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: "herramienta".into(),
            contenido:
                json!({"nombre": "bash", "argumentos": {"comando": "cat x"}, "salida": salida})
                    .to_string(),
            fecha: 0,
        };
        let viejo = (0..2000)
            .map(|i| format!("línea vieja número {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let nuevo = (0..200)
            .map(|i| format!("línea nueva número {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let (copia, _, _) = copia_de_lecturas(&[evento(1, viejo), evento(2, nuevo)], &[]);
        assert!(copia.len() <= COPIA_LECTURAS_MAX_BYTES);
        assert!(copia.ends_with("línea nueva número 199"));
        assert!(!copia.contains("línea vieja número 0\n"));
        // Una escritura deja fuera las lecturas anteriores de ese archivo, y solo esas.
        let leer = |id: i64, comando: &str, salida: String| {
            let mut e = evento(id, String::new());
            e.contenido =
                json!({"nombre": "bash", "argumentos": {"comando": comando}, "salida": salida})
                    .to_string();
            e
        };
        let texto = |etiqueta: &str| {
            (0..50)
                .map(|i| format!("{etiqueta} {i}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let mut escribir = evento(3, "ok".into());
        escribir.contenido =
            json!({"nombre": "escribir_archivo", "argumentos": {"ruta": "datos/a.txt", "contenido": "x"}, "salida": "ok"})
                .to_string();
        let pasos = [
            leer(1, "cat datos/a.txt", texto("viejo a")),
            leer(2, "cat casos/b.pampa", texto("caso b")),
            escribir,
        ];
        let (copia, _, lecturas) = copia_de_lecturas(&pasos, &[]);
        assert_eq!(lecturas, 1);
        assert!(copia.starts_with("caso b 0") && !copia.contains("viejo a"));
        // Un bash que pudo cambiar cualquier cosa, aunque esté a la vista, deja fuera todo lo anterior.
        let mut borrar = evento(4, "ok".into());
        borrar.contenido =
            json!({"nombre": "bash", "argumentos": {"comando": "rm -rf casos"}, "salida": ""})
                .to_string();
        assert!(copia_de_lecturas(&pasos, &[borrar]).0.is_empty());
    }

    #[test]
    fn sin_mundo_jepa_la_relectura_pasa_como_siempre() -> Result<()> {
        if crate::mejoras::activa("mundo_jepa") {
            return Ok(());
        }
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(&sesion.id, "intérprete", 10, 0, ahora(), ahora() + 3600)?;
        let texto = (1..=80)
            .map(|i| format!("imprimir {i}; // imprime: {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let args = json!({"comando": "cat casos/*.pampa"});
        for _ in 0..3 {
            let registro = json!({"nombre": "bash", "argumentos": args, "salida": texto});
            db.registrar_evento_tarea(&sesion.id, &tarea.id, "herramienta", &registro.to_string())?;
        }
        let ctx = ContextoGuardia {
            db: &db,
            perfil: &perfil,
            tarea: &tarea,
            nombre: "bash",
            argumentos: &args,
            huella: "h",
            es_fallo: false,
        };
        assert!(
            GuardiaRelectura.evaluar(&ctx, &texto)?.is_none(),
            "«rama» no tiene esta memoria"
        );
        let mut salida = texto.clone();
        CadenaGuardias::vacia()
            .agregar(Arc::new(GuardiaRelectura))
            .aplicar(&ctx, &mut salida, &mut Vec::new())?;
        assert_eq!(salida, texto);
        Ok(())
    }
}
