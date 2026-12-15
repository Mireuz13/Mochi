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
                texto.push_str(&inter.nota);
                intervenciones.push(inter.etiqueta);
            }
        }
        Ok(())
    }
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
}
