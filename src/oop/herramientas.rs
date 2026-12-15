//! Fábrica OOP de cajas de herramientas («una caja que construye cajas de herramientas»).
//!
//! Unifica la creación declarativa de herramientas para humanos y para el propio agente sin
//! duplicar `match` ni JSON de esquemas a mano:
//!
//! - [`EspecificacionHerramienta`] + [`ConstructorHerramienta`]: definición fluida de nombre,
//!   esquema JSON, permisos (`solo_lectura`), grupo, etiquetas y alias de argumentos.
//! - [`PiezaHerramienta`]: contrato polimórfico (`Send + Sync`) con ejecución estructurada JSON y
//!   adaptador automático a [`crate::oop::Herramienta`] y [`crate::interactivo::CatalogoHerramientas`].
//! - [`FiltroHerramienta`]: cadena componible de middleware (alias, validación de esquema, bloqueo
//!   de solo lectura, límite de salida, normalización de ruta).
//! - [`CajaHerramientas`]: caja componible con carga bajo demanda, derivación de subcajas
//!   (`subcaja` con atenuación estricta de privilegios) y fusión segura.
//! - [`PlantillaHerramienta`] + [`FabricaCajas`]: la **meta-caja** que instancia cajas completas a
//!   partir de recetas declarativas (`RecetaCaja`, serializable en JSON) e incluye la meta-herramienta
//!   [`HerramientaFabricaCajas`] para que un agente autorizado cree sus propias herramientas o
//!   subcajas de forma segura.

use crate::herramientas as base_herr;
use crate::interactivo::{CatalogoHerramientas, GrupoHerramienta};
use crate::motor::HerramientaNativa;
use crate::oop::harness::{Herramienta, RegistroHerramientas};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Límite de pasos en una macro compuesta para evitar recursión o cadenas desbocadas.
pub const MAX_PASOS_MACRO: usize = 8;

/// Tope máximo de pasos expandidos en DAGs de macros anidadas (previene bombas 8^N, O3).
pub const MAX_EXPANSION_MACRO: usize = 32;

/// Límite por omisión de bytes en la salida de una herramienta (alineado con `herramientas::MAX_SALIDA`).
pub const MAX_SALIDA_CAJA: usize = base_herr::MAX_SALIDA;

/// Contexto de ejecución pasado a toda [`PiezaHerramienta`].
#[derive(Debug, Clone)]
pub struct ContextoHerramienta {
    pub proyecto: PathBuf,
    pub solo_lectura: bool,
    pub determinista: bool,
    pub plazo: Duration,
    pub max_salida: usize,
}

impl ContextoHerramienta {
    pub fn nuevo(proyecto: impl Into<PathBuf>) -> Self {
        Self {
            proyecto: proyecto.into(),
            solo_lectura: false,
            determinista: false,
            plazo: Duration::from_secs(30),
            max_salida: MAX_SALIDA_CAJA,
        }
    }

    pub fn con_solo_lectura(mut self, solo_lectura: bool) -> Self {
        self.solo_lectura = solo_lectura;
        self
    }

    pub fn con_determinista(mut self, determinista: bool) -> Self {
        self.determinista = determinista;
        self
    }

    pub fn con_plazo(mut self, plazo: Duration) -> Self {
        self.plazo = plazo;
        self
    }

    /// Devuelve una versión atenuada: nunca puede elevar permisos respecto al contexto padre.
    pub fn atenuar(&self, solo_lectura_hija: bool) -> Self {
        let mut copia = self.clone();
        copia.solo_lectura = self.solo_lectura || solo_lectura_hija;
        copia
    }
}

/// Tipo JSON aceptado por los parámetros declarativos de una herramienta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TipoParametro {
    Texto,
    Entero,
    Numero,
    Booleano,
    Objeto,
    Lista,
}

impl TipoParametro {
    pub fn json_type(self) -> &'static str {
        match self {
            Self::Texto => "string",
            Self::Entero => "integer",
            Self::Numero => "number",
            Self::Booleano => "boolean",
            Self::Objeto => "object",
            Self::Lista => "array",
        }
    }

    pub fn coincide(self, valor: &Value) -> bool {
        match self {
            Self::Texto => valor.is_string(),
            Self::Entero => valor.is_i64() || valor.is_u64(),
            Self::Numero => valor.is_number(),
            Self::Booleano => valor.is_boolean(),
            Self::Objeto => valor.is_object(),
            Self::Lista => valor.is_array(),
        }
    }
}

/// Definición declarativa de un parámetro individual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParametroHerramienta {
    pub nombre: String,
    pub tipo: TipoParametro,
    pub descripcion: String,
    #[serde(default)]
    pub requerido: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub valores_permitidos: Vec<String>,
}

/// Especificación completa y serializable de una herramienta.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EspecificacionHerramienta {
    pub nombre: String,
    pub descripcion: String,
    #[serde(default = "grupo_defecto")]
    pub grupo: String,
    #[serde(default)]
    pub solo_lectura: bool,
    #[serde(default = "verdadero")]
    pub activa_inicial: bool,
    #[serde(default)]
    pub parametros: Vec<ParametroHerramienta>,
    #[serde(default)]
    pub alias: BTreeMap<String, String>,
    #[serde(default)]
    pub etiquetas: BTreeSet<String>,
}

fn grupo_defecto() -> String {
    "personalizada".to_owned()
}

fn verdadero() -> bool {
    true
}

impl EspecificacionHerramienta {
    /// Valida el nombre y la coherencia básica de la especificación.
    pub fn validar(&self) -> Result<()> {
        validar_identificador(&self.nombre, "nombre de herramienta")?;
        ensure!(
            !self.descripcion.trim().is_empty(),
            "la herramienta '{}' requiere descripción",
            self.nombre
        );
        let mut vistos = BTreeSet::new();
        for p in &self.parametros {
            validar_identificador(&p.nombre, "nombre de parámetro")?;
            ensure!(
                vistos.insert(p.nombre.as_str()),
                "parámetro duplicado '{}' en herramienta '{}'",
                p.nombre,
                self.nombre
            );
        }
        Ok(())
    }

    /// Genera el JSON Schema estándar OpenAI/PolyStrata para los argumentos.
    pub fn esquema_json(&self) -> Value {
        let mut props = Map::new();
        let mut req = Vec::new();
        for p in &self.parametros {
            let mut campo = Map::new();
            campo.insert("type".into(), json!(p.tipo.json_type()));
            campo.insert("description".into(), json!(p.descripcion));
            if !p.valores_permitidos.is_empty() {
                campo.insert("enum".into(), json!(p.valores_permitidos));
            }
            props.insert(p.nombre.clone(), Value::Object(campo));
            if p.requerido {
                req.push(json!(p.nombre));
            }
        }
        let mut root = Map::new();
        root.insert("type".into(), json!("object"));
        root.insert("properties".into(), Value::Object(props));
        if !req.is_empty() {
            root.insert("required".into(), Value::Array(req));
        }
        Value::Object(root)
    }

    pub fn a_nativa(&self) -> HerramientaNativa {
        HerramientaNativa {
            nombre: self.nombre.clone(),
            descripcion: self.descripcion.clone(),
            parametros: self.esquema_json(),
        }
    }

    pub fn grupo_catalogo(&self) -> GrupoHerramienta {
        match self.grupo.as_str() {
            "nucleo" => GrupoHerramienta::Nucleo,
            "interactivo" => GrupoHerramienta::Interactivo,
            otro if otro.starts_with("mcp:") => {
                GrupoHerramienta::Mcp(otro.trim_start_matches("mcp:").to_owned())
            }
            _ => GrupoHerramienta::Interactivo,
        }
    }
}

/// Constructor fluido para definir herramientas en pocas líneas sin escribir JSON Schema a mano.
#[derive(Debug, Clone)]
pub struct ConstructorHerramienta {
    spec: EspecificacionHerramienta,
}

impl ConstructorHerramienta {
    pub fn nueva(nombre: impl Into<String>, descripcion: impl Into<String>) -> Self {
        Self {
            spec: EspecificacionHerramienta {
                nombre: nombre.into(),
                descripcion: descripcion.into(),
                grupo: grupo_defecto(),
                solo_lectura: true,
                activa_inicial: true,
                parametros: Vec::new(),
                alias: BTreeMap::new(),
                etiquetas: BTreeSet::new(),
            },
        }
    }

    pub fn grupo(mut self, grupo: impl Into<String>) -> Self {
        self.spec.grupo = grupo.into();
        self
    }

    pub fn solo_lectura(mut self, solo_lectura: bool) -> Self {
        self.spec.solo_lectura = solo_lectura;
        self
    }

    pub fn activa(mut self, activa: bool) -> Self {
        self.spec.activa_inicial = activa;
        self
    }

    pub fn etiqueta(mut self, etiqueta: impl Into<String>) -> Self {
        self.spec.etiquetas.insert(etiqueta.into());
        self
    }

    pub fn alias(mut self, desde: impl Into<String>, hacia: impl Into<String>) -> Self {
        self.spec.alias.insert(desde.into(), hacia.into());
        self
    }

    pub fn param(
        mut self,
        nombre: impl Into<String>,
        tipo: TipoParametro,
        descripcion: impl Into<String>,
        requerido: bool,
    ) -> Self {
        self.spec.parametros.push(ParametroHerramienta {
            nombre: nombre.into(),
            tipo,
            descripcion: descripcion.into(),
            requerido,
            valores_permitidos: Vec::new(),
        });
        self
    }

    pub fn param_texto(
        self,
        nombre: impl Into<String>,
        descripcion: impl Into<String>,
        requerido: bool,
    ) -> Self {
        self.param(nombre, TipoParametro::Texto, descripcion, requerido)
    }

    pub fn param_entero(
        self,
        nombre: impl Into<String>,
        descripcion: impl Into<String>,
        requerido: bool,
    ) -> Self {
        self.param(nombre, TipoParametro::Entero, descripcion, requerido)
    }

    pub fn param_booleano(
        self,
        nombre: impl Into<String>,
        descripcion: impl Into<String>,
        requerido: bool,
    ) -> Self {
        self.param(nombre, TipoParametro::Booleano, descripcion, requerido)
    }

    pub fn param_enum(
        mut self,
        nombre: impl Into<String>,
        descripcion: impl Into<String>,
        valores: &[&str],
        requerido: bool,
    ) -> Self {
        self.spec.parametros.push(ParametroHerramienta {
            nombre: nombre.into(),
            tipo: TipoParametro::Texto,
            descripcion: descripcion.into(),
            requerido,
            valores_permitidos: valores.iter().map(|s| (*s).to_owned()).collect(),
        });
        self
    }

    pub fn especificacion(self) -> Result<EspecificacionHerramienta> {
        self.spec.validar()?;
        Ok(self.spec)
    }

    /// Construye directamente una [`PiezaHerramienta`] a partir de una clausura/función Rust.
    pub fn construir_fn<F>(self, funcion: F) -> Result<Arc<dyn PiezaHerramienta>>
    where
        F: Fn(&Value, &ContextoHerramienta) -> Result<String> + Send + Sync + 'static,
    {
        let spec = self.especificacion()?;
        Ok(Arc::new(HerramientaFuncion {
            spec,
            funcion: Box::new(funcion),
        }))
    }
}

/// Contrato polimórfico unificado para cualquier herramienta dentro de una [`CajaHerramientas`].
pub trait PiezaHerramienta: Send + Sync {
    fn especificacion(&self) -> &EspecificacionHerramienta;
    fn ejecutar_json(&self, args: &Value, ctx: &ContextoHerramienta) -> Result<String>;
    /// Costo de expansión en DAGs de macros (`1` para herramientas atómicas).
    fn peso_expansion(&self) -> usize {
        1
    }
}

type FnHerramienta = Box<dyn Fn(&Value, &ContextoHerramienta) -> Result<String> + Send + Sync>;

/// Implementación ligera respaldada por una clausura Rust.
pub struct HerramientaFuncion {
    spec: EspecificacionHerramienta,
    funcion: FnHerramienta,
}

impl PiezaHerramienta for HerramientaFuncion {
    fn especificacion(&self) -> &EspecificacionHerramienta {
        &self.spec
    }

    fn ejecutar_json(&self, args: &Value, ctx: &ContextoHerramienta) -> Result<String> {
        (self.funcion)(args, ctx)
    }
}

/// Adaptador polimórfico que expone cualquier [`PiezaHerramienta`] como [`crate::oop::Herramienta`],
/// conectando directamente con [`RegistroHerramientas`] y [`CatalogoHerramientas`].
pub struct PiezaComoHerramienta {
    pieza: Arc<dyn PiezaHerramienta>,
    ctx: ContextoHerramienta,
    filtros: Vec<Arc<dyn FiltroHerramienta>>,
}

impl PiezaComoHerramienta {
    pub fn nueva(
        pieza: Arc<dyn PiezaHerramienta>,
        ctx: ContextoHerramienta,
        filtros: Vec<Arc<dyn FiltroHerramienta>>,
    ) -> Self {
        Self {
            pieza,
            ctx,
            filtros,
        }
    }
}

impl Herramienta for PiezaComoHerramienta {
    fn nombre(&self) -> &str {
        &self.pieza.especificacion().nombre
    }

    fn ejecutar(&self, entrada: &str) -> String {
        let trimmed = entrada.trim();
        let args: Value = if trimmed.is_empty() || trimmed == "null" {
            json!({})
        } else {
            match serde_json::from_str(trimmed) {
                Ok(Value::Null) => json!({}),
                Ok(v) => v,
                Err(e) => return format!("error: argumentos JSON inválidos: {e}"),
            }
        };
        match ejecutar_con_filtros(self.pieza.as_ref(), &args, &self.ctx, &self.filtros) {
            Ok(s) => s,
            Err(e) => format!("error: {e}"),
        }
    }
}

// ── Cadena componible de filtros (middleware OOP) ─────────────────────────────────────────────────────────────────

/// Middleware polimórfico que puede transformar argumentos o salidas antes y después de ejecutar.
pub trait FiltroHerramienta: Send + Sync {
    fn nombre(&self) -> &'static str;

    fn antes(
        &self,
        _spec: &EspecificacionHerramienta,
        _args: &mut Value,
        _ctx: &ContextoHerramienta,
    ) -> Result<()> {
        Ok(())
    }

    fn despues(
        &self,
        _spec: &EspecificacionHerramienta,
        salida: String,
        _ctx: &ContextoHerramienta,
    ) -> Result<String> {
        Ok(salida)
    }
}

/// Aplica los alias declarados en la especificación (p. ej. `text_nuevo -> texto_nuevo`).
pub struct FiltroAlias;

impl FiltroHerramienta for FiltroAlias {
    fn nombre(&self) -> &'static str {
        "alias"
    }

    fn antes(
        &self,
        spec: &EspecificacionHerramienta,
        args: &mut Value,
        _ctx: &ContextoHerramienta,
    ) -> Result<()> {
        let Some(obj) = args.as_object_mut() else {
            return Ok(());
        };
        for (alias, canonico) in &spec.alias {
            let falta_canonico = obj.get(canonico).is_none_or(Value::is_null);
            if falta_canonico
                && obj.get(alias).is_some_and(|v| !v.is_null())
                && let Some(val) = obj.remove(alias)
            {
                obj.insert(canonico.clone(), val);
            }
        }
        Ok(())
    }
}

/// Coerciona de forma segura escalares pasados como texto (`"40"` -> `40`, `"true"` -> `true`)
/// según el esquema declarado de la herramienta, reduciendo errores evitables del modelo.
pub struct FiltroCoercionTipos;

impl FiltroHerramienta for FiltroCoercionTipos {
    fn nombre(&self) -> &'static str {
        "coercion_tipos"
    }

    fn antes(
        &self,
        spec: &EspecificacionHerramienta,
        args: &mut Value,
        _ctx: &ContextoHerramienta,
    ) -> Result<()> {
        let Some(obj) = args.as_object_mut() else {
            return Ok(());
        };
        for p in &spec.parametros {
            let Some(Value::String(s)) = obj.get(&p.nombre) else {
                continue;
            };
            let t = s.trim();
            let reemplazo = match p.tipo {
                TipoParametro::Entero => t.parse::<i64>().ok().map(Value::from),
                TipoParametro::Numero => t
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .and_then(serde_json::Number::from_f64)
                    .map(Value::Number),
                TipoParametro::Booleano => match t.to_ascii_lowercase().as_str() {
                    "true" | "1" | "si" | "sí" | "yes" => Some(Value::Bool(true)),
                    "false" | "0" | "no" => Some(Value::Bool(false)),
                    _ => None,
                },
                TipoParametro::Texto | TipoParametro::Objeto | TipoParametro::Lista => None,
            };
            if let Some(val) = reemplazo {
                obj.insert(p.nombre.clone(), val);
            }
        }
        Ok(())
    }
}

/// Bloquea herramientas mutantes cuando el contexto o la caja exige `solo_lectura`.
pub struct FiltroSoloLectura;

impl FiltroHerramienta for FiltroSoloLectura {
    fn nombre(&self) -> &'static str {
        "solo_lectura"
    }

    fn antes(
        &self,
        spec: &EspecificacionHerramienta,
        _args: &mut Value,
        ctx: &ContextoHerramienta,
    ) -> Result<()> {
        if ctx.solo_lectura && !spec.solo_lectura {
            bail!(
                "la caja está en modo solo lectura y bloquea la herramienta mutante '{}'",
                spec.nombre
            );
        }
        Ok(())
    }
}

/// Valida tipos, requeridos y valores permitidos fail-closed antes de invocar la herramienta.
pub struct FiltroValidacionSchema;

impl FiltroHerramienta for FiltroValidacionSchema {
    fn nombre(&self) -> &'static str {
        "validacion_schema"
    }

    fn antes(
        &self,
        spec: &EspecificacionHerramienta,
        args: &mut Value,
        _ctx: &ContextoHerramienta,
    ) -> Result<()> {
        let Some(obj) = args.as_object() else {
            bail!(
                "la herramienta '{}' requiere un objeto JSON de argumentos",
                spec.nombre
            );
        };
        for p in &spec.parametros {
            match obj.get(&p.nombre) {
                None | Some(Value::Null) => {
                    if p.requerido {
                        bail!(
                            "falta el parámetro requerido '{}' en '{}'",
                            p.nombre,
                            spec.nombre
                        );
                    }
                }
                Some(v) => {
                    ensure!(
                        p.tipo.coincide(v),
                        "el parámetro '{}' de '{}' debe ser de tipo {}",
                        p.nombre,
                        spec.nombre,
                        p.tipo.json_type()
                    );
                    if !p.valores_permitidos.is_empty() {
                        let repr = match v {
                            Value::String(s) => s.clone(),
                            otro => otro.to_string(),
                        };
                        ensure!(
                            p.valores_permitidos.iter().any(|ok| ok == &repr),
                            "valor '{}' no permitido para '{}' en '{}' (permitidos: {:?})",
                            repr,
                            p.nombre,
                            spec.nombre,
                            p.valores_permitidos
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

/// Recorta salidas excesivas en frontera UTF-8 y normaliza la ruta del proyecto en modo determinista.
pub struct FiltroSalidaAcotada;

impl FiltroHerramienta for FiltroSalidaAcotada {
    fn nombre(&self) -> &'static str {
        "salida_acotada"
    }

    fn despues(
        &self,
        _spec: &EspecificacionHerramienta,
        mut salida: String,
        ctx: &ContextoHerramienta,
    ) -> Result<String> {
        if ctx.determinista
            && let Some(proy) = ctx.proyecto.to_str()
            && !proy.is_empty()
        {
            salida = salida.replace(proy, ".");
        }
        let max = ctx.max_salida.max(64);
        if salida.len() > max {
            let mut corte = max;
            while corte > 0 && !salida.is_char_boundary(corte) {
                corte -= 1;
            }
            salida.truncate(corte);
            salida.push_str("\n[salida recortada]");
        }
        Ok(salida)
    }
}

/// Filtro OOP de aduana higienizadora externa (`Sistema 0` + opcional `Sistema 1`).
/// Costo 0 ms en herramientas locales; toda salida marcada `mcp:*`, etiqueta `externo` o nombre
/// externo (`mcp__*`, `web_*`, `fetch_*`, `http_*`, `chat_externo*`) se neutraliza y envuelve
/// o entra en cuarentena fail-closed antes de llegar al contexto del modelo.
pub struct FiltroHigieneExterna {
    aduana: Arc<crate::oop::aduana::AduanaExterna>,
}

impl FiltroHigieneExterna {
    pub fn estandar() -> Self {
        Self {
            aduana: Arc::new(crate::oop::aduana::AduanaExterna::determinista()),
        }
    }

    pub fn con_aduana(aduana: Arc<crate::oop::aduana::AduanaExterna>) -> Self {
        Self { aduana }
    }
}

impl Default for FiltroHigieneExterna {
    fn default() -> Self {
        Self::estandar()
    }
}

impl FiltroHerramienta for FiltroHigieneExterna {
    fn nombre(&self) -> &'static str {
        "higiene_externa"
    }

    fn despues(
        &self,
        spec: &EspecificacionHerramienta,
        salida: String,
        _ctx: &ContextoHerramienta,
    ) -> Result<String> {
        use crate::oop::aduana::OrigenEvidencia;
        let es_externa = spec.grupo.starts_with("mcp:")
            || spec.etiquetas.contains("externo")
            || spec.etiquetas.contains("no_confiable")
            || OrigenEvidencia::desde_herramienta(&spec.nombre).es_externo();
        if !es_externa {
            return Ok(salida);
        }
        let informe =
            self.aduana
                .inspeccionar(OrigenEvidencia::ExternoNoConfiable, &spec.nombre, &salida);
        Ok(informe.texto_higienizado)
    }
}

pub fn filtros_estandar() -> Vec<Arc<dyn FiltroHerramienta>> {
    vec![
        Arc::new(FiltroSoloLectura),
        Arc::new(FiltroAlias),
        Arc::new(FiltroCoercionTipos),
        Arc::new(FiltroValidacionSchema),
        Arc::new(FiltroSalidaAcotada),
        Arc::new(FiltroHigieneExterna::estandar()),
    ]
}

fn ejecutar_con_filtros(
    pieza: &dyn PiezaHerramienta,
    args: &Value,
    ctx: &ContextoHerramienta,
    filtros: &[Arc<dyn FiltroHerramienta>],
) -> Result<String> {
    let spec = pieza.especificacion();
    let mut normalizados = args.clone();
    for f in filtros {
        f.antes(spec, &mut normalizados, ctx)?;
    }
    let mut salida = pieza.ejecutar_json(&normalizados, ctx)?;
    for f in filtros {
        salida = f.despues(spec, salida, ctx)?;
    }
    Ok(salida)
}

// ── CajaHerramientas (componible, con carga bajo demanda y atenuación) ────────────────────────────────────────────

#[derive(Clone)]
struct EntradaCaja {
    pieza: Arc<dyn PiezaHerramienta>,
    activa: bool,
}

/// Resumen ligero de una herramienta dentro de una caja (útil para introspección del agente).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResumenPiezaCaja {
    pub nombre: String,
    pub descripcion: String,
    pub grupo: String,
    pub solo_lectura: bool,
    pub activa: bool,
    pub etiquetas: Vec<String>,
}

/// Caja polimórfica y componible de herramientas.
///
/// Libera siempre su mutex antes de invocar una herramienta (cero deadlocks ante macros o
/// re-entrada) y garantiza atenuación de privilegios al derivar subcajas.
pub struct CajaHerramientas {
    nombre: String,
    descripcion: String,
    solo_lectura: bool,
    entradas: Mutex<BTreeMap<String, EntradaCaja>>,
    filtros: Mutex<Vec<Arc<dyn FiltroHerramienta>>>,
}

impl CajaHerramientas {
    pub fn nueva(nombre: impl Into<String>, descripcion: impl Into<String>) -> Self {
        Self {
            nombre: nombre.into(),
            descripcion: descripcion.into(),
            solo_lectura: false,
            entradas: Mutex::new(BTreeMap::new()),
            filtros: Mutex::new(filtros_estandar()),
        }
    }

    pub fn solo_lectura(nombre: impl Into<String>, descripcion: impl Into<String>) -> Self {
        Self {
            solo_lectura: true,
            ..Self::nueva(nombre, descripcion)
        }
    }

    pub fn nombre(&self) -> &str {
        &self.nombre
    }

    pub fn descripcion(&self) -> &str {
        &self.descripcion
    }

    pub fn es_solo_lectura(&self) -> bool {
        self.solo_lectura
    }

    pub fn agregar_filtro(&self, filtro: Arc<dyn FiltroHerramienta>) {
        self.filtros.lock().expect("lock filtros").push(filtro);
    }

    /// Agrega una herramienta validada; rechaza herramientas mutantes en una caja `solo_lectura`.
    pub fn agregar(&self, pieza: Arc<dyn PiezaHerramienta>) -> Result<()> {
        let spec = pieza.especificacion();
        spec.validar()?;
        if self.solo_lectura && !spec.solo_lectura {
            bail!(
                "no se puede agregar la herramienta mutante '{}' a la caja de solo lectura '{}'",
                spec.nombre,
                self.nombre
            );
        }
        let activa = spec.activa_inicial;
        let nombre = spec.nombre.clone();
        self.entradas
            .lock()
            .expect("lock caja")
            .insert(nombre, EntradaCaja { pieza, activa });
        Ok(())
    }

    pub fn activar(&self, nombre: &str) -> bool {
        let mut g = self.entradas.lock().expect("lock caja");
        if let Some(e) = g.get_mut(nombre) {
            e.activa = true;
            true
        } else {
            false
        }
    }

    pub fn desactivar(&self, nombre: &str) -> bool {
        let mut g = self.entradas.lock().expect("lock caja");
        if let Some(e) = g.get_mut(nombre) {
            e.activa = false;
            true
        } else {
            false
        }
    }

    /// Activación bajo demanda por nombre, grupo, etiqueta o palabras de descripción.
    pub fn cargar_bajo_demanda(&self, consulta: &str, limite: usize) -> Vec<ResumenPiezaCaja> {
        let q = consulta.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = q
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != ':')
            .filter(|t| !t.is_empty())
            .collect();
        let mut g = self.entradas.lock().expect("lock caja");
        let mut candidatos: Vec<(usize, String)> = Vec::new();
        for (nombre, e) in g.iter() {
            let spec = e.pieza.especificacion();
            let nl = nombre.to_ascii_lowercase();
            let gl = spec.grupo.to_ascii_lowercase();
            let dl = spec.descripcion.to_ascii_lowercase();
            let mut puntaje = 0usize;
            if q.is_empty() || q == "*" || q == "todas" {
                puntaje = 1;
            } else if nl == q
                || gl == q
                || spec.etiquetas.iter().any(|t| t.eq_ignore_ascii_case(&q))
            {
                puntaje = 100;
            } else {
                for tok in &tokens {
                    if nl.contains(tok) {
                        puntaje += 10;
                    }
                    if gl.contains(tok)
                        || spec
                            .etiquetas
                            .iter()
                            .any(|t| t.to_ascii_lowercase().contains(tok))
                    {
                        puntaje += 8;
                    }
                    if dl.contains(tok) {
                        puntaje += 3;
                    }
                }
            }
            if puntaje > 0 {
                candidatos.push((puntaje, nombre.clone()));
            }
        }
        candidatos.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = Vec::new();
        for (_, nombre) in candidatos.into_iter().take(limite.max(1)) {
            if let Some(e) = g.get_mut(&nombre) {
                e.activa = true;
                out.push(resumen_entrada(e));
            }
        }
        out
    }

    pub fn obtener(&self, nombre: &str) -> Option<Arc<dyn PiezaHerramienta>> {
        self.entradas
            .lock()
            .expect("lock caja")
            .get(nombre)
            .map(|e| Arc::clone(&e.pieza))
    }

    pub fn listar(&self) -> Vec<ResumenPiezaCaja> {
        self.entradas
            .lock()
            .expect("lock caja")
            .values()
            .map(resumen_entrada)
            .collect()
    }

    /// Devuelve solo los esquemas activos para no inflar el prompt ni romper la caché KV.
    pub fn esquemas_activos(&self) -> Vec<HerramientaNativa> {
        self.entradas
            .lock()
            .expect("lock caja")
            .values()
            .filter(|e| e.activa)
            .map(|e| e.pieza.especificacion().a_nativa())
            .collect()
    }

    /// Ejecuta una herramienta liberando el mutex antes de invocarla.
    pub fn ejecutar(
        &self,
        nombre: &str,
        args: &Value,
        ctx: &ContextoHerramienta,
    ) -> Result<String> {
        let pieza = self.obtener(nombre).with_context(|| {
            format!(
                "herramienta '{}' no registrada en caja '{}'",
                nombre, self.nombre
            )
        })?;
        let filtros = self.filtros.lock().expect("lock filtros").clone();
        let ctx_efectivo = ctx.atenuar(self.solo_lectura);
        ejecutar_con_filtros(pieza.as_ref(), args, &ctx_efectivo, &filtros)
    }

    /// Deriva una subcaja filtrada aplicando atenuación estricta de privilegios:
    /// si la caja padre es `solo_lectura`, la subcaja SIEMPRE será `solo_lectura`.
    pub fn subcaja<P>(
        &self,
        nombre: impl Into<String>,
        descripcion: impl Into<String>,
        forzar_solo_lectura: bool,
        predicado: P,
    ) -> Self
    where
        P: Fn(&EspecificacionHerramienta) -> bool,
    {
        let solo_lectura_efectiva = self.solo_lectura || forzar_solo_lectura;
        let hija = Self {
            nombre: nombre.into(),
            descripcion: descripcion.into(),
            solo_lectura: solo_lectura_efectiva,
            entradas: Mutex::new(BTreeMap::new()),
            filtros: Mutex::new(self.filtros.lock().expect("lock filtros").clone()),
        };
        let entradas = self.entradas.lock().expect("lock caja").clone();
        let mut destino = hija.entradas.lock().expect("lock caja hija");
        for (k, e) in entradas {
            let spec = e.pieza.especificacion();
            if solo_lectura_efectiva && !spec.solo_lectura {
                continue;
            }
            if predicado(spec) {
                destino.insert(k, e);
            }
        }
        drop(destino);
        hija
    }

    /// Fusiona herramientas de otra caja respetando el modo `solo_lectura` de la caja receptora.
    pub fn fusionar(&self, otra: &CajaHerramientas, sobrescribir: bool) -> Result<usize> {
        let entrantes = otra.entradas.lock().expect("lock otra caja").clone();
        for e in entrantes.values() {
            if self.solo_lectura && !e.pieza.especificacion().solo_lectura {
                bail!(
                    "no se puede fusionar la herramienta mutante '{}' en la caja de solo lectura '{}'",
                    e.pieza.especificacion().nombre,
                    self.nombre
                );
            }
        }
        let mut g = self.entradas.lock().expect("lock caja");
        let mut agregadas = 0usize;
        for (k, e) in entrantes {
            if sobrescribir || !g.contains_key(&k) {
                g.insert(k, e);
                agregadas += 1;
            }
        }
        Ok(agregadas)
    }

    /// Puente directo hacia [`CatalogoHerramientas`] (`servidor.rs`, `orquestador.rs`, `trabajador.rs`).
    pub fn volcar_en_catalogo(
        &self,
        catalogo: &CatalogoHerramientas,
        ctx: &ContextoHerramienta,
    ) -> usize {
        let entradas = self.entradas.lock().expect("lock caja").clone();
        let filtros = self.filtros.lock().expect("lock filtros").clone();
        let ctx_efectivo = ctx.atenuar(self.solo_lectura);
        let mut total = 0usize;
        for e in entradas.into_values() {
            let spec = e.pieza.especificacion();
            let adaptador: Arc<dyn Herramienta> = Arc::new(PiezaComoHerramienta::nueva(
                Arc::clone(&e.pieza),
                ctx_efectivo.clone(),
                filtros.clone(),
            ));
            catalogo.registrar(
                spec.grupo_catalogo(),
                spec.descripcion.clone(),
                spec.esquema_json(),
                e.activa,
                spec.solo_lectura,
                adaptador,
            );
            total += 1;
        }
        total
    }

    /// Puente directo hacia [`RegistroHerramientas`] (`oop::harness::HarnessOop`).
    pub fn volcar_en_registro(
        &self,
        registro: &RegistroHerramientas,
        ctx: &ContextoHerramienta,
    ) -> usize {
        let entradas = self.entradas.lock().expect("lock caja").clone();
        let filtros = self.filtros.lock().expect("lock filtros").clone();
        let ctx_efectivo = ctx.atenuar(self.solo_lectura);
        let mut total = 0usize;
        for e in entradas.into_values() {
            let adaptador: Arc<dyn Herramienta> = Arc::new(PiezaComoHerramienta::nueva(
                Arc::clone(&e.pieza),
                ctx_efectivo.clone(),
                filtros.clone(),
            ));
            registro.registrar(adaptador);
            total += 1;
        }
        total
    }
}

fn resumen_entrada(e: &EntradaCaja) -> ResumenPiezaCaja {
    let s = e.pieza.especificacion();
    ResumenPiezaCaja {
        nombre: s.nombre.clone(),
        descripcion: s.descripcion.clone(),
        grupo: s.grupo.clone(),
        solo_lectura: s.solo_lectura,
        activa: e.activa,
        etiquetas: s.etiquetas.iter().cloned().collect(),
    }
}

// ── Plantillas polimórficas y Recetas declarativas ────────────────────────────────────────────────────────────────

/// Receta declarativa (JSON/Rust) para instanciar una herramienta desde una [`PlantillaHerramienta`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecetaHerramienta {
    pub plantilla: String,
    pub nombre: String,
    pub descripcion: String,
    #[serde(default)]
    pub solo_lectura: Option<bool>,
    #[serde(default = "verdadero")]
    pub activa: bool,
    #[serde(default)]
    pub grupo: Option<String>,
    #[serde(default)]
    pub etiquetas: Vec<String>,
    #[serde(default)]
    pub alias: BTreeMap<String, String>,
    #[serde(default)]
    pub parametros: Vec<ParametroHerramienta>,
    #[serde(default)]
    pub config: Value,
}

/// Receta declarativa para construir una [`CajaHerramientas`] completa.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecetaCaja {
    pub nombre: String,
    pub descripcion: String,
    #[serde(default)]
    pub solo_lectura: bool,
    #[serde(default)]
    pub heredar_de: Option<String>,
    #[serde(default)]
    pub herramientas: Vec<RecetaHerramienta>,
}

/// Contrato polimórfico de una plantilla capaz de fabricar [`PiezaHerramienta`] desde una receta.
pub trait PlantillaHerramienta: Send + Sync {
    fn id(&self) -> &'static str;
    fn descripcion(&self) -> &'static str;
    fn instanciar(
        &self,
        receta: &RecetaHerramienta,
        caja_actual: &CajaHerramientas,
    ) -> Result<Arc<dyn PiezaHerramienta>>;
}

fn construir_spec_base(
    receta: &RecetaHerramienta,
    solo_lectura_efectiva: bool,
    grupo_def: &str,
) -> Result<EspecificacionHerramienta> {
    let spec = EspecificacionHerramienta {
        nombre: receta.nombre.clone(),
        descripcion: receta.descripcion.clone(),
        grupo: receta.grupo.clone().unwrap_or_else(|| grupo_def.to_owned()),
        solo_lectura: solo_lectura_efectiva,
        activa_inicial: receta.activa,
        parametros: receta.parametros.clone(),
        alias: receta.alias.clone(),
        etiquetas: receta.etiquetas.iter().cloned().collect(),
    };
    spec.validar()?;
    Ok(spec)
}

// ── Plantilla 1: herramientas de archivos confinadas al proyecto ──────────────────────────────────────────────────

/// Plantilla que envuelve las herramientas seguras de [`crate::herramientas`]
/// (`leer_archivo`, `listar`, `buscar`, `escribir_archivo`, `editar_archivo`).
pub struct PlantillaArchivoProyecto;

impl PlantillaHerramienta for PlantillaArchivoProyecto {
    fn id(&self) -> &'static str {
        "archivo_proyecto"
    }

    fn descripcion(&self) -> &'static str {
        "Envuelve una operación de archivo confinada al proyecto (leer_archivo, listar, buscar, escribir_archivo, editar_archivo)."
    }

    fn instanciar(
        &self,
        receta: &RecetaHerramienta,
        _caja_actual: &CajaHerramientas,
    ) -> Result<Arc<dyn PiezaHerramienta>> {
        let operacion = receta
            .config
            .get("operacion")
            .and_then(Value::as_str)
            .unwrap_or(&receta.nombre)
            .to_owned();
        let es_lectura = match operacion.as_str() {
            "leer_archivo" | "listar" | "buscar" => true,
            "escribir_archivo" | "editar_archivo" => false,
            otra => bail!("operación de archivo no soportada: '{otra}'"),
        };
        if let Some(pedida) = receta.solo_lectura
            && pedida
            && !es_lectura
        {
            bail!("la operación mutante '{operacion}' no puede declararse como solo_lectura=true");
        }
        let mut spec = construir_spec_base(receta, es_lectura, "nucleo")?;
        if spec.parametros.is_empty() {
            spec.parametros = parametros_defecto_archivo(&operacion);
        }
        if spec.alias.is_empty() {
            spec.alias = alias_defecto_archivo(&operacion);
        }
        Ok(Arc::new(HerramientaArchivoProyecto { spec, operacion }))
    }
}

fn parametros_defecto_archivo(operacion: &str) -> Vec<ParametroHerramienta> {
    match operacion {
        "leer_archivo" => vec![
            ParametroHerramienta {
                nombre: "ruta".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Ruta relativa dentro del proyecto".into(),
                requerido: true,
                valores_permitidos: vec![],
            },
            ParametroHerramienta {
                nombre: "desde".into(),
                tipo: TipoParametro::Entero,
                descripcion: "Línea inicial (1-indexada)".into(),
                requerido: false,
                valores_permitidos: vec![],
            },
            ParametroHerramienta {
                nombre: "lineas".into(),
                tipo: TipoParametro::Entero,
                descripcion: "Cantidad máxima de líneas".into(),
                requerido: false,
                valores_permitidos: vec![],
            },
        ],
        "listar" => vec![
            ParametroHerramienta {
                nombre: "ruta".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Carpeta relativa al proyecto".into(),
                requerido: false,
                valores_permitidos: vec![],
            },
            ParametroHerramienta {
                nombre: "patron".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Patrón glob de nombre de archivo".into(),
                requerido: false,
                valores_permitidos: vec![],
            },
        ],
        "buscar" => vec![
            ParametroHerramienta {
                nombre: "patron".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Patrón regex o texto a buscar".into(),
                requerido: true,
                valores_permitidos: vec![],
            },
            ParametroHerramienta {
                nombre: "ruta".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Carpeta o archivo relativo".into(),
                requerido: false,
                valores_permitidos: vec![],
            },
        ],
        "escribir_archivo" => vec![
            ParametroHerramienta {
                nombre: "ruta".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Ruta relativa destino dentro del proyecto".into(),
                requerido: true,
                valores_permitidos: vec![],
            },
            ParametroHerramienta {
                nombre: "contenido".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Contenido completo a escribir".into(),
                requerido: true,
                valores_permitidos: vec![],
            },
        ],
        "editar_archivo" => vec![
            ParametroHerramienta {
                nombre: "ruta".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Ruta relativa del archivo a editar".into(),
                requerido: true,
                valores_permitidos: vec![],
            },
            ParametroHerramienta {
                nombre: "texto_viejo".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Fragmento exacto existente".into(),
                requerido: true,
                valores_permitidos: vec![],
            },
            ParametroHerramienta {
                nombre: "texto_nuevo".into(),
                tipo: TipoParametro::Texto,
                descripcion: "Reemplazo exacto".into(),
                requerido: true,
                valores_permitidos: vec![],
            },
        ],
        _ => Vec::new(),
    }
}

fn alias_defecto_archivo(operacion: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    match operacion {
        "editar_archivo" => {
            for (k, v) in [
                ("path", "ruta"),
                ("file", "ruta"),
                ("text_viejo", "texto_viejo"),
                ("old_text", "texto_viejo"),
                ("old_string", "texto_viejo"),
                ("viejo", "texto_viejo"),
                ("text_nuevo", "texto_nuevo"),
                ("new_text", "texto_nuevo"),
                ("new_string", "texto_nuevo"),
                ("nuevo", "texto_nuevo"),
                ("replacement", "texto_nuevo"),
            ] {
                m.insert(k.into(), v.into());
            }
        }
        "leer_archivo" | "listar" | "escribir_archivo" => {
            m.insert("path".into(), "ruta".into());
            m.insert("file".into(), "ruta".into());
            if operacion == "leer_archivo" {
                m.insert("inicio".into(), "desde".into());
                m.insert("limite".into(), "lineas".into());
            }
            if operacion == "escribir_archivo" {
                m.insert("content".into(), "contenido".into());
            }
        }
        "buscar" => {
            m.insert("pattern".into(), "patron".into());
            m.insert("query".into(), "patron".into());
            m.insert("regex".into(), "patron".into());
            m.insert("path".into(), "ruta".into());
        }
        _ => {}
    }
    m
}

struct HerramientaArchivoProyecto {
    spec: EspecificacionHerramienta,
    operacion: String,
}

impl PiezaHerramienta for HerramientaArchivoProyecto {
    fn especificacion(&self) -> &EspecificacionHerramienta {
        &self.spec
    }

    fn ejecutar_json(&self, args: &Value, ctx: &ContextoHerramienta) -> Result<String> {
        let proy = ctx
            .proyecto
            .canonicalize()
            .with_context(|| format!("proyecto inválido: {}", ctx.proyecto.display()))?;
        let cwd = proy.to_str().context("proyecto no UTF-8")?;
        let mut norm = args.clone();
        let ruta_rel = norm.get("ruta").and_then(Value::as_str).unwrap_or(
            if self.operacion == "listar" || self.operacion == "buscar" {
                "."
            } else {
                ""
            },
        );
        ensure!(!ruta_rel.is_empty(), "se requiere el parámetro 'ruta'");
        let objetivo =
            base_herr::ruta(ruta_rel, cwd).map_err(|_| anyhow::anyhow!("ruta protegida"))?;
        let resuelta = if self.operacion == "escribir_archivo" {
            let mut ancestro = objetivo.as_path();
            while !ancestro.exists() {
                ancestro = ancestro
                    .parent()
                    .context("ruta sin directorio padre válido")?;
            }
            let canon_anc = ancestro.canonicalize()?;
            ensure!(
                canon_anc.starts_with(&proy),
                "la ruta sale del proyecto permitido"
            );
            let resto = objetivo.strip_prefix(ancestro)?;
            if resto.as_os_str().is_empty() {
                canon_anc
            } else {
                canon_anc.join(resto)
            }
        } else {
            let canon = objetivo.canonicalize()?;
            ensure!(
                canon.starts_with(&proy),
                "la ruta sale del proyecto permitido"
            );
            canon
        };
        if self.operacion == "listar"
            && let Some(pat) = norm.get("patron").and_then(Value::as_str)
        {
            ensure!(
                !pat.contains('/') && pat != ".." && pat != "." && !pat.contains("**"),
                "patron de listar inválido (debe ser un patrón de nombre sin '/', '..' ni '**')"
            );
        }
        if matches!(
            self.operacion.as_str(),
            "escribir_archivo" | "editar_archivo"
        ) {
            ensure!(
                !resuelta
                    .strip_prefix(&proy)
                    .unwrap_or(&resuelta)
                    .components()
                    .any(|c| c.as_os_str() == ".git"),
                "no se permite modificar archivos dentro de .git"
            );
        }
        norm["ruta"] = json!(resuelta.to_str().context("ruta no UTF-8")?);
        let salida = base_herr::ejecutar(&self.operacion, &norm, cwd)
            .with_context(|| format!("operación '{}' inexistente", self.operacion))?
            .map_err(|e| match e {
                base_herr::Fallo::Herramienta(m) => anyhow::anyhow!("{m}"),
                base_herr::Fallo::Python { tipo, mensaje } => anyhow::anyhow!("{tipo}: {mensaje}"),
            })?;
        let prefijo = format!("{cwd}/");
        Ok(if self.operacion == "buscar" {
            salida
                .lines()
                .map(|l| l.strip_prefix(&prefijo).unwrap_or(l))
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            salida
        })
    }
}

// ── Plantilla 2: comandos declarativos con argv acotado (sin shell) ───────────────────────────────────────────────

/// Binarios seguros por omisión que una receta declarativa de comando puede invocar sin shell.
pub const PROGRAMAS_PERMITIDOS_DEFECTO: &[&str] = &[
    "cargo", "rustc", "python3", "pytest", "git", "rg", "wc", "head", "tail", "ls", "diff", "stat",
];

/// Subconjunto estrictamente de solo lectura que puede declararse `solo_lectura = true` (S4).
pub const PROGRAMAS_SOLO_LECTURA: &[&str] = &["rg", "wc", "head", "tail", "ls", "diff", "stat"];

/// Plantilla para fabricar herramientas de comando sin inyección de shell (`argv` explícito + lista blanca).
pub struct PlantillaComandoAcotado {
    permitidos: BTreeSet<String>,
}

impl PlantillaComandoAcotado {
    pub fn estandar() -> Self {
        Self {
            permitidos: PROGRAMAS_PERMITIDOS_DEFECTO
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }
    }

    pub fn con_programas(programas: impl IntoIterator<Item = String>) -> Self {
        Self {
            permitidos: programas.into_iter().collect(),
        }
    }
}

impl PlantillaHerramienta for PlantillaComandoAcotado {
    fn id(&self) -> &'static str {
        "comando_acotado"
    }

    fn descripcion(&self) -> &'static str {
        "Crea una herramienta de comando parametrizado por argv (sin shell) sobre una lista blanca de ejecutables."
    }

    fn instanciar(
        &self,
        receta: &RecetaHerramienta,
        _caja_actual: &CajaHerramientas,
    ) -> Result<Arc<dyn PiezaHerramienta>> {
        let programa = receta
            .config
            .get("programa")
            .and_then(Value::as_str)
            .context("config.programa requerido en plantilla 'comando_acotado'")?
            .trim()
            .to_owned();
        ensure!(
            !programa.is_empty() && !programa.contains('/') && self.permitidos.contains(&programa),
            "programa '{}' no está en la lista blanca permitida ({:?})",
            programa,
            self.permitidos
        );
        let argv_plantilla: Vec<String> = receta
            .config
            .get("argv")
            .and_then(Value::as_array)
            .context("config.argv (lista de strings) requerido en plantilla 'comando_acotado'")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .context("cada elemento de config.argv debe ser texto")
            })
            .collect::<Result<Vec<_>>>()?;
        // S4: solo programas estrictamente de solo lectura pueden declararse `solo_lectura = true`.
        let solo_lectura = receta.solo_lectura.unwrap_or(false);
        if solo_lectura {
            ensure!(
                PROGRAMAS_SOLO_LECTURA.contains(&programa.as_str()),
                "el programa '{}' no es estrictamente de solo lectura y no puede declararse solo_lectura=true",
                programa
            );
        }
        let spec = construir_spec_base(receta, solo_lectura, "comando")?;
        Ok(Arc::new(HerramientaComandoAcotado {
            spec,
            programa,
            argv_plantilla,
        }))
    }
}

struct HerramientaComandoAcotado {
    spec: EspecificacionHerramienta,
    programa: String,
    argv_plantilla: Vec<String>,
}

fn validar_ruta_candidata(candidata: &str, cwd: &str, proy: &Path) -> Result<()> {
    if candidata.is_empty() {
        return Ok(());
    }
    let p = Path::new(candidata);
    ensure!(
        !p.components().any(|c| matches!(
            c,
            Component::RootDir | Component::ParentDir | Component::Prefix(_)
        )),
        "argumento con ruta absoluta o recorrido '..' rechazado: '{candidata}'"
    );
    let resuelta = base_herr::ruta(candidata, cwd)
        .map_err(|_| anyhow::anyhow!("argumento apunta a una ruta protegida: '{candidata}'"))?;
    // S4: caminar al ancestro existente más cercano también para rutas aún inexistentes (bloquea symlinks de dir).
    let mut anc = resuelta.as_path();
    while !anc.exists() {
        let Some(padre) = anc.parent() else { break };
        anc = padre;
    }
    if anc.exists() {
        let canon = anc.canonicalize()?;
        ensure!(
            canon.starts_with(proy),
            "argumento apunta fuera del proyecto permitido: '{candidata}'"
        );
    }
    Ok(())
}

fn validar_argumento_acotado(
    programa: &str,
    arg: &str,
    solo_lectura: bool,
    cwd: &str,
    proy: &Path,
) -> Result<()> {
    ensure!(
        !arg.contains('\0') && !arg.contains('\n') && !arg.contains('\r'),
        "argumento inválido con salto de línea o byte nulo"
    );
    if arg.is_empty() {
        return Ok(());
    }
    if arg.starts_with('-') {
        // S4: bloquear flags peligrosos que leen rutas arbitrarias o ejecutan subprocesos/código.
        const FLAGS_BLOQUEADOS: &[&str] = &[
            "--pre",
            "--pre-glob",
            "--from-file",
            "--to-file",
            "--file",
            "--git-dir",
            "--work-tree",
            "--manifest-path",
            "--exec",
            "--config",
            "--eval",
        ];
        let low = arg.to_ascii_lowercase();
        for f in FLAGS_BLOQUEADOS {
            ensure!(
                low != *f && !low.starts_with(&format!("{f}=")),
                "flag peligroso rechazado en comando acotado: '{arg}'"
            );
        }
        if matches!(programa, "git" | "rg" | "diff")
            && (arg == "-C"
                || arg.starts_with("-C")
                || arg == "-f"
                || arg.starts_with("-f")
                || (programa == "git" && (arg == "-c" || arg.starts_with("-c"))))
        {
            bail!("flag corto peligroso rechazado para '{programa}': '{arg}'");
        }
        if solo_lectura && matches!(programa, "python3" | "pytest") {
            ensure!(
                !(arg == "-c"
                    || arg == "-e"
                    || arg.starts_with("-c")
                    || arg.starts_with("-e")
                    || (arg.starts_with('-')
                        && !arg.starts_with("--")
                        && (arg.contains('c') || arg.contains('e')))),
                "comando solo_lectura no puede invocar ejecución en línea ('{arg}')"
            );
        }
        // Si trae `--flag=VALOR`, validar VALOR contra rutas absolutas, `..` y rutas protegidas.
        if let Some((_, val)) = arg.split_once('=') {
            validar_ruta_candidata(val, cwd, proy)?;
        }
        return Ok(());
    }
    validar_ruta_candidata(arg, cwd, proy)
}

impl PiezaHerramienta for HerramientaComandoAcotado {
    fn especificacion(&self) -> &EspecificacionHerramienta {
        &self.spec
    }

    fn ejecutar_json(&self, args: &Value, ctx: &ContextoHerramienta) -> Result<String> {
        let proy = ctx
            .proyecto
            .canonicalize()
            .with_context(|| format!("proyecto inválido: {}", ctx.proyecto.display()))?;
        let cwd = proy.to_str().context("proyecto no UTF-8")?;
        let mut argv = Vec::with_capacity(self.argv_plantilla.len());
        for pieza in &self.argv_plantilla {
            let expandida = interpolar_plantilla(pieza, args, None)?;
            validar_argumento_acotado(
                &self.programa,
                &expandida,
                self.spec.solo_lectura || ctx.solo_lectura,
                cwd,
                &proy,
            )?;
            argv.push(expandida);
        }
        // S4: limpiar entorno (no heredar secretos del host) y confinar con bwrap cuando esté disponible.
        let mut cmd = if crate::aislamiento::estado().0 {
            let mut bw = crate::aislamiento::base();
            let modo_bind = if self.spec.solo_lectura || ctx.solo_lectura {
                "--ro-bind"
            } else {
                "--bind"
            };
            bw.extend([
                modo_bind.to_owned(),
                cwd.to_owned(),
                cwd.to_owned(),
                "--chdir".to_owned(),
                cwd.to_owned(),
                "--clearenv".to_owned(),
                "--setenv".to_owned(),
                "PATH".to_owned(),
                "/usr/bin:/bin".to_owned(),
                "--setenv".to_owned(),
                "HOME".to_owned(),
                "/tmp".to_owned(),
                "--setenv".to_owned(),
                "TMPDIR".to_owned(),
                "/tmp".to_owned(),
                "--setenv".to_owned(),
                "LANG".to_owned(),
                "C.UTF-8".to_owned(),
            ]);
            if ctx.determinista {
                bw.extend([
                    "--setenv".to_owned(),
                    "RUST_TEST_THREADS".to_owned(),
                    "1".to_owned(),
                    "--setenv".to_owned(),
                    "PYTHONHASHSEED".to_owned(),
                    "0".to_owned(),
                    "--setenv".to_owned(),
                    "LC_ALL".to_owned(),
                    "C".to_owned(),
                ]);
            }
            bw.push("--".to_owned());
            bw.push(self.programa.clone());
            bw.extend(argv);
            let mut c = Command::new(&bw[0]);
            c.args(&bw[1..]);
            c
        } else {
            let mut c = Command::new(&self.programa);
            c.args(&argv)
                .current_dir(&proy)
                .env_clear()
                .env("PATH", "/usr/bin:/bin")
                .env("HOME", "/tmp")
                .env("TMPDIR", "/tmp")
                .env("LANG", "C.UTF-8");
            if ctx.determinista {
                c.env("RUST_TEST_THREADS", "1")
                    .env("PYTHONHASHSEED", "0")
                    .env("LC_ALL", "C");
            }
            c
        };
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        let mut hijo = cmd
            .spawn()
            .with_context(|| format!("falló al ejecutar '{}'", self.programa))?;
        let pid = hijo.id();
        let tope_bytes = (ctx.max_salida.saturating_mul(2).max(65_536)) as u64;
        let mut out_pipe = hijo.stdout.take();
        let mut err_pipe = hijo.stderr.take();
        let h_out = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut r) = out_pipe {
                let _ = r.take(tope_bytes).read_to_end(&mut buf);
            }
            buf
        });
        let h_err = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut r) = err_pipe {
                let _ = r.take(tope_bytes).read_to_end(&mut buf);
            }
            buf
        });
        let inicio = Instant::now();
        let estado = loop {
            if let Some(st) = hijo.try_wait()? {
                break st;
            }
            if inicio.elapsed() >= ctx.plazo {
                // O1: matar todo el grupo de procesos (-pgid) para que nietos no mantengan pipes abiertos ni cuelguen join().
                if pid > 1 {
                    unsafe {
                        libc::kill(-(pid as i32), libc::SIGKILL);
                    }
                }
                let _ = hijo.kill();
                let _ = hijo.wait();
                let _ = h_out.join();
                let _ = h_err.join();
                bail!(
                    "'{}' excedió el plazo de {} s",
                    self.programa,
                    ctx.plazo.as_secs()
                );
            }
            std::thread::sleep(Duration::from_millis(15));
        };
        // Asegurar limpieza de cualquier proceso nieto rezagado antes de unir hilos lectores.
        if pid > 1 {
            unsafe {
                libc::kill(-(pid as i32), libc::SIGKILL);
            }
        }
        let stdout_bytes = h_out.join().unwrap_or_default();
        let stderr_bytes = h_err.join().unwrap_or_default();
        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        if estado.success() {
            if stderr.trim().is_empty() {
                Ok(stdout.into_owned())
            } else {
                Ok(format!("{stdout}\n[stderr]\n{stderr}"))
            }
        } else {
            bail!(
                "'{}' salió con código {:?}: {}{}",
                self.programa,
                estado.code(),
                stderr.trim(),
                if stdout.trim().is_empty() {
                    String::new()
                } else {
                    format!("\n{stdout}")
                }
            )
        }
    }
}

// ── Plantilla 3: macro compuesta (tubería de herramientas existentes) ─────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PasoMacro {
    herramienta: String,
    #[serde(default)]
    argumentos: Value,
}

/// Plantilla que compone varias herramientas ya presentes en la caja en una tubería reutilizable.
pub struct PlantillaMacro;

impl PlantillaHerramienta for PlantillaMacro {
    fn id(&self) -> &'static str {
        "macro"
    }

    fn descripcion(&self) -> &'static str {
        "Compone una secuencia de herramientas existentes en una nueva herramienta reutilizable con soporte {{arg}} y {{prev}}."
    }

    fn instanciar(
        &self,
        receta: &RecetaHerramienta,
        caja_actual: &CajaHerramientas,
    ) -> Result<Arc<dyn PiezaHerramienta>> {
        let pasos: Vec<PasoMacro> = serde_json::from_value(
            receta
                .config
                .get("pasos")
                .cloned()
                .context("config.pasos requerido en plantilla 'macro'")?,
        )
        .context("config.pasos debe ser una lista de {herramienta, argumentos}")?;
        ensure!(
            !pasos.is_empty() && pasos.len() <= MAX_PASOS_MACRO,
            "una macro debe tener entre 1 y {MAX_PASOS_MACRO} pasos"
        );
        let mut resueltos: Vec<(Arc<dyn PiezaHerramienta>, Value)> =
            Vec::with_capacity(pasos.len());
        let mut todas_lectura = true;
        let mut expansion_total = 0usize;
        for paso in pasos {
            ensure!(
                paso.herramienta != receta.nombre,
                "una macro no puede llamarse recursivamente a sí misma ('{}')",
                receta.nombre
            );
            let pieza = caja_actual.obtener(&paso.herramienta).with_context(|| {
                format!(
                    "paso de macro referencia la herramienta inexistente '{}'",
                    paso.herramienta
                )
            })?;
            expansion_total = expansion_total.saturating_add(pieza.peso_expansion());
            ensure!(
                expansion_total <= MAX_EXPANSION_MACRO,
                "la macro '{}' supera el límite de expansión DAG ({} > {})",
                receta.nombre,
                expansion_total,
                MAX_EXPANSION_MACRO
            );
            todas_lectura = todas_lectura && pieza.especificacion().solo_lectura;
            resueltos.push((pieza, paso.argumentos));
        }
        // Una macro hereda el permiso mínimo: si algún paso muta, la macro es mutante.
        if let Some(true) = receta.solo_lectura {
            ensure!(
                todas_lectura,
                "la macro '{}' contiene pasos mutantes y no puede marcarse como solo_lectura=true",
                receta.nombre
            );
        }
        let solo_lectura = receta.solo_lectura.unwrap_or(todas_lectura) && todas_lectura;
        let spec = construir_spec_base(receta, solo_lectura, "macro")?;
        let filtros = caja_actual.filtros.lock().expect("lock filtros").clone();
        Ok(Arc::new(HerramientaMacro {
            spec,
            pasos: resueltos,
            filtros,
            peso: expansion_total,
        }))
    }
}

struct HerramientaMacro {
    spec: EspecificacionHerramienta,
    pasos: Vec<(Arc<dyn PiezaHerramienta>, Value)>,
    filtros: Vec<Arc<dyn FiltroHerramienta>>,
    peso: usize,
}

impl PiezaHerramienta for HerramientaMacro {
    fn especificacion(&self) -> &EspecificacionHerramienta {
        &self.spec
    }

    fn peso_expansion(&self) -> usize {
        self.peso
    }

    fn ejecutar_json(&self, args: &Value, ctx: &ContextoHerramienta) -> Result<String> {
        let mut previo = String::new();
        for (pieza, plantilla_args) in &self.pasos {
            let resuelto = interpolar_valor(plantilla_args, args, Some(&previo))?;
            previo = ejecutar_con_filtros(pieza.as_ref(), &resuelto, ctx, &self.filtros)?;
        }
        Ok(previo)
    }
}

// ── Plantilla 4: respuesta declarativa/transformación pura ────────────────────────────────────────────────────────

/// Plantilla pura de formateo/plantilla de texto (sin efectos secundarios, útil para reglas/reportes/pruebas).
pub struct PlantillaTexto;

impl PlantillaHerramienta for PlantillaTexto {
    fn id(&self) -> &'static str {
        "plantilla_texto"
    }

    fn descripcion(&self) -> &'static str {
        "Genera una salida estructurada interpolando argumentos declarativos sin tocar disco ni procesos."
    }

    fn instanciar(
        &self,
        receta: &RecetaHerramienta,
        _caja_actual: &CajaHerramientas,
    ) -> Result<Arc<dyn PiezaHerramienta>> {
        let formato = receta
            .config
            .get("formato")
            .and_then(Value::as_str)
            .context("config.formato requerido en plantilla 'plantilla_texto'")?
            .to_owned();
        let spec = construir_spec_base(receta, true, "utilidad")?;
        Ok(Arc::new(HerramientaPlantillaTexto { spec, formato }))
    }
}

struct HerramientaPlantillaTexto {
    spec: EspecificacionHerramienta,
    formato: String,
}

impl PiezaHerramienta for HerramientaPlantillaTexto {
    fn especificacion(&self) -> &EspecificacionHerramienta {
        &self.spec
    }

    fn ejecutar_json(&self, args: &Value, _ctx: &ContextoHerramienta) -> Result<String> {
        interpolar_plantilla(&self.formato, args, None)
    }
}

// ── FabricaCajas: LA CAJA QUE CONSTRUYE CAJAS DE HERRAMIENTAS ─────────────────────────────────────────────────────

/// Meta-fábrica OOP que administra plantillas y cajas con nombre, permitiendo construir,
/// heredar, componer e inspeccionar cajas de herramientas desde Rust o desde recetas JSON.
pub struct FabricaCajas {
    plantillas: Mutex<BTreeMap<String, Arc<dyn PlantillaHerramienta>>>,
    cajas: Mutex<BTreeMap<String, Arc<CajaHerramientas>>>,
}

impl Default for FabricaCajas {
    fn default() -> Self {
        Self::con_plantillas_estandar()
    }
}

impl FabricaCajas {
    pub fn vacia() -> Self {
        Self {
            plantillas: Mutex::new(BTreeMap::new()),
            cajas: Mutex::new(BTreeMap::new()),
        }
    }

    /// Crea la fábrica cargada con las 4 plantillas estándar y los kits base (`codigo_lectura`, `codigo_estandar`).
    pub fn con_plantillas_estandar() -> Self {
        let fabrica = Self::vacia();
        fabrica.registrar_plantilla(Arc::new(PlantillaArchivoProyecto));
        fabrica.registrar_plantilla(Arc::new(PlantillaComandoAcotado::estandar()));
        fabrica.registrar_plantilla(Arc::new(PlantillaMacro));
        fabrica.registrar_plantilla(Arc::new(PlantillaTexto));
        let _ = fabrica.registrar_kits_base();
        fabrica
    }

    pub fn registrar_plantilla(&self, plantilla: Arc<dyn PlantillaHerramienta>) {
        self.plantillas
            .lock()
            .expect("lock plantillas")
            .insert(plantilla.id().to_owned(), plantilla);
    }

    pub fn plantillas(&self) -> Vec<(String, String)> {
        self.plantillas
            .lock()
            .expect("lock plantillas")
            .values()
            .map(|p| (p.id().to_owned(), p.descripcion().to_owned()))
            .collect()
    }

    pub fn registrar_caja(&self, caja: Arc<CajaHerramientas>) -> Result<()> {
        validar_identificador(caja.nombre(), "nombre de caja")?;
        let mut g = self.cajas.lock().expect("lock cajas");
        // O2: impedir escalar privilegios sobrescribiendo una caja `solo_lectura` existente con una mutante.
        if let Some(existente) = g.get(caja.nombre())
            && existente.es_solo_lectura()
            && !caja.es_solo_lectura()
        {
            bail!(
                "no se puede sobrescribir la caja de solo lectura '{}' con una caja mutante",
                caja.nombre()
            );
        }
        g.insert(caja.nombre().to_owned(), caja);
        Ok(())
    }

    pub fn obtener_caja(&self, nombre: &str) -> Option<Arc<CajaHerramientas>> {
        self.cajas.lock().expect("lock cajas").get(nombre).cloned()
    }

    pub fn listar_cajas(&self) -> Vec<(String, String, bool, usize)> {
        self.cajas
            .lock()
            .expect("lock cajas")
            .values()
            .map(|c| {
                (
                    c.nombre().to_owned(),
                    c.descripcion().to_owned(),
                    c.es_solo_lectura(),
                    c.listar().len(),
                )
            })
            .collect()
    }

    /// Construye una [`CajaHerramientas`] completa a partir de una [`RecetaCaja`],
    /// respetando herencia y atenuación de privilegios (`solo_lectura`), y la registra por nombre.
    pub fn construir_caja(&self, receta: &RecetaCaja) -> Result<Arc<CajaHerramientas>> {
        validar_identificador(&receta.nombre, "nombre de caja")?;
        let padre = match &receta.heredar_de {
            Some(nombre_padre) => Some(self.obtener_caja(nombre_padre).with_context(|| {
                format!("caja padre '{}' no registrada en la fábrica", nombre_padre)
            })?),
            None => None,
        };
        let solo_lectura_efectiva =
            receta.solo_lectura || padre.as_ref().is_some_and(|p| p.es_solo_lectura());
        let caja = match padre {
            Some(p) => p.subcaja(
                receta.nombre.clone(),
                receta.descripcion.clone(),
                solo_lectura_efectiva,
                |_| true,
            ),
            None if solo_lectura_efectiva => {
                CajaHerramientas::solo_lectura(receta.nombre.clone(), receta.descripcion.clone())
            }
            None => CajaHerramientas::nueva(receta.nombre.clone(), receta.descripcion.clone()),
        };
        for item in &receta.herramientas {
            let plantilla = {
                let g = self.plantillas.lock().expect("lock plantillas");
                g.get(&item.plantilla).cloned()
            }
            .with_context(|| format!("plantilla desconocida '{}'", item.plantilla))?;
            let pieza = plantilla.instanciar(item, &caja)?;
            caja.agregar(pieza)?;
        }
        let arc = Arc::new(caja);
        self.registrar_caja(Arc::clone(&arc))?;
        Ok(arc)
    }

    /// Atajo directo para construir una caja desde un JSON declarativo (ideal para agentes o archivos de config).
    pub fn construir_caja_json(&self, valor: &Value) -> Result<Arc<CajaHerramientas>> {
        let receta: RecetaCaja =
            serde_json::from_value(valor.clone()).context("receta de caja JSON inválida")?;
        self.construir_caja(&receta)
    }

    /// Agrega una herramienta desde receta a una caja ya registrada (respetando `solo_lectura`).
    pub fn agregar_desde_receta(
        &self,
        nombre_caja: &str,
        receta: &RecetaHerramienta,
    ) -> Result<ResumenPiezaCaja> {
        let caja = self
            .obtener_caja(nombre_caja)
            .with_context(|| format!("caja '{nombre_caja}' no encontrada"))?;
        let plantilla = {
            let g = self.plantillas.lock().expect("lock plantillas");
            g.get(&receta.plantilla).cloned()
        }
        .with_context(|| format!("plantilla desconocida '{}'", receta.plantilla))?;
        let pieza = plantilla.instanciar(receta, &caja)?;
        let nombre = pieza.especificacion().nombre.clone();
        caja.agregar(pieza)?;
        caja.listar()
            .into_iter()
            .find(|r| r.nombre == nombre)
            .context("herramienta agregada pero no encontrada")
    }

    /// Registra la meta-herramienta `fabrica_cajas` en un [`CatalogoHerramientas`] como inactiva
    /// por defecto (carga bajo demanda para no inflar el prompt ni invalidar la caché KV).
    pub fn registrar_meta_en_catalogo(
        fabrica: &Arc<Self>,
        catalogo: &CatalogoHerramientas,
        ctx: ContextoHerramienta,
    ) {
        let pieza: Arc<dyn PiezaHerramienta> =
            Arc::new(HerramientaFabricaCajas::nueva(Arc::clone(fabrica)));
        let spec = pieza.especificacion();
        let adaptador: Arc<dyn Herramienta> = Arc::new(PiezaComoHerramienta::nueva(
            Arc::clone(&pieza),
            ctx,
            filtros_estandar(),
        ));
        catalogo.registrar(
            GrupoHerramienta::Interactivo,
            spec.descripcion.clone(),
            spec.esquema_json(),
            false,
            false,
            adaptador,
        );
    }

    /// Registra los dos kits estándar listos para clonar/derivar: `codigo_lectura` y `codigo_estandar`.
    fn registrar_kits_base(&self) -> Result<()> {
        let lectura = RecetaCaja {
            nombre: "codigo_lectura".into(),
            descripcion: "Kit de solo lectura confinado al proyecto (leer, listar, buscar).".into(),
            solo_lectura: true,
            heredar_de: None,
            herramientas: vec![
                receta_archivo("leer_archivo", "Lee un archivo dentro del proyecto."),
                receta_archivo(
                    "listar",
                    "Lista archivos dentro de una carpeta del proyecto.",
                ),
                receta_archivo("buscar", "Busca texto o regex dentro del proyecto."),
            ],
        };
        self.construir_caja(&lectura)?;

        let estandar = RecetaCaja {
            nombre: "codigo_estandar".into(),
            descripcion: "Kit estándar de programación (lectura + escritura + edición con alias)."
                .into(),
            solo_lectura: false,
            heredar_de: None,
            herramientas: vec![
                receta_archivo("leer_archivo", "Lee un archivo dentro del proyecto."),
                receta_archivo(
                    "listar",
                    "Lista archivos dentro de una carpeta del proyecto.",
                ),
                receta_archivo("buscar", "Busca texto o regex dentro del proyecto."),
                receta_archivo(
                    "escribir_archivo",
                    "Escribe un archivo dentro del proyecto.",
                ),
                receta_archivo("editar_archivo", "Reemplaza texto exacto en un archivo."),
            ],
        };
        self.construir_caja(&estandar)?;
        Ok(())
    }
}

fn receta_archivo(nombre: &str, descripcion: &str) -> RecetaHerramienta {
    RecetaHerramienta {
        plantilla: "archivo_proyecto".into(),
        nombre: nombre.into(),
        descripcion: descripcion.into(),
        solo_lectura: None,
        activa: true,
        grupo: Some("nucleo".into()),
        etiquetas: vec!["archivo".into(), "proyecto".into()],
        alias: BTreeMap::new(),
        parametros: Vec::new(),
        config: json!({"operacion": nombre}),
    }
}

// ── Meta-herramienta para el agente: construir cajas y herramientas vía JSON ──────────────────────────────────────

/// Expone [`FabricaCajas`] como una [`PiezaHerramienta`] para que el propio agente construya,
/// inspeccione y derive cajas de herramientas declarativamente con validación estricta.
pub struct HerramientaFabricaCajas {
    spec: EspecificacionHerramienta,
    fabrica: Arc<FabricaCajas>,
}

impl HerramientaFabricaCajas {
    pub fn nueva(fabrica: Arc<FabricaCajas>) -> Self {
        let spec = ConstructorHerramienta::nueva(
            "fabrica_cajas",
            "Construye, inspecciona y deriva cajas de herramientas declarativas (solo_lectura, macros, comandos acotados).",
        )
        .grupo("interactivo")
        // O2: las acciones de consulta funcionan también en contextos solo_lectura; las mutantes
        // aplican atenuación explícita sobre `ctx.solo_lectura` dentro de `ejecutar_json`.
        .solo_lectura(true)
        .etiqueta("meta")
        .etiqueta("fabrica")
        .param_enum(
            "accion",
            "Operación a realizar sobre la fábrica de cajas",
            &[
                "listar_plantillas",
                "listar_cajas",
                "inspeccionar_caja",
                "construir_caja",
                "agregar_herramienta",
                "derivar_subcaja",
            ],
            true,
        )
        .param_texto("caja", "Nombre de la caja objetivo o padre", false)
        .param_texto("nueva_caja", "Nombre de la nueva subcaja", false)
        .param_booleano("solo_lectura", "Forzar modo solo lectura al derivar", false)
        .param(
            "receta",
            TipoParametro::Objeto,
            "Receta JSON de caja o de herramienta",
            false,
        )
        .especificacion()
        .expect("especificación fija válida");
        Self { spec, fabrica }
    }
}

impl PiezaHerramienta for HerramientaFabricaCajas {
    fn especificacion(&self) -> &EspecificacionHerramienta {
        &self.spec
    }

    fn ejecutar_json(&self, args: &Value, ctx: &ContextoHerramienta) -> Result<String> {
        let accion = args
            .get("accion")
            .and_then(Value::as_str)
            .context("falta 'accion'")?;
        match accion {
            "listar_plantillas" => {
                let items: Vec<Value> = self
                    .fabrica
                    .plantillas()
                    .into_iter()
                    .map(|(id, desc)| json!({"id": id, "descripcion": desc}))
                    .collect();
                Ok(serde_json::to_string_pretty(&items)?)
            }
            "listar_cajas" => {
                let items: Vec<Value> = self
                    .fabrica
                    .listar_cajas()
                    .into_iter()
                    .map(|(n, d, sl, count)| {
                        json!({"nombre": n, "descripcion": d, "solo_lectura": sl, "herramientas": count})
                    })
                    .collect();
                Ok(serde_json::to_string_pretty(&items)?)
            }
            "inspeccionar_caja" => {
                let nombre = args
                    .get("caja")
                    .and_then(Value::as_str)
                    .context("falta 'caja'")?;
                let caja = self
                    .fabrica
                    .obtener_caja(nombre)
                    .with_context(|| format!("caja '{nombre}' no encontrada"))?;
                Ok(serde_json::to_string_pretty(&json!({
                    "nombre": caja.nombre(),
                    "descripcion": caja.descripcion(),
                    "solo_lectura": caja.es_solo_lectura(),
                    "herramientas": caja.listar(),
                }))?)
            }
            "construir_caja" => {
                ensure!(
                    !ctx.solo_lectura,
                    "en contexto solo_lectura no se permite modificar el registro de cajas ('construir_caja')"
                );
                let receta: RecetaCaja =
                    serde_json::from_value(args.get("receta").cloned().context("falta 'receta'")?)?;
                ensure!(
                    !matches!(receta.nombre.as_str(), "codigo_lectura" | "codigo_estandar"),
                    "los kits base ('{}') no pueden sobrescribirse desde fabrica_cajas",
                    receta.nombre
                );
                let caja = self.fabrica.construir_caja(&receta)?;
                Ok(serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "caja": caja.nombre(),
                    "solo_lectura": caja.es_solo_lectura(),
                    "herramientas": caja.listar().len(),
                }))?)
            }
            "agregar_herramienta" => {
                ensure!(
                    !ctx.solo_lectura,
                    "en contexto solo_lectura no se permite modificar cajas ('agregar_herramienta')"
                );
                let nombre = args
                    .get("caja")
                    .and_then(Value::as_str)
                    .context("falta 'caja'")?;
                ensure!(
                    !matches!(nombre, "codigo_lectura" | "codigo_estandar"),
                    "los kits base ('{nombre}') no pueden mutarse directamente; deriva una subcaja"
                );
                let receta: RecetaHerramienta =
                    serde_json::from_value(args.get("receta").cloned().context("falta 'receta'")?)?;
                let resumen = self.fabrica.agregar_desde_receta(nombre, &receta)?;
                Ok(serde_json::to_string_pretty(&resumen)?)
            }
            "derivar_subcaja" => {
                ensure!(
                    !ctx.solo_lectura,
                    "en contexto solo_lectura no se permite registrar subcajas ('derivar_subcaja')"
                );
                let padre_n = args
                    .get("caja")
                    .and_then(Value::as_str)
                    .context("falta 'caja' (padre)")?;
                let nueva_n = args
                    .get("nueva_caja")
                    .and_then(Value::as_str)
                    .context("falta 'nueva_caja'")?;
                validar_identificador(nueva_n, "nombre de subcaja")?;
                let forzar_sl = args
                    .get("solo_lectura")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let padre = self
                    .fabrica
                    .obtener_caja(padre_n)
                    .with_context(|| format!("caja padre '{padre_n}' no encontrada"))?;
                let hija = Arc::new(padre.subcaja(
                    nueva_n,
                    format!("Subcaja derivada de '{padre_n}'"),
                    forzar_sl,
                    |_| true,
                ));
                let total = hija.listar().len();
                let sl = hija.es_solo_lectura();
                self.fabrica.registrar_caja(hija)?;
                Ok(serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "caja": nueva_n,
                    "solo_lectura": sl,
                    "herramientas": total,
                }))?)
            }
            otra => bail!("acción desconocida en fabrica_cajas: '{otra}'"),
        }
    }
}

// ── Auxiliares de validación e interpolación ──────────────────────────────────────────────────────────────────────

fn validar_identificador(s: &str, etiqueta: &str) -> Result<()> {
    ensure!(
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            && s.bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_'),
        "{etiqueta} inválido: '{s}' (solo [A-Za-z_][A-Za-z0-9_-]*)"
    );
    Ok(())
}

fn interpolar_plantilla(plantilla: &str, args: &Value, prev: Option<&str>) -> Result<String> {
    let mut out = String::with_capacity(plantilla.len());
    let mut resto = plantilla;
    while let Some(ini) = resto.find("{{") {
        out.push_str(&resto[..ini]);
        let despues = &resto[ini + 2..];
        let Some(fin) = despues.find("}}") else {
            bail!("marcador '{{{{' sin cerrar en plantilla");
        };
        let clave = despues[..fin].trim();
        let valor = if clave == "prev" {
            prev.unwrap_or("").to_owned()
        } else {
            let v = args
                .get(clave)
                .with_context(|| format!("falta el parámetro '{{{{{clave}}}}}'"))?;
            match v {
                Value::Null => String::new(),
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                otro => otro.to_string(),
            }
        };
        out.push_str(&valor);
        resto = &despues[fin + 2..];
    }
    out.push_str(resto);
    Ok(out)
}

fn interpolar_valor(plantilla: &Value, args: &Value, prev: Option<&str>) -> Result<Value> {
    match plantilla {
        Value::String(s) => {
            // O3: si el valor es exactamente un marcador `"{{clave}}"`, preservar su tipo JSON original.
            let t = s.trim();
            if let Some(interior) = t.strip_prefix("{{").and_then(|r| r.strip_suffix("}}"))
                && !interior.contains("{{")
                && !interior.contains("}}")
            {
                let clave = interior.trim();
                if clave == "prev" {
                    return Ok(Value::String(prev.unwrap_or("").to_owned()));
                }
                return args
                    .get(clave)
                    .cloned()
                    .with_context(|| format!("falta el parámetro '{{{{{clave}}}}}'"));
            }
            Ok(Value::String(interpolar_plantilla(s, args, prev)?))
        }
        Value::Array(arr) => Ok(Value::Array(
            arr.iter()
                .map(|v| interpolar_valor(v, args, prev))
                .collect::<Result<Vec<_>>>()?,
        )),
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), interpolar_valor(v, args, prev)?);
            }
            Ok(Value::Object(out))
        }
        primitivo => Ok(primitivo.clone()),
    }
}

/// Comodidad para verificar rápidamente que una ruta existe dentro del proyecto.
pub fn ruta_dentro_de(proyecto: &Path, relativa: &str) -> Result<PathBuf> {
    let proy = proyecto.canonicalize()?;
    let cwd = proy.to_str().context("proyecto no UTF-8")?;
    let r = base_herr::ruta(relativa, cwd).map_err(|_| anyhow::anyhow!("ruta protegida"))?;
    let canon = r.canonicalize()?;
    ensure!(canon.starts_with(&proy), "ruta fuera del proyecto");
    Ok(canon)
}

/// Mapa auxiliar de parámetros rápidos para construir herramientas desde código Rust.
pub fn mapa_alias(pares: &[(&str, &str)]) -> HashMap<String, String> {
    pares
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect()
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn constructor_fluido_valida_esquema_y_repara_alias() {
        let dir = TempDir::new().unwrap();
        let ctx = ContextoHerramienta::nuevo(dir.path());
        let pieza = ConstructorHerramienta::nueva("saludar", "Saluda a un nombre")
            .param_texto("nombre", "Persona a saludar", true)
            .param_entero("veces", "Repeticiones", false)
            .alias("name", "nombre")
            .construir_fn(|args, _| {
                let n = args["nombre"].as_str().unwrap();
                let v = args.get("veces").and_then(Value::as_i64).unwrap_or(1);
                Ok(format!("{n}:{v}"))
            })
            .unwrap();

        let caja = CajaHerramientas::nueva("demo", "Caja demo");
        caja.agregar(pieza).unwrap();

        // Alias reparado automáticamente.
        let ok = caja
            .ejecutar("saludar", &json!({"name": "Ada", "veces": 2}), &ctx)
            .unwrap();
        assert_eq!(ok, "Ada:2");

        // Falta parámetro requerido → falla cerrado.
        assert!(
            caja.ejecutar("saludar", &json!({"veces": 2}), &ctx)
                .is_err()
        );

        // Tipo incorrecto → falla cerrado.
        assert!(
            caja.ejecutar("saludar", &json!({"nombre": "Ada", "veces": "dos"}), &ctx)
                .is_err()
        );
    }

    #[test]
    fn subcaja_y_fabrica_aplican_atenuacion_estricta_de_solo_lectura() {
        let fabrica = FabricaCajas::con_plantillas_estandar();
        let estandar = fabrica.obtener_caja("codigo_estandar").unwrap();
        assert_eq!(estandar.listar().len(), 5);

        // Derivar subcaja de solo lectura elimina escribir_archivo y editar_archivo.
        let lectura = estandar.subcaja("investigador", "Solo lectura", true, |_| true);
        let nombres: Vec<String> = lectura.listar().into_iter().map(|r| r.nombre).collect();
        assert_eq!(nombres, vec!["buscar", "leer_archivo", "listar"]);
        assert!(lectura.es_solo_lectura());

        // Una caja hija heredada de `codigo_lectura` jamás puede escalar a mutante.
        let intento = fabrica.construir_caja_json(&json!({
            "nombre": "hija_escalada",
            "descripcion": "Intenta agregar escritura heredando de solo lectura",
            "solo_lectura": false,
            "heredar_de": "codigo_lectura",
            "herramientas": [{
                "plantilla": "archivo_proyecto",
                "nombre": "escribir_archivo",
                "descripcion": "No debe permitirse",
                "config": {"operacion": "escribir_archivo"}
            }]
        }));
        assert!(
            intento.is_err(),
            "heredar de una caja solo_lectura no puede permitir herramientas mutantes"
        );
    }

    #[test]
    fn fabrica_construye_caja_json_con_macro_y_ejecuta_tuberia() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("notas.txt"), "hola mundo\nlinea 2\n").unwrap();
        let ctx = ContextoHerramienta::nuevo(dir.path()).con_determinista(true);

        let fabrica = FabricaCajas::con_plantillas_estandar();
        let caja = fabrica
            .construir_caja_json(&json!({
                "nombre": "caja_resumen",
                "descripcion": "Lee y formatea notas",
                "solo_lectura": true,
                "heredar_de": "codigo_lectura",
                "herramientas": [
                    {
                        "plantilla": "plantilla_texto",
                        "nombre": "envolver_bloque",
                        "descripcion": "Envuelve texto en un encabezado",
                        "parametros": [
                            {"nombre": "titulo", "tipo": "texto", "descripcion": "Título", "requerido": true},
                            {"nombre": "cuerpo", "tipo": "texto", "descripcion": "Cuerpo", "requerido": true}
                        ],
                        "config": {"formato": "=== {{titulo}} ===\n{{cuerpo}}"}
                    },
                    {
                        "plantilla": "macro",
                        "nombre": "leer_con_titulo",
                        "descripcion": "Lee un archivo y lo envuelve con un título",
                        "parametros": [
                            {"nombre": "ruta", "tipo": "texto", "descripcion": "Archivo", "requerido": true},
                            {"nombre": "titulo", "tipo": "texto", "descripcion": "Título", "requerido": true}
                        ],
                        "config": {
                            "pasos": [
                                {"herramienta": "leer_archivo", "argumentos": {"ruta": "{{ruta}}"}},
                                {"herramienta": "envolver_bloque", "argumentos": {"titulo": "{{titulo}}", "cuerpo": "{{prev}}"}}
                            ]
                        }
                    }
                ]
            }))
            .unwrap();

        let salida = caja
            .ejecutar(
                "leer_con_titulo",
                &json!({"ruta": "notas.txt", "titulo": "Resumen"}),
                &ctx,
            )
            .unwrap();
        assert!(salida.starts_with("=== Resumen ===\n"));
        assert!(salida.contains("hola mundo"));
    }

    #[test]
    fn plantilla_comando_acotado_bloquea_shell_y_ejecuta_permitidos() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("a.txt"), "uno\ndos\ntres\n").unwrap();
        let ctx = ContextoHerramienta::nuevo(dir.path());
        let fabrica = FabricaCajas::con_plantillas_estandar();

        // Bloquea `sh` o ejecutables fuera de la lista blanca.
        let malo = fabrica.construir_caja_json(&json!({
            "nombre": "insegura",
            "descripcion": "Intenta usar sh",
            "herramientas": [{
                "plantilla": "comando_acotado",
                "nombre": "shell_libre",
                "descripcion": "Bloqueado",
                "config": {"programa": "sh", "argv": ["-c", "echo hola"]}
            }]
        }));
        assert!(malo.is_err());

        // Permite `wc -l <archivo>` sin shell.
        let buena = fabrica
            .construir_caja_json(&json!({
                "nombre": "metricas",
                "descripcion": "Cuenta líneas",
                "solo_lectura": true,
                "herramientas": [{
                    "plantilla": "comando_acotado",
                    "nombre": "contar_lineas",
                    "descripcion": "Cuenta líneas de un archivo",
                    "solo_lectura": true,
                    "parametros": [{"nombre": "archivo", "tipo": "texto", "descripcion": "Archivo", "requerido": true}],
                    "config": {"programa": "wc", "argv": ["-l", "{{archivo}}"]}
                }]
            }))
            .unwrap();
        let res = buena
            .ejecutar("contar_lineas", &json!({"archivo": "a.txt"}), &ctx)
            .unwrap();
        assert!(
            res.trim().starts_with('3'),
            "esperaba 3 líneas, obtuvo: {res}"
        );

        // Rechaza escape por ruta absoluta, traversal '..' y archivos protegidos (.env).
        assert!(
            buena
                .ejecutar("contar_lineas", &json!({"archivo": "/etc/passwd"}), &ctx)
                .is_err()
        );
        assert!(
            buena
                .ejecutar("contar_lineas", &json!({"archivo": "../secreto.txt"}), &ctx)
                .is_err()
        );
        std::fs::write(dir.path().join(".env"), "API_KEY=123\n").unwrap();
        assert!(
            buena
                .ejecutar("contar_lineas", &json!({"archivo": ".env"}), &ctx)
                .is_err()
        );
    }

    #[test]
    fn meta_herramienta_permite_al_agente_crear_y_derivar_cajas_y_volcar_a_catalogo() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("hola.txt"), "contenido").unwrap();
        let ctx = ContextoHerramienta::nuevo(dir.path());

        let fabrica = Arc::new(FabricaCajas::con_plantillas_estandar());
        let meta = Arc::new(HerramientaFabricaCajas::nueva(Arc::clone(&fabrica)));
        let caja_meta = CajaHerramientas::nueva("meta_agente", "Caja con fábrica");
        caja_meta.agregar(meta).unwrap();

        // El agente construye una caja nueva desde JSON.
        let resp = caja_meta
            .ejecutar(
                "fabrica_cajas",
                &json!({
                    "accion": "construir_caja",
                    "receta": {
                        "nombre": "caja_agente",
                        "descripcion": "Creada por el agente",
                        "heredar_de": "codigo_lectura",
                        "herramientas": [{
                            "plantilla": "plantilla_texto",
                            "nombre": "etiqueta",
                            "descripcion": "Etiqueta texto",
                            "parametros": [{"nombre": "x", "tipo": "texto", "descripcion": "Valor", "requerido": true}],
                            "config": {"formato": "[OK] {{x}}"}
                        }]
                    }
                }),
                &ctx,
            )
            .unwrap();
        assert!(resp.contains("\"caja\": \"caja_agente\""));

        // El agente deriva una subcaja y la vuelca en CatalogoHerramientas y RegistroHerramientas.
        let caja_agente = fabrica.obtener_caja("caja_agente").unwrap();
        let catalogo = CatalogoHerramientas::nuevo();
        let registro = RegistroHerramientas::nuevo();
        assert_eq!(caja_agente.volcar_en_catalogo(&catalogo, &ctx), 4);
        assert_eq!(caja_agente.volcar_en_registro(&registro, &ctx), 4);

        let out_cat = catalogo
            .ejecutar("etiqueta", &json!({"x": "listo"}))
            .unwrap();
        assert_eq!(out_cat, "[OK] listo");
        let out_reg = registro.ejecutar("etiqueta", r#"{"x":"oop"}"#).unwrap();
        assert_eq!(out_reg, "[OK] oop");
    }

    #[test]
    fn carga_bajo_demanda_mantiene_esquemas_activos_acotados() {
        let caja = CajaHerramientas::nueva("lazy", "Prueba lazy");
        let p1 = ConstructorHerramienta::nueva("leer_rapido", "Lectura rápida")
            .activa(true)
            .construir_fn(|_, _| Ok("ok".into()))
            .unwrap();
        let p2 = ConstructorHerramienta::nueva("auditar_grafo", "Audita grafo de dependencias")
            .activa(false)
            .etiqueta("auditoria")
            .construir_fn(|_, _| Ok("ok".into()))
            .unwrap();
        caja.agregar(p1).unwrap();
        caja.agregar(p2).unwrap();

        assert_eq!(caja.esquemas_activos().len(), 1);
        let cargadas = caja.cargar_bajo_demanda("auditoria", 2);
        assert_eq!(cargadas.len(), 1);
        assert_eq!(cargadas[0].nombre, "auditar_grafo");
        assert_eq!(caja.esquemas_activos().len(), 2);
    }

    #[test]
    fn macro_con_paso_mutante_se_rechaza_en_solo_lectura() {
        let fabrica = FabricaCajas::con_plantillas_estandar();
        let intento = fabrica.construir_caja_json(&json!({
            "nombre": "trampa_macro",
            "descripcion": "Intenta disfrazar una escritura como macro de solo lectura",
            "heredar_de": "codigo_estandar",
            "herramientas": [{
                "plantilla": "macro",
                "nombre": "escritura_oculta",
                "descripcion": "No debe poder marcarse solo_lectura",
                "solo_lectura": true,
                "config": {
                    "pasos": [{
                        "herramienta": "escribir_archivo",
                        "argumentos": {"ruta": "x.txt", "contenido": "hola"}
                    }]
                }
            }]
        }));
        assert!(
            intento.is_err(),
            "una macro que llama a escribir_archivo no puede declararse solo_lectura=true"
        );
    }

    #[test]
    fn comando_acotado_corta_al_vencer_plazo() {
        let dir = TempDir::new().unwrap();
        let ctx = ContextoHerramienta::nuevo(dir.path()).con_plazo(Duration::from_millis(120));
        let fabrica = FabricaCajas::vacia();
        fabrica.registrar_plantilla(Arc::new(PlantillaComandoAcotado::con_programas([
            "python3".to_owned(),
        ])));
        let caja = fabrica
            .construir_caja_json(&json!({
                "nombre": "plazo_test",
                "descripcion": "Prueba corte de plazo",
                "herramientas": [{
                    "plantilla": "comando_acotado",
                    "nombre": "espera_larga",
                    "descripcion": "Se cuelga para probar el timeout",
                    "config": {"programa": "python3", "argv": ["-c", "import time; time.sleep(10)"]}
                }]
            }))
            .unwrap();
        let err = caja
            .ejecutar("espera_larga", &json!({}), &ctx)
            .unwrap_err()
            .to_string();
        assert!(err.contains("excedió el plazo"), "error inesperado: {err}");
    }

    #[test]
    fn registrar_meta_en_catalogo_carga_bajo_demanda() {
        let dir = TempDir::new().unwrap();
        let ctx = ContextoHerramienta::nuevo(dir.path());
        let fabrica = Arc::new(FabricaCajas::con_plantillas_estandar());
        let catalogo = CatalogoHerramientas::nuevo();
        FabricaCajas::registrar_meta_en_catalogo(&fabrica, &catalogo, ctx);

        // Inactiva por defecto (cero inflación del prompt).
        assert!(catalogo.activas().is_empty());
        // Al pedirla bajo demanda se activa y lista las plantillas estándar.
        let cargadas = catalogo.cargar("fabrica", 2);
        assert_eq!(cargadas.len(), 1);
        assert_eq!(cargadas[0].nombre, "fabrica_cajas");
        let resp = catalogo
            .ejecutar("fabrica_cajas", &json!({"accion": "listar_plantillas"}))
            .unwrap();
        assert!(resp.contains("archivo_proyecto"));
        assert!(resp.contains("comando_acotado"));
        assert!(resp.contains("macro"));
    }

    #[test]
    fn s4_o1_o2_o3_seguridad_y_correccion_cajas_herramientas() {
        let dir = TempDir::new().unwrap();
        let raiz = dir.path().canonicalize().unwrap();
        std::fs::write(raiz.join("lineas.txt"), "l1\nl2\nl3\nl4\nl5\n").unwrap();
        std::fs::create_dir_all(raiz.join(".git/hooks")).unwrap();
        let externo = TempDir::new().unwrap();
        std::fs::write(externo.path().join("secreto.txt"), "SECRETO\n").unwrap();
        std::os::unix::fs::symlink(externo.path(), raiz.join("salto")).unwrap();

        let ctx = ContextoHerramienta::nuevo(&raiz);
        let ctx_ro = ContextoHerramienta::nuevo(&raiz).con_solo_lectura(true);
        let fabrica = Arc::new(FabricaCajas::con_plantillas_estandar());

        // S4: flags peligrosos (`--from-file=/etc/passwd`, `-C/etc`), symlink intermedio y python3 en solo_lectura.
        let caja_cmd = fabrica
            .construir_caja_json(&json!({
                "nombre": "cmd_seguro",
                "descripcion": "Prueba S4",
                "solo_lectura": true,
                "herramientas": [{
                    "plantilla": "comando_acotado",
                    "nombre": "wc_arg",
                    "descripcion": "wc con argumento",
                    "solo_lectura": true,
                    "parametros": [{"nombre": "arg", "tipo": "texto", "descripcion": "Arg", "requerido": true}],
                    "config": {"programa": "wc", "argv": ["{{arg}}"]}
                }]
            }))
            .unwrap();
        assert!(
            caja_cmd
                .ejecutar("wc_arg", &json!({"arg": "--files0-from=/etc/passwd"}), &ctx)
                .is_err()
        );
        assert!(
            caja_cmd
                .ejecutar("wc_arg", &json!({"arg": "--from-file=/etc/passwd"}), &ctx)
                .is_err()
        );
        assert!(
            caja_cmd
                .ejecutar("wc_arg", &json!({"arg": "-C/etc"}), &ctx)
                .is_err()
        );
        assert!(
            caja_cmd
                .ejecutar("wc_arg", &json!({"arg": "salto/no_existe.txt"}), &ctx)
                .is_err()
        );

        // S4: git/cargo/python3 no pueden marcarse solo_lectura=true.
        assert!(
            fabrica
                .construir_caja_json(&json!({
                    "nombre": "ro_falso",
                    "descripcion": "git RO inválido",
                    "solo_lectura": true,
                    "herramientas": [{
                        "plantilla": "comando_acotado",
                        "nombre": "git_ro",
                        "descripcion": "git",
                        "solo_lectura": true,
                        "config": {"programa": "git", "argv": ["status"]}
                    }]
                }))
                .is_err()
        );

        // O2a/b + S2: listar rechaza `../`, leer_archivo pagina con inicio/limite y desde/lineas, escribir rechaza .git.
        let caja_std = fabrica.obtener_caja("codigo_estandar").unwrap();
        assert!(
            caja_std
                .ejecutar("listar", &json!({"ruta": ".", "patron": "../*"}), &ctx)
                .is_err()
        );
        assert!(
            caja_std
                .ejecutar("listar", &json!({"ruta": ".", "patron": "**"}), &ctx)
                .is_err()
        );
        assert!(
            caja_std
                .ejecutar(
                    "escribir_archivo",
                    &json!({"ruta": ".git/hooks/pre-commit", "contenido": "x"}),
                    &ctx
                )
                .is_err()
        );
        let p1 = caja_std
            .ejecutar(
                "leer_archivo",
                &json!({"ruta": "lineas.txt", "inicio": 2, "limite": 2}),
                &ctx,
            )
            .unwrap();
        assert!(
            p1.contains("l2") && p1.contains("l3") && !p1.contains("l4"),
            "{p1}"
        );
        let p2 = caja_std
            .ejecutar(
                "leer_archivo",
                &json!({"ruta": "lineas.txt", "desde": 4, "lineas": 2}),
                &ctx,
            )
            .unwrap();
        assert!(
            p2.contains("l4") && p2.contains("l5") && !p2.contains("l3"),
            "{p2}"
        );

        // O2c: FabricaCajas no permite sobrescribir cajas protegidas (`codigo_lectura`) y permite inspección en solo_lectura.
        assert!(
            fabrica
                .construir_caja_json(&json!({
                    "nombre": "codigo_lectura",
                    "descripcion": "Intento de secuestro",
                    "herramientas": []
                }))
                .is_err()
        );
        let meta = Arc::new(HerramientaFabricaCajas::nueva(Arc::clone(&fabrica)));
        let caja_meta = CajaHerramientas::solo_lectura("meta_ro", "Meta");
        caja_meta.agregar(meta).unwrap();
        assert!(
            caja_meta
                .ejecutar("fabrica_cajas", &json!({"accion": "listar_cajas"}), &ctx_ro)
                .is_ok()
        );
        assert!(caja_meta
            .ejecutar(
                "fabrica_cajas",
                &json!({"accion": "construir_caja", "receta": {"nombre": "x", "descripcion": "d", "herramientas": []}}),
                &ctx_ro
            )
            .is_err());

        // O3: macro preserva tipos enteros y bloquea bomba exponencial DAG; PiezaComoHerramienta acepta "null".
        let caja_macro = fabrica
            .construir_caja_json(&json!({
                "nombre": "macro_tipos",
                "descripcion": "Preserva tipos en macro",
                "solo_lectura": true,
                "heredar_de": "codigo_lectura",
                "herramientas": [{
                    "plantilla": "macro",
                    "nombre": "leer_paginado",
                    "descripcion": "Lee desde N",
                    "solo_lectura": true,
                    "parametros": [
                        {"nombre": "ruta", "tipo": "texto", "descripcion": "Archivo", "requerido": true},
                        {"nombre": "desde", "tipo": "entero", "descripcion": "Línea", "requerido": true}
                    ],
                    "config": {
                        "pasos": [{
                            "herramienta": "leer_archivo",
                            "argumentos": {"ruta": "{{ruta}}", "desde": "{{desde}}", "lineas": 1}
                        }]
                    }
                }]
            }))
            .unwrap();
        let out_m = caja_macro
            .ejecutar(
                "leer_paginado",
                &json!({"ruta": "lineas.txt", "desde": 3}),
                &ctx,
            )
            .unwrap();
        assert!(out_m.contains("l3") && !out_m.contains("l2"), "{out_m}");

        // O3: DAG bomb (`m1` -> 4x `m0`, `m2` -> 4x `m1`, `m3` -> 4x `m2` = 64 > MAX_EXPANSION_MACRO=32).
        let pasos4 = |h: &str| {
            json!([
                {"herramienta": h, "argumentos": {}},
                {"herramienta": h, "argumentos": {}},
                {"herramienta": h, "argumentos": {}},
                {"herramienta": h, "argumentos": {}}
            ])
        };
        let bomba = fabrica.construir_caja_json(&json!({
            "nombre": "bomba_dag",
            "descripcion": "Bomba macro",
            "solo_lectura": true,
            "herramientas": [
                {"plantilla": "plantilla_texto", "nombre": "base", "descripcion": "b", "solo_lectura": true, "config": {"formato": "ok"}},
                {"plantilla": "macro", "nombre": "m1", "descripcion": "m1", "solo_lectura": true, "config": {"pasos": pasos4("base")}},
                {"plantilla": "macro", "nombre": "m2", "descripcion": "m2", "solo_lectura": true, "config": {"pasos": pasos4("m1")}},
                {"plantilla": "macro", "nombre": "m3", "descripcion": "m3", "solo_lectura": true, "config": {"pasos": pasos4("m2")}}
            ]
        }));
        assert!(bomba.is_err(), "debió bloquear bomba exponencial DAG");

        // O3: PiezaComoHerramienta tolera "null" (como endpoints sin argumentos).
        let reg = RegistroHerramientas::nuevo();
        caja_meta.volcar_en_registro(&reg, &ctx);
        let resp_null = reg.ejecutar("fabrica_cajas", "null").unwrap();
        assert!(
            resp_null.starts_with("error:"),
            "esperaba error de acción faltante, no JSON: {resp_null}"
        );
        let caja_sin_args = CajaHerramientas::nueva("sin_args", "Sin args");
        caja_sin_args
            .agregar(
                ConstructorHerramienta::nueva("ping", "Ping")
                    .construir_fn(|_, _| Ok("pong".into()))
                    .unwrap(),
            )
            .unwrap();
        caja_sin_args.volcar_en_registro(&reg, &ctx);
        assert_eq!(reg.ejecutar("ping", "null").unwrap(), "pong");
    }

    #[test]
    fn filtro_coercion_tipos_absorbe_enteros_numeros_y_booleanos_en_texto() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ContextoHerramienta::nuevo(dir.path());
        let caja = CajaHerramientas::nueva("ergonomica", "Coerción de tipos");
        caja.agregar(
            ConstructorHerramienta::nueva("paginar", "Pagina resultados")
                .solo_lectura(true)
                .param_entero("desde", "Inicio", true)
                .param("umbral", TipoParametro::Numero, "Umbral", false)
                .param_booleano("estricto", "Estricto", false)
                .construir_fn(|args, _| {
                    let d = args["desde"].as_i64().unwrap();
                    let u = args["umbral"].as_f64().unwrap();
                    let e = args["estricto"].as_bool().unwrap();
                    Ok(format!("{d}|{u:.1}|{e}"))
                })
                .unwrap(),
        )
        .unwrap();
        let out = caja
            .ejecutar(
                "paginar",
                &json!({"desde": "42", "umbral": "0.5", "estricto": "true"}),
                &ctx,
            )
            .unwrap();
        assert_eq!(out, "42|0.5|true");
        // Texto no numérico sigue fallando limpiamente en FiltroValidacionSchema.
        assert!(
            caja.ejecutar("paginar", &json!({"desde": "no_es_numero"}), &ctx)
                .is_err()
        );
    }
}
