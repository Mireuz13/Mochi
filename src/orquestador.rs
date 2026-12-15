//! Orquestación OOP (Fase A) de `harness-vivo`:
//!
//! 1. [`TriajePeticion`]: clasifica la petición entrante mediante [`SelectorSistema1`] en `<= 50 ms`
//!    (`R0–R1` → [`RutaEjecucion::Directa`]; `R2–R3` o prefijo `/plan` → [`RutaEjecucion::PlanIterativo`]).
//! 2. [`ControladorLatenteRol`]: cambia roles ligeros del Modelo Principal (`planificador`,
//!    `investigador`, `redactor`, `auditor`) vía [`ControladorLatente`] siempre en
//!    [`FaseLatente::Generacion`] (`huella_prefijo() == None`, 100 % caché KV preservada,
//!    degradación automática a *no-op* si `capacidades.soporta_latente == false`).
//! 3. [`PlanificadorEnsayo`]: bucle iterativo acotado a [`MAX_RONDAS_PLAN`] (= 3) rondas que cierra
//!    preguntas abiertas consultando fuentes de solo lectura, actualiza [`ListaTareas`] y congela el
//!    contrato `SPEC_PLAN.md` (protegido como especificación en `fijar_spec`).
//! 4. [`RegistroEspecialistas`] y [`DespachadorDepartamentos`]: despachan únicamente subtareas
//!    profundas hacia subagentes aislados en [`Almacen`] respetando el tope de
//!    [`MAX_ESPECIALISTAS_PARALELOS`] (= 3) hijos activos simultáneos, auditan entregables con a lo
//!    sumo 1 reintento acotado (registrando rechazos al final sin mutar el prefijo) y validan el
//!    ensamblaje final contra [`CadenaCierre`].

use crate::{
    contexto::Politica,
    guardias::{CadenaCierre, ContextoCierre},
    interactivo::{CatalogoHerramientas, EstadoTareaSesion, ListaTareas, TareaSesion},
    motor::FabricaMotores,
    oop::{
        CapacidadesMotor, ControladorLatente, DirectivaLatente, EstadoTurno, FaseLatente,
        NivelRazon, PerfilLatente, RasgosPaso, SelectorAdaptativo, SelectorSistema1,
        selector::orden_nivel,
    },
    persistencia::Almacen,
    tipos::{MotorConfig, OpcionesPerfil, Tarea, ahora, cortar, nombre},
    trabajador::Trabajador,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

/// Límite estricto de rondas iterativas de [`PlanificadorEnsayo`].
pub const MAX_RONDAS_PLAN: u8 = 3;
/// Nombre canónico del contrato interno congelado (reconocido como especificación por `fijar_spec`).
pub const ARCHIVO_SPEC_PLAN: &str = "SPEC_PLAN.md";
/// Límite estricto de especialistas profundos activos simultáneamente en `Almacen`.
pub const MAX_ESPECIALISTAS_PARALELOS: usize = 3;
/// Reintentos acotados permitidos por especialista antes de escalar al usuario.
pub const MAX_REINTENTOS_ESPECIALISTA: u8 = 1;
/// Plazo máximo (ms) del triaje rápido Sistema 1.
pub const PLAZO_TRIAJE_MS: u64 = 50;
/// Máximo de consultas simultáneas en vuelo en [`TriajePeticion`] (L1).
const MAX_TRIAJE_EN_VUELO: usize = 2;
/// Confianza mínima finita exigida al selector de triaje antes de degradar a [`SelectorAdaptativo`] (L1).
const UMBRAL_CONFIANZA_TRIAJE: f32 = 0.20;

// ---------------------------------------------------------------------------
// 1. Triaje rápido Sistema 1 (`TriajePeticion`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RutaEjecucion {
    Directa,
    PlanIterativo,
}

impl RutaEjecucion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Directa => "directa",
            Self::PlanIterativo => "plan",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResultadoTriaje {
    pub nivel: String,
    pub ruta: RutaEjecucion,
    pub explicito_plan: bool,
    pub consulta_limpia: String,
    pub confianza: f32,
    pub tiempo_ms: u128,
}

impl ResultadoTriaje {
    pub fn es_plan(&self) -> bool {
        self.ruta == RutaEjecucion::PlanIterativo
    }
}

/// Contrato polimórfico `Send + Sync` para clasificar una petición entrante.
pub trait ClasificadorTriaje: Send + Sync {
    fn clasificar(&self, peticion: &str, proyecto: Option<&str>) -> ResultadoTriaje;
}

struct CupoTriaje(Arc<AtomicUsize>);

impl Drop for CupoTriaje {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Triaje rápido de Sistema 1 basado en [`SelectorSistema1`] (`<= 50 ms`).
#[derive(Clone)]
pub struct TriajePeticion {
    selector: Arc<dyn SelectorSistema1>,
    plazo_ms: u64,
    en_vuelo: Arc<AtomicUsize>,
}

impl TriajePeticion {
    pub fn nuevo(selector: Arc<dyn SelectorSistema1>, plazo_ms: u64) -> Self {
        Self {
            selector,
            plazo_ms: plazo_ms.clamp(5, PLAZO_TRIAJE_MS),
            en_vuelo: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn adaptativo() -> Self {
        Self::nuevo(Arc::new(SelectorAdaptativo::default()), PLAZO_TRIAJE_MS)
    }

    fn intentar_reservar_cupo(&self) -> Option<CupoTriaje> {
        let mut actual = self.en_vuelo.load(Ordering::Acquire);
        loop {
            if actual >= MAX_TRIAJE_EN_VUELO {
                return None;
            }
            match self.en_vuelo.compare_exchange_weak(
                actual,
                actual + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(CupoTriaje(Arc::clone(&self.en_vuelo))),
                Err(nuevo) => actual = nuevo,
            }
        }
    }

    fn consultar_acotado(
        &self,
        estado: EstadoTurno,
        limite: Duration,
    ) -> Option<crate::oop::ResultadoSelector> {
        if limite.is_zero() {
            return None;
        }
        let cupo = self.intentar_reservar_cupo()?;
        let selector = Arc::clone(&self.selector);
        let plazo_ms = self.plazo_ms;
        let (tx, rx) = mpsc::sync_channel(1);
        let spawn = std::thread::Builder::new()
            .name("triaje-s1".into())
            .spawn(move || {
                let _cupo = cupo;
                let res = selector.decidir(&estado, &[], plazo_ms);
                let _ = tx.try_send(res);
            });
        if spawn.is_err() {
            return None;
        }
        rx.recv_timeout(limite).ok()
    }

    /// Detecta si el mensaje activa explícitamente `/plan` y devuelve el objetivo limpio.
    pub fn extraer_comando_plan(peticion: &str) -> (bool, String) {
        let trimmed = peticion.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower == "/plan" {
            return (true, String::new());
        }
        if lower.starts_with("/plan") {
            let resto = &trimmed[5..];
            if resto.starts_with(char::is_whitespace) {
                return (true, resto.trim().to_owned());
            }
        }
        (false, trimmed.to_owned())
    }
}

impl ClasificadorTriaje for TriajePeticion {
    fn clasificar(&self, peticion: &str, proyecto: Option<&str>) -> ResultadoTriaje {
        let inicio = Instant::now();
        let limite = Duration::from_millis(self.plazo_ms);
        let (explicito_plan, consulta_limpia) = Self::extraer_comando_plan(peticion);
        let estado = EstadoTurno::nuevo(consulta_limpia.clone(), proyecto.map(str::to_owned), 1);
        // L1: ejecutar el selector con plazo duro (`recv_timeout`) y validar confianza finita;
        // si vence el plazo, satura o devuelve confianza inválida/baja, degrada a `SelectorAdaptativo`.
        let restante = limite.saturating_sub(inicio.elapsed());
        let res = match self.consultar_acotado(estado.clone(), restante) {
            Some(prop)
                if inicio.elapsed() <= limite
                    && prop.confianza.is_finite()
                    && (0.0..=1.0).contains(&prop.confianza)
                    && prop.confianza >= UMBRAL_CONFIANZA_TRIAJE =>
            {
                prop
            }
            _ => SelectorAdaptativo::default().decidir(&estado, &[], self.plazo_ms),
        };
        let nivel_efectivo = if explicito_plan && orden_nivel(res.nivel_razonamiento) < 2 {
            NivelRazon::R2Analitico
        } else {
            res.nivel_razonamiento
        };
        let ruta = if explicito_plan || orden_nivel(nivel_efectivo) >= 2 {
            RutaEjecucion::PlanIterativo
        } else {
            RutaEjecucion::Directa
        };
        ResultadoTriaje {
            nivel: nivel_efectivo.codigo().to_owned(),
            ruta,
            explicito_plan,
            consulta_limpia,
            confianza: res.confianza,
            tiempo_ms: inicio.elapsed().as_millis(),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Modos `.slh` en caliente dentro del Modelo Principal (caché KV intacta)
// ---------------------------------------------------------------------------

/// Roles ligeros que viven dentro del Modelo Principal cambiando únicamente directivas `.slh`
/// en fase [`FaseLatente::Generacion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RolModeloPrincipal {
    Planificador,
    Investigador,
    Redactor,
    Auditor,
}

impl RolModeloPrincipal {
    pub fn nombre_adaptador(self) -> &'static str {
        match self {
            Self::Planificador => "planificador",
            Self::Investigador => "investigador",
            Self::Redactor => "redactor",
            Self::Auditor => "auditor",
        }
    }
}

/// Controlador latente `Send + Sync` que rota roles `.slh` siempre en `FaseLatente::Generacion`
/// (`huella_prefijo() == None`) y degrada a *no-op* cuando el motor no soporta latente.
#[derive(Clone)]
pub struct ControladorLatenteRol {
    rol: Arc<RwLock<RolModeloPrincipal>>,
    alpha: f32,
    max_alpha: f32,
}

impl ControladorLatenteRol {
    pub fn nuevo(rol_inicial: RolModeloPrincipal, alpha: f32) -> Self {
        Self {
            rol: Arc::new(RwLock::new(rol_inicial)),
            alpha,
            max_alpha: 1.5,
        }
    }

    pub fn rol_actual(&self) -> RolModeloPrincipal {
        *self.rol.read().expect("lock rol latente")
    }

    pub fn cambiar_rol(&self, nuevo: RolModeloPrincipal) {
        *self.rol.write().expect("lock rol latente") = nuevo;
    }

    /// Emite el perfil latente para un rol explícito (garantiza `huella_prefijo() == None`).
    pub fn perfil_para(
        &self,
        rol: RolModeloPrincipal,
        capacidades: &CapacidadesMotor,
    ) -> PerfilLatente {
        self.cambiar_rol(rol);
        self.planificar(&RasgosPaso::default(), capacidades)
    }
}

impl ControladorLatente for ControladorLatenteRol {
    fn nombre(&self) -> &'static str {
        "rol_principal"
    }

    fn planificar(&self, _rasgos: &RasgosPaso, capacidades: &CapacidadesMotor) -> PerfilLatente {
        if !capacidades.soporta_latente {
            return PerfilLatente::vacio();
        }
        let rol = self.rol_actual();
        PerfilLatente {
            directivas: vec![DirectivaLatente {
                nombre: rol.nombre_adaptador().to_owned(),
                alpha: self.alpha,
                fase: FaseLatente::Generacion,
            }],
        }
        .limitar_fuerza(self.max_alpha)
    }
}

// ---------------------------------------------------------------------------
// 3. Observador OOP de eventos de orquestación (conecta con bus AG-UI)
// ---------------------------------------------------------------------------

/// Contrato `Send + Sync` para observar el ciclo de vida del orquestador sin acoplarlo a HTTP/SSE.
pub trait ObservadorOrquestacion: Send + Sync {
    fn al_triaje(&self, _resultado: &ResultadoTriaje) {}
    fn al_iterar_plan(&self, _iteracion: &IteracionPlan) {}
    fn al_congelar_plan(&self, _plan: &PlanCongelado) {}
    fn al_despachar_departamento(&self, _despacho: &EstadoDespacho) {}
    fn al_verificar_ensamblaje(&self, _verificacion: &ResultadoVerificacionEnsamblaje) {}
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ObservadorNulo;

impl ObservadorOrquestacion for ObservadorNulo {}

// ---------------------------------------------------------------------------
// 4. Registro de Especialistas Profundos (`RegistroEspecialistas`)
// ---------------------------------------------------------------------------

/// Configuración de motor/adaptador de un especialista profundo (sin rutas personales hardcodeadas).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tipo", rename_all = "snake_case")]
pub enum MotorEspecialista {
    /// Hereda el motor del perfil padre.
    Heredado,
    /// Adaptador LoRA GGUF local servido vía PolyStrata/llama.cpp en loopback.
    LoraLocal {
        url: String,
        modelo: String,
        adaptador: String,
    },
    /// Motor explícito validado por [`MotorConfig`].
    Motor { config: MotorConfig },
}

impl MotorEspecialista {
    pub fn validar(&self) -> Result<()> {
        match self {
            Self::Heredado => Ok(()),
            Self::LoraLocal {
                url,
                modelo,
                adaptador,
            } => {
                ensure!(
                    !adaptador.trim().is_empty(),
                    "el adaptador LoRA no puede estar vacío"
                );
                ensure!(
                    !adaptador.contains(".."),
                    "el identificador de adaptador LoRA no puede contener '..'"
                );
                MotorConfig::Polystrata {
                    url: url.clone(),
                    modelo: modelo.clone(),
                }
                .validar()
            }
            Self::Motor { config } => config.validar(),
        }
    }

    pub fn a_motor_config(&self) -> Option<MotorConfig> {
        match self {
            Self::Heredado => None,
            Self::LoraLocal { url, modelo, .. } => Some(MotorConfig::Polystrata {
                url: url.clone(),
                modelo: modelo.clone(),
            }),
            Self::Motor { config } => Some(config.clone()),
        }
    }

    pub fn etiqueta(&self) -> String {
        match self {
            Self::Heredado => "heredado".to_owned(),
            Self::LoraLocal {
                modelo, adaptador, ..
            } => format!("lora:{modelo}:{adaptador}"),
            Self::Motor { config } => match config {
                MotorConfig::Demo => "demo".to_owned(),
                MotorConfig::Codex { modelo } => {
                    format!("codex:{}", modelo.as_deref().unwrap_or("defecto"))
                }
                MotorConfig::Claude { modelo } => {
                    format!("claude:{}", modelo.as_deref().unwrap_or("defecto"))
                }
                MotorConfig::Local { modelo, .. } => format!("local:{modelo}"),
                MotorConfig::Polystrata { modelo, .. } => format!("polystrata:{modelo}"),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerfilEspecialista {
    pub id: String,
    pub dominio: String,
    pub motor_o_lora: MotorEspecialista,
    pub presupuesto_pasos: u32,
    pub solo_lectura: bool,
    #[serde(default)]
    pub palabras_clave: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrucciones_rol: Option<String>,
}

impl PerfilEspecialista {
    pub fn validar(&self) -> Result<()> {
        nombre(&self.id)?;
        ensure!(
            !self.dominio.trim().is_empty(),
            "el dominio del especialista '{}' no puede estar vacío",
            self.id
        );
        ensure!(
            (1..=64).contains(&self.presupuesto_pasos),
            "presupuesto_pasos inválido para especialista '{}': {}",
            self.id,
            self.presupuesto_pasos
        );
        self.motor_o_lora.validar()?;
        Ok(())
    }

    fn coincide_con(&self, objetivo_normalizado: &str) -> bool {
        let dom = self.dominio.to_lowercase();
        if objetivo_normalizado.contains(&dom)
            || objetivo_normalizado.contains(&self.id.to_lowercase())
        {
            return true;
        }
        self.palabras_clave
            .iter()
            .filter(|k| !k.trim().is_empty())
            .any(|k| objetivo_normalizado.contains(&k.to_lowercase()))
    }
}

#[derive(Debug, Deserialize)]
struct ArchivoEspecialistas {
    #[serde(default)]
    especialistas: Vec<PerfilEspecialista>,
}

/// Registro thread-safe (`Send + Sync`) de perfiles de especialistas profundos.
#[derive(Default)]
pub struct RegistroEspecialistas {
    perfiles: RwLock<BTreeMap<String, PerfilEspecialista>>,
}

impl RegistroEspecialistas {
    pub fn vacio() -> Self {
        Self::default()
    }

    pub fn registrar(&self, perfil: PerfilEspecialista) -> Result<()> {
        perfil.validar()?;
        let mut g = self.perfiles.write().expect("lock especialistas");
        g.insert(perfil.id.clone(), perfil);
        Ok(())
    }

    pub fn desde_json(texto: &str) -> Result<Self> {
        let lista: Vec<PerfilEspecialista> = if texto.trim_start().starts_with('[') {
            serde_json::from_str(texto).context("JSON de lista de especialistas inválido")?
        } else {
            let env: ArchivoEspecialistas =
                serde_json::from_str(texto).context("JSON de archivo de especialistas inválido")?;
            env.especialistas
        };
        let reg = Self::vacio();
        for p in lista {
            reg.registrar(p)?;
        }
        Ok(reg)
    }

    pub fn desde_archivo(ruta: &Path) -> Result<Self> {
        let contenido = fs::read_to_string(ruta).with_context(|| {
            format!(
                "no se pudo leer registro de especialistas {}",
                ruta.display()
            )
        })?;
        Self::desde_json(&contenido)
    }

    pub fn obtener(&self, id: &str) -> Option<PerfilEspecialista> {
        self.perfiles
            .read()
            .expect("lock especialistas")
            .get(id)
            .cloned()
    }

    pub fn listar(&self) -> Vec<PerfilEspecialista> {
        self.perfiles
            .read()
            .expect("lock especialistas")
            .values()
            .cloned()
            .collect()
    }

    /// Selecciona los especialistas profundos cuyo dominio/palabras clave coinciden con `objetivo`.
    pub fn seleccionar_para_objetivo(&self, objetivo: &str) -> Vec<PerfilEspecialista> {
        let norm = objetivo.to_lowercase();
        let todos = self.listar();
        todos
            .into_iter()
            .filter(|p| p.coincide_con(&norm))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// 5. Planificador Iterativo (`PlanificadorEnsayo`, máx. 3 rondas → SPEC_PLAN.md)
// ---------------------------------------------------------------------------

/// Fuente de consulta de solo lectura usada en las rondas de refinamiento del plan.
pub trait FuenteConsultaPlan: Send + Sync {
    fn consultar(&self, pregunta: &str, proyecto: &Path) -> Result<Option<String>>;
}

/// Fuente por omisión: consulta herramientas de solo lectura del catálogo (si existe) y
/// estructura/especificaciones locales del proyecto sin escribir en disco ni abrir red.
#[derive(Default)]
pub struct FuenteCatalogoLocal {
    catalogo: Option<Arc<CatalogoHerramientas>>,
}

impl FuenteCatalogoLocal {
    pub fn nueva(catalogo: Option<Arc<CatalogoHerramientas>>) -> Self {
        Self { catalogo }
    }
}

impl FuenteConsultaPlan for FuenteCatalogoLocal {
    fn consultar(&self, pregunta: &str, proyecto: &Path) -> Result<Option<String>> {
        let p = pregunta.to_lowercase();
        if p.contains("estructura") || p.contains("archivos") || p.contains("proyecto") {
            if proyecto.is_dir() {
                let mut entradas = Vec::new();
                for entry in fs::read_dir(proyecto)? {
                    let Ok(e) = entry else { continue };
                    let nombre = e.file_name().to_string_lossy().into_owned();
                    if !nombre.starts_with('.') {
                        entradas.push(nombre);
                    }
                }
                entradas.sort();
                let resumen = if entradas.is_empty() {
                    "directorio de proyecto vacío".to_owned()
                } else {
                    format!(
                        "entradas visibles en proyecto: {}",
                        entradas.into_iter().take(20).collect::<Vec<_>>().join(", ")
                    )
                };
                return Ok(Some(resumen));
            }
            return Ok(Some(
                "directorio de proyecto aún sin inicializar".to_owned(),
            ));
        }
        if p.contains("especific") || p.contains("spec") {
            let spec = proyecto.join("SPEC.md");
            if spec.is_file() {
                let contenido = fs::read_to_string(&spec)?;
                return Ok(Some(format!(
                    "SPEC.md presente ({} bytes): {}",
                    contenido.len(),
                    cortar(contenido.lines().next().unwrap_or("sin título"), 120)
                )));
            }
            return Ok(Some(
                "no existe SPEC.md previo; el contrato vigente será SPEC_PLAN.md".to_owned(),
            ));
        }
        if p.contains("herramienta") || p.contains("mcp") {
            if let Some(cat) = &self.catalogo {
                let lista: Vec<String> = cat
                    .listar_todas()
                    .into_iter()
                    .filter(|h| h.solo_lectura)
                    .map(|h| h.nombre)
                    .collect();
                return Ok(Some(format!(
                    "herramientas de solo lectura disponibles: {}",
                    if lista.is_empty() {
                        "ninguna registrada".to_owned()
                    } else {
                        lista.join(", ")
                    }
                )));
            }
            return Ok(Some("herramientas locales estándar disponibles".to_owned()));
        }
        Ok(Some(format!(
            "revisado en contexto local del proyecto: {}",
            cortar(pregunta, 120)
        )))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtareaPlan {
    pub id: String,
    pub titulo: String,
    pub departamento: String,
    pub objetivo: String,
    pub solo_lectura: bool,
    pub presupuesto_pasos: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IteracionPlan {
    pub ronda: u8,
    pub preguntas_abiertas: Vec<String>,
    pub hallazgos: Vec<String>,
    pub resumen: String,
    pub perfil_latente: PerfilLatente,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanCongelado {
    pub objetivo: String,
    pub rondas_ejecutadas: u8,
    pub iteraciones: Vec<IteracionPlan>,
    pub preguntas_pendientes: Vec<String>,
    pub subtareas_profundas: Vec<SubtareaPlan>,
    pub spec_plan_markdown: String,
    pub ruta_spec_plan: Option<PathBuf>,
    pub perfiles_latentes_usados: Vec<PerfilLatente>,
}

/// Planificador iterativo de ensayo (`<= 3` rondas) en el Modelo Principal.
pub struct PlanificadorEnsayo {
    controlador_latente: ControladorLatenteRol,
    fuente: Arc<dyn FuenteConsultaPlan>,
    tareas: Option<Arc<ListaTareas>>,
    registro: Arc<RegistroEspecialistas>,
    capacidades: CapacidadesMotor,
    persistir_spec_plan: bool,
}

impl PlanificadorEnsayo {
    pub fn nuevo(
        registro: Arc<RegistroEspecialistas>,
        fuente: Arc<dyn FuenteConsultaPlan>,
        capacidades: CapacidadesMotor,
    ) -> Self {
        Self {
            controlador_latente: ControladorLatenteRol::nuevo(
                RolModeloPrincipal::Planificador,
                0.8,
            ),
            fuente,
            tareas: None,
            registro,
            capacidades,
            persistir_spec_plan: true,
        }
    }

    pub fn con_tareas(mut self, tareas: Arc<ListaTareas>) -> Self {
        self.tareas = Some(tareas);
        self
    }

    pub fn con_persistir_spec_plan(mut self, persistir: bool) -> Self {
        self.persistir_spec_plan = persistir;
        self
    }

    pub fn controlador_latente(&self) -> ControladorLatenteRol {
        self.controlador_latente.clone()
    }

    fn generar_preguntas_iniciales(objetivo: &str) -> Vec<String> {
        let mut preguntas = vec![
            "¿Qué estructura de archivos tiene el proyecto actual?".to_owned(),
            "¿Existe una especificación previa (SPEC.md) que acote el contrato?".to_owned(),
        ];
        let low = objetivo.to_lowercase();
        if low.contains("mcp") || low.contains("herramienta") || low.contains("investig") {
            preguntas.push(
                "¿Qué herramientas locales o MCP de solo lectura están disponibles?".to_owned(),
            );
        }
        preguntas
    }

    fn construir_subtareas_profundas(&self, objetivo: &str) -> Vec<SubtareaPlan> {
        self.registro
            .seleccionar_para_objetivo(objetivo)
            .into_iter()
            .enumerate()
            .map(|(i, esp)| SubtareaPlan {
                id: format!("dept-{}-{}", i + 1, esp.id),
                titulo: format!("Especialista {} ({})", esp.id, esp.dominio),
                departamento: esp.id.clone(),
                objetivo: format!(
                    "Subtarea del plan congelado ({ARCHIVO_SPEC_PLAN}) para dominio '{}': {}",
                    esp.dominio,
                    cortar(objetivo, 1800)
                ),
                solo_lectura: esp.solo_lectura,
                presupuesto_pasos: esp.presupuesto_pasos,
            })
            .collect()
    }

    fn actualizar_lista_tareas(
        &self,
        sesion: &str,
        ronda: u8,
        abiertas: &[String],
        hallazgos: &[String],
        subtareas: &[SubtareaPlan],
        congelado: bool,
    ) {
        let Some(gestor) = &self.tareas else {
            return;
        };
        let mut items = Vec::new();
        items.push(TareaSesion {
            titulo: format!("Planificación iterativa (ronda {ronda}/{MAX_RONDAS_PLAN})"),
            estado: if congelado {
                EstadoTareaSesion::Hecha
            } else {
                EstadoTareaSesion::EnCurso
            },
            nota: Some(if congelado {
                format!("{ARCHIVO_SPEC_PLAN} congelado")
            } else {
                format!("{} pregunta(s) abierta(s)", abiertas.len())
            }),
        });
        for h in hallazgos.iter().take(6) {
            items.push(TareaSesion {
                titulo: cortar(h, 96).to_owned(),
                estado: EstadoTareaSesion::Hecha,
                nota: Some("verificado en refinamiento".to_owned()),
            });
        }
        for q in abiertas.iter().take(6) {
            items.push(TareaSesion {
                titulo: cortar(q, 96).to_owned(),
                estado: EstadoTareaSesion::Pendiente,
                nota: Some("pregunta abierta".to_owned()),
            });
        }
        for s in subtareas.iter().take(8) {
            items.push(TareaSesion {
                titulo: cortar(&s.titulo, 96).to_owned(),
                estado: EstadoTareaSesion::Pendiente,
                nota: Some(format!("departamento: {}", s.departamento)),
            });
        }
        let _ = gestor.establecer(sesion, items);
    }

    fn renderizar_spec_plan(
        objetivo: &str,
        rondas: u8,
        hallazgos: &[String],
        pendientes: &[String],
        subtareas: &[SubtareaPlan],
    ) -> String {
        let mut out = String::new();
        out.push_str("# SPEC_PLAN\n\n");
        out.push_str(&format!("## Objetivo\n{}\n\n", objetivo.trim()));
        out.push_str(&format!(
            "## Rondas de planificación\nCompletadas: {rondas} de {MAX_RONDAS_PLAN}.\n\n"
        ));
        out.push_str("## Hallazgos verificados\n");
        if hallazgos.is_empty() {
            out.push_str("- Sin hallazgos adicionales.\n");
        } else {
            for h in hallazgos {
                out.push_str(&format!("- {h}\n"));
            }
        }
        out.push_str("\n## Requisitos\n");
        out.push_str(&format!(
            "- Cumplir el objetivo acordado sin romper el perfil MVP ni mutar el prefijo del sistema: {}\n",
            cortar(objetivo.trim(), 240)
        ));
        if !pendientes.is_empty() {
            for p in pendientes {
                out.push_str(&format!(
                    "- Resolver pregunta abierta durante ejecución: {p}\n"
                ));
            }
        }
        out.push_str("\n## Departamentos profundos\n");
        if subtareas.is_empty() {
            out.push_str("- Ninguno requerido (ejecución directa por el Modelo Principal).\n");
        } else {
            for s in subtareas {
                out.push_str(&format!(
                    "- `{}` (especialista `{}` · pasos={} · solo_lectura={}): {}\n",
                    s.id,
                    s.departamento,
                    s.presupuesto_pasos,
                    s.solo_lectura,
                    cortar(&s.titulo, 160)
                ));
            }
        }
        out.push_str("\n## Verificación\n");
        out.push_str(
            "- Revisar el resultado ensamblado contra las compuertas de cierre (`CadenaCierre`).\n",
        );
        out
    }

    /// Ejecuta el ciclo de ensayo (máx. 3 rondas) y congela `SPEC_PLAN.md`.
    pub fn planificar(
        &self,
        sesion: &str,
        objetivo: &str,
        proyecto: &Path,
        observador: &dyn ObservadorOrquestacion,
    ) -> Result<PlanCongelado> {
        let objetivo_limpio = objetivo.trim();
        ensure!(
            !objetivo_limpio.is_empty(),
            "el objetivo de planificación no puede estar vacío"
        );

        let mut iteraciones = Vec::new();
        let mut perfiles_usados = Vec::new();
        let mut hallazgos = Vec::new();
        let subtareas = self.construir_subtareas_profundas(objetivo_limpio);

        // Ronda 1: Borrador 0 en modo Planificador (.slh en FaseLatente::Generacion).
        let mut preguntas_abiertas = Self::generar_preguntas_iniciales(objetivo_limpio);
        let perfil_r1 = self
            .controlador_latente
            .perfil_para(RolModeloPrincipal::Planificador, &self.capacidades);
        perfiles_usados.push(perfil_r1.clone());
        let resumen_r1 = format!(
            "Borrador 0: {} pregunta(s) abierta(s), {} departamento(s) profundo(s) identificado(s)",
            preguntas_abiertas.len(),
            subtareas.len()
        );
        self.actualizar_lista_tareas(
            sesion,
            1,
            &preguntas_abiertas,
            &hallazgos,
            &subtareas,
            false,
        );
        let it1 = IteracionPlan {
            ronda: 1,
            preguntas_abiertas: preguntas_abiertas.clone(),
            hallazgos: Vec::new(),
            resumen: resumen_r1,
            perfil_latente: perfil_r1,
        };
        observador.al_iterar_plan(&it1);
        iteraciones.push(it1);

        // Rondas 2..=MAX_RONDAS_PLAN: refinamiento consultando fuentes solo para preguntas abiertas.
        let mut ronda_actual: u8 = 1;
        while ronda_actual < MAX_RONDAS_PLAN && !preguntas_abiertas.is_empty() {
            ronda_actual += 1;
            let perfil_inv = self
                .controlador_latente
                .perfil_para(RolModeloPrincipal::Investigador, &self.capacidades);
            perfiles_usados.push(perfil_inv.clone());

            let mut restantes = Vec::new();
            let mut nuevos_hallazgos = Vec::new();
            // En cada ronda intentamos cerrar preguntas abiertas; si una consulta falla o devuelve None,
            // queda abierta para la siguiente ronda (acotado estrictamente a MAX_RONDAS_PLAN).
            for q in preguntas_abiertas {
                match self.fuente.consultar(&q, proyecto)? {
                    Some(resp) if !resp.trim().is_empty() => {
                        let entrada = format!("{q} → {}", resp.trim());
                        hallazgos.push(entrada.clone());
                        nuevos_hallazgos.push(entrada);
                    }
                    _ => restantes.push(q),
                }
            }
            preguntas_abiertas = restantes;
            let resumen = format!(
                "Refinamiento ronda {ronda_actual}: {} hallazgo(s), {} pregunta(s) pendiente(s)",
                nuevos_hallazgos.len(),
                preguntas_abiertas.len()
            );
            self.actualizar_lista_tareas(
                sesion,
                ronda_actual,
                &preguntas_abiertas,
                &hallazgos,
                &subtareas,
                false,
            );
            let it = IteracionPlan {
                ronda: ronda_actual,
                preguntas_abiertas: preguntas_abiertas.clone(),
                hallazgos: nuevos_hallazgos,
                resumen,
                perfil_latente: perfil_inv,
            };
            observador.al_iterar_plan(&it);
            iteraciones.push(it);
        }

        // Congelación en modo Auditor (.slh en FaseLatente::Generacion).
        let perfil_aud = self
            .controlador_latente
            .perfil_para(RolModeloPrincipal::Auditor, &self.capacidades);
        perfiles_usados.push(perfil_aud);

        let spec_plan_markdown = Self::renderizar_spec_plan(
            objetivo_limpio,
            ronda_actual,
            &hallazgos,
            &preguntas_abiertas,
            &subtareas,
        );
        let ruta_spec_plan = if self.persistir_spec_plan && proyecto.is_dir() {
            let base = proyecto.canonicalize()?;
            let destino = base.join(ARCHIVO_SPEC_PLAN);
            ensure!(
                destino.starts_with(&base),
                "la ruta de SPEC_PLAN.md sale del proyecto"
            );
            // M4: nunca seguir un enlace simbólico preexistente en `SPEC_PLAN.md` fuera del proyecto.
            if let Ok(meta) = fs::symlink_metadata(&destino) {
                ensure!(
                    !meta.file_type().is_symlink(),
                    "SPEC_PLAN.md no puede ser un enlace simbólico"
                );
            }
            fs::write(&destino, &spec_plan_markdown).with_context(|| {
                format!("no se pudo escribir {} en el proyecto", destino.display())
            })?;
            Some(destino)
        } else {
            None
        };

        self.actualizar_lista_tareas(
            sesion,
            ronda_actual,
            &preguntas_abiertas,
            &hallazgos,
            &subtareas,
            true,
        );

        let congelado = PlanCongelado {
            objetivo: objetivo_limpio.to_owned(),
            rondas_ejecutadas: ronda_actual,
            iteraciones,
            preguntas_pendientes: preguntas_abiertas,
            subtareas_profundas: subtareas,
            spec_plan_markdown,
            ruta_spec_plan,
            perfiles_latentes_usados: perfiles_usados,
        };
        observador.al_congelar_plan(&congelado);
        Ok(congelado)
    }
}

// ---------------------------------------------------------------------------
// 6. Despachador de Departamentos Profundos (`DespachadorDepartamentos`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstadoDespacho {
    pub departamento_id: String,
    pub especialista: String,
    pub subagente_id: String,
    pub estado: String,
    pub intento: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntregableEspecialista {
    pub departamento_id: String,
    pub especialista: String,
    pub subagente_id: String,
    pub aprobado: bool,
    pub intentos: u8,
    pub contenido: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rechazo_motivo: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultadoVerificacionEnsamblaje {
    pub aprobado: bool,
    pub motivo: String,
    pub entregables: Vec<EntregableEspecialista>,
    pub respuesta_final: String,
    pub escalado_usuario: bool,
    pub max_paralelos_observados: usize,
}

/// Contrato polimórfico `Send + Sync` para auditar el entregable de un especialista profundo.
pub trait AuditorEspecialista: Send + Sync {
    fn auditar(&self, subtarea: &SubtareaPlan, tarea_hijo: &Tarea) -> Result<(), String>;
}

/// Auditoría por omisión del Modelo Principal: exige cierre `completa` con entregable no vacío.
#[derive(Debug, Default, Clone, Copy)]
pub struct AuditorBasico;

impl AuditorEspecialista for AuditorBasico {
    fn auditar(&self, subtarea: &SubtareaPlan, tarea_hijo: &Tarea) -> Result<(), String> {
        if tarea_hijo.estado != "completa" {
            return Err(format!(
                "el especialista '{}' terminó en estado '{}' ({})",
                subtarea.departamento,
                tarea_hijo.estado,
                tarea_hijo.resultado.as_deref().unwrap_or("sin resultado")
            ));
        }
        let contenido = tarea_hijo.resultado.as_deref().unwrap_or("").trim();
        if contenido.is_empty() {
            return Err(format!(
                "el especialista '{}' devolvió un entregable vacío",
                subtarea.departamento
            ));
        }
        Ok(())
    }
}

/// Despacha subtareas profundas de un [`PlanCongelado`] hacia subagentes en [`Almacen`]
/// (respetando el tope de 3 activos en paralelo), audita cada entrega con 1 reintento acotado y
/// verifica el ensamblaje final contra [`CadenaCierre`].
pub struct DespachadorDepartamentos {
    registro: Arc<RegistroEspecialistas>,
    fabrica: Arc<dyn FabricaMotores>,
    compuertas: CadenaCierre,
    auditor: Arc<dyn AuditorEspecialista>,
    controlador_latente: ControladorLatenteRol,
    politica: Politica,
    plazo: Duration,
}

impl DespachadorDepartamentos {
    pub fn nuevo(
        registro: Arc<RegistroEspecialistas>,
        fabrica: Arc<dyn FabricaMotores>,
        politica: Politica,
        plazo: Duration,
    ) -> Self {
        Self {
            registro,
            fabrica,
            compuertas: CadenaCierre::estandar(),
            auditor: Arc::new(AuditorBasico),
            controlador_latente: ControladorLatenteRol::nuevo(RolModeloPrincipal::Auditor, 0.8),
            politica,
            plazo,
        }
    }

    pub fn con_compuertas(mut self, compuertas: CadenaCierre) -> Self {
        self.compuertas = compuertas;
        self
    }

    pub fn con_auditor(mut self, auditor: Arc<dyn AuditorEspecialista>) -> Self {
        self.auditor = auditor;
        self
    }

    /// Ejecuta un subagente ya encolado hasta que complete, falle o agote su presupuesto de pasos.
    async fn ejecutar_subagente(&self, db: &mut Almacen, tarea_hijo_id: &str) -> Result<Tarea> {
        let politica = self
            .politica
            .clone()
            .con_controlador_latente(Arc::new(self.controlador_latente.clone()));
        let trabajador = Trabajador::nuevo(Arc::clone(&self.fabrica), politica, self.plazo)?
            .con_compuertas(CadenaCierre::vacia());
        let mut iteraciones = 0u32;
        loop {
            let actual = db.tarea(tarea_hijo_id)?;
            if matches!(actual.estado.as_str(), "completa" | "fallida" | "cancelada") {
                return Ok(actual);
            }
            if iteraciones >= actual.max_pasos.saturating_add(2) {
                return Ok(actual);
            }
            iteraciones += 1;
            let Some(reserva) =
                db.reclamar_tarea(tarea_hijo_id, ahora(), self.plazo.as_secs() as i64 + 20)?
            else {
                // M4: si el hijo está en backoff transitorio (`disponible > ahora()`), esperar hasta 5 s
                // en vez de devolver prematuramente `en_cola` y disparar un fallo de oleada.
                let ref_act = db.tarea(tarea_hijo_id)?;
                if ref_act.estado == "en_cola" && ref_act.disponible > ahora() {
                    let espera = (ref_act.disponible - ahora()).clamp(1, 5) as u64;
                    tokio::time::sleep(Duration::from_secs(espera)).await;
                    continue;
                }
                return Ok(ref_act);
            };
            let _ = trabajador.procesar_reserva_directa(db, &reserva).await?;
        }
    }

    fn encolar_subtarea(
        &self,
        db: &Almacen,
        principal: &Tarea,
        sub: &SubtareaPlan,
        objetivo: &str,
    ) -> Result<(PerfilEspecialista, String)> {
        let perfil = self.registro.obtener(&sub.departamento).with_context(|| {
            format!(
                "especialista profundo no registrado: '{}'",
                sub.departamento
            )
        })?;
        let opciones = OpcionesPerfil {
            motor: perfil.motor_o_lora.a_motor_config(),
            memoria_autonoma: false,
            instrucciones_rol: perfil.instrucciones_rol.clone().or_else(|| {
                Some(format!(
                    "Especialista profundo de dominio '{}'. Entrega evidencia concisa y verificable.",
                    perfil.dominio
                ))
            }),
        };
        let del = db.delegar_especialista(
            principal,
            &perfil.id,
            objetivo,
            perfil.solo_lectura,
            sub.presupuesto_pasos,
            opciones,
        )?;
        let subagente_id = del["tarea"]
            .as_str()
            .context("delegar_especialista no devolvió id de tarea")?
            .to_owned();
        Ok((perfil, subagente_id))
    }

    /// Despacha las subtareas del plan congelado en oleadas de como máximo 3 subagentes en paralelo,
    /// audita entregables (con 1 reintento acotado) y verifica el ensamblaje contra `CadenaCierre`.
    pub async fn ejecutar_plan(
        &self,
        db: &mut Almacen,
        principal: &Tarea,
        plan: &PlanCongelado,
        observador: &dyn ObservadorOrquestacion,
    ) -> Result<ResultadoVerificacionEnsamblaje> {
        let sesion = db.sesion(&principal.sesion)?;
        let perfil_principal = db.perfil(&sesion.perfil)?;
        let mut entregables = Vec::new();
        let mut max_paralelos_observados = 0usize;
        let mut escalado_usuario = false;

        // Oleadas estrictamente acotadas a MAX_ESPECIALISTAS_PARALELOS (3) hijos activos simultáneos.
        for oleada in plan.subtareas_profundas.chunks(MAX_ESPECIALISTAS_PARALELOS) {
            let mut cola_oleada: Vec<(&SubtareaPlan, PerfilEspecialista, String)> = Vec::new();
            for sub in oleada {
                let (esp, sub_id) = self.encolar_subtarea(db, principal, sub, &sub.objetivo)?;
                let activos = db.hijos_activos(&principal.id)?;
                max_paralelos_observados = max_paralelos_observados.max(activos);
                ensure!(
                    activos <= MAX_ESPECIALISTAS_PARALELOS,
                    "se excedió el tope de {MAX_ESPECIALISTAS_PARALELOS} especialistas simultáneos"
                );
                observador.al_despachar_departamento(&EstadoDespacho {
                    departamento_id: sub.id.clone(),
                    especialista: esp.id.clone(),
                    subagente_id: sub_id.clone(),
                    estado: "en_cola".to_owned(),
                    intento: 1,
                });
                cola_oleada.push((sub, esp, sub_id));
            }

            // Ejecuta la oleada y audita cada entregable en modo Auditor (.slh en Generacion).
            self.controlador_latente
                .cambiar_rol(RolModeloPrincipal::Auditor);
            for (sub, esp, mut sub_id) in cola_oleada {
                let mut intento = 1u8;
                loop {
                    let hijo = self.ejecutar_subagente(db, &sub_id).await?;
                    observador.al_despachar_departamento(&EstadoDespacho {
                        departamento_id: sub.id.clone(),
                        especialista: esp.id.clone(),
                        subagente_id: sub_id.clone(),
                        estado: hijo.estado.clone(),
                        intento,
                    });

                    match self.auditor.auditar(sub, &hijo) {
                        Ok(()) => {
                            let contenido = hijo.resultado.unwrap_or_default();
                            entregables.push(EntregableEspecialista {
                                departamento_id: sub.id.clone(),
                                especialista: esp.id.clone(),
                                subagente_id: sub_id.clone(),
                                aprobado: true,
                                intentos: intento,
                                contenido,
                                rechazo_motivo: None,
                            });
                            break;
                        }
                        Err(motivo) => {
                            // Registra el rechazo al final del historial sin mutar el prefijo del sistema.
                            let registro = json!({
                                "departamento_id": sub.id,
                                "especialista": esp.id,
                                "subagente_id": sub_id,
                                "intento": intento,
                                "motivo": motivo,
                            });
                            db.registrar_evento_tarea(
                                &principal.sesion,
                                &principal.id,
                                "rechazo_especialista",
                                &registro.to_string(),
                            )?;
                            if intento <= MAX_REINTENTOS_ESPECIALISTA {
                                // M4: si el subagente fallido/incompleto quedó aún activo/en_cola (p. ej.
                                // tras agotar backoff), cancelarlo antes de reencolar para no topar `activos == 3`.
                                if !matches!(
                                    hijo.estado.as_str(),
                                    "completa" | "fallida" | "cancelada"
                                ) {
                                    let _ = db.control(&sub_id, "cancelar", false);
                                }
                                intento += 1;
                                let objetivo_reintento = format!(
                                    "{}\n\n[Reintento {intento} tras auditoría del Modelo Principal]: {motivo}",
                                    cortar(&sub.objetivo, 2800)
                                );
                                let (_, nuevo_id) =
                                    self.encolar_subtarea(db, principal, sub, &objetivo_reintento)?;
                                let activos = db.hijos_activos(&principal.id)?;
                                max_paralelos_observados = max_paralelos_observados.max(activos);
                                observador.al_despachar_departamento(&EstadoDespacho {
                                    departamento_id: sub.id.clone(),
                                    especialista: esp.id.clone(),
                                    subagente_id: nuevo_id.clone(),
                                    estado: "reintento_en_cola".to_owned(),
                                    intento,
                                });
                                sub_id = nuevo_id;
                            } else {
                                escalado_usuario = true;
                                entregables.push(EntregableEspecialista {
                                    departamento_id: sub.id.clone(),
                                    especialista: esp.id.clone(),
                                    subagente_id: sub_id.clone(),
                                    aprobado: false,
                                    intentos: intento,
                                    contenido: hijo.resultado.unwrap_or_default(),
                                    rechazo_motivo: Some(motivo),
                                });
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Ensamblaje en modo Redactor/Auditor y validación final contra `CadenaCierre`.
        self.controlador_latente
            .cambiar_rol(RolModeloPrincipal::Redactor);
        let mut secciones = Vec::new();
        secciones.push(format!(
            "Ensamblaje verificado para plan congelado ({ARCHIVO_SPEC_PLAN}):"
        ));
        for e in &entregables {
            let marca = if e.aprobado { "APROBADO" } else { "ESCALADO" };
            secciones.push(format!(
                "- [{}] {} (especialista `{}`, subagente `{}`, intentos={}): {}",
                marca,
                e.departamento_id,
                e.especialista,
                e.subagente_id,
                e.intentos,
                cortar(&e.contenido, 800)
            ));
        }
        let respuesta_final = secciones.join("\n");

        let mut aprobado = !escalado_usuario;
        let mut motivo = if escalado_usuario {
            let fallidos: Vec<&str> = entregables
                .iter()
                .filter(|e| !e.aprobado)
                .map(|e| e.especialista.as_str())
                .collect();
            format!(
                "escalado al usuario tras reintento agotado en especialista(s): {}",
                fallidos.join(", ")
            )
        } else {
            "todos los entregables superaron auditoría y compuertas de cierre".to_owned()
        };

        if aprobado {
            let ctx_cierre = ContextoCierre {
                db,
                perfil: &perfil_principal,
                tarea: principal,
                respuesta: &respuesta_final,
            };
            if let Some(rechazo) = self.compuertas.evaluar(&ctx_cierre).await? {
                aprobado = false;
                motivo = rechazo.motivo.clone();
                db.registrar_evento_tarea(
                    &principal.sesion,
                    &principal.id,
                    "cierre_sin_comprobar",
                    &rechazo.a_registro(&respuesta_final).to_string(),
                )?;
            }
        }

        let resultado = ResultadoVerificacionEnsamblaje {
            aprobado,
            motivo,
            entregables,
            respuesta_final,
            escalado_usuario,
            max_paralelos_observados,
        };
        observador.al_verificar_ensamblaje(&resultado);
        Ok(resultado)
    }
}

/// Resultado consolidado de la fase de orquestación previa/completa de un turno.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResultadoOrquestacion {
    pub triaje: ResultadoTriaje,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlanCongelado>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensamblaje: Option<ResultadoVerificacionEnsamblaje>,
}

/// Verifica que un conjunto de perfiles latentes preserve el 100 % de la caché KV del prefijo.
pub fn preserva_cache_kv_latente(perfiles: &[PerfilLatente]) -> bool {
    let mut huellas = HashSet::new();
    for p in perfiles {
        if p.afecta_prefijo() {
            return false;
        }
        if let Some(h) = p.huella_prefijo() {
            huellas.insert(h);
        }
    }
    huellas.is_empty()
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::{
        guardias::{CompuertaCierre, FuturoLocal, RechazoCierre},
        motor::Motores,
        oop::SelectorReglas,
        tipos::PresupuestoTarea,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::tempdir;

    #[test]
    fn triaje_clasifica_directa_y_plan_iterativo_en_menos_de_50_ms() {
        let triaje = TriajePeticion::adaptativo();

        // Petición simple (R1) → ruta directa.
        let simple = triaje.clasificar("responde listo", Some("demo"));
        assert_eq!(simple.ruta, RutaEjecucion::Directa);
        assert_eq!(simple.nivel, "R1");
        assert!(!simple.explicito_plan);
        assert!(simple.tiempo_ms <= PLAZO_TRIAJE_MS as u128);

        // Petición compleja (R3) → plan iterativo automático.
        let compleja = triaje.clasificar(
            "Diseña la arquitectura de migraciones SQLite WAL con concurrencia",
            Some("demo"),
        );
        assert_eq!(compleja.ruta, RutaEjecucion::PlanIterativo);
        assert_eq!(compleja.nivel, "R3");
        assert!(!compleja.explicito_plan);
        assert!(compleja.tiempo_ms <= PLAZO_TRIAJE_MS as u128);

        // Prefijo explícito /plan sobre consulta corta → fuerza plan iterativo.
        let explicita = triaje.clasificar("/plan revisar endpoints", Some("demo"));
        assert_eq!(explicita.ruta, RutaEjecucion::PlanIterativo);
        assert!(explicita.explicito_plan);
        assert_eq!(explicita.consulta_limpia, "revisar endpoints");

        // Selector inyectado R0 → directa.
        let triaje_r0 = TriajePeticion::nuevo(
            Arc::new(SelectorReglas::nuevo(NivelRazon::R0Mecanico, 0.9)),
            50,
        );
        let r0 = triaje_r0.clasificar("cualquier cosa", None);
        assert_eq!(r0.ruta, RutaEjecucion::Directa);
        assert_eq!(r0.nivel, "R0");
    }

    #[test]
    fn planificador_converge_en_max_3_rondas_congela_spec_plan_y_preserva_kv() -> Result<()> {
        struct FuentePendienteUnaRonda(AtomicUsize);
        impl FuenteConsultaPlan for FuentePendienteUnaRonda {
            fn consultar(&self, pregunta: &str, _proyecto: &Path) -> Result<Option<String>> {
                let n = self.0.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Ok(None) // queda abierta para probar segunda ronda de refinamiento
                } else {
                    Ok(Some(format!("confirmado: {}", cortar(pregunta, 40))))
                }
            }
        }

        let dir = tempdir()?;
        let tareas = Arc::new(ListaTareas::nueva());
        let reg = Arc::new(RegistroEspecialistas::desde_json(
            r#"[
              {
                "id": "arquitectura",
                "dominio": "arquitectura",
                "motor_o_lora": {"tipo": "heredado"},
                "presupuesto_pasos": 4,
                "solo_lectura": true,
                "palabras_clave": ["migraciones", "sqlite"]
              }
            ]"#,
        )?);
        let mut caps = CapacidadesMotor::polystrata();
        caps.soporta_latente = true;

        let planificador = PlanificadorEnsayo::nuevo(
            reg,
            Arc::new(FuentePendienteUnaRonda(AtomicUsize::new(0))),
            caps.clone(),
        )
        .con_tareas(Arc::clone(&tareas));

        let plan = planificador.planificar(
            "s-plan",
            "Diseña arquitectura de migraciones SQLite",
            dir.path(),
            &ObservadorNulo,
        )?;

        assert!(plan.rondas_ejecutadas <= MAX_RONDAS_PLAN);
        assert_eq!(plan.rondas_ejecutadas, 3);
        assert!(plan.preguntas_pendientes.is_empty());
        assert_eq!(plan.subtareas_profundas.len(), 1);
        assert_eq!(plan.subtareas_profundas[0].departamento, "arquitectura");
        assert!(dir.path().join(ARCHIVO_SPEC_PLAN).is_file());
        assert!(plan.spec_plan_markdown.contains("## Requisitos"));
        assert!(!tareas.obtener("s-plan").is_empty());

        // Todas las rotaciones de rol `.slh` mantienen huella_prefijo() == None (100 % caché KV).
        assert!(preserva_cache_kv_latente(&plan.perfiles_latentes_usados));
        assert!(
            plan.perfiles_latentes_usados
                .iter()
                .all(|p| !p.esta_vacio() && p.huella_prefijo().is_none())
        );

        // Si el motor no soporta latente, degrada limpiamente a vacío (no-op).
        let sin_latente = CapacidadesMotor::llama_cpp();
        let ctrl = planificador.controlador_latente();
        assert!(
            ctrl.perfil_para(RolModeloPrincipal::Auditor, &sin_latente)
                .esta_vacio()
        );
        Ok(())
    }

    #[tokio::test]
    async fn despachador_respeta_tope_3_paralelos_reintenta_una_vez_y_valida_cadena_cierre()
    -> Result<()> {
        struct AuditorRechazaPrimerIntento(AtomicUsize);
        impl AuditorEspecialista for AuditorRechazaPrimerIntento {
            fn auditar(&self, subtarea: &SubtareaPlan, tarea_hijo: &Tarea) -> Result<(), String> {
                if subtarea.departamento == "seguridad"
                    && self.0.fetch_add(1, Ordering::SeqCst) == 0
                {
                    return Err("falta matriz de amenazas".to_owned());
                }
                AuditorBasico.auditar(subtarea, tarea_hijo)
            }
        }

        struct CompuertaOk;
        impl CompuertaCierre for CompuertaOk {
            fn nombre(&self) -> &'static str {
                "compuerta_prueba"
            }
            fn evaluar<'a>(
                &'a self,
                ctx: &'a ContextoCierre<'a>,
            ) -> FuturoLocal<'a, Option<RechazoCierre>> {
                Box::pin(async move {
                    if ctx.respuesta.contains("APROBADO") {
                        Ok(None)
                    } else {
                        Ok(Some(RechazoCierre::nuevo("faltan entregables aprobados")))
                    }
                })
            }
        }

        let dir = tempdir()?;
        let db_path = dir.path().join("estado.sqlite");
        let proy = dir.path().join("proy");
        fs::create_dir_all(&proy)?;
        let mut db = Almacen::abrir(&db_path)?;
        let perfil = db.crear_raiz("principal", &proy, MotorConfig::Demo, 24_000, true, true)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let now = ahora();
        let principal = db.encolar_con_criterio(
            &sesion.id,
            "Diseña arquitectura, seguridad, datos y pruebas de carga",
            PresupuestoTarea {
                max_pasos: 30,
                reintentos: 2,
                disponible: now,
                limite: now + 3600,
            },
            None,
        )?;

        // 4 especialistas → deben ejecutarse en 2 oleadas (3 + 1), nunca > 3 activos simultáneos.
        let reg = Arc::new(RegistroEspecialistas::desde_json(
            r#"[
              {"id":"arquitectura","dominio":"arquitectura","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true},
              {"id":"seguridad","dominio":"seguridad","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true},
              {"id":"datos","dominio":"datos","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true},
              {"id":"carga","dominio":"carga","motor_o_lora":{"tipo":"heredado"},"presupuesto_pasos":3,"solo_lectura":true}
            ]"#,
        )?);

        let planificador = PlanificadorEnsayo::nuevo(
            Arc::clone(&reg),
            Arc::new(FuenteCatalogoLocal::default()),
            CapacidadesMotor::basico("demo"),
        );
        let plan =
            planificador.planificar(&sesion.id, &principal.objetivo, &proy, &ObservadorNulo)?;
        assert_eq!(plan.subtareas_profundas.len(), 4);

        let despachador = DespachadorDepartamentos::nuevo(
            reg,
            Arc::new(Motores),
            Politica::nueva(None, 50)?,
            Duration::from_secs(10),
        )
        .con_auditor(Arc::new(AuditorRechazaPrimerIntento(AtomicUsize::new(0))))
        .con_compuertas(CadenaCierre::vacia().agregar(Arc::new(CompuertaOk)));

        let res = despachador
            .ejecutar_plan(&mut db, &principal, &plan, &ObservadorNulo)
            .await?;

        assert!(res.aprobado, "motivo: {}", res.motivo);
        assert!(!res.escalado_usuario);
        assert_eq!(res.entregables.len(), 4);
        assert_eq!(res.max_paralelos_observados, MAX_ESPECIALISTAS_PARALELOS);
        let seg = res
            .entregables
            .iter()
            .find(|e| e.especialista == "seguridad")
            .expect("entregable seguridad");
        assert_eq!(seg.intentos, 2);
        assert!(seg.aprobado);
        // El rechazo quedó registrado al final del historial sin mutar el prefijo.
        let rechazos = db.recientes_tarea(&principal.id, "rechazo_especialista", 10)?;
        assert_eq!(rechazos.len(), 1);
        Ok(())
    }

    #[test]
    fn l1_triaje_respeta_plazo_y_degrada_selector_lento() {
        let lento = Arc::new(
            crate::oop::SelectorLayaSimulado::nuevo(NivelRazon::R3Maximo, 0.95, 0.2)
                .con_demora_ms(220),
        );
        let triaje = TriajePeticion::nuevo(lento, 20);
        let inicio = Instant::now();
        let res = triaje.clasificar("Lista los archivos del proyecto", None);
        let trans = inicio.elapsed();
        assert!(
            trans < Duration::from_millis(120),
            "L1: triaje bloqueó {:?} en vez de cortar en 20 ms",
            trans
        );
        assert_eq!(res.ruta, RutaEjecucion::Directa);
    }

    #[test]
    fn l1_triaje_degrada_ante_confianza_nan_o_baja() {
        let nan_sel = Arc::new(crate::oop::SelectorLayaSimulado::nuevo(
            NivelRazon::R3Maximo,
            f32::NAN,
            0.2,
        ));
        let triaje = TriajePeticion::nuevo(nan_sel, 50);
        let res = triaje.clasificar("Lista los archivos del proyecto", None);
        assert!(res.confianza.is_finite());
        assert_eq!(res.ruta, RutaEjecucion::Directa);
    }
}
