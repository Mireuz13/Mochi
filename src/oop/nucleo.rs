//! Capa de aprendizaje compartida del harness (`docs/capa-aprendizaje.md`).
//!
//! Vive en `crate::oop::nucleo` sin acoplarse a SQLite ni al runtime de un worker concreto:
//! cualquier harness (`harness-vivo`, consola `harnessd`) puede evaluar políticas, puntuar candidatos,
//! registrar telemetría común anonimizada y correr el ciclo de reentrenamiento por cabeza.
//!
//! Dos contratos polimórficos (`Send + Sync`):
//! - [`PoliticaDiscreta`]: elige 1 de K acciones con exploración reproducible (`acciones.tope`,
//!   `acciones.estrategia`).
//! - [`PuntuadorCandidato`]: puntúa listas variables de candidatos y soporta selección bajo
//!   presupuesto (`memoria.escribir`, `memoria.recuperar`, `contexto.retirar`, `contexto.componer`).

use crate::oop::{
    latente::{ControladorLatente, ControladorLatenteNulo, PerfilLatente},
    modelo::CapacidadesMotor,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::OpenOptions,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, RwLock},
    time::SystemTime,
};

/// Disparador global acordado con el usuario: revisar todas las cabezas cada 30 fallos o 5 tareas.
pub const FALLOS_DISPARADOR: u32 = 30;
pub const TAREAS_DISPARADOR: u32 = 5;

/// Brazos de la cabeza `acciones.tope` (incluye el brazo barato 256).
pub const TOPES: [u32; 4] = [256, 512, 1024, 2048];

/// Acciones de la cabeza `acciones.estrategia` ante un atasco o cambios sin compilar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Estrategia {
    Seguir,
    Compilar,
    Releer,
    ReescribirFuncion,
}

pub const ESTRATEGIAS: [Estrategia; 4] = [
    Estrategia::Seguir,
    Estrategia::Compilar,
    Estrategia::Releer,
    Estrategia::ReescribirFuncion,
];

impl Estrategia {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Seguir => "seguir",
            Self::Compilar => "compilar",
            Self::Releer => "releer",
            Self::ReescribirFuncion => "reescribir_funcion",
        }
    }

    pub fn desde_str(s: &str) -> Option<Self> {
        match s {
            "seguir" => Some(Self::Seguir),
            "compilar" => Some(Self::Compilar),
            "releer" => Some(Self::Releer),
            "reescribir_funcion" => Some(Self::ReescribirFuncion),
            _ => None,
        }
    }
}

/// Alcance de persistencia y transferencia de una cabeza.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlcanceNucleo {
    /// Propio del modelo (con herencia en prueba entre modelos): `acciones.tope`, `acciones.estrategia`.
    Modelo,
    /// Compartido entre modelos del usuario (con respaldo en `base/`): memoria y contexto.
    Usuario,
}

impl AlcanceNucleo {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Modelo => "modelo",
            Self::Usuario => "usuario",
        }
    }
}

/// Las 6 cabezas de decisión de la capa de aprendizaje.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cabeza {
    AccionesTope,
    AccionesEstrategia,
    MemoriaEscribir,
    MemoriaRecuperar,
    ContextoRetirar,
    ContextoComponer,
}

/// Parámetros de reentrenamiento y promoción propios de cada cabeza.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfigCiclo {
    pub min_muestras: usize,
    pub min_tareas: u32,
    pub margen_mejora: f64,
    pub exploracion_defecto: f64,
}

/// Métrica de validación usada para puntuadores de candidatos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricaPuntuador {
    AucPr,
    Ndcg5,
}

impl Cabeza {
    pub const TODAS: [Self; 6] = [
        Self::AccionesTope,
        Self::AccionesEstrategia,
        Self::MemoriaEscribir,
        Self::MemoriaRecuperar,
        Self::ContextoRetirar,
        Self::ContextoComponer,
    ];

    /// Nombre canónico con punto (usado en telemetría y reportes).
    pub fn nombre(self) -> &'static str {
        match self {
            Self::AccionesTope => "acciones.tope",
            Self::AccionesEstrategia => "acciones.estrategia",
            Self::MemoriaEscribir => "memoria.escribir",
            Self::MemoriaRecuperar => "memoria.recuperar",
            Self::ContextoRetirar => "contexto.retirar",
            Self::ContextoComponer => "contexto.componer",
        }
    }

    /// Identificador seguro para nombres de archivo (`modelo-<slug>.json`, `datos-<slug>.jsonl`).
    pub fn slug(self) -> &'static str {
        match self {
            Self::AccionesTope => "acciones_tope",
            Self::AccionesEstrategia => "acciones_estrategia",
            Self::MemoriaEscribir => "memoria_escribir",
            Self::MemoriaRecuperar => "memoria_recuperar",
            Self::ContextoRetirar => "contexto_retirar",
            Self::ContextoComponer => "contexto_componer",
        }
    }

    pub fn alcance(self) -> AlcanceNucleo {
        match self {
            Self::AccionesTope | Self::AccionesEstrategia => AlcanceNucleo::Modelo,
            Self::MemoriaEscribir
            | Self::MemoriaRecuperar
            | Self::ContextoRetirar
            | Self::ContextoComponer => AlcanceNucleo::Usuario,
        }
    }

    pub fn es_discreta(self) -> bool {
        matches!(self, Self::AccionesTope | Self::AccionesEstrategia)
    }

    pub fn metrica_puntuador(self) -> MetricaPuntuador {
        match self {
            Self::MemoriaEscribir | Self::ContextoRetirar => MetricaPuntuador::AucPr,
            Self::MemoriaRecuperar | Self::ContextoComponer => MetricaPuntuador::Ndcg5,
            Self::AccionesTope | Self::AccionesEstrategia => MetricaPuntuador::AucPr,
        }
    }

    pub fn config_ciclo(self) -> ConfigCiclo {
        match self {
            Self::AccionesTope => ConfigCiclo {
                min_muestras: 200,
                min_tareas: 5,
                margen_mejora: 0.01,
                exploracion_defecto: 0.10,
            },
            Self::AccionesEstrategia => ConfigCiclo {
                min_muestras: 100,
                min_tareas: 10,
                margen_mejora: 0.01,
                exploracion_defecto: 0.10,
            },
            Self::MemoriaEscribir
            | Self::MemoriaRecuperar
            | Self::ContextoRetirar
            | Self::ContextoComponer => ConfigCiclo {
                min_muestras: 80,
                min_tareas: 10,
                margen_mejora: 0.01,
                exploracion_defecto: 0.0,
            },
        }
    }
}

/// Rasgos comunes del paso antes de decidir.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct RasgosPaso {
    pub errores_abiertos: f64,
    pub intentos_mismo_error: f64,
    pub pruebas_fallan: f64,
    pub cambios_sin_comprobar: f64,
    pub repeticiones_6: f64,
    pub cortes_6: f64,
    pub rechazos_cierre: f64,
    pub fraccion_pasos: f64,
    pub ultima_fallo: f64,
    pub nunca_comprobo: f64,
}

impl RasgosPaso {
    pub const NOMBRES: [&'static str; 10] = [
        "errores_abiertos",
        "intentos_mismo_error",
        "pruebas_fallan",
        "cambios_sin_comprobar",
        "repeticiones_6",
        "cortes_6",
        "rechazos_cierre",
        "fraccion_pasos",
        "ultima_fallo",
        "nunca_comprobo",
    ];

    pub fn nombres() -> [&'static str; 10] {
        Self::NOMBRES
    }

    /// Vector crudo (sin escalar), usado para persistencia legible y reglas v0.
    pub fn vector_crudo(&self) -> [f64; 10] {
        [
            self.errores_abiertos,
            self.intentos_mismo_error,
            self.pruebas_fallan,
            self.cambios_sin_comprobar,
            self.repeticiones_6,
            self.cortes_6,
            self.rechazos_cierre,
            self.fraccion_pasos,
            self.ultima_fallo,
            self.nunca_comprobo,
        ]
    }
}

fn finito_acotado(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() { v.clamp(lo, hi) } else { lo }
}

fn score_ordenable(v: f64) -> f64 {
    if v.is_finite() { v } else { f64::NEG_INFINITY }
}

fn escribir_atomico(destino: &Path, datos: &[u8]) -> Result<()> {
    if let Some(dir) = destino.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = destino.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
    std::fs::write(&tmp, datos)?;
    std::fs::rename(&tmp, destino)?;
    Ok(())
}

impl RasgosPaso {
    /// Vector escalado con `log1p` en conteos y acotado a `[0, 1]` en proporciones/indicadores.
    pub fn vector_escalado(&self) -> [f64; 10] {
        let crudo = self.vector_crudo();
        let log_pos = |v: f64| {
            if v.is_finite() {
                v.max(0.0).ln_1p()
            } else {
                0.0
            }
        };
        [
            log_pos(crudo[0]),
            log_pos(crudo[1]),
            log_pos(crudo[2]),
            log_pos(crudo[3]),
            log_pos(crudo[4]),
            log_pos(crudo[5]),
            log_pos(crudo[6]),
            finito_acotado(crudo[7], 0.0, 1.0),
            finito_acotado(crudo[8], 0.0, 1.0),
            finito_acotado(crudo[9], 0.0, 1.0),
        ]
    }

    pub fn desde_vector(x: &[f64]) -> Option<Self> {
        if x.len() != 10 {
            return None;
        }
        Some(Self {
            errores_abiertos: x[0],
            intentos_mismo_error: x[1],
            pruebas_fallan: x[2],
            cambios_sin_comprobar: x[3],
            repeticiones_6: x[4],
            cortes_6: x[5],
            rechazos_cierre: x[6],
            fraccion_pasos: x[7],
            ultima_fallo: x[8],
            nunca_comprobo: x[9],
        })
    }
}

/// Aplica el mismo escalado `log1p` de [`RasgosPaso`] a un vector crudo arbitrario.
/// Para los 10 rasgos de paso escala índices `0..7` con `ln_1p` y acota `7..10` a `[0, 1]`;
/// para rasgos adicionales aplica `sign * ln_1p(|v|)` evitando explosiones de gradiente.
pub fn escalar_rasgos_crudos(x: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            if !v.is_finite() {
                0.0
            } else if i < 7 {
                v.max(0.0).ln_1p()
            } else if i < 10 {
                v.clamp(0.0, 1.0)
            } else {
                v.signum() * v.abs().ln_1p()
            }
        })
        .collect()
}

/// Regla v0 de `acciones.tope`: 2048 tras insistir >= 2 veces en el mismo error, 1024 con errores
/// abiertos / pruebas fallando / rechazos de cierre, 512 en el resto.
pub fn tope_por_reglas(r: &RasgosPaso) -> u32 {
    if r.errores_abiertos > 0.0 && r.intentos_mismo_error >= 2.0 {
        2048
    } else if r.errores_abiertos > 0.0 || r.pruebas_fallan > 0.0 || r.rechazos_cierre > 0.0 {
        1024
    } else {
        512
    }
}

/// Regla v0 de `acciones.estrategia`: coincide con los disparadores fijos de compilación automática.
pub fn estrategia_por_reglas(r: &RasgosPaso) -> Estrategia {
    if r.cambios_sin_comprobar >= 6.0 || (r.repeticiones_6 >= 2.0 && r.cambios_sin_comprobar >= 1.0)
    {
        Estrategia::Compilar
    } else {
        Estrategia::Seguir
    }
}

/// Salida de una [`PoliticaDiscreta`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Decision<A> {
    pub accion: A,
    pub prob: f64,
    pub explorada: bool,
    pub version: String,
}

/// Contrato 1: elige 1 de K acciones discretas (`acciones.tope`, `acciones.estrategia`).
pub trait PoliticaDiscreta<A: Copy + PartialEq>: Send + Sync {
    fn decidir(&self, rasgos_crudos: &[f64], tarea: &str, paso: u32) -> Decision<A>;
}

/// Salida por candidato de un [`PuntuadorCandidato`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Puntaje {
    pub id: String,
    pub score: f64,
    pub elegido: bool,
    pub prob: f64,
}

/// Entrada genérica para puntuar candidatos (`memoria.*`, `contexto.*`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidatoPuntaje {
    pub id: String,
    pub rasgos: Vec<f64>,
    pub costo: usize,
    pub score_regla: f64,
}

/// Contrato 2: puntúa una lista variable de candidatos (`memoria.*`, `contexto.*`).
pub trait PuntuadorCandidato<C>: Send + Sync {
    fn puntuar(&self, candidatos: &[C]) -> Vec<Puntaje>;
}

/// Número determinista en `[0, 1)` para `(cabeza, tarea, paso)`.
pub fn azar_cabeza(cabeza: &str, tarea: &str, paso: u32) -> f64 {
    let h = Sha256::digest(format!("{cabeza}:{tarea}:{paso}").as_bytes());
    let n = u64::from_le_bytes(h[..8].try_into().unwrap_or_default());
    (n >> 11) as f64 / (1u64 << 53) as f64
}

fn sigmoide(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.5;
    }
    1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
}

fn valor_escalado_candidato(v: f64) -> f64 {
    if !v.is_finite() {
        0.0
    } else if (0.0..=1.0).contains(&v) {
        v
    } else {
        v.signum() * v.abs().ln_1p()
    }
}

/// Factor de decaimiento exponencial por tarea (`gamma^edad`): las tareas recientes pesan más sin
/// borrar el historial acumulado.
pub const GAMMA_DECAIMIENTO_TAREA: f64 = 0.97;
/// Peso de exploración guiada por incertidumbre (LinUCB diagonal) cuando `epsilon > 0`.
pub const BETA_UCB_DEFECTO: f64 = 0.35;

/// Modelo entrenado para una cabeza discreta (regresión logística por acción con prior común y
/// varianza posterior diagonal de Laplace para exploración guiada por incertidumbre tipo LinUCB).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModeloDiscreto {
    pub cabeza: String,
    pub version: String,
    pub rasgos: Vec<String>,
    pub pesos: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub prior_comun: Option<Vec<f64>>,
    /// Varianza posterior diagonal por acción (`len == rasgos.len() + 1`) para bono LinUCB.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub varianza_diag: BTreeMap<String, Vec<f64>>,
    /// Factor multiplicador de incertidumbre cuando la exploración está activa (`0.0` = voraz puro).
    #[serde(default)]
    pub beta_ucb: f64,
    #[serde(default)]
    pub exploracion: Option<f64>,
    /// Si `true`, los rasgos crudos se transforman con [`escalar_rasgos_crudos`] antes de inferir.
    #[serde(default = "default_true")]
    pub escalado: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heredado_de: Option<String>,
}

fn default_true() -> bool {
    true
}

impl ModeloDiscreto {
    pub fn evaluar_clave(&self, clave: &str, x_crudo: &[f64]) -> Option<f64> {
        let w = self.pesos.get(clave).or(self.prior_comun.as_ref())?;
        if w.len() != x_crudo.len() + 1 {
            return None;
        }
        let escalado;
        let x: &[f64] = if self.escalado {
            escalado = escalar_rasgos_crudos(x_crudo);
            &escalado
        } else {
            x_crudo
        };
        let z = x.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() + w[x.len()];
        Some(sigmoide(z))
    }

    /// Incertidumbre posterior diagonal `sqrt(x^T diag(var) x + var_bias)` (bono LinUCB).
    pub fn incertidumbre_clave(&self, clave: &str, x_crudo: &[f64]) -> f64 {
        let Some(var) = self.varianza_diag.get(clave) else {
            return 0.0;
        };
        if var.len() != x_crudo.len() + 1 {
            return 0.0;
        }
        let escalado;
        let x: &[f64] = if self.escalado {
            escalado = escalar_rasgos_crudos(x_crudo);
            &escalado
        } else {
            x_crudo
        };
        let suma = x
            .iter()
            .zip(var)
            .map(|(xi, vi)| xi * xi * vi.max(0.0))
            .sum::<f64>()
            + var[x.len()].max(0.0);
        suma.sqrt()
    }

    pub fn probabilidades_topes(&self, x_crudo: &[f64]) -> Vec<(u32, f64)> {
        TOPES
            .iter()
            .filter_map(|&t| Some((t, self.evaluar_clave(&t.to_string(), x_crudo)?)))
            .collect()
    }

    pub fn probabilidades_estrategias(&self, x_crudo: &[f64]) -> Vec<(Estrategia, f64)> {
        ESTRATEGIAS
            .iter()
            .filter_map(|&e| Some((e, self.evaluar_clave(e.as_str(), x_crudo)?)))
            .collect()
    }
}

/// Implementación de [`PoliticaDiscreta`] respaldada por un [`ModeloDiscreto`] opcional y reglas v0.
pub struct PoliticaModeloDiscreto<A: 'static, F, K> {
    cabeza: &'static str,
    acciones: &'static [A],
    modelo: Option<Arc<ModeloDiscreto>>,
    reglas: F,
    clave_de: K,
    epsilon: f64,
}

impl<A, F, K> PoliticaModeloDiscreto<A, F, K>
where
    A: Copy + PartialEq + Send + Sync + 'static,
    F: Fn(&[f64]) -> A + Send + Sync,
    K: Fn(A) -> String + Send + Sync,
{
    pub fn nueva(
        cabeza: Cabeza,
        acciones: &'static [A],
        modelo: Option<Arc<ModeloDiscreto>>,
        reglas: F,
        clave_de: K,
        epsilon: f64,
    ) -> Self {
        Self {
            cabeza: cabeza.nombre(),
            acciones,
            modelo,
            reglas,
            clave_de,
            epsilon: finito_acotado(epsilon, 0.0, 1.0),
        }
    }
}

impl<A, F, K> PoliticaDiscreta<A> for PoliticaModeloDiscreto<A, F, K>
where
    A: Copy + PartialEq + Send + Sync + 'static,
    F: Fn(&[f64]) -> A + Send + Sync,
    K: Fn(A) -> String + Send + Sync,
{
    fn decidir(&self, rasgos_crudos: &[f64], tarea: &str, paso: u32) -> Decision<A> {
        let usar_ucb = self.epsilon > 0.0;
        let (voraz, version) = match &self.modelo {
            Some(m) => {
                let beta = if usar_ucb { m.beta_ucb.max(0.0) } else { 0.0 };
                let mejor = self
                    .acciones
                    .iter()
                    .filter_map(|&a| {
                        let clave = (self.clave_de)(a);
                        let p = m.evaluar_clave(&clave, rasgos_crudos)?;
                        if !p.is_finite() {
                            return None;
                        }
                        let bono = if beta > 0.0 {
                            let b = beta * m.incertidumbre_clave(&clave, rasgos_crudos);
                            if b.is_finite() { b } else { 0.0 }
                        } else {
                            0.0
                        };
                        Some((a, p + bono))
                    })
                    .max_by(|a, b| score_ordenable(a.1).total_cmp(&score_ordenable(b.1)))
                    .map_or_else(|| (self.reglas)(rasgos_crudos), |(a, _)| a);
                (mejor, m.version.clone())
            }
            None => ((self.reglas)(rasgos_crudos), "reglas-v0".to_owned()),
        };
        let n = self.acciones.len().max(1);
        let u = azar_cabeza(self.cabeza, tarea, paso);
        let (accion, explorada) = if self.epsilon > 0.0 && u < self.epsilon {
            let idx = ((u / self.epsilon.max(f64::MIN_POSITIVE)) * n as f64) as usize;
            (self.acciones[idx.min(n - 1)], true)
        } else {
            (voraz, false)
        };
        let prob = self.epsilon / n as f64
            + if accion == voraz {
                1.0 - self.epsilon
            } else {
                0.0
            };
        Decision {
            accion,
            prob,
            explorada,
            version,
        }
    }
}

/// Modelo entrenado para una cabeza de puntuación de candidatos (regresión logística).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModeloPuntuador {
    pub cabeza: String,
    pub version: String,
    pub rasgos: Vec<String>,
    /// Pesos de los rasgos + sesgo al final (`len == rasgos.len() + 1`).
    pub pesos: Vec<f64>,
    #[serde(default = "default_umbral")]
    pub umbral: f64,
}

fn default_umbral() -> f64 {
    0.5
}

impl ModeloPuntuador {
    pub fn puntuar_rasgos(&self, rasgos: &[f64]) -> Option<f64> {
        if self.pesos.len() != rasgos.len() + 1 {
            return None;
        }
        let z = rasgos
            .iter()
            .zip(&self.pesos)
            .map(|(&v, &w)| valor_escalado_candidato(v) * w)
            .sum::<f64>()
            + self.pesos[rasgos.len()];
        Some(sigmoide(z))
    }
}

/// Implementación de [`PuntuadorCandidato`] con modelo entrenado opcional y respaldo exacto v0.
pub struct PuntuadorModelo {
    modelo: Option<Arc<ModeloPuntuador>>,
    umbral_regla: f64,
}

impl PuntuadorModelo {
    pub fn nuevo(modelo: Option<Arc<ModeloPuntuador>>, umbral_regla: f64) -> Self {
        Self {
            modelo,
            umbral_regla,
        }
    }

    pub fn version(&self) -> &str {
        self.modelo
            .as_ref()
            .map_or("reglas-v0", |m| m.version.as_str())
    }
}

impl PuntuadorCandidato<CandidatoPuntaje> for PuntuadorModelo {
    fn puntuar(&self, candidatos: &[CandidatoPuntaje]) -> Vec<Puntaje> {
        let umbral = self.modelo.as_ref().map_or(self.umbral_regla, |m| m.umbral);
        candidatos
            .iter()
            .map(|c| {
                let score = self
                    .modelo
                    .as_ref()
                    .and_then(|m| m.puntuar_rasgos(&c.rasgos))
                    .unwrap_or(c.score_regla);
                Puntaje {
                    id: c.id.clone(),
                    score,
                    elegido: score >= umbral,
                    prob: 1.0,
                }
            })
            .collect()
    }
}

/// Selección voraz de candidatos bajo límite de cantidad y presupuesto de costo (bytes/tokens).
/// Respeta el orden de puntaje descendente (desempate estable por índice original) y marca `elegido`.
pub fn seleccionar_bajo_presupuesto(
    puntajes: &mut [Puntaje],
    costos: &[usize],
    limite_items: usize,
    presupuesto: usize,
) -> Vec<usize> {
    for p in puntajes.iter_mut() {
        p.elegido = false;
    }
    let mut orden: Vec<usize> = (0..puntajes.len()).collect();
    orden.sort_by(|&a, &b| {
        score_ordenable(puntajes[b].score)
            .total_cmp(&score_ordenable(puntajes[a].score))
            .then_with(|| a.cmp(&b))
    });
    let mut elegidos = Vec::new();
    let mut acumulado = 0usize;
    for idx in orden {
        if elegidos.len() >= limite_items {
            break;
        }
        let costo = costos.get(idx).copied().unwrap_or(0);
        if acumulado.saturating_add(costo) > presupuesto {
            continue;
        }
        acumulado = acumulado.saturating_add(costo);
        puntajes[idx].elegido = true;
        elegidos.push(idx);
    }
    elegidos
}

// ---------------------------------------------------------------------------
// Caché en memoria para no releer ni parsear JSON en cada paso
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct HuellaArchivo {
    len: u64,
    modificado: Option<SystemTime>,
}

fn huella_archivo(ruta: &Path) -> Option<HuellaArchivo> {
    let meta = std::fs::metadata(ruta).ok()?;
    Some(HuellaArchivo {
        len: meta.len(),
        modificado: meta.modified().ok(),
    })
}

enum ModeloEnCache {
    Discreto(Arc<ModeloDiscreto>),
    Puntuador(Arc<ModeloPuntuador>),
}

type MapaCache = HashMap<PathBuf, (HuellaArchivo, ModeloEnCache)>;

fn cache_modelos() -> &'static RwLock<MapaCache> {
    static CACHE: OnceLock<RwLock<MapaCache>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn cargar_discreto_en_cache(ruta: &Path) -> Result<Option<Arc<ModeloDiscreto>>> {
    let Some(huella) = huella_archivo(ruta) else {
        return Ok(None);
    };
    if let Ok(guard) = cache_modelos().read()
        && let Some((h, ModeloEnCache::Discreto(m))) = guard.get(ruta)
        && *h == huella
    {
        return Ok(Some(Arc::clone(m)));
    }
    let bytes = std::fs::read(ruta)?;
    let mut m: ModeloDiscreto = serde_json::from_slice(&bytes)
        .with_context(|| format!("modelo discreto inválido: {}", ruta.display()))?;
    if m.cabeza.is_empty() {
        m.cabeza = Cabeza::AccionesTope.nombre().to_owned();
    }
    let arc = Arc::new(m);
    if let Ok(mut guard) = cache_modelos().write() {
        guard.insert(
            ruta.to_path_buf(),
            (huella, ModeloEnCache::Discreto(Arc::clone(&arc))),
        );
    }
    Ok(Some(arc))
}

pub fn cargar_puntuador_en_cache(ruta: &Path) -> Result<Option<Arc<ModeloPuntuador>>> {
    let Some(huella) = huella_archivo(ruta) else {
        return Ok(None);
    };
    if let Ok(guard) = cache_modelos().read()
        && let Some((h, ModeloEnCache::Puntuador(m))) = guard.get(ruta)
        && *h == huella
    {
        return Ok(Some(Arc::clone(m)));
    }
    let bytes = std::fs::read(ruta)?;
    let m: ModeloPuntuador = serde_json::from_slice(&bytes)
        .with_context(|| format!("modelo puntuador inválido: {}", ruta.display()))?;
    let arc = Arc::new(m);
    if let Ok(mut guard) = cache_modelos().write() {
        guard.insert(
            ruta.to_path_buf(),
            (huella, ModeloEnCache::Puntuador(Arc::clone(&arc))),
        );
    }
    Ok(Some(arc))
}

// ---------------------------------------------------------------------------
// Entrenamiento y validación K-fold agrupada por tarea
// ---------------------------------------------------------------------------

/// Una fila de entrenamiento para cabezas discretas (`acciones.tope`, `acciones.estrategia`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FilaDiscreta {
    pub tarea: String,
    pub x: Vec<f64>,
    pub accion: String,
    pub prob: f64,
    pub recompensa: f64,
}

/// Una fila de entrenamiento para cabezas de puntuación (`memoria.*`, `contexto.*`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FilaCandidato {
    pub tarea: String,
    pub grupo: String,
    pub id: String,
    pub x: Vec<f64>,
    pub etiqueta: f64,
    pub score_regla: f64,
}

fn ajustar_logistica(
    filas: &[(Vec<f64>, f64, f64)],
    dim: usize,
    prior: Option<&[f64]>,
    lambda: f64,
    iteraciones: usize,
    tasa: f64,
) -> Vec<f64> {
    let mut w = prior.map_or_else(|| vec![0.0; dim + 1], |p| p.to_vec());
    if filas.is_empty() {
        return w;
    }
    let suma_pesos: f64 = filas.iter().map(|(_, _, pw)| *pw).sum::<f64>().max(1e-9);
    for _ in 0..iteraciones {
        let mut g = vec![0.0; dim + 1];
        for (x, y, pw) in filas {
            let z = x.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() + w[dim];
            let err = sigmoide(z) - y.clamp(0.0, 1.0);
            for i in 0..dim {
                g[i] += pw * err * x[i];
            }
            g[dim] += pw * err;
        }
        for i in 0..=dim {
            let centro = prior.map_or(0.0, |p| p[i]);
            let reg = if i < dim || prior.is_some() {
                lambda * (w[i] - centro)
            } else {
                0.0
            };
            w[i] -= tasa * (g[i] / suma_pesos + reg);
        }
    }
    w
}

/// Calcula el peso exponencial de recencia por tarea en orden de aparición (`gamma^edad`, en `[0.15, 1.0]`).
pub fn pesos_temporales_por_tarea(tareas: &[&str], gamma: f64) -> HashMap<String, f64> {
    let mut orden: Vec<&str> = Vec::new();
    let mut vistas: HashMap<&str, usize> = HashMap::new();
    for &t in tareas {
        if !vistas.contains_key(t) {
            vistas.insert(t, orden.len());
            orden.push(t);
        }
    }
    let total = orden.len();
    let g = gamma.clamp(0.5, 1.0);
    orden
        .into_iter()
        .enumerate()
        .map(|(i, t)| {
            let edad = (total.saturating_sub(1).saturating_sub(i)) as i32;
            (t.to_owned(), g.powi(edad).clamp(0.15, 1.0))
        })
        .collect()
}

fn varianza_laplace_diagonal(filas: &[(Vec<f64>, f64, f64)], w: &[f64], lambda: f64) -> Vec<f64> {
    let dim = w.len().saturating_sub(1);
    let mut info = vec![lambda.max(0.05); dim + 1];
    for (x, _, pw) in filas {
        if x.len() != dim {
            continue;
        }
        let z = x.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() + w[dim];
        let p = sigmoide(z);
        let cur = (p * (1.0 - p)).max(1e-4) * pw;
        for i in 0..dim {
            info[i] += cur * x[i] * x[i];
        }
        info[dim] += cur;
    }
    info.into_iter().map(|h| 1.0 / h.max(1e-6)).collect()
}

/// Entrena una regresión logística por acción con **prior común** (pooling parcial),
/// **decaimiento temporal por recencia** (`gamma = 0.97`) y **varianza posterior diagonal** para
/// exploración guiada por incertidumbre (LinUCB). Ningún brazo con `< 30` filas se cae.
pub fn entrenar_discreto(
    cabeza: Cabeza,
    version: impl Into<String>,
    nombres_rasgos: &[&str],
    acciones: &[&str],
    datos: &[FilaDiscreta],
) -> ModeloDiscreto {
    let dim = nombres_rasgos.len();
    let tareas_ord: Vec<&str> = datos.iter().map(|f| f.tarea.as_str()).collect();
    let recencia = pesos_temporales_por_tarea(&tareas_ord, GAMMA_DECAIMIENTO_TAREA);
    let todas: Vec<(Vec<f64>, f64, f64)> = datos
        .iter()
        .filter(|f| f.x.len() == dim)
        .map(|f| {
            let w_rec = recencia.get(&f.tarea).copied().unwrap_or(1.0);
            (
                escalar_rasgos_crudos(&f.x),
                finito_acotado(f.recompensa, 0.0, 1.0),
                w_rec * (1.0 / finito_acotado(f.prob, 0.05, 1.0)).min(10.0),
            )
        })
        .collect();
    let prior = ajustar_logistica(&todas, dim, None, 0.05, 300, 0.25);

    let mut pesos = BTreeMap::new();
    let mut varianza_diag = BTreeMap::new();
    for &accion in acciones {
        let del_brazo: Vec<(Vec<f64>, f64, f64)> = datos
            .iter()
            .filter(|f| f.accion == accion && f.x.len() == dim)
            .map(|f| {
                let w_rec = recencia.get(&f.tarea).copied().unwrap_or(1.0);
                (
                    escalar_rasgos_crudos(&f.x),
                    f.recompensa.clamp(0.0, 1.0),
                    w_rec * (1.0 / f.prob.max(0.05)).min(10.0),
                )
            })
            .collect();
        if del_brazo.is_empty() {
            pesos.insert(accion.to_owned(), prior.clone());
            varianza_diag.insert(accion.to_owned(), vec![1.0; dim + 1]);
            continue;
        }
        // Contracción más fuerte cuando el brazo tiene pocas filas (< 30), sin descartarlo nunca.
        let factor = if del_brazo.len() >= 30 {
            0.05
        } else {
            0.05 + 0.25 * (30.0 / del_brazo.len() as f64)
        };
        let w = ajustar_logistica(&del_brazo, dim, Some(&prior), factor, 350, 0.25);
        let var = varianza_laplace_diagonal(&del_brazo, &w, factor.max(0.25));
        pesos.insert(accion.to_owned(), w);
        varianza_diag.insert(accion.to_owned(), var);
    }

    ModeloDiscreto {
        cabeza: cabeza.nombre().to_owned(),
        version: version.into(),
        rasgos: nombres_rasgos.iter().map(|s| (*s).to_owned()).collect(),
        pesos,
        prior_comun: Some(prior),
        varianza_diag,
        beta_ucb: BETA_UCB_DEFECTO,
        exploracion: Some(cabeza.config_ciclo().exploracion_defecto),
        escalado: true,
        heredado_de: None,
    }
}

/// Resultado de evaluación offline K-fold agrupada por tarea (Doubly Robust auto-normalizado).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvaluacionOffline {
    pub folds: usize,
    pub valor_actual: f64,
    pub valor_nuevo: f64,
    pub soporte_efectivo: f64,
}

fn asignar_folds_por_tarea(tareas: &[&str], max_folds: usize) -> (usize, HashMap<String, usize>) {
    let mut unicas: Vec<String> = tareas
        .iter()
        .map(|s| (*s).to_owned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    // Orden determinista mezclado por hash para evitar sesgos por orden alfabético/temporal.
    unicas.sort_by_key(|t| {
        let h = Sha256::digest(t.as_bytes());
        u64::from_le_bytes(h[..8].try_into().unwrap_or_default())
    });
    let k = unicas.len().min(max_folds.max(2));
    let mut mapa = HashMap::with_capacity(unicas.len());
    for (i, t) in unicas.into_iter().enumerate() {
        mapa.insert(t, i % k.max(1));
    }
    (k, mapa)
}

fn mejor_accion_modelo<'a>(
    m: &ModeloDiscreto,
    acciones: &'a [&'a str],
    x: &[f64],
) -> Option<&'a str> {
    acciones
        .iter()
        .filter_map(|&a| {
            let s = m.evaluar_clave(a, x)?;
            s.is_finite().then_some((a, s))
        })
        .max_by(|a, b| score_ordenable(a.1).total_cmp(&score_ordenable(b.1)))
        .map(|(a, _)| a)
}

/// Validación offline **K-fold agrupada por `tarea`** con estimador **Doubly Robust (DR)
/// auto-normalizado** sobre SNIPS: combina el modelo directo fuera de muestra `q_hat(x, pi(x))`
/// con la corrección residual `w * (r - q_hat(x, a)) / sum(w)` para reducir la varianza.
pub fn evaluar_snips_kfold<F>(
    cabeza: Cabeza,
    nombres_rasgos: &[&str],
    acciones: &[&str],
    datos: &[FilaDiscreta],
    politica_actual: F,
) -> Option<EvaluacionOffline>
where
    F: Fn(&[f64]) -> String,
{
    let tareas: Vec<&str> = datos.iter().map(|d| d.tarea.as_str()).collect();
    let (k, fold_de) = asignar_folds_por_tarea(&tareas, 5);
    if k < 2 {
        return None;
    }

    let mut total_val = 0usize;
    let (mut dir_actual, mut corr_actual, mut den_actual) = (0.0f64, 0.0f64, 0.0f64);
    let (mut dir_nuevo, mut corr_nuevo, mut den_nuevo, mut sum_w2_nuevo) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    for fold in 0..k {
        let mut train = Vec::new();
        let mut val = Vec::new();
        for f in datos {
            if fold_de.get(&f.tarea).copied() == Some(fold) {
                val.push(f);
            } else {
                train.push(f.clone());
            }
        }
        if train.is_empty() || val.is_empty() {
            continue;
        }
        let modelo_fold = entrenar_discreto(cabeza, "cv", nombres_rasgos, acciones, &train);
        for f in val {
            total_val += 1;
            let w = (1.0 / f.prob.max(0.05)).min(10.0);
            let q_obs = modelo_fold.evaluar_clave(&f.accion, &f.x).unwrap_or(0.5);

            let act = politica_actual(&f.x);
            let q_act = modelo_fold.evaluar_clave(&act, &f.x).unwrap_or(q_obs);
            dir_actual += q_act;
            if act == f.accion {
                corr_actual += w * (f.recompensa - q_obs);
                den_actual += w;
            }

            let pred_nueva = mejor_accion_modelo(&modelo_fold, acciones, &f.x)
                .map(str::to_owned)
                .unwrap_or(act);
            let q_new = modelo_fold
                .evaluar_clave(&pred_nueva, &f.x)
                .unwrap_or(q_obs);
            dir_nuevo += q_new;
            if pred_nueva == f.accion {
                corr_nuevo += w * (f.recompensa - q_obs);
                den_nuevo += w;
                sum_w2_nuevo += w * w;
            }
        }
    }

    if total_val == 0 || den_actual <= 0.0 || den_nuevo <= 0.0 {
        return None;
    }
    let ess = if sum_w2_nuevo > 0.0 {
        (den_nuevo * den_nuevo) / sum_w2_nuevo
    } else {
        0.0
    };
    let v_actual = dir_actual / total_val as f64 + corr_actual / den_actual;
    let v_nuevo = dir_nuevo / total_val as f64 + corr_nuevo / den_nuevo;
    Some(EvaluacionOffline {
        folds: k,
        valor_actual: v_actual,
        valor_nuevo: v_nuevo,
        soporte_efectivo: ess,
    })
}

/// Entrena un [`ModeloPuntuador`] supervisado con regularización L2 y decaimiento temporal por tarea.
pub fn entrenar_puntuador(
    cabeza: Cabeza,
    version: impl Into<String>,
    nombres_rasgos: &[&str],
    datos: &[FilaCandidato],
) -> ModeloPuntuador {
    let dim = nombres_rasgos.len();
    let tareas_ord: Vec<&str> = datos.iter().map(|f| f.tarea.as_str()).collect();
    let recencia = pesos_temporales_por_tarea(&tareas_ord, GAMMA_DECAIMIENTO_TAREA);
    let filas: Vec<(Vec<f64>, f64, f64)> = datos
        .iter()
        .filter(|f| f.x.len() == dim)
        .map(|f| {
            let w_rec = recencia.get(&f.tarea).copied().unwrap_or(1.0);
            (
                f.x.iter().copied().map(valor_escalado_candidato).collect(),
                finito_acotado(f.etiqueta, 0.0, 1.0),
                w_rec,
            )
        })
        .collect();
    let pesos = ajustar_logistica(&filas, dim, None, 0.05, 350, 0.25);
    ModeloPuntuador {
        cabeza: cabeza.nombre().to_owned(),
        version: version.into(),
        rasgos: nombres_rasgos.iter().map(|s| (*s).to_owned()).collect(),
        pesos,
        umbral: 0.5,
    }
}

/// Average Precision (área bajo la curva precisión-recobrado).
pub fn auc_pr(pares: &[(f64, f64)]) -> f64 {
    let positivos: f64 = pares.iter().filter(|(_, y)| *y >= 0.5).count() as f64;
    if positivos == 0.0 {
        return 0.0;
    }
    let mut orden: Vec<(f64, f64)> = pares.to_vec();
    orden.sort_by(|a, b| score_ordenable(b.0).total_cmp(&score_ordenable(a.0)));
    let mut aciertos = 0.0;
    let mut suma_prec = 0.0;
    for (i, &(_, y)) in orden.iter().enumerate() {
        if y >= 0.5 {
            aciertos += 1.0;
            suma_prec += aciertos / (i as f64 + 1.0);
        }
    }
    suma_prec / positivos
}

/// NDCG@K promedio sobre grupos (`grupo -> [(score, relevancia)]`).
pub fn ndcg_at_k(grupos: &BTreeMap<String, Vec<(f64, f64)>>, k: usize) -> f64 {
    let mut total = 0.0;
    let mut n = 0usize;
    for items in grupos.values() {
        let mut ideal: Vec<f64> = items.iter().map(|(_, r)| r.max(0.0)).collect();
        ideal.sort_by(|a, b| b.total_cmp(a));
        let idcg: f64 = ideal
            .iter()
            .take(k)
            .enumerate()
            .map(|(i, &r)| (2f64.powf(r) - 1.0) / (i as f64 + 2.0).log2())
            .sum();
        if idcg <= 0.0 {
            continue;
        }
        let mut pred = items.clone();
        pred.sort_by(|a, b| b.0.total_cmp(&a.0));
        let dcg: f64 = pred
            .iter()
            .take(k)
            .enumerate()
            .map(|(i, &(_, r))| (2f64.powf(r.max(0.0)) - 1.0) / (i as f64 + 2.0).log2())
            .sum();
        total += dcg / idcg;
        n += 1;
    }
    if n == 0 { 0.0 } else { total / n as f64 }
}

/// Validación offline **K-fold agrupada por `tarea`** para puntuadores (`AUC-PR` o `NDCG@5`).
pub fn evaluar_puntuador_kfold(
    cabeza: Cabeza,
    nombres_rasgos: &[&str],
    datos: &[FilaCandidato],
    actual: Option<&ModeloPuntuador>,
) -> Option<EvaluacionOffline> {
    let tareas: Vec<&str> = datos.iter().map(|d| d.tarea.as_str()).collect();
    let (k, fold_de) = asignar_folds_por_tarea(&tareas, 5);
    if k < 2 {
        return None;
    }

    let mut pares_actual = Vec::new();
    let mut pares_nuevo = Vec::new();
    let mut grupos_actual: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    let mut grupos_nuevo: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();

    for fold in 0..k {
        let mut train = Vec::new();
        let mut val = Vec::new();
        for f in datos {
            if fold_de.get(&f.tarea).copied() == Some(fold) {
                val.push(f);
            } else {
                train.push(f.clone());
            }
        }
        if train.is_empty() || val.is_empty() {
            continue;
        }
        let modelo_fold = entrenar_puntuador(cabeza, "cv", nombres_rasgos, &train);
        for f in val {
            let s_act = actual
                .and_then(|m| m.puntuar_rasgos(&f.x))
                .unwrap_or(f.score_regla);
            let s_new = modelo_fold.puntuar_rasgos(&f.x).unwrap_or(f.score_regla);
            pares_actual.push((s_act, f.etiqueta));
            pares_nuevo.push((s_new, f.etiqueta));
            grupos_actual
                .entry(f.grupo.clone())
                .or_default()
                .push((s_act, f.etiqueta));
            grupos_nuevo
                .entry(f.grupo.clone())
                .or_default()
                .push((s_new, f.etiqueta));
        }
    }

    if pares_actual.is_empty() {
        return None;
    }
    let (valor_actual, valor_nuevo) = match cabeza.metrica_puntuador() {
        MetricaPuntuador::AucPr => (auc_pr(&pares_actual), auc_pr(&pares_nuevo)),
        MetricaPuntuador::Ndcg5 => (ndcg_at_k(&grupos_actual, 5), ndcg_at_k(&grupos_nuevo, 5)),
    };
    Some(EvaluacionOffline {
        folds: k,
        valor_actual,
        valor_nuevo,
        soporte_efectivo: pares_nuevo.len() as f64,
    })
}

// ---------------------------------------------------------------------------
// Telemetría común JSONL anonimizada (sirve a las 6 cabezas y a LoRA/activaciones)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidatoTelemetria {
    pub id: String,
    pub score: f64,
    pub elegido: bool,
    pub prob: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rasgos: Vec<f64>,
}

/// Esquema común en JSONL anonimizado para las 6 cabezas.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RegistroCabeza {
    pub tarea: String,
    pub paso: u32,
    pub modelo: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sello_gguf: Option<String>,
    pub cabeza: String,
    pub alcance: AlcanceNucleo,
    pub version: String,
    pub rasgos: serde_json::Value,
    pub decision: serde_json::Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidatos: Vec<CandidatoTelemetria>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resultado: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub puntaje_juez: Option<f64>,
}

/// Reemplaza rutas del proyecto por `.` y elimina prefijos `/home/<usuario>` o `/Users/<usuario>`.
pub fn anonimizar_texto(texto: &str, proyecto: Option<&Path>) -> String {
    let mut s = texto.to_owned();
    if let Some(p) = proyecto {
        let ruta = p.to_string_lossy();
        if !ruta.is_empty() && ruta != "." {
            s = s.replace(ruta.as_ref(), ".");
        }
    }
    for prefijo in ["/home/", "/Users/"] {
        while let Some(pos) = s.find(prefijo) {
            let resto = &s[pos + prefijo.len()..];
            let fin_usuario = resto
                .find(['/', ' ', '\n', '\t', '"', '\'', ':', ')'])
                .unwrap_or(resto.len());
            let reemplazo = if resto[fin_usuario..].starts_with('/') {
                "~"
            } else {
                "~/"
            };
            s.replace_range(pos..pos + prefijo.len() + fin_usuario, reemplazo);
        }
    }
    s
}

/// Sanea un nombre de modelo para usarlo como carpeta del sistema de archivos.
pub fn sanear_identificador(nombre: &str) -> String {
    let mut out = String::with_capacity(nombre.len());
    for c in nombre.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    let limpio = out.trim_matches(['.', '_']);
    if limpio.is_empty() {
        "modelo".to_owned()
    } else {
        limpio.to_owned()
    }
}

// ---------------------------------------------------------------------------
// Almacenamiento por alcance (`base / usuario / modelo`) + ciclo por cabeza + reversa
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct EstadoCabeza {
    pub muestras_nuevas: usize,
    pub tareas_nuevas: u32,
    pub versiones: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_activa: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrica_promocion: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metricas_recientes: Vec<f64>,
    #[serde(default)]
    pub reversas: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CicloEstado {
    pub registradas: Vec<String>,
    pub fallos_desde: u32,
    pub tareas_desde: u32,
    #[serde(default)]
    pub cabezas: BTreeMap<String, EstadoCabeza>,
}

/// Resultado de una cabeza durante el cierre de tarea.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct InformeCabeza {
    pub cabeza: String,
    pub muestras_agregadas: usize,
    pub muestras_acumuladas: usize,
    pub tareas_acumuladas: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entrenado: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promovido: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revertida: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valor_actual: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valor_nuevo: Option<f64>,
}

/// Informe consolidado al cerrar una tarea.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct InformeCiclo {
    pub tarea: String,
    pub solo_registrar: bool,
    pub fallos_desde: u32,
    pub tareas_desde: u32,
    pub disparador_activado: bool,
    pub telemetria_escrita: usize,
    pub cabezas: Vec<InformeCabeza>,
}

/// Lote de datos que una tarea cerrada entrega al ciclo de entrenamiento.
#[derive(Debug, Clone, Default)]
pub struct CierreTareaNucleo {
    pub tarea: String,
    pub modelo: String,
    pub fallos: u32,
    pub registros: Vec<RegistroCabeza>,
    pub discretas: BTreeMap<Cabeza, Vec<FilaDiscreta>>,
    pub candidatos: BTreeMap<Cabeza, Vec<FilaCandidato>>,
    /// Métrica observada de la tarea por cabeza (en `[0, 1]`) para vigilar reversa automática.
    pub metricas_tarea: BTreeMap<Cabeza, f64>,
}

/// Almacén en disco separado por alcance (`modelos/<modelo>/nucleo`, `usuario/nucleo`, `base/nucleo`).
#[derive(Debug, Clone)]
pub struct AlmacenNucleo {
    pub raiz: PathBuf,
    pub base_dir: Option<PathBuf>,
    pub solo_lectura: bool,
    pub solo_registrar: bool,
}

impl AlmacenNucleo {
    pub fn nuevo(raiz: impl Into<PathBuf>) -> Self {
        let raiz = raiz.into();
        let base_dir = Some(raiz.join("base"));
        Self {
            raiz,
            base_dir,
            solo_lectura: false,
            solo_registrar: false,
        }
    }

    pub fn con_base(mut self, base: Option<PathBuf>) -> Self {
        self.base_dir = base;
        self
    }

    pub fn con_solo_lectura(mut self, solo_lectura: bool) -> Self {
        self.solo_lectura = solo_lectura;
        self
    }

    pub fn con_solo_registrar(mut self, solo_registrar: bool) -> Self {
        self.solo_registrar = solo_registrar;
        self
    }

    pub fn dir_cabeza(&self, cabeza: Cabeza, modelo: &str) -> PathBuf {
        match cabeza.alcance() {
            AlcanceNucleo::Modelo => self
                .raiz
                .join("modelos")
                .join(sanear_identificador(modelo))
                .join("nucleo"),
            AlcanceNucleo::Usuario => self.raiz.join("usuario").join("nucleo"),
        }
    }

    pub fn ruta_modelo(&self, cabeza: Cabeza, modelo: &str) -> PathBuf {
        self.dir_cabeza(cabeza, modelo)
            .join(format!("modelo-{}.json", cabeza.slug()))
    }

    pub fn ruta_modelo_prev(&self, cabeza: Cabeza, modelo: &str) -> PathBuf {
        self.dir_cabeza(cabeza, modelo)
            .join(format!("modelo-{}.prev.json", cabeza.slug()))
    }

    pub fn ruta_datos(&self, cabeza: Cabeza, modelo: &str) -> PathBuf {
        self.dir_cabeza(cabeza, modelo)
            .join(format!("datos-{}.jsonl", cabeza.slug()))
    }

    pub fn ruta_telemetria(&self) -> PathBuf {
        self.raiz.join("telemetria.jsonl")
    }

    pub fn ruta_ciclo(&self) -> PathBuf {
        self.raiz.join("ciclo.json")
    }

    fn ruta_base(&self, cabeza: Cabeza) -> Option<PathBuf> {
        self.base_dir.as_ref().map(|b| {
            b.join("nucleo")
                .join(format!("modelo-{}.json", cabeza.slug()))
        })
    }

    /// Si el modelo actual no tiene aún modelo propio para una cabeza de alcance `Modelo`,
    /// busca el modelo más reciente de otro modelo bajo `modelos/*/nucleo/` y lo copia en prueba.
    pub fn heredar_modelo_si_vacio(&self, cabeza: Cabeza, modelo: &str) -> Result<Option<String>> {
        if cabeza.alcance() != AlcanceNucleo::Modelo || self.solo_lectura || self.solo_registrar {
            return Ok(None);
        }
        let destino = self.ruta_modelo(cabeza, modelo);
        if destino.exists() {
            return Ok(None);
        }
        let modelos_dir = self.raiz.join("modelos");
        if !modelos_dir.is_dir() {
            return Ok(None);
        }
        let propio = sanear_identificador(modelo);
        let archivo = format!("modelo-{}.json", cabeza.slug());
        let mut candidato: Option<(SystemTime, String, PathBuf)> = None;
        for entrada in std::fs::read_dir(&modelos_dir)? {
            let entrada = entrada?;
            if !entrada.file_type()?.is_dir() {
                continue;
            }
            let nombre = entrada.file_name().to_string_lossy().into_owned();
            if nombre == propio {
                continue;
            }
            let ruta = entrada.path().join("nucleo").join(&archivo);
            if !ruta.is_file() {
                continue;
            }
            let mtime = std::fs::metadata(&ruta)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            if candidato.as_ref().is_none_or(|(t, _, _)| mtime > *t) {
                candidato = Some((mtime, nombre, ruta));
            }
        }
        let Some((_, origen, ruta_origen)) = candidato else {
            return Ok(None);
        };
        let mut m: ModeloDiscreto = serde_json::from_slice(&std::fs::read(&ruta_origen)?)?;
        m.heredado_de = Some(origen.clone());
        m.exploracion = Some(m.exploracion.unwrap_or(0.10).max(0.10));
        escribir_atomico(&destino, &serde_json::to_vec_pretty(&m)?)?;
        Ok(Some(origen))
    }

    /// Carga el modelo discreto activo desde caché en memoria.
    /// En `solo_registrar` devuelve `None` (línea base pura `reglas-v0`).
    pub fn cargar_discreto(
        &self,
        cabeza: Cabeza,
        modelo: &str,
    ) -> Result<Option<Arc<ModeloDiscreto>>> {
        if self.solo_registrar {
            return Ok(None);
        }
        let ruta = self.ruta_modelo(cabeza, modelo);
        if ruta.exists() {
            return cargar_discreto_en_cache(&ruta);
        }
        // O9: si la cabeza fue revertida para este modelo (sin `.prev.json`), no volver a heredar
        // inmediatamente otro modelo desde `modelos/*`; quedar en línea base `reglas-v0`.
        let clave_estado = Self::clave_estado_cabeza(cabeza, modelo);
        let fue_revertida = self
            .cargar_ciclo()
            .cabezas
            .get(&clave_estado)
            .is_some_and(|e| e.reversas > 0 && e.version_activa.is_none());
        if cabeza.alcance() == AlcanceNucleo::Modelo
            && !fue_revertida
            && self.heredar_modelo_si_vacio(cabeza, modelo)?.is_some()
            && ruta.exists()
        {
            return cargar_discreto_en_cache(&ruta);
        }
        // Compatibilidad con la ruta plana anterior (`modelo-tope.json`) para `acciones.tope`.
        if cabeza == Cabeza::AccionesTope {
            let legado = self.raiz.join("modelo-tope.json");
            if legado.exists() {
                return cargar_discreto_en_cache(&legado);
            }
        }
        if let Some(base) = self.ruta_base(cabeza)
            && base.exists()
        {
            return cargar_discreto_en_cache(&base);
        }
        Ok(None)
    }

    /// Carga el modelo puntuador activo desde caché en memoria (usuario → base).
    /// En `solo_registrar` devuelve `None` (línea base pura `reglas-v0`).
    pub fn cargar_puntuador(
        &self,
        cabeza: Cabeza,
        modelo: &str,
    ) -> Result<Option<Arc<ModeloPuntuador>>> {
        if self.solo_registrar {
            return Ok(None);
        }
        let ruta = self.ruta_modelo(cabeza, modelo);
        if ruta.exists() {
            return cargar_puntuador_en_cache(&ruta);
        }
        if let Some(base) = self.ruta_base(cabeza)
            && base.exists()
        {
            return cargar_puntuador_en_cache(&base);
        }
        Ok(None)
    }

    /// Agrega registros anonimizados a `telemetria.jsonl`.
    pub fn registrar_telemetria(&self, registros: &[RegistroCabeza]) -> Result<usize> {
        if self.solo_lectura || registros.is_empty() {
            return Ok(0);
        }
        std::fs::create_dir_all(&self.raiz)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.ruta_telemetria())?;
        for r in registros {
            writeln!(f, "{}", serde_json::to_string(r)?)?;
        }
        Ok(registros.len())
    }

    fn cargar_ciclo(&self) -> CicloEstado {
        std::fs::read(self.ruta_ciclo())
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    fn guardar_ciclo(&self, ciclo: &CicloEstado) -> Result<()> {
        std::fs::create_dir_all(&self.raiz)?;
        let ruta = self.ruta_ciclo();
        let tmp = ruta.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, serde_json::to_vec_pretty(ciclo)?)?;
        std::fs::rename(&tmp, &ruta)?;
        Ok(())
    }

    /// Clave del estado de una cabeza en `ciclo.json`: separada por modelo para cabezas de alcance
    /// `Modelo` y compartida para cabezas de alcance `Usuario`.
    pub fn clave_estado_cabeza(cabeza: Cabeza, modelo: &str) -> String {
        match cabeza.alcance() {
            AlcanceNucleo::Modelo => {
                format!("{}:{}", cabeza.slug(), sanear_identificador(modelo))
            }
            AlcanceNucleo::Usuario => cabeza.slug().to_owned(),
        }
    }

    /// Calcula la métrica online comparable con la de promoción (`AUC-PR` o `NDCG@5`) para un
    /// puntuador promovido sobre los candidatos reales de la tarea. Devuelve `None` si no hay
    /// candidatos o no hay etiquetas positivas (métrica indefinida).
    fn metrica_online_puntuador(
        &self,
        cabeza: Cabeza,
        modelo: &str,
        filas: &[FilaCandidato],
    ) -> Option<f64> {
        if filas.is_empty() || !filas.iter().any(|f| f.etiqueta > 0.0) {
            return None;
        }
        let puntuador = self.cargar_puntuador(cabeza, modelo).ok().flatten()?;
        let mut pares = Vec::with_capacity(filas.len());
        let mut grupos: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
        for f in filas {
            let s = puntuador.puntuar_rasgos(&f.x).unwrap_or(f.score_regla);
            pares.push((s, f.etiqueta));
            grupos
                .entry(f.grupo.clone())
                .or_default()
                .push((s, f.etiqueta));
        }
        Some(match cabeza.metrica_puntuador() {
            MetricaPuntuador::AucPr => auc_pr(&pares),
            MetricaPuntuador::Ndcg5 => ndcg_at_k(&grupos, 5),
        })
    }

    /// Procesa el cierre de una tarea:
    /// 1. Idempotente por `tarea`.
    /// 2. Escribe telemetría común y filas por cabeza.
    /// 3. Actualiza contadores globales y **contadores independientes por cabeza**.
    /// 4. Comprueba reversa automática por cabeza si su métrica reciente cae tras una promoción.
    /// 5. Cuando se alcanza `30 fallos o 5 tareas`, revisa todas las cabezas y reentrena solo las
    ///    que alcanzaron su propio mínimo (`min_muestras` y `min_tareas`), validando por K-fold
    ///    agrupado por tarea (`SNIPS` para discretas, `AUC-PR`/`NDCG@5` para puntuadores).
    pub fn cerrar_tarea(&self, cierre: &CierreTareaNucleo) -> Result<Option<InformeCiclo>> {
        if self.solo_lectura {
            return Ok(None);
        }
        std::fs::create_dir_all(&self.raiz)?;
        let mut ciclo = self.cargar_ciclo();
        if ciclo.registradas.iter().any(|t| t == &cierre.tarea) {
            return Ok(None);
        }

        let telemetria_escrita = self.registrar_telemetria(&cierre.registros)?;

        let mut agregadas_por_cabeza: BTreeMap<Cabeza, usize> = BTreeMap::new();
        for (&cabeza, filas) in &cierre.discretas {
            if filas.is_empty() {
                continue;
            }
            let ruta = self.ruta_datos(cabeza, &cierre.modelo);
            if let Some(dir) = ruta.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut f = OpenOptions::new().create(true).append(true).open(&ruta)?;
            for fila in filas {
                writeln!(f, "{}", serde_json::to_string(fila)?)?;
            }
            agregadas_por_cabeza.insert(cabeza, filas.len());
        }
        for (&cabeza, filas) in &cierre.candidatos {
            if filas.is_empty() {
                continue;
            }
            let ruta = self.ruta_datos(cabeza, &cierre.modelo);
            if let Some(dir) = ruta.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut f = OpenOptions::new().create(true).append(true).open(&ruta)?;
            for fila in filas {
                writeln!(f, "{}", serde_json::to_string(fila)?)?;
            }
            agregadas_por_cabeza.insert(cabeza, filas.len());
        }

        ciclo.registradas.push(cierre.tarea.clone());
        ciclo.fallos_desde += cierre.fallos;
        ciclo.tareas_desde += 1;

        for cabeza in Cabeza::TODAS {
            let clave = Self::clave_estado_cabeza(cabeza, &cierre.modelo);
            // Migrar una sola vez claves legadas sin modelo (si existieran) para cabezas de alcance Modelo.
            if cabeza.alcance() == AlcanceNucleo::Modelo
                && !ciclo.cabezas.contains_key(&clave)
                && let Some(legado) = ciclo.cabezas.remove(cabeza.slug())
            {
                ciclo.cabezas.insert(clave.clone(), legado);
            }
            let n = agregadas_por_cabeza.get(&cabeza).copied().unwrap_or(0);
            let estado = ciclo.cabezas.entry(clave).or_default();
            if n > 0 {
                estado.muestras_nuevas += n;
                estado.tareas_nuevas += 1;
            }
        }

        let disparador_activado =
            ciclo.fallos_desde >= FALLOS_DISPARADOR || ciclo.tareas_desde >= TAREAS_DISPARADOR;
        let mut informes = Vec::with_capacity(Cabeza::TODAS.len());

        for cabeza in Cabeza::TODAS {
            let cfg = cabeza.config_ciclo();
            let agregadas = agregadas_por_cabeza.get(&cabeza).copied().unwrap_or(0);
            let clave = Self::clave_estado_cabeza(cabeza, &cierre.modelo);
            let estado = ciclo.cabezas.entry(clave).or_default();
            let mut inf = InformeCabeza {
                cabeza: cabeza.nombre().to_owned(),
                muestras_agregadas: agregadas,
                muestras_acumuladas: estado.muestras_nuevas,
                tareas_acumuladas: estado.tareas_nuevas,
                ..Default::default()
            };

            // Reversa automática individual si una cabeza promovida degrada en tareas posteriores.
            // Comparamos métricas homogéneas: recompensa media vs SNIPS en discretas; AUC-PR o
            // NDCG@5 del modelo activo sobre candidatos reales en puntuadores (nunca fracción de etiquetas).
            let metrica_comparable = if cabeza.es_discreta() {
                cierre.metricas_tarea.get(&cabeza).copied()
            } else {
                cierre
                    .candidatos
                    .get(&cabeza)
                    .and_then(|filas| self.metrica_online_puntuador(cabeza, &cierre.modelo, filas))
            };
            if !self.solo_registrar
                && let Some(m_tarea) = metrica_comparable.filter(|v| v.is_finite())
                && let (Some(ver), Some(base_prom)) = (
                    estado.version_activa.clone(),
                    estado.metrica_promocion.filter(|v| v.is_finite()),
                )
            {
                estado.metricas_recientes.push(m_tarea);
                if estado.metricas_recientes.len() > 5 {
                    estado.metricas_recientes.remove(0);
                }
                if estado.metricas_recientes.len() >= 3 {
                    let promedio = estado.metricas_recientes.iter().sum::<f64>()
                        / estado.metricas_recientes.len() as f64;
                    if promedio + 0.05 < base_prom {
                        self.revertir_cabeza(cabeza, &cierre.modelo)?;
                        estado.reversas += 1;
                        estado.version_activa = None;
                        estado.metrica_promocion = None;
                        estado.metricas_recientes.clear();
                        inf.revertida = Some(ver);
                    }
                }
            }

            // Reentrenamiento independiente por cabeza cuando dispara el ciclo global.
            if !self.solo_registrar
                && disparador_activado
                && estado.muestras_nuevas >= cfg.min_muestras
                && estado.tareas_nuevas >= cfg.min_tareas
            {
                if cabeza.es_discreta() {
                    self.reentrenar_discreta(cabeza, &cierre.modelo, cfg, estado, &mut inf)?;
                } else {
                    self.reentrenar_puntuador(cabeza, &cierre.modelo, cfg, estado, &mut inf)?;
                }
                if inf.entrenado.is_some() {
                    estado.muestras_nuevas = 0;
                    estado.tareas_nuevas = 0;
                    inf.muestras_acumuladas = 0;
                    inf.tareas_acumuladas = 0;
                }
            }
            informes.push(inf);
        }

        let fallos_desde = ciclo.fallos_desde;
        let tareas_desde = ciclo.tareas_desde;
        if disparador_activado {
            ciclo.fallos_desde = 0;
            ciclo.tareas_desde = 0;
        }
        self.guardar_ciclo(&ciclo)?;

        Ok(Some(InformeCiclo {
            tarea: cierre.tarea.clone(),
            solo_registrar: self.solo_registrar,
            fallos_desde,
            tareas_desde,
            disparador_activado,
            telemetria_escrita,
            cabezas: informes,
        }))
    }

    fn revertir_cabeza(&self, cabeza: Cabeza, modelo: &str) -> Result<()> {
        let actual = self.ruta_modelo(cabeza, modelo);
        let prev = self.ruta_modelo_prev(cabeza, modelo);
        if prev.exists() {
            let bytes = std::fs::read(&prev)?;
            escribir_atomico(&actual, &bytes)?;
        } else if actual.exists() {
            std::fs::remove_file(&actual)?;
        }
        Ok(())
    }

    fn reentrenar_discreta(
        &self,
        cabeza: Cabeza,
        modelo: &str,
        cfg: ConfigCiclo,
        estado: &mut EstadoCabeza,
        inf: &mut InformeCabeza,
    ) -> Result<()> {
        let ruta_datos = self.ruta_datos(cabeza, modelo);
        if !ruta_datos.exists() {
            return Ok(());
        }
        let datos: Vec<FilaDiscreta> = std::fs::read_to_string(&ruta_datos)?
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        if datos.len() < cfg.min_muestras {
            return Ok(());
        }
        let acciones: Vec<&str> = match cabeza {
            Cabeza::AccionesTope => vec!["256", "512", "1024", "2048"],
            Cabeza::AccionesEstrategia => {
                vec!["seguir", "compilar", "releer", "reescribir_funcion"]
            }
            _ => return Ok(()),
        };
        let nombres = RasgosPaso::nombres();
        let actual = self.cargar_discreto(cabeza, modelo).ok().flatten();
        let eval = evaluar_snips_kfold(cabeza, &nombres, &acciones, &datos, |x| {
            if let Some(m) = actual.as_deref()
                && let Some(a) = mejor_accion_modelo(m, &acciones, x)
            {
                return a.to_owned();
            }
            let r = RasgosPaso::desde_vector(x).unwrap_or_default();
            match cabeza {
                Cabeza::AccionesTope => tope_por_reglas(&r).to_string(),
                Cabeza::AccionesEstrategia => estrategia_por_reglas(&r).as_str().to_owned(),
                _ => String::new(),
            }
        });
        estado.versiones += 1;
        let version = format!("{}-v{}", cabeza.slug(), estado.versiones);
        let nuevo = entrenar_discreto(cabeza, version.clone(), &nombres, &acciones, &datos);
        let dir = self.dir_cabeza(cabeza, modelo);
        escribir_atomico(
            &dir.join(format!("modelo-{version}.json")),
            &serde_json::to_vec_pretty(&nuevo)?,
        )?;
        inf.entrenado = Some(version.clone());
        if let Some(ev) = eval
            && ev.valor_actual.is_finite()
            && ev.valor_nuevo.is_finite()
            && ev.soporte_efectivo.is_finite()
        {
            inf.valor_actual = Some(ev.valor_actual);
            inf.valor_nuevo = Some(ev.valor_nuevo);
            if ev.soporte_efectivo >= 15.0 && ev.valor_nuevo > ev.valor_actual + cfg.margen_mejora {
                let destino = self.ruta_modelo(cabeza, modelo);
                if destino.exists() {
                    let _ = std::fs::copy(&destino, self.ruta_modelo_prev(cabeza, modelo));
                }
                escribir_atomico(&destino, &serde_json::to_vec_pretty(&nuevo)?)?;
                estado.version_activa = Some(version.clone());
                estado.metrica_promocion = Some(ev.valor_nuevo);
                estado.metricas_recientes.clear();
                inf.promovido = Some(version);
            }
        }
        Ok(())
    }

    fn reentrenar_puntuador(
        &self,
        cabeza: Cabeza,
        modelo: &str,
        cfg: ConfigCiclo,
        estado: &mut EstadoCabeza,
        inf: &mut InformeCabeza,
    ) -> Result<()> {
        let ruta_datos = self.ruta_datos(cabeza, modelo);
        if !ruta_datos.exists() {
            return Ok(());
        }
        let datos: Vec<FilaCandidato> = std::fs::read_to_string(&ruta_datos)?
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        if datos.len() < cfg.min_muestras {
            return Ok(());
        }
        let dim = datos.first().map_or(0, |f| f.x.len());
        if dim == 0 {
            return Ok(());
        }
        let nombres_propios: Vec<String> = (0..dim).map(|i| format!("f{i}")).collect();
        let nombres_refs: Vec<&str> = nombres_propios.iter().map(String::as_str).collect();
        let actual = self.cargar_puntuador(cabeza, modelo).ok().flatten();
        let eval = evaluar_puntuador_kfold(cabeza, &nombres_refs, &datos, actual.as_deref());
        estado.versiones += 1;
        let version = format!("{}-v{}", cabeza.slug(), estado.versiones);
        let nuevo = entrenar_puntuador(cabeza, version.clone(), &nombres_refs, &datos);
        let dir = self.dir_cabeza(cabeza, modelo);
        escribir_atomico(
            &dir.join(format!("modelo-{version}.json")),
            &serde_json::to_vec_pretty(&nuevo)?,
        )?;
        inf.entrenado = Some(version.clone());
        if let Some(ev) = eval
            && ev.valor_actual.is_finite()
            && ev.valor_nuevo.is_finite()
        {
            inf.valor_actual = Some(ev.valor_actual);
            inf.valor_nuevo = Some(ev.valor_nuevo);
            if ev.valor_nuevo > ev.valor_actual + cfg.margen_mejora {
                let destino = self.ruta_modelo(cabeza, modelo);
                if destino.exists() {
                    let _ = std::fs::copy(&destino, self.ruta_modelo_prev(cabeza, modelo));
                }
                escribir_atomico(&destino, &serde_json::to_vec_pretty(&nuevo)?)?;
                estado.version_activa = Some(version.clone());
                estado.metrica_promocion = Some(ev.valor_nuevo);
                estado.metricas_recientes.clear();
                inf.promovido = Some(version);
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Fachada OOP unificada (`trait Nucleo`): encapsula las 6 cabezas + control latente
// ---------------------------------------------------------------------------

/// Resultado de puntuar candidatos a través de [`Nucleo`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResultadoPuntuacion {
    pub version: String,
    pub puntajes: Vec<Puntaje>,
    /// `true` si se aplicó un modelo entrenado/promovido; `false` en `reglas-v0`.
    pub usa_modelo: bool,
    /// Umbral de corte efectivo del modelo o de la regla.
    pub umbral: f64,
}

/// Contrato polimórfico único de la capa de aprendizaje (`Send + Sync`).
/// Permite inyectar, heredar o decorar (`NucleoReglas`, `NucleoSoloRegistrar`, `NucleoAprendido`)
/// sin acoplar `contexto`, `trabajador` ni la consola a funciones libres ni a SQLite.
pub trait Nucleo: Send + Sync {
    fn nombre(&self) -> &'static str;

    fn solo_registrar(&self) -> bool {
        false
    }

    fn decidir_tope(&self, rasgos: &RasgosPaso, tarea: &str, paso: u32) -> Decision<u32>;

    fn decidir_estrategia(
        &self,
        rasgos: &RasgosPaso,
        regla_compilar: bool,
        tarea: &str,
        paso: u32,
    ) -> Decision<Estrategia>;

    fn puntuar_candidatos(
        &self,
        cabeza: Cabeza,
        candidatos: &[CandidatoPuntaje],
        umbral_regla: f64,
    ) -> ResultadoPuntuacion;

    fn planificar_latente(
        &self,
        _rasgos: &RasgosPaso,
        _capacidades: &CapacidadesMotor,
    ) -> PerfilLatente {
        PerfilLatente::vacio()
    }
}

/// Implementación `v0` puramente por reglas (cero I/O de disco, determinista).
pub struct NucleoReglas {
    epsilon_tope: f64,
    latente: Arc<dyn ControladorLatente>,
}

impl Default for NucleoReglas {
    fn default() -> Self {
        Self::nuevo()
    }
}

impl NucleoReglas {
    pub fn nuevo() -> Self {
        Self {
            epsilon_tope: 0.0,
            latente: Arc::new(ControladorLatenteNulo),
        }
    }

    pub fn con_exploracion_tope(mut self, epsilon: f64) -> Self {
        self.epsilon_tope = epsilon.clamp(0.0, 1.0);
        self
    }

    pub fn con_latente(mut self, latente: Arc<dyn ControladorLatente>) -> Self {
        self.latente = latente;
        self
    }
}

impl Nucleo for NucleoReglas {
    fn nombre(&self) -> &'static str {
        "reglas_v0"
    }

    fn decidir_tope(&self, rasgos: &RasgosPaso, tarea: &str, paso: u32) -> Decision<u32> {
        let pol = PoliticaModeloDiscreto::nueva(
            Cabeza::AccionesTope,
            &TOPES,
            None,
            |x| tope_por_reglas(&RasgosPaso::desde_vector(x).unwrap_or_default()),
            |t| t.to_string(),
            self.epsilon_tope,
        );
        pol.decidir(&rasgos.vector_crudo(), tarea, paso)
    }

    fn decidir_estrategia(
        &self,
        rasgos: &RasgosPaso,
        regla_compilar: bool,
        tarea: &str,
        paso: u32,
    ) -> Decision<Estrategia> {
        let acc = if regla_compilar {
            Estrategia::Compilar
        } else {
            Estrategia::Seguir
        };
        let pol = PoliticaModeloDiscreto::nueva(
            Cabeza::AccionesEstrategia,
            &ESTRATEGIAS,
            None,
            move |_| acc,
            |e| e.as_str().to_owned(),
            0.0,
        );
        pol.decidir(&rasgos.vector_crudo(), tarea, paso)
    }

    fn puntuar_candidatos(
        &self,
        _cabeza: Cabeza,
        candidatos: &[CandidatoPuntaje],
        umbral_regla: f64,
    ) -> ResultadoPuntuacion {
        let puntuador = PuntuadorModelo::nuevo(None, umbral_regla);
        ResultadoPuntuacion {
            version: puntuador.version().to_owned(),
            puntajes: puntuador.puntuar(candidatos),
            usa_modelo: false,
            umbral: umbral_regla,
        }
    }

    fn planificar_latente(
        &self,
        rasgos: &RasgosPaso,
        capacidades: &CapacidadesMotor,
    ) -> PerfilLatente {
        self.latente.planificar(rasgos, capacidades)
    }
}

/// Implementación de línea base pura: siempre `reglas-v0`, exploración `0.0`, latente vacío y
/// `solo_registrar() == true`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NucleoSoloRegistrar;

impl Nucleo for NucleoSoloRegistrar {
    fn nombre(&self) -> &'static str {
        "solo_registrar"
    }

    fn solo_registrar(&self) -> bool {
        true
    }

    fn decidir_tope(&self, rasgos: &RasgosPaso, tarea: &str, paso: u32) -> Decision<u32> {
        NucleoReglas::nuevo().decidir_tope(rasgos, tarea, paso)
    }

    fn decidir_estrategia(
        &self,
        rasgos: &RasgosPaso,
        regla_compilar: bool,
        tarea: &str,
        paso: u32,
    ) -> Decision<Estrategia> {
        NucleoReglas::nuevo().decidir_estrategia(rasgos, regla_compilar, tarea, paso)
    }

    fn puntuar_candidatos(
        &self,
        cabeza: Cabeza,
        candidatos: &[CandidatoPuntaje],
        umbral_regla: f64,
    ) -> ResultadoPuntuacion {
        NucleoReglas::nuevo().puntuar_candidatos(cabeza, candidatos, umbral_regla)
    }
}

/// Implementación respaldada por [`AlmacenNucleo`] (caché en memoria por alcance usuario/modelo,
/// degradación limpia a `reglas-v0` en cabezas sin modelo promovido y controlador latente opcional).
pub struct NucleoAprendido {
    almacen: AlmacenNucleo,
    modelo_llm: String,
    activar_capa: bool,
    exploracion_override: Option<f64>,
    latente: Arc<dyn ControladorLatente>,
}

impl NucleoAprendido {
    pub fn nuevo(
        almacen: AlmacenNucleo,
        modelo_llm: impl Into<String>,
        activar_capa: bool,
    ) -> Self {
        Self {
            almacen,
            modelo_llm: modelo_llm.into(),
            activar_capa,
            exploracion_override: None,
            latente: Arc::new(ControladorLatenteNulo),
        }
    }

    pub fn con_exploracion(mut self, exploracion: Option<f64>) -> Self {
        self.exploracion_override = exploracion;
        self
    }

    pub fn con_latente(mut self, latente: Arc<dyn ControladorLatente>) -> Self {
        self.latente = latente;
        self
    }
}

impl Nucleo for NucleoAprendido {
    fn nombre(&self) -> &'static str {
        if self.almacen.solo_registrar {
            "solo_registrar"
        } else {
            "aprendido"
        }
    }

    fn solo_registrar(&self) -> bool {
        self.almacen.solo_registrar
    }

    fn decidir_tope(&self, rasgos: &RasgosPaso, tarea: &str, paso: u32) -> Decision<u32> {
        if self.almacen.solo_registrar {
            return NucleoSoloRegistrar.decidir_tope(rasgos, tarea, paso);
        }
        let modelo = self
            .almacen
            .cargar_discreto(Cabeza::AccionesTope, &self.modelo_llm)
            .ok()
            .flatten();
        let epsilon = self
            .exploracion_override
            .or_else(|| modelo.as_ref().and_then(|m| m.exploracion))
            .unwrap_or(Cabeza::AccionesTope.config_ciclo().exploracion_defecto);
        let pol = PoliticaModeloDiscreto::nueva(
            Cabeza::AccionesTope,
            &TOPES,
            modelo,
            |x| tope_por_reglas(&RasgosPaso::desde_vector(x).unwrap_or_default()),
            |t| t.to_string(),
            epsilon,
        );
        pol.decidir(&rasgos.vector_crudo(), tarea, paso)
    }

    fn decidir_estrategia(
        &self,
        rasgos: &RasgosPaso,
        regla_compilar: bool,
        tarea: &str,
        paso: u32,
    ) -> Decision<Estrategia> {
        if self.almacen.solo_registrar || !self.activar_capa {
            return NucleoReglas::nuevo().decidir_estrategia(rasgos, regla_compilar, tarea, paso);
        }
        let modelo = self
            .almacen
            .cargar_discreto(Cabeza::AccionesEstrategia, &self.modelo_llm)
            .ok()
            .flatten();
        let epsilon = self
            .exploracion_override
            .or_else(|| modelo.as_ref().and_then(|m| m.exploracion))
            .unwrap_or(0.0);
        let acc = if regla_compilar {
            Estrategia::Compilar
        } else {
            Estrategia::Seguir
        };
        let pol = PoliticaModeloDiscreto::nueva(
            Cabeza::AccionesEstrategia,
            &ESTRATEGIAS,
            modelo,
            move |_| acc,
            |e| e.as_str().to_owned(),
            epsilon,
        );
        pol.decidir(&rasgos.vector_crudo(), tarea, paso)
    }

    fn puntuar_candidatos(
        &self,
        cabeza: Cabeza,
        candidatos: &[CandidatoPuntaje],
        umbral_regla: f64,
    ) -> ResultadoPuntuacion {
        if self.almacen.solo_registrar || !self.activar_capa {
            return NucleoReglas::nuevo().puntuar_candidatos(cabeza, candidatos, umbral_regla);
        }
        let modelo = self
            .almacen
            .cargar_puntuador(cabeza, &self.modelo_llm)
            .ok()
            .flatten();
        let usa_modelo = modelo.is_some();
        let umbral = modelo.as_ref().map_or(umbral_regla, |m| m.umbral);
        let puntuador = PuntuadorModelo::nuevo(modelo, umbral_regla);
        ResultadoPuntuacion {
            version: puntuador.version().to_owned(),
            puntajes: puntuador.puntuar(candidatos),
            usa_modelo,
            umbral,
        }
    }

    fn planificar_latente(
        &self,
        rasgos: &RasgosPaso,
        capacidades: &CapacidadesMotor,
    ) -> PerfilLatente {
        if self.almacen.solo_registrar {
            return PerfilLatente::vacio();
        }
        self.latente.planificar(rasgos, capacidades)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn rasgos_aplican_log1p_a_conteos_y_acotan_proporciones() {
        let r = RasgosPaso {
            errores_abiertos: 100.0,
            intentos_mismo_error: 3.0,
            pruebas_fallan: 0.0,
            cambios_sin_comprobar: 7.0,
            repeticiones_6: 4.0,
            cortes_6: 1.0,
            rechazos_cierre: 2.0,
            fraccion_pasos: 1.5,
            ultima_fallo: 1.0,
            nunca_comprobo: -0.2,
        };
        let v = r.vector_escalado();
        assert!((v[0] - 101.0f64.ln()).abs() < 1e-9);
        assert!((v[1] - 4.0f64.ln()).abs() < 1e-9);
        assert_eq!(v[2], 0.0);
        assert_eq!(v[7], 1.0);
        assert_eq!(v[8], 1.0);
        assert_eq!(v[9], 0.0);
    }

    #[test]
    fn prior_comun_conserva_brazo_con_menos_de_30_filas() {
        let mut datos = Vec::new();
        for i in 0..180 {
            let intentos = f64::from(i % 4);
            let r = RasgosPaso {
                errores_abiertos: if intentos > 0.0 { 2.0 } else { 0.0 },
                intentos_mismo_error: intentos,
                ..Default::default()
            };
            let accion = if i < 10 {
                "256"
            } else {
                match i % 3 {
                    0 => "512",
                    1 => "1024",
                    _ => "2048",
                }
            };
            let bien = if intentos >= 2.0 {
                accion == "2048"
            } else {
                accion == "256" || accion == "512"
            };
            datos.push(FilaDiscreta {
                tarea: format!("t{}", i % 6),
                x: r.vector_crudo().to_vec(),
                accion: accion.to_owned(),
                prob: 0.25,
                recompensa: if bien { 1.0 } else { 0.0 },
            });
        }
        let m = entrenar_discreto(
            Cabeza::AccionesTope,
            "v1",
            &RasgosPaso::nombres(),
            &["256", "512", "1024", "2048"],
            &datos,
        );
        // Ningún brazo (ni 256 con 10 filas) se cae del modelo.
        assert_eq!(m.pesos.len(), 4);
        assert!(m.pesos.contains_key("256"));
        assert!(m.prior_comun.is_some());
    }

    #[test]
    fn snips_kfold_premia_mejora_real_y_rechaza_ruido() {
        let mut datos = Vec::new();
        for t in 0..8 {
            for s in 0..40 {
                let tarea = format!("tarea-{t}");
                let errores = if s % 2 == 0 { 3.0 } else { 0.0 };
                let intentos = if errores > 0.0 { 3.0 } else { 0.0 };
                let r = RasgosPaso {
                    errores_abiertos: errores,
                    intentos_mismo_error: intentos,
                    ..Default::default()
                };
                let tope = TOPES[(s / 2) % 4];
                let recompensa = if errores > 0.0 {
                    if tope == 2048 { 1.0 } else { 0.1 }
                } else if tope == 256 {
                    1.0
                } else {
                    0.2
                };
                datos.push(FilaDiscreta {
                    tarea,
                    x: r.vector_crudo().to_vec(),
                    accion: tope.to_string(),
                    prob: 0.25,
                    recompensa,
                });
            }
        }
        let ev = evaluar_snips_kfold(
            Cabeza::AccionesTope,
            &RasgosPaso::nombres(),
            &["256", "512", "1024", "2048"],
            &datos,
            |_| "512".to_owned(),
        )
        .expect("evaluación válida");
        assert_eq!(ev.folds, 5);
        assert!(
            ev.valor_nuevo > ev.valor_actual + 0.3,
            "nuevo={} actual={}",
            ev.valor_nuevo,
            ev.valor_actual
        );
        assert!(ev.soporte_efectivo >= 15.0);

        // Con recompensa constante (sin señal real), la mejora no supera el margen.
        let ruido: Vec<FilaDiscreta> = datos
            .into_iter()
            .map(|mut f| {
                f.recompensa = 0.5;
                f
            })
            .collect();
        let ev_ruido = evaluar_snips_kfold(
            Cabeza::AccionesTope,
            &RasgosPaso::nombres(),
            &["256", "512", "1024", "2048"],
            &ruido,
            |_| "512".to_owned(),
        )
        .expect("evaluación ruido");
        assert!((ev_ruido.valor_nuevo - ev_ruido.valor_actual).abs() < 1e-6);
    }

    #[test]
    fn puntuador_kfold_mejora_auc_pr_y_ndcg_sobre_regla_inversa() {
        let mut datos = Vec::new();
        for t in 0..10 {
            for c in 0..12 {
                let util = c < 3;
                let x = if util {
                    vec![0.9, 1.0, 0.0]
                } else {
                    vec![0.1, 0.0, 1.0]
                };
                datos.push(FilaCandidato {
                    tarea: format!("t{t}"),
                    grupo: format!("t{t}:0"),
                    id: format!("c{c}"),
                    x,
                    etiqueta: if util { 1.0 } else { 0.0 },
                    // Regla mala a propósito (invierte el orden) para confirmar que el modelo gana.
                    score_regla: if util { 0.1 } else { 0.9 },
                });
            }
        }
        let ev_pr =
            evaluar_puntuador_kfold(Cabeza::MemoriaEscribir, &["f0", "f1", "f2"], &datos, None)
                .expect("auc-pr");
        assert!(ev_pr.valor_nuevo > ev_pr.valor_actual + 0.5, "{ev_pr:?}");

        let ev_ndcg =
            evaluar_puntuador_kfold(Cabeza::MemoriaRecuperar, &["f0", "f1", "f2"], &datos, None)
                .expect("ndcg");
        assert!(
            ev_ndcg.valor_nuevo > ev_ndcg.valor_actual + 0.4,
            "{ev_ndcg:?}"
        );
    }

    #[test]
    fn contadores_por_cabeza_sobreviven_al_reinicio_del_disparador_global() {
        let dir = tempdir().unwrap();
        let almacen = AlmacenNucleo::nuevo(dir.path());
        // 5 tareas con 10 muestras en estrategia (mínimo 100 muestras / 10 tareas) y 40 muestras en tope
        // (mínimo 200 muestras / 5 tareas): al llegar la tarea 5 se dispara el ciclo global,
        // tope entrena y reinicia sus contadores, pero estrategia CONSERVA sus 50 muestras y 5 tareas.
        for t in 0..5 {
            let mut discretas = BTreeMap::new();
            let filas_tope: Vec<FilaDiscreta> = (0..40)
                .map(|i| FilaDiscreta {
                    tarea: format!("t{t}"),
                    x: RasgosPaso::default().vector_crudo().to_vec(),
                    accion: TOPES[i % 4].to_string(),
                    prob: 0.25,
                    recompensa: 0.5,
                })
                .collect();
            let filas_est: Vec<FilaDiscreta> = (0..10)
                .map(|i| FilaDiscreta {
                    tarea: format!("t{t}"),
                    x: RasgosPaso::default().vector_crudo().to_vec(),
                    accion: ESTRATEGIAS[i % 4].as_str().to_owned(),
                    prob: 0.25,
                    recompensa: 0.5,
                })
                .collect();
            discretas.insert(Cabeza::AccionesTope, filas_tope);
            discretas.insert(Cabeza::AccionesEstrategia, filas_est);
            let inf = almacen
                .cerrar_tarea(&CierreTareaNucleo {
                    tarea: format!("t{t}"),
                    modelo: "modelo-local-v5".into(),
                    fallos: 1,
                    discretas,
                    ..Default::default()
                })
                .unwrap()
                .unwrap();
            if t == 4 {
                assert!(inf.disparador_activado);
                let inf_tope = inf
                    .cabezas
                    .iter()
                    .find(|c| c.cabeza == "acciones.tope")
                    .unwrap();
                let inf_est = inf
                    .cabezas
                    .iter()
                    .find(|c| c.cabeza == "acciones.estrategia")
                    .unwrap();
                assert!(inf_tope.entrenado.is_some());
                assert_eq!(inf_tope.muestras_acumuladas, 0);
                assert_eq!(inf_tope.tareas_acumuladas, 0);
                assert!(inf_est.entrenado.is_none());
                assert_eq!(inf_est.muestras_acumuladas, 50);
                assert_eq!(inf_est.tareas_acumuladas, 5);
            }
        }
    }

    #[test]
    fn herencia_de_modelo_en_prueba_y_reversa_automatica_por_cabeza() {
        let dir = tempdir().unwrap();
        let almacen = AlmacenNucleo::nuevo(dir.path());
        let origen = ModeloDiscreto {
            cabeza: Cabeza::AccionesTope.nombre().into(),
            version: "acciones_tope-v1".into(),
            rasgos: RasgosPaso::nombres()
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            pesos: BTreeMap::from([("512".into(), vec![0.0; 11])]),
            prior_comun: Some(vec![0.0; 11]),
            varianza_diag: BTreeMap::new(),
            beta_ucb: 0.0,
            exploracion: Some(0.05),
            escalado: true,
            heredado_de: None,
        };
        let ruta_a = almacen.ruta_modelo(Cabeza::AccionesTope, "modelo-a");
        std::fs::create_dir_all(ruta_a.parent().unwrap()).unwrap();
        std::fs::write(&ruta_a, serde_json::to_vec_pretty(&origen).unwrap()).unwrap();

        // Modelo B hereda en prueba el modelo de A (con exploración >= 0.10).
        let heredado = almacen
            .cargar_discreto(Cabeza::AccionesTope, "modelo-b")
            .unwrap()
            .expect("heredado");
        assert_eq!(heredado.heredado_de.as_deref(), Some("modelo-a"));
        assert!(heredado.exploracion.unwrap_or(0.0) >= 0.10);

        // Modo solo_registrar ignora modelos en disco y no promueve nada.
        let almacen_reg = almacen.clone().con_solo_registrar(true);
        assert!(
            almacen_reg
                .cargar_discreto(Cabeza::AccionesTope, "modelo-b")
                .unwrap()
                .is_none()
        );

        // Simular una promoción activa con `.prev.json` y 3 tareas degradadas -> reversa automática.
        let prev = ModeloDiscreto {
            version: "acciones_tope-v0-prev".into(),
            ..origen.clone()
        };
        std::fs::write(
            almacen.ruta_modelo_prev(Cabeza::AccionesTope, "modelo-a"),
            serde_json::to_vec_pretty(&prev).unwrap(),
        )
        .unwrap();
        let mut ciclo = almacen.cargar_ciclo();
        ciclo.cabezas.insert(
            AlmacenNucleo::clave_estado_cabeza(Cabeza::AccionesTope, "modelo-a"),
            EstadoCabeza {
                versiones: 1,
                version_activa: Some("acciones_tope-v1".into()),
                metrica_promocion: Some(0.80),
                ..Default::default()
            },
        );
        almacen.guardar_ciclo(&ciclo).unwrap();

        let mut revertida = None;
        for i in 0..3 {
            let inf = almacen
                .cerrar_tarea(&CierreTareaNucleo {
                    tarea: format!("rev-{i}"),
                    modelo: "modelo-a".into(),
                    metricas_tarea: BTreeMap::from([(Cabeza::AccionesTope, 0.40)]),
                    ..Default::default()
                })
                .unwrap()
                .unwrap();
            let c = inf
                .cabezas
                .iter()
                .find(|c| c.cabeza == "acciones.tope")
                .unwrap();
            if c.revertida.is_some() {
                revertida = c.revertida.clone();
            }
        }
        assert_eq!(revertida.as_deref(), Some("acciones_tope-v1"));
        let restaurado: ModeloDiscreto =
            serde_json::from_slice(&std::fs::read(&ruta_a).unwrap()).unwrap();
        assert_eq!(restaurado.version, "acciones_tope-v0-prev");
    }

    #[test]
    fn anonimizador_elimina_rutas_personales_y_seleccion_respeta_presupuesto() {
        let s = anonimizar_texto(
            "error en /home/edo/ai/proyecto/src/main.rs y /Users/alice/tmp/a.py",
            Some(Path::new("/home/edo/ai/proyecto")),
        );
        assert!(!s.contains("/home/edo"), "{s}");
        assert!(!s.contains("/Users/alice"), "{s}");
        assert!(s.contains("./src/main.rs"), "{s}");

        let mut puntajes = vec![
            Puntaje {
                id: "a".into(),
                score: 0.9,
                elegido: false,
                prob: 1.0,
            },
            Puntaje {
                id: "b".into(),
                score: 0.8,
                elegido: false,
                prob: 1.0,
            },
            Puntaje {
                id: "c".into(),
                score: 0.7,
                elegido: false,
                prob: 1.0,
            },
        ];
        let elegidos = seleccionar_bajo_presupuesto(&mut puntajes, &[10, 25, 10], 2, 20);
        assert_eq!(elegidos, vec![0, 2]);
        assert!(puntajes[0].elegido);
        assert!(!puntajes[1].elegido);
        assert!(puntajes[2].elegido);
    }

    #[test]
    fn cache_en_memoria_reutiliza_y_recarga_al_cambiar_archivo() {
        let dir = tempdir().unwrap();
        let ruta = dir.path().join("modelo-acciones_tope.json");
        let m1 = ModeloDiscreto {
            cabeza: Cabeza::AccionesTope.nombre().into(),
            version: "v1".into(),
            rasgos: RasgosPaso::nombres()
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            pesos: BTreeMap::from([("512".into(), vec![0.0; 11])]),
            prior_comun: Some(vec![0.0; 11]),
            varianza_diag: BTreeMap::new(),
            beta_ucb: 0.0,
            exploracion: Some(0.0),
            escalado: true,
            heredado_de: None,
        };
        std::fs::write(&ruta, serde_json::to_vec_pretty(&m1).unwrap()).unwrap();
        let a = cargar_discreto_en_cache(&ruta).unwrap().unwrap();
        let b = cargar_discreto_en_cache(&ruta).unwrap().unwrap();
        assert!(Arc::ptr_eq(&a, &b));

        let m2 = ModeloDiscreto {
            version: "v2-actualizado".into(),
            ..m1
        };
        std::fs::write(&ruta, serde_json::to_vec_pretty(&m2).unwrap()).unwrap();
        let c = cargar_discreto_en_cache(&ruta).unwrap().unwrap();
        assert_eq!(c.version, "v2-actualizado");
        assert!(!Arc::ptr_eq(&a, &c));
    }

    #[test]
    fn fachada_oop_nucleo_es_intercambiable_via_dyn() {
        let dir = tempdir().unwrap();
        let almacen = AlmacenNucleo::nuevo(dir.path());
        let reg: Arc<dyn Nucleo> = Arc::new(NucleoSoloRegistrar);
        let reglas: Arc<dyn Nucleo> = Arc::new(NucleoReglas::nuevo());
        let aprendido: Arc<dyn Nucleo> = Arc::new(
            NucleoAprendido::nuevo(almacen, "caveling-2-mini", true).con_exploracion(Some(0.0)),
        );
        let r = RasgosPaso {
            errores_abiertos: 1.0,
            intentos_mismo_error: 2.0,
            ..Default::default()
        };
        assert!(reg.solo_registrar());
        assert!(!reglas.solo_registrar());
        assert_eq!(reg.decidir_tope(&r, "t", 0).accion, 2048);
        assert_eq!(reglas.decidir_tope(&r, "t", 0).accion, 2048);
        assert_eq!(aprendido.decidir_tope(&r, "t", 0).accion, 2048);
        assert_eq!(
            aprendido.decidir_estrategia(&r, true, "t", 0).accion,
            Estrategia::Compilar
        );
        assert_eq!(
            aprendido.decidir_estrategia(&r, false, "t", 0).accion,
            Estrategia::Seguir
        );
        let res = aprendido.puntuar_candidatos(
            Cabeza::MemoriaEscribir,
            &[CandidatoPuntaje {
                id: "k".into(),
                rasgos: vec![1.0],
                costo: 10,
                score_regla: 1.0,
            }],
            0.5,
        );
        assert!(!res.usa_modelo);
        assert!(res.puntajes[0].elegido);
    }

    #[test]
    fn decaimiento_temporal_y_linucb_favorecen_recencia_e_incertidumbre() {
        let pesos = pesos_temporales_por_tarea(&["t0", "t0", "t1", "t2", "t3"], 0.90);
        assert!((pesos["t3"] - 1.0).abs() < 1e-9);
        assert!((pesos["t2"] - 0.90).abs() < 1e-9);
        assert!(pesos["t3"] > pesos["t0"]);

        // Brazo 512 con muchas observaciones vs brazo 256 con solo 2: 256 debe tener mayor incertidumbre LinUCB.
        let mut datos = Vec::new();
        for i in 0..80 {
            datos.push(FilaDiscreta {
                tarea: format!("t{}", i % 8),
                x: RasgosPaso::default().vector_crudo().to_vec(),
                accion: if i < 2 { "256" } else { "512" }.into(),
                prob: 0.5,
                recompensa: 0.6,
            });
        }
        let m = entrenar_discreto(
            Cabeza::AccionesTope,
            "v1",
            &RasgosPaso::nombres(),
            &["256", "512", "1024", "2048"],
            &datos,
        );
        let x0 = RasgosPaso::default().vector_crudo();
        let inc_256 = m.incertidumbre_clave("256", &x0);
        let inc_512 = m.incertidumbre_clave("512", &x0);
        assert!(inc_256 > inc_512, "inc_256={inc_256} vs inc_512={inc_512}");
    }

    #[test]
    fn ciclo_separa_modelos_y_reversa_puntuador_usa_metrica_homogenea() -> Result<()> {
        let dir = tempdir()?;
        let almacen = AlmacenNucleo::nuevo(dir.path());
        // 1. Dos modelos distintos acumulan contadores independientes en cabezas de alcance Modelo.
        let fila = |t: &str| FilaDiscreta {
            tarea: t.into(),
            x: RasgosPaso::default().vector_crudo().to_vec(),
            accion: "512".into(),
            prob: 1.0,
            recompensa: 0.8,
        };
        let _ = almacen.cerrar_tarea(&CierreTareaNucleo {
            tarea: "t-a".into(),
            modelo: "modelo-a".into(),
            discretas: BTreeMap::from([(Cabeza::AccionesTope, vec![fila("t-a"); 5])]),
            ..Default::default()
        })?;
        let inf_b = almacen
            .cerrar_tarea(&CierreTareaNucleo {
                tarea: "t-b".into(),
                modelo: "modelo-b".into(),
                discretas: BTreeMap::from([(Cabeza::AccionesTope, vec![fila("t-b"); 2])]),
                ..Default::default()
            })?
            .unwrap();
        let tope_b = inf_b
            .cabezas
            .iter()
            .find(|c| c.cabeza == "acciones.tope")
            .unwrap();
        assert_eq!(
            tope_b.muestras_acumuladas, 2,
            "modelo-b no debe heredar muestras de modelo-a"
        );

        // 2. Un puntuador promovido con NDCG@5 = 1.0 y solo 15% de etiquetas positivas NO debe
        //    revertirse falsamente por comparar NDCG@5 (1.0) contra fracción de etiquetas (0.15).
        let puntuador = ModeloPuntuador {
            cabeza: Cabeza::MemoriaRecuperar.nombre().into(),
            version: "memoria_recuperar-v1".into(),
            rasgos: vec!["f0".into(), "f1".into()],
            pesos: vec![4.0, 0.0, -2.0],
            umbral: 0.5,
        };
        let ruta_m = almacen.ruta_modelo(Cabeza::MemoriaRecuperar, "modelo-a");
        std::fs::create_dir_all(ruta_m.parent().unwrap())?;
        std::fs::write(&ruta_m, serde_json::to_vec_pretty(&puntuador)?)?;
        let mut ciclo = almacen.cargar_ciclo();
        ciclo.cabezas.insert(
            AlmacenNucleo::clave_estado_cabeza(Cabeza::MemoriaRecuperar, "modelo-a"),
            EstadoCabeza {
                versiones: 1,
                version_activa: Some("memoria_recuperar-v1".into()),
                metrica_promocion: Some(0.95),
                ..Default::default()
            },
        );
        almacen.guardar_ciclo(&ciclo)?;

        for i in 0..4 {
            // 1 positivo (x[0]=1.0 -> score alto) y 6 negativos (x[0]=0.0 -> score bajo): NDCG@5 = 1.0,
            // aunque la fracción de positivos sea apenas 1/7 = 0.14.
            let mut cands = vec![FilaCandidato {
                tarea: format!("rec-{i}"),
                grupo: format!("g-{i}"),
                id: "pos".into(),
                x: vec![1.0, 0.0],
                etiqueta: 1.0,
                score_regla: 0.1,
            }];
            for j in 0..6 {
                cands.push(FilaCandidato {
                    tarea: format!("rec-{i}"),
                    grupo: format!("g-{i}"),
                    id: format!("neg-{j}"),
                    x: vec![0.0, 0.0],
                    etiqueta: 0.0,
                    score_regla: 0.9,
                });
            }
            let inf = almacen
                .cerrar_tarea(&CierreTareaNucleo {
                    tarea: format!("rec-{i}"),
                    modelo: "modelo-a".into(),
                    candidatos: BTreeMap::from([(Cabeza::MemoriaRecuperar, cands)]),
                    metricas_tarea: BTreeMap::from([(Cabeza::MemoriaRecuperar, 1.0 / 7.0)]),
                    ..Default::default()
                })?
                .unwrap();
            let rec = inf
                .cabezas
                .iter()
                .find(|c| c.cabeza == "memoria.recuperar")
                .unwrap();
            assert!(
                rec.revertida.is_none(),
                "no debe revertir cuando NDCG@5=1.0: {rec:?}"
            );
        }
        Ok(())
    }
}
