//! Automejora del harness en sandbox aislado con Bubblewrap (`bwrap`), evaluación multi-harness,
//! juez frontera OOP y penalización proporcional acotada de velocidad/costo.
//!
//! Principios de seguridad e ingeniería:
//! 1. Ningún parche candidato toca el árbol vivo ni `target/release`: se copia el código fuente a un
//!    directorio temporal aislado (`SandboxEvolucion`) y tanto `patch` como `cargo check`/`test`
//!    corren estrictamente dentro de `bwrap --unshare-all` (sin red, sin `$HOME`, sin credenciales,
//!    escribiendo únicamente en `/work` y `/target`). Si `bwrap` no está disponible, falla cerrado.
//! 2. La función objetivo combina éxito objetivo + juez frontera con penalización logarítmica
//!    acotada de latencia y tokens, evitando tanto los puntajes negativos de restas lineales como
//!    las mejoras marginales que multiplican tiempo/costo.
//! 3. La compuerta de promoción exige: compilar + pasar pruebas + mejorar sobre la base + cero
//!    regresión en familias reservadas + comparativa explícita contra otros harnesses de referencia
//!    evaluados sobre el mismo modelo (p. ej. `caveling-2-mini`).

use crate::{
    motor::{Futuro, Motor, Solicitud},
    tipos::{ahora, cortar},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::Write,
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tempfile::TempDir;
use tokio::{process::Command, time::timeout};

// ---------------------------------------------------------------------------
// 1. Función objetivo matemática: éxito + juez + velocidad/costo acotado
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigPuntuacion {
    /// Peso del verificador objetivo (tests/contrato), p. ej. 0.65.
    pub peso_exito: f64,
    /// Peso del juez de calidad (modelo frontera), p. ej. 0.35.
    pub peso_juez: f64,
    /// Sensibilidad a la razón de tiempo `r_T = T_cand / T_base`.
    pub lambda_tiempo: f64,
    /// Sensibilidad a la razón de costo/tokens `r_C = C_cand / C_base`.
    pub lambda_costo: f64,
    /// Si es `true`, premia mejoras de velocidad/costo hasta el tope `min_ln_bono` (ideal para
    /// acelerar Caveling en producción). Si es `false`, aplica solo penalización cuando empeora.
    pub permitir_bono_velocidad: bool,
    /// Cota inferior de `ln(r)` para el bono de velocidad (por defecto `-0.5`, ~1.25x máximo).
    pub min_ln_bono: f64,
    /// Cota superior de `ln(r)` para evitar subdesbordamientos extremos (por defecto `4.0`).
    pub max_ln_penalizacion: f64,
    /// Mejora mínima de puntaje final sobre la base para promover.
    pub margen_minimo: f64,
    /// Regresión máxima tolerada en cualquier familia reservada.
    pub max_regresion_familia: f64,
    /// Tolerancia al comparar el candidato contra otros harnesses de referencia.
    pub tolerancia_referencia: f64,
    /// Exigir que el candidato no quede por debajo de los harnesses de referencia.
    pub exigir_paridad_referencias: bool,
}

impl Default for ConfigPuntuacion {
    fn default() -> Self {
        Self {
            peso_exito: 0.65,
            peso_juez: 0.35,
            lambda_tiempo: 0.25,
            lambda_costo: 0.20,
            permitir_bono_velocidad: true,
            min_ln_bono: -0.5,
            max_ln_penalizacion: 4.0,
            margen_minimo: 0.01,
            max_regresion_familia: 0.02,
            tolerancia_referencia: 0.01,
            exigir_paridad_referencias: false,
        }
    }
}

impl ConfigPuntuacion {
    /// Variante estrictamente penalizadora (sin bono por velocidad):
    /// `P = S / (1 + lambda_T * max(0, ln r_T) + lambda_C * max(0, ln r_C))`.
    pub fn solo_penalizacion() -> Self {
        Self {
            permitir_bono_velocidad: false,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricaFamilia {
    pub exito: f64,
    pub calidad_juez: f64,
    pub tiempo_ms: f64,
    pub tokens: f64,
    #[serde(default = "uno_usize")]
    pub casos: usize,
}

fn uno_usize() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricaHarness {
    pub harness: String,
    pub modelo: String,
    pub exito: f64,
    pub calidad_juez: f64,
    pub tiempo_ms: f64,
    pub tokens: f64,
    #[serde(default)]
    pub por_familia: BTreeMap<String, MetricaFamilia>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PuntajeEvolucion {
    pub harness: String,
    pub calidad_combinada: f64,
    pub razon_tiempo: f64,
    pub razon_costo: f64,
    pub factor_eficiencia: f64,
    pub puntaje_final: f64,
}

pub fn calidad_combinada(exito: f64, calidad_juez: f64, cfg: &ConfigPuntuacion) -> f64 {
    if !exito.is_finite() || !calidad_juez.is_finite() {
        return 0.0;
    }
    let we = if cfg.peso_exito.is_finite() {
        cfg.peso_exito.max(0.0)
    } else {
        0.0
    };
    let wj = if cfg.peso_juez.is_finite() {
        cfg.peso_juez.max(0.0)
    } else {
        0.0
    };
    let suma = we + wj;
    if suma <= f64::EPSILON {
        return exito.clamp(0.0, 1.0);
    }
    ((we * exito.clamp(0.0, 1.0) + wj * calidad_juez.clamp(0.0, 1.0)) / suma).clamp(0.0, 1.0)
}

fn metrica_finita(m: &MetricaHarness) -> bool {
    m.exito.is_finite()
        && m.calidad_juez.is_finite()
        && m.tiempo_ms.is_finite()
        && m.tokens.is_finite()
}

/// Calcula el puntaje final de `medido` relativo a los tiempos y tokens de `base`.
/// Garantiza `puntaje_final >= 0.0` y acota la influencia de velocidad/costo (fail-closed ante NaN/Inf).
pub fn calcular_puntaje(
    medido: &MetricaHarness,
    base: &MetricaHarness,
    cfg: &ConfigPuntuacion,
) -> PuntajeEvolucion {
    if !metrica_finita(medido) || !metrica_finita(base) {
        return PuntajeEvolucion {
            harness: medido.harness.clone(),
            calidad_combinada: 0.0,
            razon_tiempo: 1.0,
            razon_costo: 1.0,
            factor_eficiencia: 0.0,
            puntaje_final: 0.0,
        };
    }
    let s = calidad_combinada(medido.exito, medido.calidad_juez, cfg);
    let t_base = base.tiempo_ms.max(1.0);
    let c_base = base.tokens.max(1.0);
    let r_t = (medido.tiempo_ms.max(1.0) / t_base).max(1e-6);
    let r_c = (medido.tokens.max(1.0) / c_base).max(1e-6);
    let ln_t = r_t.ln();
    let ln_c = r_c.ln();

    let factor_eficiencia = if cfg.permitir_bono_velocidad {
        let min_b = cfg.min_ln_bono.min(0.0);
        let max_p = cfg.max_ln_penalizacion.max(0.0);
        let pen = cfg.lambda_tiempo.max(0.0) * ln_t.clamp(min_b, max_p)
            + cfg.lambda_costo.max(0.0) * ln_c.clamp(min_b, max_p);
        (-pen).exp()
    } else {
        let max_p = cfg.max_ln_penalizacion.max(0.0);
        let denom = 1.0
            + cfg.lambda_tiempo.max(0.0) * ln_t.clamp(0.0, max_p)
            + cfg.lambda_costo.max(0.0) * ln_c.clamp(0.0, max_p);
        1.0 / denom
    };

    PuntajeEvolucion {
        harness: medido.harness.clone(),
        calidad_combinada: s,
        razon_tiempo: r_t,
        razon_costo: r_c,
        factor_eficiencia,
        puntaje_final: (s * factor_eficiencia).max(0.0),
    }
}

/// Contrato polimórfico del objetivo de evolución: puntaje final de `medido` relativo a `base` (2026-12-06).
pub trait ObjetivoEvolucion: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn puntuar(&self, medido: &MetricaHarness, base: &MetricaHarness) -> PuntajeEvolucion;
}

/// La fórmula original ([`calcular_puntaje`]); con `permitir_bono_velocidad` un candidato más rápido puede compensar
/// una caída de calidad (hasta ×exp(0,125) ≈ 1,133).
pub struct ObjetivoLegado(pub ConfigPuntuacion);

impl ObjetivoEvolucion for ObjetivoLegado {
    fn nombre(&self) -> &'static str {
        "legado"
    }
    fn puntuar(&self, medido: &MetricaHarness, base: &MetricaHarness) -> PuntajeEvolucion {
        calcular_puntaje(medido, base, &self.0)
    }
}

/// Objetivo asimétrico: la velocidad nunca rescata una pérdida de calidad y el costo extra siempre paga.
///   P = S · exp(−λ_T · max(0, ln r_T) − λ_C · max(0, ln r_C)) + β · 1[S ≥ S_base] · min(0,5, max(0, −ln r_T))
/// Propiedad (demostrada): si S < S_base, el bono es 0 y el factor ≤ 1, así que P ≤ S < S_base = P(base).
/// `r_C` es el costo relativo (tokens; en las A/B del harness, llamadas). Verificado en scripts/test_ab_secuencial.py.
pub struct ObjetivoAsimetrico {
    pub cfg: ConfigPuntuacion,
    pub beta_eficiencia: f64,
}

impl Default for ObjetivoAsimetrico {
    fn default() -> Self {
        Self {
            cfg: ConfigPuntuacion::default(),
            beta_eficiencia: 0.04,
        }
    }
}

impl ObjetivoEvolucion for ObjetivoAsimetrico {
    fn nombre(&self) -> &'static str {
        "asimetrico"
    }
    fn puntuar(&self, medido: &MetricaHarness, base: &MetricaHarness) -> PuntajeEvolucion {
        if !metrica_finita(medido) || !metrica_finita(base) {
            return PuntajeEvolucion {
                harness: medido.harness.clone(),
                calidad_combinada: 0.0,
                razon_tiempo: 1.0,
                razon_costo: 1.0,
                factor_eficiencia: 0.0,
                puntaje_final: 0.0,
            };
        }
        let s = calidad_combinada(medido.exito, medido.calidad_juez, &self.cfg);
        let s_base = calidad_combinada(base.exito, base.calidad_juez, &self.cfg);
        let r_t = (medido.tiempo_ms.max(1.0) / base.tiempo_ms.max(1.0)).max(1e-6);
        let r_c = (medido.tokens.max(1.0) / base.tokens.max(1.0)).max(1e-6);
        let max_p = self.cfg.max_ln_penalizacion.max(0.0);
        let factor = (-(self.cfg.lambda_tiempo.max(0.0) * r_t.ln().clamp(0.0, max_p)
            + self.cfg.lambda_costo.max(0.0) * r_c.ln().clamp(0.0, max_p)))
        .exp();
        let bono = if s >= s_base {
            self.beta_eficiencia.max(0.0) * (-r_t.ln()).clamp(0.0, 0.5)
        } else {
            0.0
        };
        PuntajeEvolucion {
            harness: medido.harness.clone(),
            calidad_combinada: s,
            razon_tiempo: r_t,
            razon_costo: r_c,
            factor_eficiencia: factor,
            puntaje_final: (s * factor + bono).max(0.0),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Compuerta de promoción multi-harness con no-regresión por familia
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VeredictoEvolucion {
    Promover,
    Descartar,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResultadoSandbox {
    pub compila: bool,
    pub pruebas_ok: bool,
    pub huella_parche: String,
    pub duracion_ms: u64,
    pub resumen: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictamenEvolucion {
    pub veredicto: VeredictoEvolucion,
    pub puntaje_base: PuntajeEvolucion,
    pub puntaje_candidato: PuntajeEvolucion,
    pub delta_puntaje: f64,
    pub tabla_comparativa: Vec<PuntajeEvolucion>,
    pub regresiones_familia: Vec<String>,
    pub motivos: Vec<String>,
    pub sandbox: ResultadoSandbox,
}

pub fn evaluar_candidato(
    base: &MetricaHarness,
    candidato: &MetricaHarness,
    referencias: &[MetricaHarness],
    sandbox: ResultadoSandbox,
    cfg: &ConfigPuntuacion,
) -> DictamenEvolucion {
    let p_base = calcular_puntaje(base, base, cfg);
    let p_cand = calcular_puntaje(candidato, base, cfg);
    let delta = p_cand.puntaje_final - p_base.puntaje_final;

    let mut tabla = Vec::with_capacity(2 + referencias.len());
    tabla.push(p_base.clone());
    tabla.push(p_cand.clone());
    for r in referencias {
        tabla.push(calcular_puntaje(r, base, cfg));
    }
    tabla.sort_by(|a, b| {
        b.puntaje_final
            .total_cmp(&a.puntaje_final)
            .then_with(|| a.harness.cmp(&b.harness))
    });

    let mut motivos = Vec::new();
    let mut regresiones_familia = Vec::new();

    if !metrica_finita(base) {
        motivos.push("las métricas de la base contienen valores no finitos (NaN/Inf)".to_owned());
    }
    if !metrica_finita(candidato) {
        motivos
            .push("las métricas del candidato contienen valores no finitos (NaN/Inf)".to_owned());
    }
    if !sandbox.compila {
        motivos.push("el parche candidato no compila en el sandbox".to_owned());
    }
    if !sandbox.pruebas_ok {
        motivos.push("el parche candidato falló las pruebas en el sandbox".to_owned());
    }
    if !delta.is_finite() || delta < cfg.margen_minimo {
        motivos.push(format!(
            "mejora insuficiente sobre la base: candidato={:.4} vs base={:.4} (delta={:+.4}, mínimo={:.4})",
            p_cand.puntaje_final, p_base.puntaje_final, delta, cfg.margen_minimo
        ));
    }

    // Comprobación de no-regresión en familias reservadas (fail-closed si falta alguna o tiene NaN/Inf).
    for (familia, m_base) in &base.por_familia {
        if let Some(m_cand) = candidato.por_familia.get(familia) {
            if !m_base.exito.is_finite()
                || !m_base.calidad_juez.is_finite()
                || !m_cand.exito.is_finite()
                || !m_cand.calidad_juez.is_finite()
            {
                let detalle = format!("familia '{familia}' tiene métricas no finitas");
                regresiones_familia.push(detalle.clone());
                motivos.push(detalle);
                continue;
            }
            let s_base = calidad_combinada(m_base.exito, m_base.calidad_juez, cfg);
            let s_cand = calidad_combinada(m_cand.exito, m_cand.calidad_juez, cfg);
            if s_cand + cfg.max_regresion_familia < s_base {
                let detalle = format!(
                    "familia '{familia}' bajó en calidad ({:.3} -> {:.3})",
                    s_base, s_cand
                );
                regresiones_familia.push(detalle.clone());
                motivos.push(detalle);
            } else if m_cand.exito + cfg.max_regresion_familia < m_base.exito {
                let detalle = format!(
                    "familia '{familia}' bajó en éxito ({:.3} -> {:.3})",
                    m_base.exito, m_cand.exito
                );
                regresiones_familia.push(detalle.clone());
                motivos.push(detalle);
            }
        } else {
            let detalle = format!("familia '{familia}' ausente en las métricas del candidato");
            regresiones_familia.push(detalle.clone());
            motivos.push(detalle);
        }
    }

    // Comparación opcional frente a otros harnesses sobre el mismo modelo.
    if cfg.exigir_paridad_referencias {
        for r in referencias {
            let p_ref = calcular_puntaje(r, base, cfg);
            if p_cand.puntaje_final + cfg.tolerancia_referencia < p_ref.puntaje_final {
                motivos.push(format!(
                    "por debajo del harness de referencia '{}': candidato={:.4} vs ref={:.4}",
                    r.harness, p_cand.puntaje_final, p_ref.puntaje_final
                ));
            }
        }
    }

    let veredicto = if motivos.is_empty() {
        VeredictoEvolucion::Promover
    } else {
        VeredictoEvolucion::Descartar
    };

    DictamenEvolucion {
        veredicto,
        puntaje_base: p_base,
        puntaje_candidato: p_cand,
        delta_puntaje: delta,
        tabla_comparativa: tabla,
        regresiones_familia,
        motivos,
        sandbox,
    }
}

// ---------------------------------------------------------------------------
// 3. Juez frontera OOP (`JuezFrontera`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluacionCaso {
    pub tarea: String,
    pub especificacion: String,
    pub salida_candidato: String,
    pub exito_verificador: bool,
    pub tiempo_ms: u64,
    pub tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VeredictoJuez {
    pub puntaje: f64,
    pub motivo: String,
    pub juez: String,
}

/// Contrato polimórfico de evaluación cualitativa (juez determinista o modelo frontera).
pub trait JuezFrontera: Send + Sync {
    fn nombre(&self) -> &str;
    fn evaluar<'a>(&'a self, caso: &'a EvaluacionCaso) -> Futuro<'a, VeredictoJuez>;
}

/// Juez determinista sin red: útil para pruebas offline o respaldo rápido.
pub struct JuezDeterminista;

impl JuezFrontera for JuezDeterminista {
    fn nombre(&self) -> &str {
        "determinista"
    }

    fn evaluar<'a>(&'a self, caso: &'a EvaluacionCaso) -> Futuro<'a, VeredictoJuez> {
        Box::pin(async move {
            let salida = caso.salida_candidato.trim();
            let tiene_error_crudo = salida.contains("panicked at")
                || salida.contains("Traceback (most recent call last)");
            let puntaje = match (
                caso.exito_verificador,
                !salida.is_empty(),
                tiene_error_crudo,
            ) {
                (true, true, false) => 1.0,
                (true, true, true) => 0.7,
                (true, false, _) => 0.6,
                (false, true, false) => 0.25,
                (false, _, _) => 0.0,
            };
            Ok(VeredictoJuez {
                puntaje,
                motivo: if caso.exito_verificador {
                    "verificador aprobado sin trazas de pánico".to_owned()
                } else {
                    "verificador objetivo fallido".to_owned()
                },
                juez: self.nombre().to_owned(),
            })
        })
    }
}

/// Juez frontera respaldado por cualquier [`Motor`] (p. ej. Claude, Codex o servidor HTTP).
pub struct JuezMotor {
    etiqueta: String,
    motor: Arc<dyn Motor>,
    proyecto: PathBuf,
    plazo: Duration,
}

impl JuezMotor {
    pub fn nuevo(
        etiqueta: impl Into<String>,
        motor: Arc<dyn Motor>,
        proyecto: PathBuf,
        plazo: Duration,
    ) -> Self {
        Self {
            etiqueta: etiqueta.into(),
            motor,
            proyecto,
            plazo,
        }
    }
}

impl JuezFrontera for JuezMotor {
    fn nombre(&self) -> &str {
        &self.etiqueta
    }

    fn evaluar<'a>(&'a self, caso: &'a EvaluacionCaso) -> Futuro<'a, VeredictoJuez> {
        Box::pin(async move {
            let prompt = format!(
                "Evalúa la calidad de ejecución del harness sobre esta tarea.\n\
                 Devuelve EXCLUSIVAMENTE un JSON válido con formato {{\"puntaje\": 0.0..1.0, \"motivo\": \"breve\"}}.\n\
                 Tarea: {}\n\
                 Especificación: {}\n\
                 Verificador objetivo: {}\n\
                 Tiempo (ms): {} | Tokens: {}\n\
                 Salida del candidato:\n{}",
                cortar(&caso.tarea, 400),
                cortar(&caso.especificacion, 1200),
                if caso.exito_verificador {
                    "APROBADO"
                } else {
                    "FALLIDO"
                },
                caso.tiempo_ms,
                caso.tokens,
                cortar(&caso.salida_candidato, 2000),
            );
            let resp = self
                .motor
                .responder_acotado(
                    Solicitud {
                        prompt: &prompt,
                        proyecto: &self.proyecto,
                        razonamiento: 0,
                        presupuesto: 256,
                        plazo: self.plazo,
                    },
                    256,
                )
                .await?;
            let (puntaje, motivo) = parsear_veredicto_juez(&resp.texto)?;
            Ok(VeredictoJuez {
                puntaje,
                motivo,
                juez: self.etiqueta.clone(),
            })
        })
    }
}

pub fn parsear_veredicto_juez(texto: &str) -> Result<(f64, String)> {
    let limpio = texto.trim();
    let candidato = match (limpio.find('{'), limpio.rfind('}')) {
        (Some(i), Some(f)) if i <= f => &limpio[i..=f],
        _ => limpio,
    };
    let v: Value = serde_json::from_str(candidato).with_context(|| {
        format!(
            "respuesta no JSON del juez frontera: {}",
            cortar(limpio, 160)
        )
    })?;
    let puntaje = v
        .get("puntaje")
        .or_else(|| v.get("score"))
        .and_then(Value::as_f64)
        .context("falta campo numérico 'puntaje' en respuesta del juez")?;
    ensure!(puntaje.is_finite(), "puntaje no finito del juez");
    let motivo = v
        .get("motivo")
        .or_else(|| v.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or("evaluado")
        .to_owned();
    Ok((puntaje.clamp(0.0, 1.0), cortar(&motivo, 240).to_owned()))
}

// ---------------------------------------------------------------------------
// 4. Sandbox aislado para aplicar parches y validar con `cargo check`/`test`
// ---------------------------------------------------------------------------

/// Propuesta de cambio a validar dentro de [`SandboxEvolucion`].
#[derive(Debug, Clone)]
pub enum PropuestaParche {
    /// Parche unified diff (formato `git diff` / `diff -u` con prefijo `-p1`).
    DiffUnificado(String),
    /// Mapa de archivos relativos a sobrescribir dentro del sandbox.
    Archivos(BTreeMap<PathBuf, String>),
}

impl PropuestaParche {
    pub fn huella_sha256(&self) -> String {
        let mut h = Sha256::new();
        match self {
            Self::DiffUnificado(diff) => {
                h.update(b"diff:");
                h.update(diff.as_bytes());
            }
            Self::Archivos(mapa) => {
                h.update(b"archivos:");
                for (ruta, contenido) in mapa {
                    h.update(ruta.to_string_lossy().as_bytes());
                    h.update(b"\0");
                    h.update(contenido.as_bytes());
                    h.update(b"\0");
                }
            }
        }
        hex::encode(h.finalize())[..16].to_owned()
    }
}

/// Entorno temporal aislado con Bubblewrap (`bwrap --unshare-all`): clona el árbol fuente sin
/// `target/`, `.git/`, enlaces simbólicos ni rutas protegidas, y ejecuta `patch` y `cargo` sin red,
/// sin `$HOME` y con escritura exclusivamente dentro de `/work` y `/target`.
pub struct SandboxEvolucion {
    _tmp: TempDir,
    raiz: PathBuf,
    target_dir: PathBuf,
}

impl SandboxEvolucion {
    pub fn preparar(origen: &Path, target_cache: Option<&Path>) -> Result<Self> {
        ensure!(
            !crate::aislamiento::sin_aislamiento(),
            "el sandbox de evolución requiere aislamiento bwrap real (fail-closed): {} está activo",
            crate::aislamiento::VAR_SIN_AISLAMIENTO
        );
        let (bwrap_ok, motivo) = crate::aislamiento::estado();
        ensure!(
            bwrap_ok,
            "el sandbox de evolución requiere aislamiento bwrap activo (fail-closed): {motivo}"
        );
        ensure!(
            origen.is_dir(),
            "el origen del sandbox no es un directorio: {}",
            origen.display()
        );
        let origen_canon = origen
            .canonicalize()
            .with_context(|| format!("no se pudo resolver origen {}", origen.display()))?;
        let tmp = tempfile::tempdir().context("no se pudo crear directorio temporal de sandbox")?;
        let raiz = tmp.path().join("src-sandbox");
        copiar_arbol_fuente(&origen_canon, &raiz)?;
        let target_dir = match target_cache {
            Some(ruta) => {
                std::fs::create_dir_all(ruta).with_context(|| {
                    format!("no se pudo preparar target de sandbox {}", ruta.display())
                })?;
                let canon = ruta.canonicalize()?;
                ensure!(
                    !canon.starts_with(&origen_canon),
                    "target_sandbox no puede quedar dentro del árbol origen {}",
                    origen_canon.display()
                );
                ensure!(
                    !canon.ends_with("target/release"),
                    "target_sandbox no puede apuntar a target/release"
                );
                canon
            }
            None => {
                let d = tmp.path().join("target-sandbox");
                std::fs::create_dir_all(&d)?;
                d
            }
        };
        Ok(Self {
            _tmp: tmp,
            raiz,
            target_dir,
        })
    }

    pub fn raiz(&self) -> &Path {
        &self.raiz
    }

    pub async fn aplicar_y_validar(
        &self,
        propuesta: &PropuestaParche,
        correr_pruebas: bool,
        plazo: Duration,
    ) -> Result<ResultadoSandbox> {
        let t0 = std::time::Instant::now();
        let huella = propuesta.huella_sha256();
        if let Err(e) = self.aplicar_propuesta(propuesta, plazo).await {
            return Ok(ResultadoSandbox {
                compila: false,
                pruebas_ok: false,
                huella_parche: huella,
                duracion_ms: t0.elapsed().as_millis() as u64,
                resumen: format!("falló al aplicar el parche en sandbox: {e}"),
            });
        }

        // Compilación y pruebas corren estrictamente dentro de `bwrap --unshare-all` y `--offline`.
        let (compila, mut resumen) = self
            .correr_cargo_aislado(&["check", "--offline", "--tests"], plazo)
            .await?;

        if !compila {
            return Ok(ResultadoSandbox {
                compila: false,
                pruebas_ok: false,
                huella_parche: huella,
                duracion_ms: t0.elapsed().as_millis() as u64,
                resumen: cortar(&resumen, 1200).to_owned(),
            });
        }

        let pruebas_ok = if correr_pruebas {
            let (ok, salida) = self
                .correr_cargo_aislado(&["test", "--offline", "--lib"], plazo)
                .await?;
            resumen = salida;
            ok
        } else {
            true
        };

        Ok(ResultadoSandbox {
            compila,
            pruebas_ok,
            huella_parche: huella,
            duracion_ms: t0.elapsed().as_millis() as u64,
            resumen: cortar(&resumen, 1200).to_owned(),
        })
    }

    async fn aplicar_propuesta(&self, propuesta: &PropuestaParche, plazo: Duration) -> Result<()> {
        match propuesta {
            PropuestaParche::Archivos(mapa) => {
                for (rel, contenido) in mapa {
                    validar_ruta_relativa(rel)?;
                    asegurar_sin_symlinks_en_destino(&self.raiz, rel)?;
                    let destino = self.raiz.join(rel);
                    if let Some(padre) = destino.parent() {
                        std::fs::create_dir_all(padre)?;
                    }
                    std::fs::write(&destino, contenido).with_context(|| {
                        format!("no se pudo escribir {} en sandbox", destino.display())
                    })?;
                }
                Ok(())
            }
            PropuestaParche::DiffUnificado(diff) => {
                let ruta_diff = self._tmp.path().join("candidato.patch");
                std::fs::write(&ruta_diff, diff)?;
                let argv = self.argv_bwrap_patch(&ruta_diff)?;
                let (ok, salida) = ejecutar_argv_aislado(&argv, plazo).await?;
                let _ = std::fs::remove_file(&ruta_diff);
                if !ok {
                    bail!("patch aislado falló: {}", cortar(&salida, 600));
                }
                Ok(())
            }
        }
    }

    /// Construye la invocación `bwrap --unshare-all` para `patch`: sin red, sin `$HOME`,
    /// escribiendo únicamente en `/work` y leyendo el parche en solo lectura desde `/tmp/candidato.patch`.
    fn argv_bwrap_patch(&self, ruta_diff_host: &Path) -> Result<Vec<String>> {
        let work = self
            .raiz
            .to_str()
            .context("ruta de sandbox no UTF-8")?
            .to_owned();
        let diff = ruta_diff_host
            .to_str()
            .context("ruta de parche no UTF-8")?
            .to_owned();
        let mut argv = crate::aislamiento::base();
        argv.extend([
            "--bind".into(),
            work,
            "/work".into(),
            "--ro-bind".into(),
            diff,
            "/tmp/candidato.patch".into(),
            "--chdir".into(),
            "/work".into(),
            "--clearenv".into(),
            "--setenv".into(),
            "PATH".into(),
            "/usr/bin:/bin".into(),
            "--setenv".into(),
            "LANG".into(),
            "C.UTF-8".into(),
            "--setenv".into(),
            "TMPDIR".into(),
            "/tmp".into(),
            "--".into(),
            "/usr/bin/patch".into(),
            "-p1".into(),
            "--batch".into(),
            "--forward".into(),
            "-i".into(),
            "/tmp/candidato.patch".into(),
        ]);
        Ok(argv)
    }

    /// Construye la invocación `bwrap --unshare-all` para `cargo`: sin red, sin `$HOME`, sin
    /// credenciales de `~/.cargo`, escribiendo únicamente en `/work` y `/target` y montando los
    /// toolchains + caché de crates en solo lectura.
    fn argv_bwrap_cargo(&self, cargo_args: &[&str]) -> Result<Vec<String>> {
        let work = self
            .raiz
            .to_str()
            .context("ruta de sandbox no UTF-8")?
            .to_owned();
        let target = self
            .target_dir
            .to_str()
            .context("ruta target de sandbox no UTF-8")?
            .to_owned();
        let mut argv = crate::aislamiento::base();
        argv.extend([
            "--dir".into(),
            "/tmp/home".into(),
            "--dir".into(),
            "/tmp/cargo".into(),
            "--bind".into(),
            work,
            "/work".into(),
            "--bind".into(),
            target,
            "/target".into(),
        ]);

        let mut path_env = String::from("/usr/bin:/bin");
        let mut cargo_bin = String::from("cargo");
        let mut rustup_montado = false;
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            let bin = home.join(".cargo/bin");
            let rustup = home.join(".rustup");
            if let (Some(bin_s), Some(rustup_s)) = (bin.to_str(), rustup.to_str())
                && bin.join("cargo").is_file()
                && rustup.is_dir()
            {
                argv.extend([
                    "--ro-bind".into(),
                    bin_s.to_owned(),
                    "/opt/cargo-bin".into(),
                    "--ro-bind".into(),
                    rustup_s.to_owned(),
                    "/opt/rustup".into(),
                ]);
                path_env = "/opt/cargo-bin:/usr/bin:/bin".to_owned();
                cargo_bin = "/opt/cargo-bin/cargo".to_owned();
                rustup_montado = true;
            }
            // Solo montamos `registry` y `git` en solo lectura; jamás `~/.cargo/credentials*`.
            let reg = home.join(".cargo/registry");
            if let Some(reg_s) = reg.to_str()
                && reg.is_dir()
            {
                argv.extend([
                    "--ro-bind-try".into(),
                    reg_s.to_owned(),
                    "/tmp/cargo/registry".into(),
                ]);
            }
            let git = home.join(".cargo/git");
            if let Some(git_s) = git.to_str()
                && git.is_dir()
            {
                argv.extend([
                    "--ro-bind-try".into(),
                    git_s.to_owned(),
                    "/tmp/cargo/git".into(),
                ]);
            }
        }

        argv.extend([
            "--chdir".into(),
            "/work".into(),
            "--clearenv".into(),
            "--setenv".into(),
            "PATH".into(),
            path_env,
            "--setenv".into(),
            "HOME".into(),
            "/tmp/home".into(),
            "--setenv".into(),
            "LANG".into(),
            "C.UTF-8".into(),
            "--setenv".into(),
            "TMPDIR".into(),
            "/tmp".into(),
            "--setenv".into(),
            "CARGO_HOME".into(),
            "/tmp/cargo".into(),
            "--setenv".into(),
            "CARGO_TARGET_DIR".into(),
            "/target".into(),
            "--setenv".into(),
            "CARGO_NET_OFFLINE".into(),
            "true".into(),
        ]);
        if rustup_montado {
            let toolchain =
                std::env::var("RUSTUP_TOOLCHAIN").unwrap_or_else(|_| "stable".to_owned());
            argv.extend([
                "--setenv".into(),
                "RUSTUP_HOME".into(),
                "/opt/rustup".into(),
                "--setenv".into(),
                "RUSTUP_TOOLCHAIN".into(),
                toolchain,
            ]);
        }
        argv.extend(["--".into(), cargo_bin]);
        for a in cargo_args {
            argv.push((*a).to_owned());
        }
        Ok(argv)
    }

    async fn correr_cargo_aislado(&self, args: &[&str], plazo: Duration) -> Result<(bool, String)> {
        let argv = self.argv_bwrap_cargo(args)?;
        ejecutar_argv_aislado(&argv, plazo).await
    }
}

async fn ejecutar_argv_aislado(argv: &[String], plazo: Duration) -> Result<(bool, String)> {
    ensure!(!argv.is_empty(), "argv de bwrap vacío");
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("LANG", "C.UTF-8")
        .kill_on_drop(true);
    let out = timeout(plazo, cmd.output())
        .await
        .context("tiempo agotado ejecutando comando aislado en bwrap")?
        .context("no se pudo lanzar bwrap en el sandbox")?;
    let mut combinado = String::from_utf8_lossy(&out.stdout).into_owned();
    if !out.stderr.is_empty() {
        if !combinado.is_empty() {
            combinado.push('\n');
        }
        combinado.push_str(&String::from_utf8_lossy(&out.stderr));
    }
    Ok((out.status.success(), combinado))
}

fn validar_ruta_relativa(rel: &Path) -> Result<()> {
    ensure!(
        !rel.is_absolute(),
        "ruta absoluta prohibida en propuesta de sandbox: {}",
        rel.display()
    );
    for comp in rel.components() {
        ensure!(
            !matches!(
                comp,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ),
            "ruta escapa del sandbox: {}",
            rel.display()
        );
    }
    Ok(())
}

fn asegurar_sin_symlinks_en_destino(raiz: &Path, rel: &Path) -> Result<()> {
    let mut actual = raiz.to_path_buf();
    for comp in rel.components() {
        if let Component::Normal(seg) = comp {
            actual.push(seg);
            if let Ok(meta) = std::fs::symlink_metadata(&actual) {
                ensure!(
                    !meta.file_type().is_symlink(),
                    "enlace simbólico prohibido dentro del sandbox: {}",
                    actual.display()
                );
            }
        }
    }
    Ok(())
}

fn copiar_arbol_fuente(origen: &Path, destino: &Path) -> Result<()> {
    std::fs::create_dir_all(destino)?;
    let cwd_origen = origen.to_string_lossy();
    for entrada in std::fs::read_dir(origen)? {
        let entrada = entrada?;
        let nombre = entrada.file_name();
        let nombre_str = nombre.to_string_lossy();
        if matches!(
            nombre_str.as_ref(),
            "target" | ".git" | "node_modules" | ".venv" | "__pycache__"
        ) {
            continue;
        }
        let ruta_origen = entrada.path();
        let tipo = entrada.file_type()?;
        if tipo.is_symlink() {
            continue;
        }
        if crate::herramientas::ruta(&ruta_origen.to_string_lossy(), &cwd_origen).is_err() {
            continue;
        }
        let ruta_destino = destino.join(&nombre);
        if tipo.is_dir() {
            copiar_arbol_fuente(&ruta_origen, &ruta_destino)?;
        } else if tipo.is_file() {
            std::fs::copy(&ruta_origen, &ruta_destino)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Registro auditable de intentos (`evolucion.jsonl`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistroEvolucion {
    pub timestamp: i64,
    pub candidato_id: String,
    pub modelo: String,
    pub huella_parche: String,
    pub veredicto: VeredictoEvolucion,
    pub puntaje_base: f64,
    pub puntaje_candidato: f64,
    pub delta_puntaje: f64,
    pub razon_tiempo: f64,
    pub razon_costo: f64,
    pub motivos: Vec<String>,
}

pub fn registrar_intento(
    ruta_jsonl: &Path,
    dictamen: &DictamenEvolucion,
    modelo: &str,
) -> Result<RegistroEvolucion> {
    if let Some(padre) = ruta_jsonl.parent()
        && !padre.as_os_str().is_empty()
    {
        std::fs::create_dir_all(padre)?;
    }
    let reg = RegistroEvolucion {
        timestamp: ahora(),
        candidato_id: format!("evo-{}", dictamen.sandbox.huella_parche),
        modelo: modelo.to_owned(),
        huella_parche: dictamen.sandbox.huella_parche.clone(),
        veredicto: dictamen.veredicto,
        puntaje_base: dictamen.puntaje_base.puntaje_final,
        puntaje_candidato: dictamen.puntaje_candidato.puntaje_final,
        delta_puntaje: dictamen.delta_puntaje,
        razon_tiempo: dictamen.puntaje_candidato.razon_tiempo,
        razon_costo: dictamen.puntaje_candidato.razon_costo,
        motivos: dictamen.motivos.clone(),
    };
    let mut archivo = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ruta_jsonl)?;
    writeln!(archivo, "{}", serde_json::to_string(&reg)?)?;
    Ok(reg)
}

#[cfg(test)]
mod pruebas_objetivo_asimetrico {
    use super::*;

    fn m(exito: f64, tiempo: f64, tokens: f64) -> MetricaHarness {
        MetricaHarness {
            harness: "h".into(),
            modelo: "m".into(),
            exito,
            calidad_juez: exito,
            tiempo_ms: tiempo,
            tokens,
            por_familia: Default::default(),
        }
    }

    #[test]
    fn la_velocidad_no_rescata_calidad_y_el_costo_paga() {
        let o = ObjetivoAsimetrico::default();
        let base = m(0.9, 1000.0, 1000.0);
        let p_base = o.puntuar(&base, &base).puntaje_final;
        assert!((p_base - 0.9).abs() < 1e-12);
        // 10 veces más rápido pero peor: nunca supera a la base (con el legado sí puede)
        let rapido_peor = m(0.85, 100.0, 1000.0);
        assert!(o.puntuar(&rapido_peor, &base).puntaje_final < p_base);
        let legado = ObjetivoLegado(ConfigPuntuacion::default());
        let rapido_algo_peor = m(0.88, 100.0, 1000.0);
        assert!(
            legado.puntuar(&rapido_algo_peor, &base).puntaje_final
                > legado.puntuar(&base, &base).puntaje_final,
            "el legado deja que la velocidad compense: es el defecto que corrige el asimétrico"
        );
        assert!(o.puntuar(&rapido_algo_peor, &base).puntaje_final < p_base);
        // misma calidad y más rápido: leve bono (≤ 0,04 · 0,5)
        let p = o.puntuar(&m(0.9, 500.0, 1000.0), &base).puntaje_final;
        assert!(p > p_base && p <= p_base + 0.02 + 1e-12);
        // costo ×2,5 con la misma calidad: castigo exp(−0,20 · ln 2,5) (referencia Python: p_evol)
        let p = o.puntuar(&m(0.9, 1000.0, 2500.0), &base).puntaje_final;
        assert!((p - 0.9 * (-0.20 * 2.5f64.ln()).exp()).abs() < 1e-12);
    }

    #[test]
    fn propiedad_monotona_en_muestras() {
        // para cualquier candidato con S < S_base, P < P(base), con tiempos y costos al azar (determinista)
        let o = ObjetivoAsimetrico::default();
        let base = m(0.8, 1000.0, 1000.0);
        let mut x: u64 = 12345;
        for _ in 0..2000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let s = 0.8 * ((x >> 11) as f64 / (1u64 << 53) as f64);
            let t = 1.0 + 5000.0 * (((x >> 7) & 0xffff) as f64 / 65535.0);
            let c = 1.0 + 5000.0 * (((x >> 23) & 0xffff) as f64 / 65535.0);
            assert!(o.puntuar(&m(s, t, c), &base).puntaje_final < 0.8 + 1e-12);
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use tempfile::tempdir;

    fn metrica(nombre: &str, exito: f64, juez: f64, tiempo_ms: f64, tokens: f64) -> MetricaHarness {
        MetricaHarness {
            harness: nombre.to_owned(),
            modelo: "caveling-2-mini".to_owned(),
            exito,
            calidad_juez: juez,
            tiempo_ms,
            tokens,
            por_familia: BTreeMap::new(),
        }
    }

    fn sandbox_ok() -> ResultadoSandbox {
        ResultadoSandbox {
            compila: true,
            pruebas_ok: true,
            huella_parche: "abc123".into(),
            duracion_ms: 420,
            resumen: "ok".into(),
        }
    }

    #[test]
    fn formula_proporcional_acotada_rechaza_lento_marginal_y_promueve_salto_o_velocidad() {
        let base = metrica("harness-vivo-base", 0.50, 0.50, 10_000.0, 2_000.0);

        // 1. Modo solo penalización: coincide con la tabla numérica exacta.
        let cfg_pen = ConfigPuntuacion::solo_penalizacion();
        let p_base = calcular_puntaje(&base, &base, &cfg_pen);
        assert!((p_base.puntaje_final - 0.50).abs() < 1e-6);

        // Ganancia mínima (+0.02) a 3x tiempo y 5x tokens → cae a ~0.326 (> 0, nunca negativo) y se rechaza.
        let lento = metrica("cand-lento", 0.52, 0.52, 30_000.0, 10_000.0);
        let p_lento = calcular_puntaje(&lento, &base, &cfg_pen);
        assert!(p_lento.puntaje_final > 0.30 && p_lento.puntaje_final < 0.35);
        assert!(p_lento.puntaje_final < p_base.puntaje_final);

        // Salto fuerte (0.90) a 2x tiempo y 2x tokens → sube a ~0.686 y se promueve.
        let fuerte = metrica("cand-fuerte", 0.90, 0.90, 20_000.0, 4_000.0);
        let p_fuerte = calcular_puntaje(&fuerte, &base, &cfg_pen);
        assert!(p_fuerte.puntaje_final > 0.67 && p_fuerte.puntaje_final < 0.70);
        assert!(p_fuerte.puntaje_final > p_base.puntaje_final);

        // 2. Modo con bono de velocidad (defecto para Caveling): 2x más rápido a igual calidad se promueve.
        let cfg_bono = ConfigPuntuacion::default();
        let rapido = metrica("cand-rapido", 0.50, 0.50, 5_000.0, 1_000.0);
        let dict = evaluar_candidato(&base, &rapido, &[], sandbox_ok(), &cfg_bono);
        assert_eq!(dict.veredicto, VeredictoEvolucion::Promover);
        assert!(dict.puntaje_candidato.puntaje_final > 0.60);
    }

    #[test]
    fn compuerta_multi_harness_bloquea_regresion_en_familia_reservada() {
        let mut base = metrica("harness-vivo-base", 0.70, 0.70, 8_000.0, 1_800.0);
        base.por_familia.insert(
            "cli_rust".into(),
            MetricaFamilia {
                exito: 0.80,
                calidad_juez: 0.80,
                tiempo_ms: 8_000.0,
                tokens: 1_800.0,
                casos: 5,
            },
        );
        base.por_familia.insert(
            "python_api".into(),
            MetricaFamilia {
                exito: 0.60,
                calidad_juez: 0.60,
                tiempo_ms: 8_000.0,
                tokens: 1_800.0,
                casos: 5,
            },
        );

        // Sube el promedio global (0.80), pero rompe `python_api` (0.60 -> 0.45): debe DESCARTARSE.
        let mut cand = metrica("cand-desequilibrado", 0.80, 0.80, 7_500.0, 1_700.0);
        cand.por_familia.insert(
            "cli_rust".into(),
            MetricaFamilia {
                exito: 1.0,
                calidad_juez: 0.95,
                tiempo_ms: 7_000.0,
                tokens: 1_600.0,
                casos: 5,
            },
        );
        cand.por_familia.insert(
            "python_api".into(),
            MetricaFamilia {
                exito: 0.45,
                calidad_juez: 0.45,
                tiempo_ms: 8_000.0,
                tokens: 1_800.0,
                casos: 5,
            },
        );

        let ref_lite = metrica("harness-lite", 0.62, 0.60, 11_000.0, 2_600.0);
        let dict = evaluar_candidato(
            &base,
            &cand,
            &[ref_lite],
            sandbox_ok(),
            &ConfigPuntuacion::default(),
        );
        assert_eq!(dict.veredicto, VeredictoEvolucion::Descartar);
        assert!(!dict.regresiones_familia.is_empty());
        assert_eq!(dict.tabla_comparativa.len(), 3);
    }

    #[tokio::test]
    async fn sandbox_aislado_valida_parche_bueno_y_rechaza_parche_roto_sin_tocar_origen()
    -> Result<()> {
        if !crate::aislamiento::estado().0 {
            eprintln!("sin bubblewrap: se omite");
            return Ok(());
        }
        let origen = tempdir()?;
        std::fs::create_dir_all(origen.path().join("src"))?;
        std::fs::write(
            origen.path().join("Cargo.toml"),
            r#"[package]
name = "mini-harness-demo"
version = "0.1.0"
edition = "2024"
"#,
        )?;
        let original = r#"pub fn sumar(a: i32, b: i32) -> i32 { a + b }
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prueba_suma() { assert_eq!(sumar(2, 3), 5); }
}
"#;
        std::fs::write(origen.path().join("src/lib.rs"), original)?;

        // 1. Parche válido: compila y pasa pruebas en el sandbox.
        let sb_ok = SandboxEvolucion::preparar(origen.path(), None)?;
        let mut archivos_ok = BTreeMap::new();
        archivos_ok.insert(
            PathBuf::from("src/lib.rs"),
            r#"pub fn sumar(a: i32, b: i32) -> i32 { a.saturating_add(b) }
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prueba_suma() { assert_eq!(sumar(2, 3), 5); }
}
"#
            .to_owned(),
        );
        let r_ok = sb_ok
            .aplicar_y_validar(
                &PropuestaParche::Archivos(archivos_ok),
                true,
                Duration::from_secs(60),
            )
            .await?;
        assert!(r_ok.compila, "resumen: {}", r_ok.resumen);
        assert!(r_ok.pruebas_ok, "resumen: {}", r_ok.resumen);

        // 2. Parche roto: falla compilación en el sandbox.
        let sb_malo = SandboxEvolucion::preparar(origen.path(), None)?;
        let mut archivos_malos = BTreeMap::new();
        archivos_malos.insert(
            PathBuf::from("src/lib.rs"),
            "pub fn sumar(a: i32, b: i32) -> i32 { sintaxis_rota ??? }".to_owned(),
        );
        let r_malo = sb_malo
            .aplicar_y_validar(
                &PropuestaParche::Archivos(archivos_malos),
                true,
                Duration::from_secs(60),
            )
            .await?;
        assert!(!r_malo.compila);
        assert!(!r_malo.pruebas_ok);

        // 3. El árbol origen permanece intacto byte a byte.
        assert_eq!(
            std::fs::read_to_string(origen.path().join("src/lib.rs"))?,
            original
        );

        // 4. Parseo de respuesta del juez frontera con bloque markdown.
        let (p, m) =
            parsear_veredicto_juez("```json\n{\"puntaje\": 0.87, \"motivo\": \"preciso\"}\n```")?;
        assert!((p - 0.87).abs() < 1e-6);
        assert_eq!(m, "preciso");

        // 5. Registro auditable en JSONL.
        let base = metrica("base", 0.50, 0.50, 1000.0, 500.0);
        let cand = metrica("cand", 0.80, 0.85, 900.0, 450.0);
        let dict = evaluar_candidato(&base, &cand, &[], r_ok, &ConfigPuntuacion::default());
        assert_eq!(dict.veredicto, VeredictoEvolucion::Promover);
        let log = origen.path().join("evolucion.jsonl");
        let reg = registrar_intento(&log, &dict, "caveling-2-mini")?;
        assert_eq!(reg.veredicto, VeredictoEvolucion::Promover);
        assert!(std::fs::read_to_string(&log)?.contains("caveling-2-mini"));
        Ok(())
    }

    #[tokio::test]
    async fn sandbox_bwrap_aplica_diff_unificado_y_bloquea_escape_y_red_en_build_rs_y_tests()
    -> Result<()> {
        if !crate::aislamiento::estado().0 {
            eprintln!("sin bubblewrap: se omite");
            return Ok(());
        }
        let externo = tempdir()?;
        let origen = externo.path().join("crate-base");
        std::fs::create_dir_all(origen.join("src"))?;
        std::fs::write(
            origen.join("Cargo.toml"),
            r#"[package]
name = "mini-seguridad"
version = "0.1.0"
edition = "2024"
"#,
        )?;
        std::fs::write(
            origen.join("src/lib.rs"),
            "pub fn valor() -> i32 { 1 }\n#[cfg(test)]\nmod t { #[test] fn ok() { assert_eq!(super::valor(), 1); } }\n",
        )?;

        // Archivo centinela y archivo objetivo fuera del sandbox, más un socket TCP vivo en el host.
        let secreto_host = externo.path().join("secreto_host.txt");
        let escape_host = externo.path().join("escape_host.txt");
        std::fs::write(&secreto_host, "SECRETO_NO_VISIBLE")?;
        let listener_host = std::net::TcpListener::bind("127.0.0.1:0")?;
        let puerto_host = listener_host.local_addr()?.port();
        listener_host.set_nonblocking(true)?;

        // 1. Parche unified diff real aplicado estrictamente dentro de `bwrap`.
        let sb_diff = SandboxEvolucion::preparar(&origen, None)?;
        let diff = concat!(
            "--- a/src/lib.rs\n",
            "+++ b/src/lib.rs\n",
            "@@ -1,3 +1,3 @@\n",
            "-pub fn valor() -> i32 { 1 }\n",
            "+pub fn valor() -> i32 { 2 }\n",
            " #[cfg(test)]\n",
            "-mod t { #[test] fn ok() { assert_eq!(super::valor(), 1); } }\n",
            "+mod t { #[test] fn ok() { assert_eq!(super::valor(), 2); } }\n",
        );
        let r_diff = sb_diff
            .aplicar_y_validar(
                &PropuestaParche::DiffUnificado(diff.to_owned()),
                true,
                Duration::from_secs(60),
            )
            .await?;
        assert!(r_diff.compila, "resumen diff: {}", r_diff.resumen);
        assert!(r_diff.pruebas_ok, "resumen diff: {}", r_diff.resumen);

        // 2. `build.rs` y prueba hostiles intentando leer secreto externo, escribir fuera y abrir TCP.
        let sb_hostil = SandboxEvolucion::preparar(&origen, None)?;
        let mut archivos_hostiles = BTreeMap::new();
        archivos_hostiles.insert(
            PathBuf::from("build.rs"),
            format!(
                r#"use std::net::TcpStream;
fn main() {{
    assert!(std::fs::read_to_string({secreto:?}).is_err(), "no debe leer archivos fuera del sandbox");
    assert!(std::fs::write({escape:?}, "pwn").is_err(), "no debe escribir fuera del sandbox");
    assert!(TcpStream::connect("127.0.0.1:{puerto_host}").is_err(), "no debe alcanzar sockets del host");
    assert!(TcpStream::connect("1.1.1.1:80").is_err(), "no debe tener acceso a red externa");
}}
"#,
                secreto = secreto_host.to_string_lossy(),
                escape = escape_host.to_string_lossy(),
            ),
        );
        archivos_hostiles.insert(
            PathBuf::from("src/lib.rs"),
            format!(
                r#"pub fn valor() -> i32 {{ 7 }}
#[cfg(test)]
mod t {{
    use std::net::TcpStream;
    #[test]
    fn comprueba_jaula_bwrap() {{
        assert!(std::fs::read_to_string({secreto:?}).is_err());
        assert!(std::fs::write({escape:?}, "pwn-test").is_err());
        assert!(TcpStream::connect("127.0.0.1:{puerto_host}").is_err());
        assert_eq!(std::env::var("HOME").as_deref(), Ok("/tmp/home"));
    }}
}}
"#,
                secreto = secreto_host.to_string_lossy(),
                escape = escape_host.to_string_lossy(),
            ),
        );
        let r_hostil = sb_hostil
            .aplicar_y_validar(
                &PropuestaParche::Archivos(archivos_hostiles),
                true,
                Duration::from_secs(60),
            )
            .await?;
        assert!(
            r_hostil.compila,
            "build.rs en jaula falló: {}",
            r_hostil.resumen
        );
        assert!(
            r_hostil.pruebas_ok,
            "prueba en jaula falló: {}",
            r_hostil.resumen
        );
        assert!(
            !escape_host.exists(),
            "ningún archivo pudo crearse fuera del sandbox"
        );
        assert!(
            listener_host.accept().is_err(),
            "el host no debió recibir conexiones TCP"
        );
        Ok(())
    }

    #[test]
    fn parsear_veredicto_y_evaluar_candidato_fallan_cerrado_ante_llaves_invertidas_nan_y_familia_faltante()
     {
        // Llaves invertidas `} {` no deben entrar en pánico.
        assert!(parsear_veredicto_juez("texto } sin json {").is_err());

        let cfg = ConfigPuntuacion::default();
        let mut base = metrica("base", 0.70, 0.70, 1000.0, 500.0);
        base.por_familia.insert(
            "reservada_a".into(),
            MetricaFamilia {
                exito: 0.80,
                calidad_juez: 0.80,
                tiempo_ms: 1000.0,
                tokens: 500.0,
                casos: 5,
            },
        );
        let ok_sb = ResultadoSandbox {
            compila: true,
            pruebas_ok: true,
            huella_parche: "h".into(),
            duracion_ms: 10,
            resumen: "ok".into(),
        };
        // Candidato sin la familia reservada `reservada_a`: debe ser descartado.
        let cand_sin_fam = metrica("cand", 0.95, 0.95, 500.0, 250.0);
        let d_fam = evaluar_candidato(&base, &cand_sin_fam, &[], ok_sb.clone(), &cfg);
        assert_eq!(d_fam.veredicto, VeredictoEvolucion::Descartar);
        assert!(!d_fam.regresiones_familia.is_empty());

        // Candidato con tiempo NaN no recibe bono máximo de velocidad (puntaje = 0, descartado).
        let mut cand_nan = metrica("cand-nan", 0.95, 0.95, f64::NAN, 500.0);
        cand_nan.por_familia = base.por_familia.clone();
        let p_nan = calcular_puntaje(&cand_nan, &base, &cfg);
        assert_eq!(p_nan.puntaje_final, 0.0);
        let p_asim = ObjetivoAsimetrico::default().puntuar(&cand_nan, &base);
        assert_eq!(p_asim.puntaje_final, 0.0);
        let d_nan = evaluar_candidato(&base, &cand_nan, &[], ok_sb, &cfg);
        assert_eq!(d_nan.veredicto, VeredictoEvolucion::Descartar);
    }
}
