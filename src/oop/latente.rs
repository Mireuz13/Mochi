//! Contrato OOP de control latente (Latent Harness) sobre el motor de inferencia.
//!
//! Modela directivas de proyección post-bloque (`nombre`, fuerza `alpha`, fase `prompt`/`generacion`)
//! detrás de un trait polimórfico `ControladorLatente: Send + Sync`:
//! - Degrada automáticamente a vacío (*no-op*) cuando `CapacidadesMotor::soporta_latente == false`.
//! - Separa la fase `Generacion` (no altera el prefijo ni invalida la caché KV) de `Prompt`/`Ambas`,
//!   exponiendo `PerfilLatente::huella_prefijo()` para incluirla en la clave de caché solo cuando
//!   corresponda.

use crate::oop::{modelo::CapacidadesMotor, nucleo::RasgosPaso};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Fase de inferencia donde se aplica un adaptador latente.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaseLatente {
    /// Solo durante `prefill` (afecta la caché KV del prefijo).
    Prompt,
    /// Solo durante `decode` / generación (conserva el 100 % de la caché KV del prefijo).
    Generacion,
    /// En ambas fases (`prefill` + `decode`).
    Ambas,
}

impl FaseLatente {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prompt => "prompt",
            Self::Generacion => "generation",
            Self::Ambas => "both",
        }
    }

    pub fn afecta_prefijo(self) -> bool {
        matches!(self, Self::Prompt | Self::Ambas)
    }
}

/// Una proyección latente individual (`h <- h + alpha * (h A) B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectivaLatente {
    pub nombre: String,
    pub alpha: f32,
    pub fase: FaseLatente,
}

/// Conjunto de directivas latentes a mezclar en un paso de inferencia.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PerfilLatente {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub directivas: Vec<DirectivaLatente>,
}

impl PerfilLatente {
    pub fn vacio() -> Self {
        Self::default()
    }

    pub fn esta_vacio(&self) -> bool {
        self.directivas.is_empty()
    }

    /// Acota `alpha` a `[-max_alpha, max_alpha]` y descarta directivas nulas, vacías o no finitas.
    pub fn limitar_fuerza(mut self, max_alpha: f32) -> Self {
        let tope = if max_alpha.is_finite() {
            max_alpha.abs()
        } else {
            1.0
        };
        self.directivas.retain_mut(|d| {
            if d.nombre.trim().is_empty() || !d.alpha.is_finite() {
                return false;
            }
            d.alpha = d.alpha.clamp(-tope, tope);
            d.alpha.abs() > 1e-6
        });
        self
    }

    /// Indica si alguna directiva modifica el `prefill` (y por ende la clave de caché KV).
    pub fn afecta_prefijo(&self) -> bool {
        // O12: consistente con `huella_prefijo()`, ignorar directivas nulas o no finitas.
        self.directivas
            .iter()
            .any(|d| d.fase.afecta_prefijo() && d.alpha.is_finite() && d.alpha.abs() > 1e-6)
    }

    /// Huella corta de las directivas que afectan el prefijo (`None` si solo actúan en generación).
    pub fn huella_prefijo(&self) -> Option<String> {
        let mut partes: Vec<String> = self
            .directivas
            .iter()
            .filter(|d| d.fase.afecta_prefijo() && d.alpha.is_finite() && d.alpha.abs() > 1e-6)
            .map(|d| format!("{}:{:.4}:{}", d.nombre, d.alpha, d.fase.as_str()))
            .collect();
        if partes.is_empty() {
            return None;
        }
        partes.sort();
        let h = Sha256::digest(partes.join("|").as_bytes());
        Some(hex::encode(&h[..8]))
    }

    /// Representación JSON lista para el campo `strata_latent` de PolyStrata.
    pub fn a_valor_polystrata(&self) -> Option<serde_json::Value> {
        if self.esta_vacio() {
            return None;
        }
        // O12: filtrar directivas vacías, no finitas (`NaN`/`Inf`) o insignificantes para nunca serializar `null`.
        let items: Vec<serde_json::Value> = self
            .directivas
            .iter()
            .filter(|d| !d.nombre.trim().is_empty() && d.alpha.is_finite() && d.alpha.abs() > 1e-6)
            .map(|d| {
                serde_json::json!({
                    "name": d.nombre,
                    "alpha": d.alpha,
                    "phase": d.fase.as_str(),
                })
            })
            .collect();
        if items.is_empty() {
            None
        } else {
            Some(serde_json::Value::Array(items))
        }
    }
}

/// Contrato polimórfico que decide las directivas latentes de un paso según el estado y el motor.
pub trait ControladorLatente: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn planificar(&self, rasgos: &RasgosPaso, capacidades: &CapacidadesMotor) -> PerfilLatente;
}

/// Implementación por omisión: nunca envía directivas latentes (cero cambios en MVP).
#[derive(Debug, Default, Clone, Copy)]
pub struct ControladorLatenteNulo;

impl ControladorLatente for ControladorLatenteNulo {
    fn nombre(&self) -> &'static str {
        "nulo"
    }

    fn planificar(&self, _rasgos: &RasgosPaso, _capacidades: &CapacidadesMotor) -> PerfilLatente {
        PerfilLatente::vacio()
    }
}

/// Aplica un conjunto fijo de directivas si y solo si el motor declara `soporta_latente`.
#[derive(Debug, Clone)]
pub struct ControladorLatenteFijo {
    perfil: PerfilLatente,
    max_alpha: f32,
}

impl ControladorLatenteFijo {
    pub fn nuevo(directivas: Vec<DirectivaLatente>, max_alpha: f32) -> Self {
        Self {
            perfil: PerfilLatente { directivas }.limitar_fuerza(max_alpha),
            max_alpha,
        }
    }
}

impl ControladorLatente for ControladorLatenteFijo {
    fn nombre(&self) -> &'static str {
        "fijo"
    }

    fn planificar(&self, _rasgos: &RasgosPaso, capacidades: &CapacidadesMotor) -> PerfilLatente {
        if !capacidades.soporta_latente {
            return PerfilLatente::vacio();
        }
        self.perfil.clone().limitar_fuerza(self.max_alpha)
    }
}

/// Modula la fuerza `alpha` de un adaptador en fase `Generacion` según el estado del paso
/// (conservando el 100 % de la caché KV del prefijo).
#[derive(Debug, Clone)]
pub struct ControladorLatenteAdaptativo {
    pub adaptador: String,
    pub alpha_base: f32,
    pub alpha_atasco: f32,
    pub max_alpha: f32,
}

impl ControladorLatenteAdaptativo {
    pub fn nuevo(adaptador: impl Into<String>, alpha_base: f32, alpha_atasco: f32) -> Self {
        Self {
            adaptador: adaptador.into(),
            alpha_base,
            alpha_atasco,
            max_alpha: 1.5,
        }
    }
}

impl ControladorLatente for ControladorLatenteAdaptativo {
    fn nombre(&self) -> &'static str {
        "adaptativo"
    }

    fn planificar(&self, rasgos: &RasgosPaso, capacidades: &CapacidadesMotor) -> PerfilLatente {
        if !capacidades.soporta_latente {
            return PerfilLatente::vacio();
        }
        let atascado = rasgos.errores_abiertos > 0.0
            || rasgos.repeticiones_6 > 0.0
            || rasgos.rechazos_cierre > 0.0;
        let alpha = if atascado {
            self.alpha_atasco
        } else {
            self.alpha_base
        };
        PerfilLatente {
            directivas: vec![DirectivaLatente {
                nombre: self.adaptador.clone(),
                alpha,
                fase: FaseLatente::Generacion,
            }],
        }
        .limitar_fuerza(self.max_alpha)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn degrada_a_vacio_si_el_motor_no_soporta_latente() {
        let ctrl = ControladorLatenteFijo::nuevo(
            vec![DirectivaLatente {
                nombre: "hpd-caveling".into(),
                alpha: 0.8,
                fase: FaseLatente::Generacion,
            }],
            1.5,
        );
        let sin_latente = CapacidadesMotor::llama_cpp();
        assert!(
            ctrl.planificar(&RasgosPaso::default(), &sin_latente)
                .esta_vacio()
        );

        let mut con_latente = CapacidadesMotor::polystrata();
        con_latente.soporta_latente = true;
        let p = ctrl.planificar(&RasgosPaso::default(), &con_latente);
        assert_eq!(p.directivas.len(), 1);
        assert!(!p.afecta_prefijo());
        assert!(p.huella_prefijo().is_none());
    }

    #[test]
    fn huella_prefijo_solo_cambia_cuando_afecta_prompt_y_acota_fuerza() {
        let p = PerfilLatente {
            directivas: vec![
                DirectivaLatente {
                    nombre: "invalido".into(),
                    alpha: f32::NAN,
                    fase: FaseLatente::Prompt,
                },
                DirectivaLatente {
                    nombre: "cero".into(),
                    alpha: 0.0,
                    fase: FaseLatente::Ambas,
                },
                DirectivaLatente {
                    nombre: "disciplina".into(),
                    alpha: 3.5,
                    fase: FaseLatente::Prompt,
                },
            ],
        }
        .limitar_fuerza(1.5);
        assert_eq!(p.directivas.len(), 1);
        assert!((p.directivas[0].alpha - 1.5).abs() < 1e-6);
        assert!(p.afecta_prefijo());
        assert!(p.huella_prefijo().is_some());
        let json = p.a_valor_polystrata().expect("json");
        assert_eq!(json[0]["name"], "disciplina");
        assert_eq!(json[0]["phase"], "prompt");
    }

    #[test]
    fn controlador_adaptativo_modula_alpha_en_fase_generacion() {
        let mut caps = CapacidadesMotor::polystrata();
        caps.soporta_latente = true;
        let ctrl = ControladorLatenteAdaptativo::nuevo("caveling-hpd", 0.4, 1.0);
        let limpio = ctrl.planificar(&RasgosPaso::default(), &caps);
        assert!((limpio.directivas[0].alpha - 0.4).abs() < 1e-6);
        assert_eq!(limpio.directivas[0].fase, FaseLatente::Generacion);

        let con_error = RasgosPaso {
            errores_abiertos: 2.0,
            ..Default::default()
        };
        let fuerte = ctrl.planificar(&con_error, &caps);
        assert!((fuerte.directivas[0].alpha - 1.0).abs() < 1e-6);
    }
}
