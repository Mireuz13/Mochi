//! Trait `Modelo` intercambiable con capacidades y presupuesto de contexto.

use serde::{Deserialize, Serialize};

/// Capacidades declaradas por un modelo local o simulado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapacidadesModelo {
    /// Máximo de tokens de contexto que acepta el modelo.
    pub presupuesto_contexto: usize,
    /// Nivel de razonamiento máximo soportado (`0 = R0`, `3 = R3`).
    pub nivel_razonamiento_max: u8,
    /// Si el modelo soporta llamadas a herramientas.
    pub soporta_herramientas: bool,
    /// Si el modelo soporta inyección compacta de memoria heredada.
    pub soporta_memoria: bool,
}

/// Capacidades de ejecución detectadas o declaradas por el motor de inferencia
/// (PolyStrata, Strata directo, llama.cpp, CLI o simulado).
/// El harness consulta estas capacidades en lugar de bifurcar por nombre de motor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapacidadesMotor {
    pub familia: String,
    pub herramientas_nativas: bool,
    pub tope_razonamiento_por_paso: bool,
    pub streaming: bool,
    pub cancelacion_al_desconectar: bool,
    pub conteo_tokens: bool,
    pub cache_kv_prefijo: bool,
    pub soporta_latente: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ventana_tokens: Option<u32>,
}

impl Default for CapacidadesMotor {
    fn default() -> Self {
        Self::basico("desconocido")
    }
}

impl CapacidadesMotor {
    pub fn polystrata() -> Self {
        Self {
            familia: "polystrata".to_owned(),
            herramientas_nativas: true,
            tope_razonamiento_por_paso: true,
            streaming: true,
            cancelacion_al_desconectar: true,
            conteo_tokens: true,
            cache_kv_prefijo: true,
            soporta_latente: false,
            ventana_tokens: None,
        }
    }

    pub fn strata() -> Self {
        Self {
            familia: "strata".to_owned(),
            ..Self::polystrata()
        }
    }

    pub fn llama_cpp() -> Self {
        Self {
            familia: "llama_cpp".to_owned(),
            herramientas_nativas: false,
            tope_razonamiento_por_paso: false,
            streaming: true,
            cancelacion_al_desconectar: true,
            conteo_tokens: true,
            cache_kv_prefijo: true,
            soporta_latente: false,
            ventana_tokens: None,
        }
    }

    pub fn basico(familia: impl Into<String>) -> Self {
        Self {
            familia: familia.into(),
            herramientas_nativas: false,
            tope_razonamiento_por_paso: false,
            streaming: false,
            cancelacion_al_desconectar: false,
            conteo_tokens: false,
            cache_kv_prefijo: false,
            soporta_latente: false,
            ventana_tokens: None,
        }
    }

    /// Lista legible de funciones desactivadas por degradación limpia del motor.
    pub fn degradaciones(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if !self.herramientas_nativas {
            out.push("sin_herramientas_nativas");
        }
        if !self.tope_razonamiento_por_paso {
            out.push("sin_tope_razonamiento_por_paso");
        }
        if !self.streaming || !self.cancelacion_al_desconectar {
            out.push("sin_corte_streaming");
        }
        if !self.conteo_tokens {
            out.push("sin_conteo_tokens");
        }
        if !self.cache_kv_prefijo {
            out.push("sin_cache_kv_prefijo");
        }
        if !self.soporta_latente {
            out.push("sin_control_latente");
        }
        out
    }
}

/// Trait polimórfico de modelo intercambiable.
pub trait Modelo: Send + Sync {
    /// Identificador estable del modelo.
    fn id(&self) -> &str;
    /// Capacidades declaradas.
    fn capacidades(&self) -> CapacidadesModelo;
    /// Presupuesto de contexto en tokens.
    fn presupuesto_contexto(&self) -> usize {
        self.capacidades().presupuesto_contexto
    }
    /// Nivel de razonamiento máximo soportado (0..=3).
    fn nivel_razonamiento_max(&self) -> u8 {
        self.capacidades().nivel_razonamiento_max
    }
}

/// Modelo local servido por PolyStrata en producción.
#[derive(Debug, Clone)]
pub struct ModeloLocalStrata {
    pub id: String,
    pub presupuesto_contexto: usize,
    pub nivel_razonamiento_max: u8,
}

impl ModeloLocalStrata {
    pub fn nuevo(
        id: impl Into<String>,
        presupuesto_contexto: usize,
        nivel_razonamiento_max: u8,
    ) -> Self {
        Self {
            id: id.into(),
            presupuesto_contexto,
            nivel_razonamiento_max: nivel_razonamiento_max.min(3),
        }
    }

    pub fn desde_calibracion(id: impl Into<String>, ctx_modelo: i64) -> Self {
        let ctx = usize::try_from(ctx_modelo.max(4096)).unwrap_or(32_768);
        Self::nuevo(id, ctx, 3)
    }

    pub fn desde_capacidades(
        id: impl Into<String>,
        presupuesto_contexto: usize,
        caps: &CapacidadesMotor,
    ) -> Self {
        // O8: respetar el límite `caps.ventana_tokens` del motor en vez de anularlo con `.max(presupuesto_contexto)`.
        let ctx = caps.ventana_tokens.map_or(presupuesto_contexto, |v| {
            presupuesto_contexto.min((v as usize).saturating_mul(4))
        });
        Self::nuevo(id, ctx, 3)
    }
}

impl Modelo for ModeloLocalStrata {
    fn id(&self) -> &str {
        &self.id
    }

    fn capacidades(&self) -> CapacidadesModelo {
        CapacidadesModelo {
            presupuesto_contexto: self.presupuesto_contexto,
            nivel_razonamiento_max: self.nivel_razonamiento_max,
            soporta_herramientas: true,
            soporta_memoria: true,
        }
    }
}

/// Modelo simulado para pruebas deterministas sin GPU.
#[derive(Debug, Clone)]
pub struct ModeloSimulado {
    pub id: String,
    pub presupuesto_contexto: usize,
    pub nivel_razonamiento_max: u8,
}

impl ModeloSimulado {
    pub fn nuevo(
        id: impl Into<String>,
        presupuesto_contexto: usize,
        nivel_razonamiento_max: u8,
    ) -> Self {
        Self {
            id: id.into(),
            presupuesto_contexto,
            nivel_razonamiento_max: nivel_razonamiento_max.min(3),
        }
    }
}

impl Modelo for ModeloSimulado {
    fn id(&self) -> &str {
        &self.id
    }

    fn capacidades(&self) -> CapacidadesModelo {
        CapacidadesModelo {
            presupuesto_contexto: self.presupuesto_contexto,
            nivel_razonamiento_max: self.nivel_razonamiento_max,
            soporta_herramientas: true,
            soporta_memoria: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modelos_intercambiables_via_dyn() {
        let local: Box<dyn Modelo> = Box::new(ModeloLocalStrata::desde_calibracion(
            "modelo-local-v4",
            65_536,
        ));
        let sim: Box<dyn Modelo> = Box::new(ModeloSimulado::nuevo("sim", 4096, 2));
        assert_eq!(local.id(), "modelo-local-v4");
        assert_eq!(local.presupuesto_contexto(), 65_536);
        assert_eq!(local.nivel_razonamiento_max(), 3);
        assert_eq!(sim.nivel_razonamiento_max(), 2);
        assert_ne!(local.presupuesto_contexto(), sim.presupuesto_contexto());
    }
}
