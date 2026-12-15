//! Contrato `SelectorSistema1` (Laya V1, plazo <= 50 ms) e implementaciones.

use std::time::Duration;

use crate::oop::memoria::{Recuerdo, puntuacion_relevancia};
use crate::oop::razonamiento::{NivelRazon, decidir_razonamiento_adaptativo};

/// Estado del turno entregado al selector de Sistema 1.
/// Incluye tanto la consulta original como la acción concreta y el historial en turnos multipaso.
#[derive(Debug, Clone)]
pub struct EstadoTurno {
    /// Consulta/objetivo original del turno.
    pub consulta: String,
    /// Acción concreta del paso actual en ejecución multipaso (`None` en turno de paso único).
    pub accion_actual: Option<String>,
    /// Historial de pasos ya ejecutados en el turno.
    pub historial_pasos: Vec<String>,
    pub proyecto: Option<String>,
    pub paso: u32,
    pub ultimo: String,
    pub escalamiento: u8,
    pub esfuerzo_usuario: Option<String>,
}

impl EstadoTurno {
    pub fn nuevo(consulta: impl Into<String>, proyecto: Option<String>, paso: u32) -> Self {
        Self {
            consulta: consulta.into(),
            accion_actual: None,
            historial_pasos: Vec::new(),
            proyecto,
            paso,
            ultimo: "ninguno".into(),
            escalamiento: 0,
            esfuerzo_usuario: None,
        }
    }

    /// Texto efectivo del paso: combina la acción concreta (si existe) con la consulta original.
    pub fn texto_paso(&self) -> &str {
        self.accion_actual
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.consulta)
    }
}

/// Decisión conjunta propuesta por Sistema 1 (razonamiento + recuerdo + confianza).
#[derive(Debug, Clone, PartialEq)]
pub struct ResultadoSelector {
    pub nivel_razonamiento: NivelRazon,
    pub tope_razonamiento: i64,
    pub recuerdo: Option<(String, u32)>,
    pub confianza: f32,
}

impl ResultadoSelector {
    pub fn nuevo(
        nivel: NivelRazon,
        tope: i64,
        recuerdo: Option<(String, u32)>,
        confianza: f32,
    ) -> Self {
        Self {
            nivel_razonamiento: nivel,
            tope_razonamiento: tope,
            recuerdo,
            confianza,
        }
    }
}

/// Convierte `NivelRazon` a índice ordinal `0..=3` para validar contra `Modelo::nivel_razonamiento_max`.
pub fn orden_nivel(n: NivelRazon) -> u8 {
    match n {
        NivelRazon::R0Mecanico => 0,
        NivelRazon::R1Tactico => 1,
        NivelRazon::R2Analitico => 2,
        NivelRazon::R3Maximo => 3,
    }
}

/// Contrato polimórfico de Laya V1 / Sistema 1: método único `decidir` acotado a `plazo_ms` (50 ms).
pub trait SelectorSistema1: Send + Sync {
    fn decidir(
        &self,
        estado: &EstadoTurno,
        candidatos: &[Recuerdo],
        plazo_ms: u64,
    ) -> ResultadoSelector;
}

/// Selector de producción sin GPU extra: combina el clasificador adaptativo R0-R3
/// (`turno::decidir_razonamiento_adaptativo`) con puntuación léxica rápida (< 1 ms)
/// y abstención segura cuando ningún candidato supera `umbral_recuerdo`.
pub struct SelectorAdaptativo {
    pub p1_base: i64,
    pub p2_base: i64,
    pub umbral_recuerdo: f32,
}

impl SelectorAdaptativo {
    pub fn nuevo(p1_base: i64, p2_base: i64, umbral_recuerdo: f32) -> Self {
        Self {
            p1_base,
            p2_base,
            umbral_recuerdo,
        }
    }
}

impl Default for SelectorAdaptativo {
    fn default() -> Self {
        Self::nuevo(48, 24, 0.35)
    }
}

impl SelectorSistema1 for SelectorAdaptativo {
    fn decidir(
        &self,
        estado: &EstadoTurno,
        candidatos: &[Recuerdo],
        _plazo_ms: u64,
    ) -> ResultadoSelector {
        let texto_eval = estado.texto_paso();
        let (nivel, tope) = decidir_razonamiento_adaptativo(
            texto_eval,
            i64::from(estado.paso.max(1)),
            &estado.ultimo,
            estado.escalamiento,
            estado.esfuerzo_usuario.as_deref(),
            self.p1_base,
            self.p2_base,
        );
        let mut mejor: Option<(&Recuerdo, f32)> = None;
        for c in candidatos.iter().take(2) {
            let sc = puntuacion_relevancia(texto_eval, c);
            if mejor.is_none_or(|(_, s_prev)| sc > s_prev) {
                mejor = Some((c, sc));
            }
        }
        match mejor {
            Some((rec, sc)) if sc >= self.umbral_recuerdo => {
                ResultadoSelector::nuevo(nivel, tope, Some((rec.clave.clone(), rec.revision)), sc)
            }
            _ => ResultadoSelector::nuevo(nivel, tope, None, 1.0),
        }
    }
}

/// Selector determinista por reglas (útil como línea base y pruebas).
pub struct SelectorReglas {
    pub nivel_base: NivelRazon,
    pub confianza_base: f32,
}

impl SelectorReglas {
    pub fn nuevo(nivel_base: NivelRazon, confianza_base: f32) -> Self {
        Self {
            nivel_base,
            confianza_base,
        }
    }
}

impl SelectorSistema1 for SelectorReglas {
    fn decidir(
        &self,
        _estado: &EstadoTurno,
        candidatos: &[Recuerdo],
        _plazo_ms: u64,
    ) -> ResultadoSelector {
        let recuerdo = candidatos.first().map(|r| (r.clave.clone(), r.revision));
        ResultadoSelector::nuevo(self.nivel_base, 48, recuerdo, self.confianza_base)
    }
}

/// Selector simulado de Laya V1 con umbral de confianza, abstención, recuerdo forzado y latencia simulada.
pub struct SelectorLayaSimulado {
    pub nivel_base: NivelRazon,
    pub confianza_base: f32,
    pub umbral_confianza: f32,
    pub demora_ms: Option<u64>,
    pub abstener: bool,
    pub recuerdo_forzado: Option<(String, u32)>,
}

impl SelectorLayaSimulado {
    pub fn nuevo(nivel_base: NivelRazon, confianza_base: f32, umbral_confianza: f32) -> Self {
        Self {
            nivel_base,
            confianza_base,
            umbral_confianza,
            demora_ms: None,
            abstener: false,
            recuerdo_forzado: None,
        }
    }

    pub fn con_timeout(mut self) -> Self {
        self.demora_ms = Some(120);
        self
    }

    pub fn con_demora_ms(mut self, ms: u64) -> Self {
        self.demora_ms = Some(ms);
        self
    }

    pub fn con_abstencion(mut self) -> Self {
        self.abstener = true;
        self
    }

    pub fn con_recuerdo_forzado(mut self, clave: impl Into<String>, revision: u32) -> Self {
        self.recuerdo_forzado = Some((clave.into(), revision));
        self
    }
}

impl SelectorSistema1 for SelectorLayaSimulado {
    fn decidir(
        &self,
        _estado: &EstadoTurno,
        candidatos: &[Recuerdo],
        _plazo_ms: u64,
    ) -> ResultadoSelector {
        if let Some(ms) = self.demora_ms {
            std::thread::sleep(Duration::from_millis(ms));
        }
        if self.abstener {
            return ResultadoSelector::nuevo(NivelRazon::R0Mecanico, 24, None, 0.0);
        }
        let recuerdo = self
            .recuerdo_forzado
            .clone()
            .or_else(|| candidatos.first().map(|r| (r.clave.clone(), r.revision)));
        let confianza =
            if self.confianza_base.is_finite() && self.confianza_base < self.umbral_confianza {
                0.0
            } else {
                self.confianza_base
            };
        ResultadoSelector::nuevo(self.nivel_base, 48, recuerdo, confianza)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oop::memoria::Ambito;

    #[test]
    fn selector_adaptativo_clasifica_r3_y_elige_recuerdo_relevante() {
        let s = SelectorAdaptativo::default();
        let estado = EstadoTurno::nuevo(
            "Diseña una base de datos con migraciones SQLite WAL",
            Some("clinica".into()),
            1,
        );
        let cands = vec![Recuerdo::nuevo(
            "bd-wal",
            2,
            true,
            Ambito::Proyecto,
            "Las migraciones SQLite usan modo WAL y PRAGMA foreign_keys=ON",
            Some("clinica".into()),
        )];
        let res = s.decidir(&estado, &cands, 50);
        assert_eq!(res.nivel_razonamiento, NivelRazon::R3Maximo);
        assert_eq!(res.tope_razonamiento, 1536);
        assert_eq!(res.recuerdo, Some(("bd-wal".into(), 2)));
        assert!(res.confianza >= 0.35);
    }

    #[test]
    fn selector_adaptativo_se_abstiene_si_recuerdo_no_aplica() {
        let s = SelectorAdaptativo::default();
        let estado = EstadoTurno::nuevo("Lista los archivos del directorio", None, 1);
        let cands = vec![Recuerdo::nuevo(
            "factura",
            1,
            true,
            Ambito::Global,
            "Regla tributaria para boletas Isapre",
            None,
        )];
        let res = s.decidir(&estado, &cands, 50);
        assert!(res.recuerdo.is_none());
    }
}
