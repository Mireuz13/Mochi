//! Adaptador por modelo de [`super::jepa`] (mejora `adaptacion_film`).
//!
//! La red se entrena con tareas de prueba de los modelos ya medidos; el uso real y un modelo nuevo son distintos.
//! Al cerrar cada tarea esto aprende un sesgo por régimen que depende del último paso (FiLM solo aditivo) y lo mezcla
//! con la red según cuánto haya acertado de verdad.
//!
//! * Salida por RÉGIMEN, no por cabeza: un mismo sesgo para todas las opciones no puede cambiar cuál gana.
//! * Se compara contra la propia red, así que el peso solo sube si de verdad acierta más que ella.
//! * Peso por evidencia (Hedge por tarea): en la simulación de `scripts/verificacion_formulas.py §G` no pierde
//!   contra la red sola ni con un adversario que invierte el sesgo en cada tarea.
//! * El estado es un evento de la tarea de la que aprendió (`adaptador_jepa`): sin archivos ni tablas propias.
//!
//! Medido 2026-12-13 en las 12 tareas reales, en orden y con una red que no las vio (3 semillas): acierto 74 → 78 %,
//! entropía 0,68 → 0,65. Con un modelo que la red nunca vio: Qwen4 0,674 → 0,525 e Inkling 0,816 → 0,760.

use super::jepa::{DIM_OBSERVACION, NUM_REGIMENES, ObservacionPasoJepa, RegimenTrayectoria};
use crate::{persistencia::Almacen, tipos::Tarea};
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Tipo del evento que guarda el estado.
const EVENTO: &str = "adaptador_jepa";

/// Una ventana cuyo futuro ya se conoce.
#[derive(Debug, Clone)]
pub struct VentanaObservada {
    pub ultimo: ObservacionPasoJepa,
    /// Probabilidades de la red sin adaptar.
    pub base: [f64; NUM_REGIMENES],
    pub regimen: RegimenTrayectoria,
}

const PASO: f64 = 0.05;
const ENCOGER: f64 = 0.02;
const SESGO_MAX: f64 = 2.0;
/// Ventanas vecinas comparten 5 de sus 6 pasos futuros: cada una vale 1/6 de evidencia.
const EVIDENCIA: f64 = 1.0 / 6.0;
/// Fracción del peso que vuelve a 0,5 en cada tarea, para poder cambiar de opinión.
const RETORNO: f64 = 0.02;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EstadoAdaptador {
    pub modelo: String,
    /// Pesos de la red sobre la que se aprendió; con otra red el sesgo no vale y se parte de cero.
    pub red: String,
    /// Una fila por régimen: [`DIM_OBSERVACION`] rasgos y el término fijo.
    pub sesgo: Vec<Vec<f64>>,
    /// Log-razón a favor de la versión adaptada (0 = mitad y mitad).
    pub evidencia: f64,
    pub tareas: u64,
}

pub(super) fn softmax(l: [f64; NUM_REGIMENES]) -> [f64; NUM_REGIMENES] {
    let max = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e = l.map(|v| (v - max).exp());
    let suma: f64 = e.iter().sum();
    e.map(|v| v / suma)
}

impl EstadoAdaptador {
    pub fn nuevo(modelo: &str, red: &str) -> Self {
        Self {
            modelo: modelo.to_owned(),
            red: red.to_owned(),
            sesgo: vec![vec![0.0; DIM_OBSERVACION + 1]; NUM_REGIMENES],
            evidencia: 0.0,
            tareas: 0,
        }
    }

    /// Lo último aprendido para este modelo con estos pesos, o un estado en blanco (que no cambia nada).
    pub fn de(db: &Almacen, modelo: &str, red: &str) -> Result<Self> {
        Ok(db
            .ultimo_evento_de_modelo(EVENTO, modelo, red)?
            .and_then(|t| serde_json::from_str::<Self>(&t).ok())
            .filter(|e| {
                e.sesgo.len() == NUM_REGIMENES
                    && e.sesgo.iter().all(|f| f.len() == DIM_OBSERVACION + 1)
            })
            .unwrap_or_else(|| Self::nuevo(modelo, red)))
    }

    pub fn ya_aprendio(db: &Almacen, tarea: &str) -> Result<bool> {
        Ok(!db.recientes_tarea(tarea, EVENTO, 1)?.is_empty())
    }

    pub fn guardar(&self, db: &Almacen, tarea: &Tarea) -> Result<()> {
        db.registrar_evento_tarea(
            &tarea.sesion,
            &tarea.id,
            EVENTO,
            &serde_json::to_string(self)?,
        )?;
        Ok(())
    }

    /// Peso de la versión adaptada en la mezcla, en (0, 1).
    pub fn peso(&self) -> f64 {
        1.0 / (1.0 + (-self.evidencia).exp())
    }

    fn adaptada(
        &self,
        base: &[f64; NUM_REGIMENES],
        x: &ObservacionPasoJepa,
    ) -> [f64; NUM_REGIMENES] {
        softmax(std::array::from_fn(|c| {
            let f = &self.sesgo[c];
            base[c].max(1e-12).ln()
                + f[DIM_OBSERVACION]
                + f.iter()
                    .zip(&x.rasgos)
                    .map(|(w, v)| w * f64::from(*v))
                    .sum::<f64>()
        }))
    }

    pub fn mezclar(
        &self,
        base: &[f64; NUM_REGIMENES],
        x: &ObservacionPasoJepa,
    ) -> [f64; NUM_REGIMENES] {
        if x.rasgos.iter().any(|v| !v.is_finite()) {
            return *base;
        }
        let (w, a) = (self.peso(), self.adaptada(base, x));
        std::array::from_fn(|c| w * a[c] + (1.0 - w) * base[c])
    }

    pub fn aprender(&mut self, ventanas: &[VentanaObservada]) {
        let v: Vec<_> = ventanas
            .iter()
            .filter(|v| v.ultimo.rasgos.iter().all(|x| x.is_finite()))
            .collect();
        if v.is_empty() {
            return;
        }
        let mut grad = vec![vec![0.0; DIM_OBSERVACION + 1]; NUM_REGIMENES];
        for o in &v {
            let a = self.adaptada(&o.base, &o.ultimo);
            let y = o.regimen.indice();
            // Evidencia con el sesgo de ANTES de ver esta tarea.
            self.evidencia += EVIDENCIA * (a[y].max(1e-6).ln() - o.base[y].max(1e-6).ln());
            for c in 0..NUM_REGIMENES {
                let err = f64::from(u8::from(c == y)) - a[c];
                for (g, x) in grad[c].iter_mut().zip(o.ultimo.rasgos.iter().chain(&[1.0])) {
                    *g += err * f64::from(*x);
                }
            }
        }
        let w = (1.0 - RETORNO) * self.peso() + RETORNO * 0.5;
        self.evidencia = (w / (1.0 - w)).ln();
        let escala = PASO / (v.len() as f64).sqrt();
        for (fila, g) in self.sesgo.iter_mut().zip(&grad) {
            for (s, g) in fila.iter_mut().zip(g) {
                *s = (*s * (1.0 - ENCOGER) + escala * g).clamp(-SESGO_MAX, SESGO_MAX);
            }
        }
        self.tareas += 1;
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn obs(v: f32) -> ObservacionPasoJepa {
        ObservacionPasoJepa {
            rasgos: [v; DIM_OBSERVACION],
        }
    }

    fn tarea(regimen: RegimenTrayectoria) -> Vec<VentanaObservada> {
        (0..20)
            .map(|i| VentanaObservada {
                ultimo: obs(i as f32 / 20.0),
                base: [0.6, 0.1, 0.1, 0.2],
                regimen,
            })
            .collect()
    }

    #[test]
    fn sin_aprender_es_la_identidad() {
        let base = [0.6, 0.1, 0.1, 0.2];
        for (a, b) in EstadoAdaptador::nuevo("m", "r")
            .mezclar(&base, &obs(0.7))
            .iter()
            .zip(&base)
        {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn un_modelo_que_siempre_se_atasca_cambia_la_clase_ganadora() {
        let mut e = EstadoAdaptador::nuevo("m", "r");
        for _ in 0..60 {
            e.aprender(&tarea(RegimenTrayectoria::AtascadoCompilacion));
        }
        let p = e.mezclar(&[0.6, 0.1, 0.1, 0.2], &obs(0.5));
        assert!(p[3] > p[0], "{p:?}");
        assert!(e.peso() > 0.9);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn si_adaptar_empeora_el_peso_baja_y_manda_la_red() {
        let mut e = EstadoAdaptador::nuevo("m", "r");
        for i in 0..80 {
            e.aprender(&tarea(if i % 2 == 0 {
                RegimenTrayectoria::AtascadoCompilacion
            } else {
                RegimenTrayectoria::AvanceSano
            }));
            // Sesgo falso a propósito: lo aprendido es siempre lo contrario de lo que viene.
            let s = if i % 2 == 0 { 2.0 } else { -2.0 };
            e.sesgo[3][DIM_OBSERVACION] = s;
        }
        assert!(e.peso() < 0.1, "peso {}", e.peso());
    }

    #[test]
    fn coincide_con_la_simulacion_de_verificacion_formulas() {
        use RegimenTrayectoria::{AtascadoCompilacion as Atasco, AvanceSano as Sano};
        let mut e = EstadoAdaptador::nuevo("m", "r");
        for r in [Atasco, Atasco, Sano, Atasco] {
            e.aprender(&tarea(r));
        }
        let p = e.mezclar(&[0.6, 0.1, 0.1, 0.2], &obs(0.5));
        // Valores de `AdaptadorRegimenSim` (Python) con las mismas tareas.
        assert!((e.evidencia - 0.055568289).abs() < 1e-6, "{}", e.evidencia);
        assert!(
            (p[0] - 0.42906179).abs() < 1e-6 && (p[3] - 0.41313268).abs() < 1e-6,
            "{p:?}"
        );
    }
}
