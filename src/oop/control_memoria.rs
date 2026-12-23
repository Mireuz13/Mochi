//! ¿Una lección ayuda, o la tarea habría salido bien igual? Grupo de control para la memoria de experiencia.
//!
//! El crédito de `experiencia.rs` cuenta en cuántas tareas que vieron la lección no volvió el problema. Sin tareas que no
//! la vieran no hay con qué comparar: en la base local (2026-12-22) la lección de flujo figuraba con «ayudó en 87 de
//! 104», el 84 %, y las tareas de ese modelo se completaban el 86 % de las veces.
//!
//! Aquí cada lección que iba a entrar se sortea por tarea: se muestra o se guarda. Las dos ramas se juzgan con la misma
//! regla de crédito y llevan su [`Cuenta`] con olvido. La creencia de cada rama es Beta(1 + k, 1 + n − k), y la lección
//! se muestra con probabilidad `PISO + (1 − 2·PISO)·P(con > sin + MARGEN)`: muestreo de Thompson con un piso, para que
//! ninguna rama se quede sin datos y una lección que dejó de servir (o volvió a servir) se note.
//! Verificado en `scripts/verificacion_formulas.py §H`.

use super::credito::{Azar, Beta, Cuenta};
use sha2::{Digest, Sha256};

/// Probabilidad mínima de cada rama.
pub const PISO: f64 = 0.1;
/// Lo que una lección tiene que mejorar para pagar los tokens que ocupa.
pub const MARGEN: f64 = 0.02;

/// Cómo salieron las tareas con la lección y sin ella.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Comparacion {
    pub con: Cuenta,
    pub sin: Cuenta,
}

impl Comparacion {
    pub fn observar(&mut self, mostrada: bool, bien: bool) {
        if mostrada {
            self.con.observar(bien);
        } else {
            self.sin.observar(bien);
        }
    }
}

/// Decide si una lección ya elegida entra al contexto de esta tarea.
pub trait AsignadorMemoria: Send + Sync {
    fn mostrar(&self, tarea: &str, leccion: i64, c: &Comparacion) -> bool;
}

/// Muestra todo lo elegido: el comportamiento de siempre.
pub struct SiempreMostrar;

impl AsignadorMemoria for SiempreMostrar {
    fn mostrar(&self, _: &str, _: i64, _: &Comparacion) -> bool {
        true
    }
}

/// Sorteo con grupo de control (`memoria_con_control`). La misma tarea, lección y cuenta dan la misma decisión.
pub struct GrupoDeControl;

impl AsignadorMemoria for GrupoDeControl {
    fn mostrar(&self, tarea: &str, leccion: i64, c: &Comparacion) -> bool {
        let h = Sha256::digest(format!("{tarea}|{leccion}"));
        let semilla = h[..8].iter().fold(0u64, |s, b| (s << 8) | u64::from(*b));
        let mut r = Azar::nuevo(semilla);
        let u = r.uniforme();
        if u < PISO {
            return true;
        }
        if u < 2.0 * PISO {
            return false;
        }
        let prior = Beta { a: 1.0, b: 1.0 };
        let con = c.con.posterior(prior).muestra(&mut r);
        let sin = c.sin.posterior(prior).muestra(&mut r);
        con > sin + MARGEN
    }
}

/// El asignador que corresponde a los interruptores.
pub fn asignador() -> &'static dyn AsignadorMemoria {
    if crate::mejoras::activa("memoria_con_control") {
        &GrupoDeControl
    } else {
        &SiempreMostrar
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn comparacion(con: (usize, usize), sin: (usize, usize)) -> Comparacion {
        let mut c = Comparacion::default();
        for (rama, (bien, total)) in [(true, con), (false, sin)] {
            for i in 0..total {
                // Reparte los aciertos para que el olvido no premie el orden.
                c.observar(rama, (i * bien) / total != ((i + 1) * bien) / total);
            }
        }
        c
    }

    fn fraccion(c: &Comparacion) -> f64 {
        let n = 4_000;
        let si = (0..n)
            .filter(|t| GrupoDeControl.mostrar(&format!("t{t}"), 7, c))
            .count();
        si as f64 / f64::from(n)
    }

    #[test]
    fn sin_datos_reparte_casi_por_mitades() {
        let f = fraccion(&Comparacion::default());
        assert!((0.42..0.55).contains(&f), "{f}");
    }

    #[test]
    fn muestra_mas_lo_que_ayuda_y_casi_nunca_lo_que_estorba() {
        let ayuda = fraccion(&comparacion((36, 40), (16, 40)));
        let estorba = fraccion(&comparacion((16, 40), (36, 40)));
        assert!(ayuda > 0.85, "{ayuda}");
        assert!(estorba < 0.15, "{estorba}");
        // El piso deja datos en las dos ramas aunque la creencia sea casi segura.
        assert!(ayuda < 0.93 && estorba > 0.07, "{ayuda} {estorba}");
    }

    #[test]
    fn acertar_mucho_no_basta_si_sin_la_leccion_sale_igual() {
        // El caso medido: 84 % con la lección y 86 % de base.
        let f = fraccion(&comparacion((84, 100), (86, 100)));
        assert!(f < 0.5, "{f}");
    }

    #[test]
    fn la_decision_es_estable_por_tarea_y_leccion() {
        let c = Comparacion::default();
        for t in 0..50 {
            let t = format!("t{t}");
            assert_eq!(
                GrupoDeControl.mostrar(&t, 1, &c),
                GrupoDeControl.mostrar(&t, 1, &c)
            );
        }
    }
}
