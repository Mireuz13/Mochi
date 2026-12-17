//! Crédito con olvido: cuánto conviene algo según cómo le fue, con más peso a lo reciente.
//!
//! Una sola cuenta para todo lo que el harness aprende de a «sirvió / no sirvió». Cada vez que se usa, lo anterior vale
//! γ = [`GAMMA`]: `n ← γ·n + 1`, `k ← γ·k + y` (y = 1 si sirvió). La creencia es Beta(a₀ + k, b₀ + n − k), con a₀ y b₀
//! del prior de quien la use. Así una cuenta nunca pasa de 1/(1 − γ) = 20 observaciones efectivas y sigue al modelo si
//! cambia.
//!
//! Fuentes:
//! - Muestreo de Thompson: Thompson (1933), «On the likelihood that one unknown probability exceeds another».
//! - Thompson con descuento para recompensas que cambian: Raj y Kalyani (2017), «Taming non-stationary bandits: a
//!   Bayesian approach», arXiv 1707.09727. Ellos descuentan todos los brazos en cada ronda; aquí se descuenta solo al
//!   usar, como ya hacía `experiencia.rs` con `n_eff`/`k_eff` (misma γ).
//! - Muestras de Gamma: Marsaglia y Tsang (2000), «A simple method for generating gamma variables», ACM TOMS 26(3).

use serde::{Deserialize, Serialize};

/// Peso de lo anterior en cada observación. Es la misma γ de `experiencia::BF_GAMMA`.
pub const GAMMA: f64 = 0.95;

/// Conteos descontados de una cosa: usos (`n`) y veces que sirvió (`k`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Cuenta {
    pub n: f64,
    pub k: f64,
}

impl Cuenta {
    pub fn observar(&mut self, sirvio: bool) {
        self.n = GAMMA * self.n + 1.0;
        self.k = GAMMA * self.k + if sirvio { 1.0 } else { 0.0 };
    }

    /// Creencia sobre la tasa con el prior dado.
    pub fn posterior(self, prior: Beta) -> Beta {
        Beta {
            a: prior.a + self.k,
            b: prior.b + (self.n - self.k).max(0.0),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Beta {
    pub a: f64,
    pub b: f64,
}

impl Beta {
    /// Beta(κ·tasa, κ·(1 − tasa)): un prior con media `tasa` que vale κ observaciones.
    pub fn con_media(tasa: f64, kappa: f64) -> Self {
        let t = tasa.clamp(0.01, 0.99);
        Self {
            a: kappa * t,
            b: kappa * (1.0 - t),
        }
    }

    pub fn media(self) -> f64 {
        self.a / (self.a + self.b)
    }

    /// Una muestra, con dos Gamma (θ = X / (X + Y)).
    pub fn muestra(self, r: &mut Azar) -> f64 {
        let x = r.gamma(self.a);
        let y = r.gamma(self.b);
        if x + y <= 0.0 {
            self.media()
        } else {
            x / (x + y)
        }
    }
}

/// xorshift64*: determinista por semilla, para que el mismo estado dé la misma decisión.
pub struct Azar(u64);

impl Azar {
    pub fn nuevo(semilla: u64) -> Self {
        Self(semilla.max(1))
    }

    fn u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniforme en (0, 1).
    pub fn uniforme(&mut self) -> f64 {
        ((self.u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniforme(), self.uniforme());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// Marsaglia y Tsang; para forma < 1, Gamma(k + 1)·U^(1/k).
    fn gamma(&mut self, k: f64) -> f64 {
        if k <= 0.0 {
            return 0.0;
        }
        if k < 1.0 {
            let u = self.uniforme();
            return self.gamma(k + 1.0) * u.powf(1.0 / k);
        }
        let d = k - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.uniforme();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn la_cuenta_olvida_y_no_pasa_de_veinte() {
        let mut c = Cuenta::default();
        for _ in 0..500 {
            c.observar(false);
        }
        assert!((c.n - 20.0).abs() < 1e-6 && c.k == 0.0);
        for _ in 0..40 {
            c.observar(true);
        }
        // Tras 40 éxitos seguidos lo reciente manda: k = 20·(1 − 0,95⁴⁰) ≈ 17,4 de n = 20, media ≈ 0,74.
        assert!(c.posterior(Beta::con_media(0.1, 4.0)).media() > 0.7);
    }

    #[test]
    fn coincide_con_los_conteos_de_experiencia() {
        // experiencia.rs: n_eff = 20·(1 − 0,95^vista) cuando todo se observó con esta misma regla.
        let mut c = Cuenta::default();
        for _ in 0..7 {
            c.observar(true);
        }
        assert!((c.n - 20.0 * (1.0 - GAMMA.powi(7))).abs() < 1e-9);
        assert_eq!(GAMMA, crate::experiencia::BF_GAMMA);
    }

    #[test]
    fn thompson_es_determinista_y_respeta_la_media() {
        let b = Beta { a: 2.0, b: 6.0 };
        let mut r = Azar::nuevo(7);
        let n = 20_000;
        let media: f64 = (0..n).map(|_| b.muestra(&mut r)).sum::<f64>() / n as f64;
        assert!((media - 0.25).abs() < 0.01, "{media}");
        let (mut x, mut y) = (Azar::nuevo(3), Azar::nuevo(3));
        assert_eq!(b.muestra(&mut x), b.muestra(&mut y));
    }
}
