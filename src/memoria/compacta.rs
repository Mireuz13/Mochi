use anyhow::{Result, ensure};
use rusqlite::{Statement, params};

pub(super) struct Compacto {
    pub(super) escala: f64,
    pub(super) norma: f64,
    pub(super) error: f64,
    pub(super) bytes: Vec<u8>,
}

impl Compacto {
    pub(super) fn nuevo(vector: &[f32]) -> Result<Self> {
        let maximo = vector
            .iter()
            .map(|n| f64::from(n.abs()))
            .fold(0.0, f64::max);
        ensure!(
            maximo > 0.0 && vector.iter().all(|v| v.is_finite()),
            "vector compacto inválido"
        );
        let escala = maximo / 127.0;
        let mut norma = 0.0;
        let mut error = 0.0;
        let mut bytes = Vec::with_capacity(vector.len());
        for &valor in vector {
            let valor = f64::from(valor);
            let entero = (valor / escala).round() as i8;
            let aproximado = f64::from(entero) * escala;
            norma += aproximado * aproximado;
            error += (valor - aproximado).powi(2);
            bytes.push(entero as u8);
        }
        Ok(Self {
            escala,
            norma: norma.sqrt(),
            error: error.sqrt(),
            bytes,
        })
    }

    pub(super) fn guardar(
        &self,
        stmt: &mut Statement<'_>,
        evento: i64,
        modelo: &str,
        comienzo: usize,
        sesion: &str,
        objetivo: Option<&str>,
    ) -> Result<()> {
        stmt.execute(params![
            evento,
            modelo,
            comienzo,
            sesion,
            objetivo,
            self.escala,
            self.norma,
            self.error,
            self.bytes
        ])?;
        Ok(())
    }
}

pub(super) const INSERTAR: &str = "INSERT OR IGNORE INTO memoria_compacta
    (evento,modelo,comienzo,sesion,objetivo,escala,norma,error,vector) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)";

pub(super) fn floats(blob: &[u8]) -> Result<Vec<f32>> {
    let (trozos, resto) = blob.as_chunks::<4>();
    ensure!(
        resto.is_empty() && !trozos.is_empty(),
        "vector SQLite inválido"
    );
    Ok(trozos.iter().map(|n| f32::from_le_bytes(*n)).collect())
}

pub(super) struct Consulta {
    codificada: Compacto,
    norma: f64,
    error_redondeo: f64,
}

impl Consulta {
    pub(super) fn nueva(vector: &[f32]) -> Result<Self> {
        let eps = (vector.len() as f64 + 2.0) * f64::from(f32::EPSILON);
        ensure!(
            eps < 0.25,
            "dimensión semántica fuera del rango de cuantización"
        );
        Ok(Self {
            codificada: Compacto::nuevo(vector)?,
            norma: vector
                .iter()
                .map(|x| f64::from(*x).powi(2))
                .sum::<f64>()
                .sqrt(),
            error_redondeo: eps / (1.0 - eps),
        })
    }

    pub(super) fn techo(&self, escala: f64, norma: f64, error: f64, vector: &[u8]) -> Result<f64> {
        ensure!(
            self.codificada.bytes.len() == vector.len(),
            "dimensión compacta inválida"
        );
        ensure!(
            [escala, norma, error]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0),
            "metadatos compactos inválidos"
        );
        // Hasta 4096 componentes de 8 bits caben holgadamente en un acumulador i32.
        let producto: i32 = self
            .codificada
            .bytes
            .iter()
            .zip(vector)
            .map(|(&a, &b)| i32::from(a as i8) * i32::from(b as i8))
            .sum();
        let aproximado = producto as f64 * self.codificada.escala * escala;
        // Cauchy–Schwarz sobre los dos residuos, más el redondeo de la suma exacta en f32.
        Ok(aproximado
            + self.codificada.error * norma
            + self.norma * error
            + self.error_redondeo * self.norma * (norma + error)
            + 1.0e-9)
    }
}

#[cfg(test)]
mod pruebas {
    use super::{Compacto, Consulta};
    use crate::memoria::unitario;
    use anyhow::Result;

    #[test]
    fn la_cota_cubre_el_coseno_original_en_distintas_dimensiones() -> Result<()> {
        let mut semilla = 0x853c49e6748fea9bu64;
        let mut muestra = || {
            semilla = semilla
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (semilla >> 32) as i32 as f32 / i32::MAX as f32
        };
        for dimension in [8, 384, 4096] {
            let q = unitario((0..dimension).map(|_| muestra()).collect())?;
            let consulta = Consulta::nueva(&q)?;
            for i in -24..=24 {
                let correlacion = i as f32 / 24.0;
                let v = unitario(
                    q.iter()
                        .map(|&x| x * correlacion + muestra() * (1.0 - correlacion.abs()))
                        .collect(),
                )?;
                let exacto: f32 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
                let c = Compacto::nuevo(&v)?;
                assert!(
                    f64::from(exacto) <= consulta.techo(c.escala, c.norma, c.error, &c.bytes)?,
                    "dimensión {dimension}, correlación {correlacion}, coseno {exacto}"
                );
            }
        }
        Ok(())
    }
}
