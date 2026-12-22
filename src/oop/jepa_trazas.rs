//! Exporta de SQLite las señales numéricas que ve `nucleo_jepa`, calculadas por el MISMO código que corre en
//! producción ([`secuencia_desde_eventos`]).
//!
//! Hasta 2026-12-12 `scripts/jepa_nucleo_entrenar.py` reimplementaba esas reglas en Python y las dos copias se
//! separaron (qué es lectura, qué cambia código, cuántos errores hay): la red se entrenaba con unas señales y en
//! producción veía otras. Aquí solo salen números, nunca texto de la tarea.

use super::jepa::{
    Adaptador, BanderasPaso, NUM_REGIMENES, NucleoJepa, ObservacionPasoJepa,
    secuencia_desde_eventos,
};
use crate::tipos::Evento;
use anyhow::Result;
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// Una tarea de una traza: observaciones y banderas por paso.
#[derive(Debug, Serialize)]
pub struct TrazaJepa {
    pub archivo: String,
    pub tarea: String,
    pub modelo: String,
    pub inicio: i64,
    pub rasgos: Vec<ObservacionPasoJepa>,
    pub banderas: Vec<BanderasPaso>,
    /// Pasos (índice en `rasgos`) después de los que JEPA intervino: su futuro pudo cambiar.
    pub avisos: Vec<usize>,
    /// El modelo cerró la tarea (estado `completa`): el final de la traza es real, no un corte.
    pub completa: bool,
}

/// Lee todas las tareas de `ruta` en solo lectura. `excluir`: si el nombre del archivo o el objetivo contiene alguno
/// de esos textos (tareas reservadas), la tarea no se exporta.
pub fn exportar(ruta: &Path, excluir: &[String]) -> Result<Vec<TrazaJepa>> {
    let db = Connection::open_with_flags(ruta, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let archivo = ruta
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let mut tareas = db.prepare(
        "SELECT t.id,t.objetivo,t.max_pasos,COALESCE(p.datos,'{}'),t.estado FROM tareas t
         JOIN sesiones s ON s.id=t.sesion LEFT JOIN perfiles p ON p.id=s.perfil ORDER BY t.rowid",
    )?;
    let filas = tareas
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut lista = db.prepare(
        "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1 ORDER BY id ASC",
    )?;
    let mut salida = Vec::new();
    for (id, objetivo, max_pasos, perfil, estado) in filas {
        let donde = format!("{archivo} {objetivo}").to_lowercase();
        if excluir.iter().any(|x| donde.contains(&x.to_lowercase())) {
            continue;
        }
        let eventos = lista
            .query_map([&id], |r| {
                Ok(Evento {
                    id: r.get(0)?,
                    sesion: r.get(1)?,
                    tarea: r.get(2)?,
                    tipo: r.get(3)?,
                    contenido: r.get(4)?,
                    fecha: r.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let pares = secuencia_desde_eventos(&eventos, u32::try_from(max_pasos).unwrap_or(1));
        if pares.is_empty() {
            continue;
        }
        let (rasgos, banderas) = pares.into_iter().unzip();
        let perfil: serde_json::Value = serde_json::from_str(&perfil).unwrap_or_default();
        salida.push(TrazaJepa {
            archivo: archivo.clone(),
            tarea: id,
            modelo: perfil["motor"]["modelo"].as_str().unwrap_or("?").to_owned(),
            inicio: eventos.first().map_or(0, |e| e.fecha),
            rasgos,
            banderas,
            avisos: super::jepa::pasos_intervenidos(&eventos),
            completa: estado == "completa",
        });
    }
    Ok(salida)
}

/// Pérdida logarítmica, acierto y Brier acumulados de una forma de predecir.
#[derive(Debug, Default, Clone, Copy)]
struct Marcador {
    ventanas: usize,
    log: f64,
    aciertos: usize,
    brier: f64,
}

impl Marcador {
    fn sumar(&mut self, p: &[f64; NUM_REGIMENES], y: usize) {
        let mejor = (0..NUM_REGIMENES)
            .max_by(|a, b| p[*a].total_cmp(&p[*b]))
            .unwrap_or(0);
        self.ventanas += 1;
        self.log -= p[y].max(1e-6).ln();
        self.aciertos += usize::from(mejor == y);
        self.brier += (0..NUM_REGIMENES)
            .map(|c| (p[c] - f64::from(u8::from(c == y))).powi(2))
            .sum::<f64>();
    }

    fn json(&self) -> Value {
        let n = self.ventanas.max(1) as f64;
        let r = |x: f64| (x * 10_000.0).round() / 10_000.0;
        json!({"log_loss": r(self.log / n), "acierto": r(self.aciertos as f64 / n), "brier": r(self.brier / n)})
    }
}

/// Frecuencias de regímenes vistas hasta ahora, con un conteo previo de 1 por régimen (regla de Laplace): la
/// «climatología» de la verificación de pronósticos, la referencia contra la que se mide si un pronóstico sabe algo.
#[derive(Debug, Clone, Copy)]
struct Climatologia([f64; NUM_REGIMENES]);

impl Default for Climatologia {
    fn default() -> Self {
        Self([1.0; NUM_REGIMENES])
    }
}

impl Climatologia {
    fn prediccion(&self) -> [f64; NUM_REGIMENES] {
        let n: f64 = self.0.iter().sum();
        self.0.map(|c| c / n)
    }
}

/// Repasa las tareas en el orden en que corrieron y, en cada una, mide ANTES de aprender de ella cómo predicen la red
/// sola, el adaptador v1 y el v2 (`jepa_adaptador_v2`). Cada modelo tiene sus adaptadores, como en producción, y se
/// dejan fuera las ventanas que cambió un aviso de JEPA. Sirve para comparar las dos versiones sin correr modelos.
///
/// Trae dos referencias que no miran los pasos: `uniforme` (1/4 a cada régimen; su log loss es ln 4 ≈ 1,386) y
/// `climatologia` (las frecuencias de las tareas anteriores del mismo modelo). `habilidad` es 1 − pérdida/pérdida de
/// la climatología, para log loss y Brier: mayor que 0 si la red sabe algo más que la frecuencia de cada régimen
/// (puntajes propios, Gneiting y Raftery 2007; Brier skill score, Murphy 1973).
pub fn repasar(trazas: &[TrazaJepa]) -> Value {
    let nucleo = NucleoJepa::vigente();
    let mut orden: Vec<&TrazaJepa> = trazas.iter().collect();
    orden.sort_by_key(|t| t.inicio);
    type Estado = (Adaptador, Adaptador, [Marcador; 5], usize, Climatologia);
    let mut por_modelo: BTreeMap<&str, Estado> = BTreeMap::new();
    let mut total = [Marcador::default(); 5];
    for t in orden {
        let pasos: Vec<_> = t
            .rasgos
            .iter()
            .copied()
            .zip(t.banderas.iter().copied())
            .collect();
        let ventanas = nucleo.ventanas_observadas(&pasos, &t.avisos, t.completa);
        if ventanas.is_empty() {
            continue;
        }
        let (v1, v2, marcas, tareas, clima) = por_modelo.entry(&t.modelo).or_insert_with(|| {
            (
                Adaptador::nuevo(false, &t.modelo, ""),
                Adaptador::nuevo(true, &t.modelo, ""),
                [Marcador::default(); 5],
                0,
                Climatologia::default(),
            )
        });
        let antes = clima.prediccion();
        for o in &ventanas {
            let y = o.regimen.indice();
            let p = [
                o.base,
                v1.mezclar(&o.base, &o.ultimo),
                v2.mezclar(&o.base, &o.ultimo),
                [1.0 / NUM_REGIMENES as f64; NUM_REGIMENES],
                antes,
            ];
            for k in 0..5 {
                marcas[k].sumar(&p[k], y);
                total[k].sumar(&p[k], y);
            }
        }
        for o in &ventanas {
            clima.0[o.regimen.indice()] += 1.0;
        }
        v1.aprender(&ventanas);
        v2.aprender(&ventanas);
        *tareas += 1;
    }
    let tabla = |m: &[Marcador; 5], tareas: usize| {
        let habilidad = |k: usize| {
            let r = |x: f64| (x * 10_000.0).round() / 10_000.0;
            let (yo, ref_) = (m[k], m[4]);
            json!({"log": r(1.0 - yo.log / ref_.log.max(1e-12)), "brier": r(1.0 - yo.brier / ref_.brier.max(1e-12))})
        };
        json!({"tareas": tareas, "ventanas": m[0].ventanas, "red": m[0].json(), "v1": m[1].json(), "v2": m[2].json(),
               "uniforme": m[3].json(), "climatologia": m[4].json(),
               "habilidad": {"red": habilidad(0), "v1": habilidad(1), "v2": habilidad(2)}})
    };
    json!({
        "total": tabla(&total, por_modelo.values().map(|e| e.3).sum()),
        "por_modelo": por_modelo.iter().map(|(m, e)| ((*m).to_owned(), tabla(&e.2, e.3))).collect::<BTreeMap<_, _>>(),
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_repaso_mide_antes_de_aprender_y_separa_modelos() {
        // Una tarea con bucle de errores repetidos al final.
        let mut banderas = vec![BanderasPaso::default(); 30];
        for b in banderas.iter_mut().skip(12) {
            b.errores_abiertos = 2;
        }
        let traza = |modelo: &str, inicio| TrazaJepa {
            archivo: "a".into(),
            tarea: format!("t{inicio}"),
            modelo: modelo.into(),
            inicio,
            rasgos: vec![ObservacionPasoJepa::default(); 30],
            banderas: banderas.clone(),
            avisos: vec![],
            completa: false,
        };
        let r = repasar(&[traza("m1", 2), traza("m1", 1), traza("m2", 3)]);
        assert_eq!(r["total"]["tareas"], 3);
        assert_eq!(r["por_modelo"]["m1"]["tareas"], 2);
        // En la primera tarea de cada modelo los adaptadores aún no saben nada: m2 (una sola tarea) da igual que la red.
        let m2 = &r["por_modelo"]["m2"];
        assert_eq!(m2["v1"], m2["red"]);
        assert_eq!(m2["v2"], m2["red"]);
        let ventanas = r["total"]["ventanas"].as_u64().unwrap();
        assert!(ventanas > 0);
        // La referencia uniforme tiene log loss ln 4 en cualquier traza.
        let uniforme = r["total"]["uniforme"]["log_loss"].as_f64().unwrap();
        assert!((uniforme - 4f64.ln()).abs() < 1e-3, "{uniforme}");
        // En la primera tarea la climatología aún no vio nada: es la uniforme.
        assert_eq!(m2["climatologia"], m2["uniforme"]);
        assert!(r["total"]["habilidad"]["red"]["log"].is_number());
    }
}
