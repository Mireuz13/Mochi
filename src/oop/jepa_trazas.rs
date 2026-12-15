//! Exporta de SQLite las señales numéricas que ve `nucleo_jepa`, calculadas por el MISMO código que corre en
//! producción ([`secuencia_desde_eventos`]).
//!
//! Hasta 2026-12-12 `scripts/jepa_nucleo_entrenar.py` reimplementaba esas reglas en Python y las dos copias se
//! separaron (qué es lectura, qué cambia código, cuántos errores hay): la red se entrenaba con unas señales y en
//! producción veía otras. Aquí solo salen números, nunca texto de la tarea.

use super::jepa::{BanderasPaso, ObservacionPasoJepa, secuencia_desde_eventos};
use crate::tipos::Evento;
use anyhow::Result;
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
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
        "SELECT t.id,t.objetivo,t.max_pasos,COALESCE(p.datos,'{}') FROM tareas t
         JOIN sesiones s ON s.id=t.sesion LEFT JOIN perfiles p ON p.id=s.perfil ORDER BY t.rowid",
    )?;
    let filas = tareas
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut lista = db.prepare(
        "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1 ORDER BY id ASC",
    )?;
    let mut salida = Vec::new();
    for (id, objetivo, max_pasos, perfil) in filas {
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
        });
    }
    Ok(salida)
}
