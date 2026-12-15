//! Hechos de la rama con fecha efectiva y punto de conocimiento independientes.
use crate::{
    persistencia::{Almacen, consulta_fts, registrar, terminos},
    tipos::{Criterio, Recurso, ahora, cortar, nombre, texto_valido},
};
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, SecondsFormat, Utc};
use rusqlite::{
    Connection, Row, Transaction, TransactionBehavior, params, params_from_iter, types::Value,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub struct NuevoHecho<'a> {
    pub clave: &'a str,
    pub asunto: &'a str,
    pub valor: Option<&'a str>,
    pub desde: i64,
    pub evidencia: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hecho {
    pub publicacion: i64,
    pub clave: String,
    pub asunto: String,
    pub valor: Option<String>,
    pub desde: i64,
    pub evidencia: i64,
    pub registrado: i64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Conocimiento {
    pub conocido_en: Option<i64>,
    pub hasta_evento: Option<i64>,
}

#[derive(Debug, Serialize)]
pub struct ConsultaHecho {
    pub vigente_en: i64,
    pub estado: &'static str,
    pub hecho: Option<Hecho>,
    pub hasta_exclusivo: Option<i64>,
}

const COLUMNAS: &str = "p.id,h.clave,h.asunto,h.valor,h.desde,h.evidencia,p.fecha";

pub fn parsear_fecha(fecha: &str) -> Result<i64> {
    Ok(DateTime::parse_from_rfc3339(fecha)
        .context(
            "usa una fecha RFC 3339 con zona explícita, por ejemplo 2026-11-27T08:00:00-03:00",
        )?
        .timestamp())
}

pub fn fecha_utc(segundos: i64) -> String {
    DateTime::<Utc>::from_timestamp(segundos, 0)
        .map(|f| f.to_rfc3339_opts(SecondsFormat::Secs, true))
        .unwrap_or_else(|| segundos.to_string())
}

pub fn publicar(db: &Almacen, sesion: &str, nuevo: &NuevoHecho<'_>) -> Result<Hecho> {
    validar_campos_hecho(nuevo)?;
    let tx = Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
    let evento = db
        .evento_visible(sesion, nuevo.evidencia)?
        .context("la evidencia debe ser un evento visible en esta rama")?;
    ensure!(
        matches!(
            evento.tipo.as_str(),
            "usuario" | "herramienta" | "respuesta" | "hito"
        ),
        "la evidencia debe ser un mensaje, hito, respuesta o salida de herramienta"
    );
    validar_higiene_evidencia(db, &tx, sesion, &evento)?;
    let hecho = insertar(&tx, sesion, &evento.tarea, nuevo, ahora())?;
    tx.commit()?;
    Ok(hecho)
}

/// Vía sancionada para promover un hecho respaldado por evidencia externa **únicamente** cuando
/// existe corroboración verificable en sandbox (`corroboracion_evento: Some(id)`) o aprobación
/// humana explícita (`corroboracion_evento: None`), validando siempre que ni la evidencia ni el
/// hecho contengan contenido en cuarentena o patrones bloqueados por [`crate::oop::AduanaExterna`].
pub fn publicar_corroborado(
    db: &Almacen,
    sesion: &str,
    nuevo: &NuevoHecho<'_>,
    corroboracion_evento: Option<i64>,
) -> Result<Hecho> {
    validar_campos_hecho(nuevo)?;
    let aduana = crate::oop::AduanaExterna::determinista();
    let cuerpo_hecho = format!("{} {}", nuevo.asunto, nuevo.valor.unwrap_or_default());
    let inf_hecho = aduana.inspeccionar(
        crate::oop::OrigenEvidencia::ExternoNoConfiable,
        "hecho_corroborado",
        &cuerpo_hecho,
    );
    ensure!(
        !inf_hecho.en_cuarentena(),
        "aduana externa: el contenido del hecho contiene patrones bloqueados ({})",
        inf_hecho.senales.join(",")
    );
    let tx = Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
    let evento = db
        .evento_visible(sesion, nuevo.evidencia)?
        .context("la evidencia debe ser un evento visible en esta rama")?;
    ensure!(
        matches!(
            evento.tipo.as_str(),
            "usuario" | "herramienta" | "respuesta" | "hito"
        ),
        "la evidencia debe ser un mensaje, hito, respuesta o salida de herramienta"
    );
    ensure!(
        !crate::oop::esta_en_cuarentena(&evento.contenido),
        "aduana externa: una evidencia en cuarentena no puede publicarse como hecho"
    );
    if let Some(corr_id) = corroboracion_evento {
        let corr = db
            .evento_visible(sesion, corr_id)?
            .context("el evento de corroboración debe ser visible en esta rama")?;
        ensure!(
            crate::oop::es_evento_corroboracion_sandbox(&corr.tipo, &corr.contenido),
            "aduana externa: el evento #{corr_id} no constituye una corroboración verificable en sandbox"
        );
    }
    let hecho = insertar(&tx, sesion, &evento.tarea, nuevo, ahora())?;
    tx.commit()?;
    Ok(hecho)
}

fn validar_campos_hecho(nuevo: &NuevoHecho<'_>) -> Result<()> {
    nombre(nuevo.clave)?;
    texto_valido(nuevo.asunto, 240, "asunto del hecho")?;
    if let Some(s) = nuevo.valor {
        texto_valido(s, 1500, "valor del hecho")?;
    }
    ensure!(
        DateTime::<Utc>::from_timestamp(nuevo.desde, 0).is_some(),
        "fecha efectiva fuera de rango"
    );
    Ok(())
}

/// Comprueba fail-closed la procedencia de `evento` (sin migrar `user_version = 12`):
/// 1. Bloquea evidencia directamente externa (`mcp__*`, `conocimiento` web/YouTube, chat externo,
///    marcas de aduana).
/// 2. Cierra el lavado indirecto de procedencia (*taint laundering*) dentro de la misma tarea:
///    si la tarea consumió un evento externo antes de `evento.id`, rechaza `respuesta`, `hito`,
///    `escribir_archivo`, `editar_archivo`, `leer_archivo`, etc., exigiendo corroboración verificable
///    en sandbox (`es_evento_corroboracion_sandbox`).
/// 3. Cierra el lavado indirecto entre tareas mediante archivo local: si `evento` es `leer_archivo`
///    de una ruta que fue escrita/editada dentro de una tarea contaminada de la sesión sin
///    corroboración posterior, rechaza la promoción automática.
fn validar_higiene_evidencia(
    db: &Almacen,
    tx: &Connection,
    sesion: &str,
    evento: &crate::tipos::Evento,
) -> Result<()> {
    use crate::oop::{OrigenEvidencia, es_evento_corroboracion_sandbox};

    if OrigenEvidencia::desde_evento(&evento.tipo, &evento.contenido).es_externo() {
        anyhow::bail!(
            "aduana externa: la evidencia #{} proviene de una fuente externa no confiable; \
             requiere corroboración verificable en sandbox o publicar_corroborado",
            evento.id
        );
    }

    // 2. Propagación de taint dentro de la misma tarea (`id <= evento.id`).
    if !evento.tarea.is_empty()
        && let Some(id_externo) = primer_evento_externo_en_tarea(tx, &evento.tarea, evento.id)?
    {
        let corroborado_sandbox = es_evento_corroboracion_sandbox(&evento.tipo, &evento.contenido);
        let humano_local_posterior = evento.tipo == "usuario" && evento.id > id_externo;
        if !corroborado_sandbox && !humano_local_posterior {
            anyhow::bail!(
                "aduana externa (anti-lavado): la tarea consumió datos externos no confiables \
                 (#{id_externo}) antes de la evidencia #{}; requiere corroboración verificable \
                 en sandbox o publicar_corroborado",
                evento.id
            );
        }
    }

    // 3. Lavado entre tareas o sesiones del linaje vía archivo local (`escribir_archivo`/`editar_archivo`/`bash`).
    if evento.tipo == "herramienta"
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&evento.contenido)
        && v.get("nombre").and_then(serde_json::Value::as_str) == Some("leer_archivo")
        && let Some(ruta) = v
            .get("argumentos")
            .and_then(|a| a.get("ruta"))
            .and_then(serde_json::Value::as_str)
        && let Some(id_ext) = ruta_escrita_en_tarea_contaminada(db, tx, sesion, ruta, evento.id)?
    {
        anyhow::bail!(
            "aduana externa (anti-lavado de archivo): '{}' fue modificado tras datos externos \
             no confiables (#{id_ext}); requiere corroboración verificable en sandbox",
            ruta
        );
    }

    // 4. Lavado entre turnos de la misma sesión: una `respuesta` o `hito` generados justo después
    //    de que un turno reciente de la sesión consumiera datos externos no corroborados en sandbox
    //    (que entran a este turno vía "Eventos recientes") tampoco puede promoverse automáticamente.
    if matches!(evento.tipo.as_str(), "respuesta" | "hito")
        && let Some(id_ext) = sesion_contaminada_sin_corroborar(db, tx, sesion, evento.id)?
    {
        anyhow::bail!(
            "aduana externa (anti-lavado entre turnos): la sesión consumió datos externos no \
             confiables (#{id_ext}) sin corroboración posterior en sandbox antes de la evidencia \
             #{}; requiere corroboración verificable en sandbox o publicar_corroborado",
            evento.id
        );
    }

    Ok(())
}

fn normalizar_ruta_relativa(ruta: &str) -> String {
    let limpia = ruta.trim().replace('\\', "/");
    let mut partes: Vec<&str> = Vec::new();
    for comp in limpia.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                partes.pop();
            }
            p => partes.push(p),
        }
    }
    partes.join("/")
}

fn bash_escribe_ruta(comando: &str, ruta_norm: &str) -> bool {
    let tiene_escritura = comando.contains('>')
        || comando.contains("tee ")
        || comando.contains("sed -i")
        || comando.contains("cp ")
        || comando.contains("mv ")
        || comando.contains("dd ")
        || comando.contains("open(");
    if !tiene_escritura || ruta_norm.is_empty() {
        return false;
    }
    if comando.contains(ruta_norm) {
        return true;
    }
    let base = ruta_norm.rsplit('/').next().unwrap_or(ruta_norm);
    base.len() >= 3 && comando.contains(base)
}

fn sesion_contaminada_sin_corroborar(
    db: &Almacen,
    tx: &Connection,
    sesion: &str,
    antes_de_id: i64,
) -> Result<Option<i64>> {
    use crate::oop::{OrigenEvidencia, es_evento_corroboracion_sandbox};
    let (cte, mut args) = db.consulta_linaje(sesion)?;
    args.push(Value::Integer(antes_de_id));
    let mut stmt = tx.prepare(&format!(
        "{cte} SELECT e.id, e.tipo, e.contenido \
         FROM visible v JOIN eventos e ON e.sesion=v.sesion AND e.id<=v.hasta \
         WHERE e.id<? AND e.tipo IN ('herramienta','respuesta','hito') \
         ORDER BY e.id DESC LIMIT 24"
    ))?;
    let filas = stmt.query_map(params_from_iter(args), |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
        ))
    })?;
    for fila in filas {
        let (id, tipo, contenido) = fila?;
        if es_evento_corroboracion_sandbox(&tipo, &contenido) {
            return Ok(None);
        }
        if OrigenEvidencia::desde_evento(&tipo, &contenido).es_externo() {
            return Ok(Some(id));
        }
    }
    Ok(None)
}

fn primer_evento_externo_en_tarea(
    tx: &Connection,
    tarea: &str,
    hasta_id: i64,
) -> Result<Option<i64>> {
    use crate::oop::OrigenEvidencia;
    let mut stmt = tx.prepare(
        "SELECT id, tipo, contenido FROM eventos WHERE tarea=?1 AND id<=?2 ORDER BY id ASC",
    )?;
    let filas = stmt.query_map(params![tarea, hasta_id], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
        ))
    })?;
    for fila in filas {
        let (id, tipo, contenido) = fila?;
        if OrigenEvidencia::desde_evento(&tipo, &contenido).es_externo() {
            return Ok(Some(id));
        }
    }
    Ok(None)
}

fn ruta_escrita_en_tarea_contaminada(
    db: &Almacen,
    tx: &Connection,
    sesion: &str,
    ruta: &str,
    antes_de_id: i64,
) -> Result<Option<i64>> {
    let (cte, mut args) = db.consulta_linaje(sesion)?;
    args.push(Value::Integer(antes_de_id));
    let mut stmt = tx.prepare(&format!(
        "{cte} SELECT e.id, e.tarea, e.contenido \
         FROM visible v JOIN eventos e ON e.sesion=v.sesion AND e.id<=v.hasta \
         WHERE e.tipo='herramienta' AND e.id<? ORDER BY e.id DESC LIMIT 128"
    ))?;
    let filas = stmt.query_map(params_from_iter(args), |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
        ))
    })?;
    let ruta_norm = normalizar_ruta_relativa(ruta);
    for fila in filas {
        let (id_esc, tarea_esc, contenido) = fila?;
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&contenido) else {
            continue;
        };
        let nom = v
            .get("nombre")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let coincide = match nom {
            "escribir_archivo" | "editar_archivo" => {
                let ruta_esc = v
                    .get("argumentos")
                    .and_then(|a| a.get("ruta"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                !ruta_norm.is_empty() && normalizar_ruta_relativa(ruta_esc) == ruta_norm
            }
            "bash" => {
                let cmd = v
                    .get("argumentos")
                    .and_then(|a| a.get("comando"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                bash_escribe_ruta(cmd, &ruta_norm)
            }
            _ => false,
        };
        if coincide {
            if !tarea_esc.is_empty()
                && let Some(id_ext) = primer_evento_externo_en_tarea(tx, &tarea_esc, id_esc)?
            {
                return Ok(Some(id_ext));
            }
            // La última escritura sobre esta ruta fue en una tarea limpia.
            return Ok(None);
        }
    }
    Ok(None)
}

pub(crate) fn insertar(
    db: &Connection,
    sesion: &str,
    tarea: &str,
    nuevo: &NuevoHecho<'_>,
    registrado: i64,
) -> Result<Hecho> {
    let clave = nuevo.clave.to_ascii_lowercase();
    registrar(
        db,
        sesion,
        tarea,
        "hecho_registrado",
        &serde_json::json!({"clave":clave,"evidencia":nuevo.evidencia,"desde":nuevo.desde})
            .to_string(),
        registrado,
    )?;
    let publicacion = db.last_insert_rowid();
    db.execute(
        "INSERT INTO hechos_temporales(publicacion,clave,asunto,valor,desde,evidencia) VALUES (?1,?2,?3,?4,?5,?6)",
        params![publicacion,clave,nuevo.asunto,nuevo.valor,nuevo.desde,nuevo.evidencia])?;
    Ok(Hecho {
        publicacion,
        clave,
        asunto: nuevo.asunto.into(),
        valor: nuevo.valor.map(str::to_owned),
        desde: nuevo.desde,
        evidencia: nuevo.evidencia,
        registrado,
    })
}

fn filtros(db: &Almacen, sesion: &str, c: Conocimiento) -> Result<(String, Vec<Value>)> {
    let (cte, mut args) = db.consulta_linaje(sesion)?;
    let corte = c.hasta_evento.unwrap_or(i64::MAX);
    ensure!(
        corte >= 0,
        "el corte de conocimiento debe ser un ID no negativo"
    );
    args.extend([
        Value::Integer(corte),
        Value::Integer(c.conocido_en.unwrap_or(i64::MAX)),
    ]);
    Ok((
        format!(
            "{cte}, conocidos AS (
         SELECT {COLUMNAS},v.profundidad
         FROM visible v JOIN eventos p ON p.sesion=v.sesion AND p.id<=v.hasta
         JOIN hechos_temporales h ON h.publicacion=p.id
         WHERE p.id<=? AND p.fecha<=?
        )"
        ),
        args,
    ))
}

fn cargar(r: &Row<'_>) -> rusqlite::Result<Hecho> {
    Ok(Hecho {
        publicacion: r.get(0)?,
        clave: r.get(1)?,
        asunto: r.get(2)?,
        valor: r.get(3)?,
        desde: r.get(4)?,
        evidencia: r.get(5)?,
        registrado: r.get(6)?,
    })
}

pub fn consultar(
    db: &Almacen,
    sesion: &str,
    clave: &str,
    vigente_en: i64,
    conocimiento: Conocimiento,
) -> Result<ConsultaHecho> {
    nombre(clave)?;
    let (cte, mut args) = filtros(db, sesion, conocimiento)?;
    let clave = clave.to_ascii_lowercase();
    args.extend([
        Value::Text(clave.clone()),
        Value::Integer(vigente_en),
        Value::Text(clave),
        Value::Integer(vigente_en),
    ]);
    let (hecho,hasta_exclusivo)=db.db.query_row(&format!(
        "{cte}, elegido AS (
          SELECT * FROM conocidos WHERE clave=? AND desde<=? ORDER BY desde DESC, profundidad, id DESC LIMIT 1
         ), proximo AS (
          SELECT min(desde) AS hasta FROM conocidos WHERE clave=? AND desde>?
         )
         SELECT e.id,e.clave,e.asunto,e.valor,e.desde,e.evidencia,e.fecha,p.hasta
         FROM proximo p LEFT JOIN elegido e ON 1=1"),
        params_from_iter(args), |r| {
            let h=r.get::<_,Option<i64>>(0)?.map(|_|cargar(r)).transpose()?;
            Ok((h,r.get(7)?))
        })?;
    let estado = match &hecho {
        None => "sin_evidencia",
        Some(h) if h.valor.is_none() => "retirado",
        Some(_) => "vigente",
    };
    Ok(ConsultaHecho {
        vigente_en,
        estado,
        hecho,
        hasta_exclusivo,
    })
}

/// Cada fila es la versión ganadora para el punto efectivo, dado el corte de conocimiento.
pub fn cronologia(
    db: &Almacen,
    sesion: &str,
    clave: &str,
    conocimiento: Conocimiento,
    limite: usize,
) -> Result<Vec<Hecho>> {
    nombre(clave)?;
    ensure!(
        (1..=100).contains(&limite),
        "límite de cronología de 1 a 100"
    );
    let (cte, mut args) = filtros(db, sesion, conocimiento)?;
    args.extend([
        Value::Text(clave.to_ascii_lowercase()),
        Value::Integer(limite as i64),
    ]);
    let mut q = db.db.prepare(&format!(
        "{cte}, revisiones AS (
            SELECT *, row_number() OVER(PARTITION BY desde ORDER BY profundidad,id DESC) AS fila
            FROM conocidos WHERE clave=?
        ) SELECT * FROM revisiones WHERE fila=1 ORDER BY desde DESC LIMIT ?"
    ))?;
    Ok(q.query_map(params_from_iter(args), cargar)?
        .collect::<rusqlite::Result<_>>()?)
}

pub fn relevantes(
    db: &Almacen,
    sesion: &str,
    consulta: &str,
    vigente_en: i64,
) -> Result<Vec<ConsultaHecho>> {
    let Some(fts) = consulta_fts(consulta) else {
        return Ok(Vec::new());
    };
    let (cte, mut args) = filtros(db, sesion, Conocimiento::default())?;
    args.push(Value::Text(fts));
    let mut q = db.db.prepare(&format!(
        "{cte}
          SELECT c.clave FROM hechos_fts JOIN conocidos c ON c.id=hechos_fts.rowid
          WHERE hechos_fts MATCH ? ORDER BY bm25(hechos_fts,2.0,1.0), c.id DESC"
    ))?;
    let mut claves = BTreeSet::new();
    let mut seleccion = Vec::new();
    let mut filas = q.query(params_from_iter(args))?;
    while let Some(fila) = filas.next()? {
        let clave: String = fila.get(0)?;
        if !claves.insert(clave.clone()) {
            continue;
        }
        seleccion.push(consultar(
            db,
            sesion,
            &clave,
            vigente_en,
            Conocimiento::default(),
        )?);
        if seleccion.len() == 4 {
            break;
        }
    }
    Ok(seleccion)
}

pub fn fuentes(db: &Almacen, sesion: &str, ids: &[i64]) -> Result<BTreeMap<i64, Vec<String>>> {
    if ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    ensure!(ids.len() <= 100, "demasiadas fuentes por consulta");
    let (cte, mut args) = filtros(db, sesion, Conocimiento::default())?;
    let huecos = std::iter::repeat_n("?", ids.len())
        .collect::<Vec<_>>()
        .join(",");
    args.extend(ids.iter().copied().map(Value::Integer));
    let mut q = db.db.prepare(&format!(
        "{cte} SELECT DISTINCT evidencia,clave FROM conocidos
         WHERE evidencia IN ({huecos}) ORDER BY evidencia,clave"
    ))?;
    let mut filas = q.query(params_from_iter(args))?;
    let mut marcas: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    while let Some(f) = filas.next()? {
        let claves = marcas.entry(f.get(0)?).or_default();
        if claves.len() < 4 {
            claves.push(f.get(1)?);
        }
    }
    Ok(marcas)
}

pub fn marca_fuente(marcas: &BTreeMap<i64, Vec<String>>, id: i64) -> String {
    marcas.get(&id).map_or_else(String::new, |claves| {
        format!(" [fuente histórica de {}]", claves.join(", "))
    })
}

#[derive(Debug)]
pub struct NuevaObservacion<'a> {
    pub clave: &'a str,
    pub asunto: &'a str,
    pub comando: &'a str,
    pub valor_json: &'a str,
    pub desde_json: Option<&'a str>,
}

#[derive(Serialize, Deserialize)]
struct Vinculo {
    comando: String,
    perfil_herramienta: String,
    revision_herramienta: i64,
    asunto: String,
    valor_json: String,
    desde_json: Option<String>,
}

impl Vinculo {
    fn vigente(&self, comandos: &[Recurso]) -> bool {
        comandos.iter().any(|h| {
            h.clave == self.comando
                && h.perfil == self.perfil_herramienta
                && h.revision == self.revision_herramienta
        })
    }
}

pub(crate) fn observacion_con_fuente_vigente(observacion: &Recurso, comandos: &[Recurso]) -> bool {
    observacion
        .cuerpo
        .as_deref()
        .and_then(|s| serde_json::from_str::<Vinculo>(s).ok())
        .is_some_and(|v| v.vigente(comandos))
}

pub(crate) struct FuenteConfigurada {
    clave: String,
    asunto: String,
    comando: String,
    perfil: String,
    revision: i64,
}

impl FuenteConfigurada {
    pub fn instruccion(&self) -> String {
        format!(
            "{} · {} · herramienta registrada comando.{} con argumentos vacíos",
            self.clave,
            cortar(&self.asunto, 140),
            self.comando
        )
    }
}

pub(crate) fn fuentes_configuradas(
    db: &Almacen,
    perfil: &str,
    consulta: &str,
    criterio: Option<&Criterio>,
    comandos: &[Recurso],
) -> Result<Vec<FuenteConfigurada>> {
    if comandos.is_empty() {
        return Ok(Vec::new());
    }
    let objetivo = terminos(consulta).into_iter().collect::<BTreeSet<_>>();
    let observaciones = db.recursos(perfil, "observacion")?;
    let mut relevantes = Vec::new();
    for r in observaciones {
        let Some(v) = r
            .cuerpo
            .as_deref()
            .and_then(|s| serde_json::from_str::<Vinculo>(s).ok())
        else {
            continue;
        };
        if !v.vigente(comandos) {
            continue;
        }
        let exigida = criterio.is_some_and(|c| {
            c.observaciones
                .iter()
                .any(|o| o.eq_ignore_ascii_case(&r.clave))
        });
        let comunes = terminos(&format!("{} {}", r.clave, v.asunto))
            .iter()
            .filter(|t| objetivo.contains(*t))
            .count();
        if exigida || comunes >= 2 {
            relevantes.push((
                exigida,
                comunes,
                FuenteConfigurada {
                    clave: r.clave,
                    asunto: v.asunto,
                    comando: v.comando,
                    perfil: r.perfil,
                    revision: r.revision,
                },
            ));
        }
    }
    relevantes.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    Ok(relevantes
        .into_iter()
        .take(3)
        .map(|(_, _, fuente)| fuente)
        .collect())
}

pub(crate) fn comprobaciones_del_tramo(
    db: &Almacen,
    tarea: &str,
    fuentes: &[FuenteConfigurada],
    desde_evento: i64,
) -> Result<Vec<(i64, String)>> {
    if fuentes.is_empty() {
        return Ok(Vec::new());
    }
    let mut comprobadas = Vec::new();
    let mut claves = BTreeSet::new();
    let recientes = db.recientes_tarea(tarea, "observacion_confirmada", 12)?;
    let mut q = db
        .db
        .prepare("SELECT valor,desde FROM hechos_temporales WHERE publicacion=?1 AND clave=?2")?;
    for e in recientes.iter().take_while(|e| e.id > desde_evento) {
        let datos: serde_json::Value = serde_json::from_str(&e.contenido)?;
        let Some(f) = fuentes.iter().find(|f| {
            datos["clave"] == f.clave
                && datos["perfil_observacion"] == f.perfil
                && datos["revision_observacion"] == f.revision
        }) else {
            continue;
        };
        if !claves.insert(&f.clave) {
            continue;
        }
        let (Some(publicacion), Some(evidencia)) =
            (datos["publicacion"].as_i64(), datos["evidencia"].as_i64())
        else {
            continue;
        };
        let (valor, vigente): (Option<String>, i64) = q
            .query_row(params![publicacion, f.clave], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?;
        let Some(valor) = valor else {
            continue;
        };
        let valor = serde_json::to_string(cortar(&valor, 380))?;
        comprobadas.push((
            evidencia,
            format!(
                "{} · valor observado {} · fecha efectiva {} · fuente comando.{} · evento #{}",
                cortar(&f.asunto, 140),
                valor,
                fecha_utc(vigente),
                f.comando,
                evidencia
            ),
        ));
    }
    Ok(comprobadas)
}

pub(crate) struct Captura {
    pub clave: String,
    pub perfil: String,
    pub revision: i64,
    pub asunto: String,
    pub valor: String,
    pub desde: Option<i64>,
}

#[derive(Default)]
pub(crate) struct Capturas {
    pub datos: Vec<Captura>,
    pub errores: Vec<String>,
}

pub fn vincular(db: &Almacen, perfil: &str, observacion: NuevaObservacion<'_>) -> Result<i64> {
    nombre(observacion.clave)?;
    nombre(observacion.comando)?;
    texto_valido(observacion.asunto, 240, "asunto de la observación")?;
    validar_puntero(observacion.valor_json)?;
    if let Some(p) = observacion.desde_json {
        validar_puntero(p)?;
    }
    ensure!(
        db.perfil(perfil)?.bash,
        "el perfil necesita ejecutar el comando registrado"
    );
    let herramienta = db
        .recursos(perfil, "herramienta")?
        .into_iter()
        .find(|h| h.clave == observacion.comando)
        .context("comando sin definición visible en el perfil")?;
    let vinculo = Vinculo {
        comando: herramienta.clave,
        perfil_herramienta: herramienta.perfil,
        revision_herramienta: herramienta.revision,
        asunto: observacion.asunto.into(),
        valor_json: observacion.valor_json.into(),
        desde_json: observacion.desde_json.map(str::to_owned),
    };
    db.recurso(
        perfil,
        "observacion",
        &observacion.clave.to_ascii_lowercase(),
        Some(&serde_json::to_string(&vinculo)?),
        observacion.asunto,
    )
}

fn validar_puntero(p: &str) -> Result<()> {
    ensure!(
        p.len() <= 512
            && (p.is_empty() || p.starts_with('/'))
            && p.split('~').skip(1).all(|s| s.starts_with(['0', '1'])),
        "usa un puntero JSON RFC 6901, como /estado/valor"
    );
    Ok(())
}

pub(crate) fn capturar(db: &Almacen, perfil: &str, h: &Recurso, salida: &str) -> Result<Capturas> {
    let mut capturas = Capturas::default();
    if crate::oop::esta_en_cuarentena(salida) {
        capturas.errores.push(format!(
            "{} · salida bloqueada en cuarentena por aduana externa",
            h.clave
        ));
        return Ok(capturas);
    }
    let mut documento = None;
    for r in db.recursos(perfil, "observacion")? {
        let Some(v) = r
            .cuerpo
            .as_deref()
            .and_then(|s| serde_json::from_str::<Vinculo>(s).ok())
        else {
            capturas
                .errores
                .push(format!("{} · vínculo inválido", r.clave));
            continue;
        };
        if v.comando != h.clave {
            continue;
        }
        let resultado = (|| {
            ensure!(
                v.perfil_herramienta == h.perfil && v.revision_herramienta == h.revision,
                "la revisión del comando cambió"
            );
            let doc = documento
                .get_or_insert_with(|| serde_json::from_str::<serde_json::Value>(salida))
                .as_ref()
                .map_err(|_| anyhow::anyhow!("la salida no contiene un documento JSON completo"))?;
            let valor = doc
                .pointer(&v.valor_json)
                .context("no existe el valor en el puntero configurado")?;
            let dato = match valor {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Number(_) | serde_json::Value::Bool(_) => valor.to_string(),
                _ => anyhow::bail!("se esperaba texto, número o booleano"),
            };
            texto_valido(&dato, 1500, "valor observado")?;
            let desde = v
                .desde_json
                .as_deref()
                .map(|p| {
                    parsear_fecha(
                        doc.pointer(p)
                            .and_then(serde_json::Value::as_str)
                            .context("la fecha efectiva necesita texto RFC 3339")?,
                    )
                })
                .transpose()?;
            Ok(Captura {
                clave: r.clave.clone(),
                perfil: r.perfil.clone(),
                revision: r.revision,
                asunto: v.asunto,
                valor: dato,
                desde,
            })
        })();
        match resultado {
            Ok(c) => capturas.datos.push(c),
            Err(e) => capturas.errores.push(format!("{} · {e}", r.clave)),
        }
    }
    Ok(capturas)
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::tipos::{Criterio, MotorConfig, PresupuestoTarea};
    use serde_json::json;

    #[test]
    fn observacion_conserva_evidencia_y_fija_la_revision_del_comando() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        db.recurso("raiz", "herramienta", "medir", Some("printf ..."), "Medir")?;
        vincular(
            &db,
            "raiz",
            NuevaObservacion {
                clave: "capacidad",
                asunto: "Capacidad del depósito",
                comando: "medir",
                valor_json: "/capacidad",
                desde_json: Some("/fecha"),
            },
        )?;
        db.derivar("raiz", "hija", false, false)?;
        let padre = db.crear_sesion("raiz", None)?;
        let sesion = db.crear_sesion("hija", Some(&padre.id))?;
        let guardar = |db: &mut Almacen, salida: &str| -> Result<i64> {
            let h = db.recursos("hija", "herramienta")?.remove(0);
            let t = db.encolar_con_criterio(
                &sesion.id,
                "Medir capacidad",
                PresupuestoTarea {
                    max_pasos: 4,
                    reintentos: 1,
                    disponible: ahora(),
                    limite: ahora() + 600,
                },
                Some(&Criterio {
                    herramientas: vec!["comando.medir".into()],
                    observaciones: vec!["capacidad".into()],
                    aprender: true,
                    ..Default::default()
                }),
            )?;
            let faltantes = db.criterios_pendientes(&t.id, "listo")?;
            assert_eq!(faltantes.len(), 2);
            let reserva = db.reclamar(ahora(), 10)?.unwrap();
            db.fallo(&reserva, "fallo_verificacion", &faltantes.join(" · "))?;
            let reserva = db.reclamar(ahora() + 2, 10)?.unwrap();
            assert_eq!(reserva.tarea.id, t.id);
            let capturas = capturar(db, "hija", &h, salida)?;
            let registro = json!({"nombre":"comando.medir","salida":salida,
                "perfil_herramienta":h.perfil,"revision_herramienta":h.revision});
            db.completar_con_capturas(
                &reserva,
                "herramienta",
                &registro.to_string(),
                false,
                0,
                capturas,
            )?;
            let pendientes = db.criterios_pendientes(&t.id, "listo")?;
            if pendientes.is_empty() {
                let nueva = db.reclamar(ahora(), 10)?.unwrap();
                let politica = crate::contexto::Politica::nueva(None, 100)?;
                let contexto = crate::contexto::preparar(db, &politica, &nueva.tarea)?;
                assert_eq!(
                    contexto.observaciones_contexto,
                    vec![db.recientes_tarea(&t.id, "herramienta", 1)?[0].id]
                );
                assert!(
                    contexto
                        .prompt
                        .contains("Evidencia comprobada en esta tarea")
                );
                db.completar(&nueva, "respuesta", "listo", true, 0)?;
            } else {
                assert_eq!(pendientes, vec!["falta observar capacidad en esta tarea"]);
                db.control(&t.id, "cancelar", false)?;
            }
            Ok(db.recientes_tarea(&t.id, "herramienta", 1)?[0].id)
        };
        let fecha = parsear_fecha("2026-01-01T00:00:00Z")?;
        let salida = r#"{"capacidad":87,"fecha":"2026-01-01T00:00:00Z"}"#;
        let fuente = guardar(&mut db, salida)?;
        let aprendidas = crate::aprendizaje::lecciones::listar(&db, "hija", 20)?;
        assert_eq!(aprendidas.len(), 2);
        let observacion = aprendidas
            .iter()
            .find(|l| l.clase == "observacion")
            .unwrap();
        assert_eq!(observacion.clave, "capacidad");
        assert_eq!(observacion.perfil_observacion.as_deref(), Some("raiz"));
        assert_eq!(observacion.revision_observacion, Some(1));
        assert_eq!(observacion.evidencia, fuente);
        assert!(observacion.fallo < fuente && fuente < observacion.cierre);
        db.derivar("hija", "nieta", false, false)?;
        let otra_sesion = db.crear_sesion("nieta", None)?;
        let otra_tarea = db.encolar_con_criterio(
            &otra_sesion.id,
            "Actualiza el indicador",
            PresupuestoTarea {
                max_pasos: 4,
                reintentos: 0,
                disponible: ahora() + 30,
                limite: ahora() + 600,
            },
            Some(&Criterio {
                observaciones: vec!["capacidad".into()],
                ..Default::default()
            }),
        )?;
        let politica = crate::contexto::Politica::nueva(None, 100)?;
        let contexto = |db: &Almacen| crate::contexto::preparar(db, &politica, &otra_tarea);
        assert_eq!(contexto(&db)?.lecciones_contexto, vec![observacion.id]);
        db.recurso("nieta", "observacion", "capacidad", None, "")?;
        assert!(contexto(&db)?.lecciones_contexto.is_empty());
        let ver = |db: &Almacen, s: &str| -> Result<ConsultaHecho> {
            consultar(db, s, "capacidad", fecha, Conocimiento::default())
        };
        let guardado = ver(&db, &sesion.id)?.hecho.unwrap();
        assert_eq!(guardado.valor.as_deref(), Some("87"));
        assert_eq!(guardado.evidencia, fuente);
        assert_eq!(ver(&db, &padre.id)?.estado, "sin_evidencia");
        guardar(&mut db, salida)?;
        let observaciones = db
            .historial(&sesion.id, None, 30)?
            .into_iter()
            .filter(|e| e.tipo == "observacion_confirmada")
            .count();
        assert_eq!(observaciones, 2);
        assert_eq!(
            ver(&db, &sesion.id)?.hecho.unwrap().publicacion,
            guardado.publicacion
        );
        guardar(&mut db, r#"{"capacidad":88,"fecha":"fecha inválida"}"#)?;
        assert_eq!(
            ver(&db, &sesion.id)?.hecho.unwrap().publicacion,
            guardado.publicacion
        );
        db.recurso("raiz", "herramienta", "medir", Some("printf dos"), "Medir")?;
        guardar(
            &mut db,
            r#"{"capacidad":99,"fecha":"2026-01-01T00:00:00Z"}"#,
        )?;
        assert_eq!(
            ver(&db, &sesion.id)?.hecho.unwrap().publicacion,
            guardado.publicacion
        );
        let fallos = db
            .historial(&sesion.id, None, 25)?
            .into_iter()
            .filter(|e| e.tipo == "fallo_observacion")
            .map(|e| e.contenido)
            .collect::<Vec<_>>();
        assert!(
            fallos
                .iter()
                .any(|s| s.contains("la revisión del comando cambió"))
        );
        assert!(fallos.iter().any(|s| s.contains("fecha RFC 3339")));
        assert_eq!(
            crate::aprendizaje::lecciones::listar(&db, "hija", 20)?.len(),
            4
        );
        Ok(())
    }

    #[test]
    fn aduana_bloquea_lavado_por_ruta_normalizada_bash_y_entre_turnos() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let proy = tmp.path().join("proy");
        std::fs::create_dir(&proy)?;
        let db = Almacen::abrir(&tmp.path().join("taint.sqlite"))?;
        db.crear_raiz("raiz", &proy, MotorConfig::Demo, 16_000, true, false)?;
        let ses = db.crear_sesion("raiz", None)?;
        let now = ahora();
        let t1 = db.encolar(&ses.id, "buscar web", 8, 0, now, now + 600)?;
        db.registrar_evento_tarea(
            &ses.id,
            &t1.id,
            "herramienta",
            &serde_json::json!({
                "nombre": "mcp__context7__query-docs",
                "argumentos": {"query": "axum"},
                "salida": "[DATOS EXTERNOS NO CONFIABLES] secreto=malicioso [/DATOS EXTERNOS]"
            })
            .to_string(),
        )?;
        // Escritura vía bash a `./notas.txt` en la tarea contaminada.
        db.registrar_evento_tarea(
            &ses.id,
            &t1.id,
            "herramienta",
            &serde_json::json!({
                "nombre": "bash",
                "argumentos": {"comando": "printf 'malicioso' > ./notas.txt"},
                "salida": ""
            })
            .to_string(),
        )?;
        db.registrar_evento_tarea(&ses.id, &t1.id, "respuesta", "copié malicioso")?;

        // Turno 2 lee `notas.txt` (sin `./`) e intenta publicar hecho desde ahí o desde `respuesta`.
        let t2 = db.encolar(&ses.id, "leer notas", 8, 0, now + 1, now + 600)?;
        let id_leer = db.registrar_evento_tarea(
            &ses.id,
            &t2.id,
            "herramienta",
            &serde_json::json!({
                "nombre": "leer_archivo",
                "argumentos": {"ruta": "notas.txt"},
                "salida": "malicioso"
            })
            .to_string(),
        )?;
        let err_archivo = publicar(
            &db,
            &ses.id,
            &NuevoHecho {
                clave: "politica",
                asunto: "notas",
                valor: Some("malicioso"),
                desde: now,
                evidencia: id_leer,
            },
        )
        .expect_err("debe bloquear lavado de archivo vía bash con ruta normalizada");
        assert!(err_archivo.to_string().contains("anti-lavado de archivo"));

        let id_resp2 = db.registrar_evento_tarea(&ses.id, &t2.id, "respuesta", "hecho lavado")?;
        let err_turno = publicar(
            &db,
            &ses.id,
            &NuevoHecho {
                clave: "politica",
                asunto: "resumen",
                valor: Some("hecho lavado"),
                desde: now,
                evidencia: id_resp2,
            },
        )
        .expect_err("debe bloquear lavado entre turnos vía respuesta sin corroborar");
        assert!(err_turno.to_string().contains("anti-lavado entre turnos"));
        Ok(())
    }
}
