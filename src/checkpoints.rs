use crate::{
    persistencia::{Almacen, registrar},
    tipos::*,
};
use anyhow::{Context, Result, bail, ensure};
use rusqlite::{OptionalExtension, TransactionBehavior, params};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Component, Path, PathBuf},
};

const MAX_BYTES_CHECKPOINT: u64 = 512 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct Checkpoint {
    pub id: i64,
    pub paso: u32,
    pub herramienta: String,
    pub ruta: String,
    pub existia: bool,
    pub bytes: usize,
    pub sha256: Option<String>,
    pub fecha: i64,
}

fn ruta_relativa_proyecto(proyecto: &Path, destino: &Path) -> Result<String> {
    let rel = destino
        .strip_prefix(proyecto)
        .ok()
        .or_else(|| {
            let raiz = proyecto.canonicalize().ok()?;
            destino.strip_prefix(&raiz).ok()
        })
        .context("la ruta del checkpoint sale del proyecto")?;
    let txt = rel
        .to_str()
        .context("ruta del checkpoint no UTF-8")?
        .to_owned();
    ensure!(!txt.is_empty(), "ruta vacía en checkpoint");
    Ok(txt)
}

fn destino_seguro_en_proyecto(raiz: &Path, rel: &str) -> Result<PathBuf> {
    let mut ruta = raiz.to_path_buf();
    let p = Path::new(rel);
    ensure!(!rel.is_empty(), "ruta vacía en checkpoint");
    for comp in p.components() {
        let Component::Normal(seg) = comp else {
            bail!("ruta insegura en checkpoint: {rel}");
        };
        ruta.push(seg);
        if let Ok(meta) = fs::symlink_metadata(&ruta) {
            ensure!(
                !meta.file_type().is_symlink(),
                "la ruta del checkpoint atraviesa un enlace simbólico: {rel}"
            );
        }
    }
    Ok(ruta)
}

pub(crate) fn capturar_antes_de_editar(
    db: &Almacen,
    tarea: &Tarea,
    proyecto: &Path,
    herramienta: &str,
    destino: &Path,
) -> Result<Option<i64>> {
    if !crate::mejoras::activa("checkpoints") {
        return Ok(None);
    }
    let rel = ruta_relativa_proyecto(proyecto, destino)?;
    let (existia, contenido, sha256) = match fs::symlink_metadata(destino) {
        Ok(meta) if meta.file_type().is_file() => {
            if meta.len() > MAX_BYTES_CHECKPOINT {
                return Ok(None);
            }
            let bytes = fs::read(destino)?;
            let huella = hex::encode(Sha256::digest(&bytes));
            (true, Some(bytes), Some(huella))
        }
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (false, None, None),
        Err(e) => return Err(e.into()),
    };
    let previo: Option<(u32, bool, Option<String>)> = db
        .db
        .query_row(
            "SELECT paso, existia, sha256 FROM checkpoints WHERE tarea=?1 AND ruta=?2 ORDER BY id DESC LIMIT 1",
            params![tarea.id, rel],
            |r| Ok((r.get(0)?, r.get::<_, i64>(1)? != 0, r.get(2)?)),
        )
        .optional()?;
    if previo
        .as_ref()
        .is_some_and(|(p, ex, sha)| *p == tarea.paso && *ex == existia && *sha == sha256)
    {
        return Ok(None);
    }
    let id: i64 = db.db.query_row(
        "INSERT INTO checkpoints(sesion, tarea, paso, herramienta, ruta, existia, contenido, sha256, fecha)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) RETURNING id",
        params![
            tarea.sesion,
            tarea.id,
            tarea.paso,
            herramienta,
            rel,
            i64::from(existia),
            contenido.as_deref(),
            sha256.as_deref(),
            ahora(),
        ],
        |r| r.get(0),
    )?;
    Ok(Some(id))
}

/// Elimina un checkpoint recién creado cuando la escritura/edición asociada falló antes de modificar el disco.
pub(crate) fn eliminar_checkpoint(db: &Almacen, id: i64) -> Result<()> {
    db.db
        .execute("DELETE FROM checkpoints WHERE id=?1", params![id])?;
    Ok(())
}

/// `true` solo si, tras la última comprobación verde (`id_ok`), ningún paso cambió código del
/// proyecto Y la comprobación verde ya cubría todo lo que pide el comando de guardia.
/// Función pura: la usan `guardia_final_async`/`guardia_final_con` para no reejecutar
/// `cargo build --release && cargo test` (~5.5 s) cuando nada cambió desde la última verificación.
pub(crate) fn sin_cambios_tras_verificacion(
    pasos_desc: &[crate::tipos::Evento],
    id_ok: i64,
    cmd_ok: &str,
    cmd_guardia: &str,
) -> bool {
    let sin_ediciones = !pasos_desc.iter().any(|e| {
        e.id > id_ok && e.tipo == "herramienta" && {
            let v: serde_json::Value = serde_json::from_str(&e.contenido).unwrap_or_default();
            crate::contexto::cambia_codigo(
                v["nombre"].as_str().unwrap_or_default(),
                &v["argumentos"],
            )
        }
    });
    let cubre = (!cmd_guardia.contains("cargo build --release")
        || cmd_ok.contains("cargo build --release"))
        && (!cmd_guardia.contains("cargo test") || cmd_ok.contains("cargo test"));
    sin_ediciones && cubre
}

/// El archivo como estaba antes de que la tarea lo tocara por primera vez; `None` si no existía o no se guardó.
pub(crate) fn primera_version(db: &Almacen, tarea: &str, ruta: &str) -> Result<Option<String>> {
    let bytes: Option<Option<Vec<u8>>> = db
        .db
        .query_row(
            "SELECT contenido FROM checkpoints WHERE tarea=?1 AND ruta=?2 ORDER BY id LIMIT 1",
            params![tarea, ruta],
            |r| r.get(0),
        )
        .optional()?;
    Ok(bytes.flatten().and_then(|b| String::from_utf8(b).ok()))
}

pub fn listar(db: &Almacen, tarea: &str, limite: usize) -> Result<Vec<Checkpoint>> {
    ensure!(
        (1..=500).contains(&limite),
        "límite de checkpoints de 1 a 500"
    );
    db.tarea(tarea)?;
    let mut stmt = db.db.prepare(
        "SELECT id, paso, herramienta, ruta, existia, coalesce(length(contenido), 0), sha256, fecha
         FROM checkpoints WHERE tarea=?1 ORDER BY id DESC LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(params![tarea, limite as i64], |r| {
            Ok(Checkpoint {
                id: r.get(0)?,
                paso: r.get(1)?,
                herramienta: r.get(2)?,
                ruta: r.get(3)?,
                existia: r.get::<_, i64>(4)? != 0,
                bytes: usize::try_from(r.get::<_, i64>(5)?).unwrap_or(0),
                sha256: r.get(6)?,
                fecha: r.get(7)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn rollback(db: &Almacen, tarea: &str, hasta: Option<i64>) -> Result<serde_json::Value> {
    let t = db.tarea(tarea)?;
    ensure!(
        t.estado != "activa",
        "pausa o espera a que termine la tarea antes de revertir"
    );
    let sesion = db.sesion(&t.sesion)?;
    let perfil = db.perfil(&sesion.perfil)?;
    let raiz = perfil.proyecto.canonicalize()?;

    let desde_id = match hasta {
        Some(id) => {
            let existe: bool = db.db.query_row(
                "SELECT EXISTS(SELECT 1 FROM checkpoints WHERE id=?1 AND tarea=?2)",
                params![id, tarea],
                |r| r.get(0),
            )?;
            ensure!(existe, "checkpoint {id} inexistente en la tarea {tarea}");
            id
        }
        None => {
            let ultimo_paso: Option<u32> = db.db.query_row(
                "SELECT max(paso) FROM checkpoints WHERE tarea=?1",
                [tarea],
                |r| r.get(0),
            )?;
            let paso = ultimo_paso.context("la tarea no tiene checkpoints para revertir")?;
            db.db.query_row(
                "SELECT min(id) FROM checkpoints WHERE tarea=?1 AND paso=?2",
                params![tarea, paso],
                |r| r.get(0),
            )?
        }
    };

    type FilaCp = (i64, String, bool, Option<Vec<u8>>);
    let mut stmt = db.db.prepare(
        "SELECT id, ruta, existia, contenido FROM checkpoints WHERE tarea=?1 AND id>=?2 ORDER BY id DESC",
    )?;
    let filas: Vec<FilaCp> = stmt
        .query_map(params![tarea, desde_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get::<_, i64>(2)? != 0, r.get(3)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    ensure!(!filas.is_empty(), "sin checkpoints para revertir");

    let mut destinos = Vec::with_capacity(filas.len());
    for (_, rel, _, _) in &filas {
        destinos.push(destino_seguro_en_proyecto(&raiz, rel)?);
    }

    let mut archivos = Vec::new();
    for ((_, rel, existia, contenido), destino) in filas.iter().zip(destinos.iter()) {
        if *existia {
            if let Some(padre) = destino.parent() {
                fs::create_dir_all(padre)?;
            }
            fs::write(destino, contenido.as_deref().unwrap_or_default())?;
        } else if let Ok(meta) = fs::symlink_metadata(destino)
            && meta.file_type().is_file()
        {
            fs::remove_file(destino)?;
        }
        if !archivos.iter().any(|r| r == rel) {
            archivos.push(rel.clone());
        }
    }

    let detalle = serde_json::json!({
        "desde_checkpoint": desde_id,
        "revertidos": filas.len(),
        "archivos": archivos,
    });
    let tx = rusqlite::Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
    tx.execute(
        "DELETE FROM checkpoints WHERE tarea=?1 AND id>=?2",
        params![tarea, desde_id],
    )?;
    registrar(
        &tx,
        &t.sesion,
        &t.id,
        "rollback",
        &detalle.to_string(),
        ahora(),
    )?;
    tx.commit()?;
    Ok(detalle)
}

/// Devuelve los archivos que editó un turno terminado a como estaban antes de él, en la carpeta donde trabajó. Lo que cambió después
/// no se toca: lo pudo editar la persona. Lo que hizo `bash` no queda respaldado.
pub fn deshacer(db: &Almacen, tarea: &str, proyecto: &Path) -> Result<serde_json::Value> {
    let t = db.tarea(tarea)?;
    ensure!(
        db.tarea_activa_de_sesion(&t.sesion)?.is_none(),
        "hay un turno en curso en esta conversación"
    );
    let raiz = proyecto
        .canonicalize()
        .context("la carpeta de ese turno ya no existe")?;
    // De cada archivo, la versión anterior al turno y la última vez que el harness lo pudo tocar: en ese turno, o al deshacer uno más
    // nuevo.
    let primeras = db
        .db
        .prepare(
            "SELECT ruta, existia, contenido, (SELECT max(fecha) FROM eventos WHERE tarea=c.tarea
                 OR (sesion=c.sesion AND tipo='rollback' AND instr(contenido, json_quote(c.ruta))>0))
             FROM checkpoints c WHERE tarea=?1 AND id=(SELECT min(id) FROM checkpoints WHERE tarea=c.tarea AND ruta=c.ruta)
             ORDER BY id",
        )?
        .query_map([tarea], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? != 0, r.get(2)?, r.get(3)?)))?
        .collect::<rusqlite::Result<Vec<(String, bool, Option<Vec<u8>>, i64)>>>()?;
    let (mut devueltos, mut intactos) = (Vec::new(), Vec::new());
    for (ruta, existia, antes, ultima) in primeras {
        let devuelto = destino_seguro_en_proyecto(&raiz, &ruta).and_then(|destino| {
            let cambio = fs::metadata(&destino).and_then(|m| m.modified()).ok();
            let cambio = cambio.and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok());
            ensure!(
                cambio.is_none_or(|d| d.as_secs() as i64 <= ultima),
                "cambió después"
            );
            match (existia, cambio) {
                (true, _) => fs::write(&destino, antes.unwrap_or_default())?,
                (false, Some(_)) => fs::remove_file(&destino)?,
                (false, None) => {}
            }
            Ok(())
        });
        if devuelto.is_ok() {
            devueltos.push(ruta)
        } else {
            intactos.push(ruta)
        }
    }
    if !devueltos.is_empty() {
        let nota =
            "La persona deshizo las ediciones de ese turno: estos archivos están como antes de él.";
        let detalle = serde_json::json!({"nota": nota, "archivos": devueltos});
        let tx = rusqlite::Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
        tx.execute("DELETE FROM checkpoints WHERE tarea=?1", [tarea])?;
        registrar(
            &tx,
            &t.sesion,
            &t.id,
            "rollback",
            &detalle.to_string(),
            ahora(),
        )?;
        tx.commit()?;
    }
    Ok(serde_json::json!({"devueltos": devueltos, "intactos": intactos}))
}

/// Contrato OOP para verificar el proyecto al cierre (`guardia_final`), siempre dentro del sandbox `bwrap`.
pub trait VerificadorProyecto: Send + Sync {
    fn comando(&self, proyecto: &Path) -> Option<String>;
    fn comprobar(&self, proyecto: &Path, comando: &str) -> bool;
}

/// Verificador de proyectos Cargo aislado con Bubblewrap + toolchains (nunca corre código del modelo en el host).
pub struct VerificadorCargoAislado;

impl VerificadorProyecto for VerificadorCargoAislado {
    fn comando(&self, proyecto: &Path) -> Option<String> {
        proyecto
            .join("Cargo.toml")
            .is_file()
            .then(|| "cargo build --release --quiet 2>&1 && cargo test --quiet 2>&1".to_owned())
    }

    fn comprobar(&self, proyecto: &Path, comando: &str) -> bool {
        let Some(cwd) = proyecto.to_str() else {
            return false;
        };
        let Ok((argv, entorno)) = crate::aislamiento::comando(comando, cwd, None) else {
            // Falla cerrado: nunca ejecuta build.rs ni #[test] fuera del aislamiento.
            return false;
        };
        let argv = crate::trabajador::con_toolchains(argv);
        std::process::Command::new("timeout")
            .arg("180")
            .args(&argv)
            .env_clear()
            .envs(entorno)
            .output()
            .map(|o| {
                let texto = format!(
                    "{}{}",
                    String::from_utf8_lossy(&o.stdout),
                    String::from_utf8_lossy(&o.stderr)
                );
                o.status.success() && !crate::contexto::salida_fallo_comprobacion_pub(&texto)
            })
            .unwrap_or(false)
    }
}

/// Aplica en disco los checkpoints desde `desde_id` sin tocar aún SQLite, para poder revertir si `pasa()` falla.
fn aplicar_checkpoints_en_disco(
    db: &Almacen,
    tarea: &str,
    raiz: &Path,
    desde_id: i64,
) -> Result<Vec<(i64, String)>> {
    type FilaCp = (i64, String, bool, Option<Vec<u8>>);
    let mut stmt = db.db.prepare(
        "SELECT id, ruta, existia, contenido FROM checkpoints WHERE tarea=?1 AND id>=?2 ORDER BY id DESC",
    )?;
    let filas: Vec<FilaCp> = stmt
        .query_map(params![tarea, desde_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get::<_, i64>(2)? != 0, r.get(3)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut destinos = Vec::with_capacity(filas.len());
    for (_, rel, _, _) in &filas {
        destinos.push(destino_seguro_en_proyecto(raiz, rel)?);
    }
    let mut aplicados = Vec::with_capacity(filas.len());
    for ((id, rel, existia, contenido), destino) in filas.iter().zip(destinos.iter()) {
        if *existia {
            if let Some(padre) = destino.parent() {
                fs::create_dir_all(padre)?;
            }
            fs::write(destino, contenido.as_deref().unwrap_or_default())?;
        } else if let Ok(meta) = fs::symlink_metadata(destino)
            && meta.file_type().is_file()
        {
            fs::remove_file(destino)?;
        }
        aplicados.push((*id, rel.clone()));
    }
    Ok(aplicados)
}

/// Versión asíncrona de [`guardia_final`]: corre el verificador `bwrap` dentro de `spawn_blocking`
/// para no bloquear el executor Tokio en el worker ni en `servidor.rs`.
pub async fn guardia_final_async(db: &Almacen, tarea: &str) -> Result<Option<serde_json::Value>> {
    if !crate::mejoras::activa("guardia_final") {
        return Ok(None);
    }
    let t = db.tarea(tarea)?;
    if t.estado == "activa" {
        return Ok(None);
    }
    let sesion = db.sesion(&t.sesion)?;
    let perfil = db.perfil(&sesion.perfil)?;
    let pasos_hist = db.ultimos_pasos(tarea, 500)?;
    let mut ultima: Option<(String, i64, u32, i64)> = None;
    for e in &pasos_hist {
        let v: serde_json::Value = serde_json::from_str(&e.contenido).unwrap_or_default();
        let cmd = v["argumentos"]["comando"].as_str().unwrap_or_default();
        if e.tipo == "herramienta"
            && v["nombre"] == "bash"
            && crate::contexto::es_comprobacion_pub(cmd)
            && !crate::contexto::salida_fallo_comprobacion_pub(
                v["salida"].as_str().unwrap_or_default(),
            )
        {
            let paso_ok = pasos_hist.iter().filter(|x| x.id < e.id).count() as u32;
            ultima = Some((cmd.to_owned(), e.fecha, paso_ok, e.id));
            break;
        }
    }
    let Some((cmd_ok, fecha_ok, paso_ok, id_ok)) = ultima else {
        return Ok(None);
    };
    let verificador = VerificadorCargoAislado;
    let Some(cmd) = verificador.comando(&perfil.proyecto) else {
        return Ok(None);
    };
    // Si la última comprobación verde ya cubre el comando de guardia y no hubo ediciones ni
    // checkpoints posteriores, no vale la pena reejecutar `cargo build --release && cargo test`.
    let sin_cps_post = listar(db, tarea, 500)?
        .iter()
        .all(|c| !(c.fecha > fecha_ok || (c.fecha == fecha_ok && c.paso >= paso_ok)));
    if sin_cps_post && sin_cambios_tras_verificacion(&pasos_hist, id_ok, &cmd_ok, &cmd) {
        return Ok(Some(serde_json::json!({
            "guardia_final": "pasa",
            "comando": cmd,
            "verificado_previo": true
        })));
    }
    let comprobar_async = |proy: PathBuf, comando: String| async move {
        tokio::task::spawn_blocking(move || VerificadorCargoAislado.comprobar(&proy, &comando))
            .await
            .unwrap_or(false)
    };
    if comprobar_async(perfil.proyecto.clone(), cmd.clone()).await {
        return Ok(Some(
            serde_json::json!({"guardia_final": "pasa", "comando": cmd}),
        ));
    }
    let mut intento_instantanea = false;
    if let Some(inst) = dir_instantanea(tarea).filter(|d| d.is_dir()) {
        intento_instantanea = true;
        let raiz = perfil.proyecto.canonicalize()?;
        let respaldo = inst.with_extension("respaldo");
        let _ = fs::remove_dir_all(&respaldo);
        let (actuales, _) = archivos_proyecto(&raiz);
        for p in actuales {
            let rel = p.strip_prefix(&raiz)?;
            let d = respaldo.join(rel);
            if let Some(padre) = d.parent() {
                fs::create_dir_all(padre)?;
            }
            fs::copy(&p, &d)?;
        }
        let espejado_ok = espejar(&inst, &raiz).is_ok();
        if espejado_ok && comprobar_async(perfil.proyecto.clone(), cmd.clone()).await {
            let _ = fs::remove_dir_all(&respaldo);
            let r = serde_json::json!({"guardia_final": "restaurada_instantanea", "comando": cmd});
            let _ = db.registrar_evento_tarea(&t.sesion, tarea, "guardia_final", &r.to_string());
            return Ok(Some(r));
        }
        let _ = espejar(&respaldo, &raiz);
        let _ = fs::remove_dir_all(&respaldo);
    }
    let posteriores: Vec<Checkpoint> = listar(db, tarea, 500)?
        .into_iter()
        .filter(|c| c.fecha > fecha_ok || (c.fecha == fecha_ok && c.paso >= paso_ok))
        .collect();
    let Some(desde) = posteriores.iter().map(|c| c.id).min() else {
        let estado = if intento_instantanea {
            "falla_igual_instantanea"
        } else {
            "falla_sin_checkpoints"
        };
        let r = serde_json::json!({"guardia_final": estado, "comando": cmd});
        let _ = db.registrar_evento_tarea(&t.sesion, tarea, "guardia_final", &r.to_string());
        return Ok(Some(r));
    };
    let raiz = perfil.proyecto.canonicalize()?;
    let mut respaldo = Vec::new();
    for c in &posteriores {
        let p = destino_seguro_en_proyecto(&raiz, &c.ruta)?;
        respaldo.push((p.clone(), fs::read(&p).ok()));
    }
    let aplicados = aplicar_checkpoints_en_disco(db, tarea, &raiz, desde)?;
    let r = if comprobar_async(perfil.proyecto.clone(), cmd.clone()).await {
        let mut archivos = Vec::new();
        for (_, rel) in &aplicados {
            if !archivos.iter().any(|x| x == rel) {
                archivos.push(rel.clone());
            }
        }
        let detalle = serde_json::json!({
            "desde_checkpoint": desde,
            "revertidos": aplicados.len(),
            "archivos": archivos,
        });
        let tx = rusqlite::Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
        tx.execute(
            "DELETE FROM checkpoints WHERE tarea=?1 AND id>=?2",
            params![tarea, desde],
        )?;
        registrar(
            &tx,
            &t.sesion,
            &t.id,
            "rollback",
            &detalle.to_string(),
            ahora(),
        )?;
        tx.commit()?;
        serde_json::json!({"guardia_final": "revertido", "comando": cmd, "archivos": posteriores.len()})
    } else {
        for (p, contenido) in respaldo {
            match contenido {
                Some(b) => {
                    if let Some(padre) = p.parent() {
                        let _ = fs::create_dir_all(padre);
                    }
                    fs::write(&p, b)?;
                }
                None => {
                    let _ = fs::remove_file(&p);
                }
            }
        }
        serde_json::json!({"guardia_final": "falla_igual", "comando": cmd})
    };
    let _ = db.registrar_evento_tarea(&t.sesion, tarea, "guardia_final", &r.to_string());
    Ok(Some(r))
}

/// `guardia_final` (2026-12-04): al terminar una tarea, si la última comprobación que había pasado ahora falla,
/// revierte solo las ediciones posteriores a ella (con instantánea o checkpoints) y se queda con eso si vuelve a pasar.
/// Corre estrictamente dentro del sandbox Bubblewrap (nunca ejecuta código del modelo en el host).
pub fn guardia_final(db: &Almacen, tarea: &str) -> Result<Option<serde_json::Value>> {
    guardia_final_con(db, tarea, &VerificadorCargoAislado)
}

pub fn guardia_final_con(
    db: &Almacen,
    tarea: &str,
    verificador: &dyn VerificadorProyecto,
) -> Result<Option<serde_json::Value>> {
    if !crate::mejoras::activa("guardia_final") {
        return Ok(None);
    }
    let t = db.tarea(tarea)?;
    if t.estado == "activa" {
        return Ok(None);
    }
    let sesion = db.sesion(&t.sesion)?;
    let perfil = db.perfil(&sesion.perfil)?;
    // la última comprobación que pasó (más reciente primero)
    let pasos_hist = db.ultimos_pasos(tarea, 500)?;
    let mut ultima: Option<(String, i64, u32, i64)> = None;
    for e in &pasos_hist {
        let v: serde_json::Value = serde_json::from_str(&e.contenido).unwrap_or_default();
        let cmd = v["argumentos"]["comando"].as_str().unwrap_or_default();
        if e.tipo == "herramienta"
            && v["nombre"] == "bash"
            && crate::contexto::es_comprobacion_pub(cmd)
            && !crate::contexto::salida_fallo_comprobacion_pub(
                v["salida"].as_str().unwrap_or_default(),
            )
        {
            let paso_ok = pasos_hist.iter().filter(|x| x.id < e.id).count() as u32;
            ultima = Some((cmd.to_owned(), e.fecha, paso_ok, e.id));
            break;
        }
    }
    let Some((cmd_ok, fecha_ok, paso_ok, id_ok)) = ultima else {
        return Ok(None);
    };
    let Some(cmd) = verificador.comando(&perfil.proyecto) else {
        return Ok(None);
    };
    // Atajo: verificación previa verde que ya cubre el comando de guardia y sin cambios posteriores.
    let sin_cps_post = listar(db, tarea, 500)?
        .iter()
        .all(|c| !(c.fecha > fecha_ok || (c.fecha == fecha_ok && c.paso >= paso_ok)));
    if sin_cps_post && sin_cambios_tras_verificacion(&pasos_hist, id_ok, &cmd_ok, &cmd) {
        return Ok(Some(serde_json::json!({
            "guardia_final": "pasa",
            "comando": cmd,
            "verificado_previo": true
        })));
    }
    let pasa = || verificador.comprobar(&perfil.proyecto, &cmd);
    if pasa() {
        return Ok(Some(
            serde_json::json!({"guardia_final": "pasa", "comando": cmd}),
        ));
    }
    // Primero la instantánea de la última comprobación verde (cubre ediciones por bash); si falla, caer a checkpoints.
    let mut intento_instantanea = false;
    if let Some(inst) = dir_instantanea(tarea).filter(|d| d.is_dir()) {
        intento_instantanea = true;
        let raiz = perfil.proyecto.canonicalize()?;
        let respaldo = inst.with_extension("respaldo");
        let _ = fs::remove_dir_all(&respaldo);
        let (actuales, _) = archivos_proyecto(&raiz);
        for p in actuales {
            let rel = p.strip_prefix(&raiz)?;
            let d = respaldo.join(rel);
            if let Some(padre) = d.parent() {
                fs::create_dir_all(padre)?;
            }
            fs::copy(&p, &d)?;
        }
        let espejado_ok = espejar(&inst, &raiz).is_ok();
        if espejado_ok && pasa() {
            let _ = fs::remove_dir_all(&respaldo);
            let r = serde_json::json!({"guardia_final": "restaurada_instantanea", "comando": cmd});
            let _ = db.registrar_evento_tarea(&t.sesion, tarea, "guardia_final", &r.to_string());
            return Ok(Some(r));
        }
        let _ = espejar(&respaldo, &raiz);
        let _ = fs::remove_dir_all(&respaldo);
    }
    // Exige `fecha > fecha_ok` o, en el mismo segundo UNIX, `paso >= paso_ok` para no revertir ediciones
    // previas a la comprobación verde del mismo segundo.
    let posteriores: Vec<Checkpoint> = listar(db, tarea, 500)?
        .into_iter()
        .filter(|c| c.fecha > fecha_ok || (c.fecha == fecha_ok && c.paso >= paso_ok))
        .collect();
    let Some(desde) = posteriores.iter().map(|c| c.id).min() else {
        let estado = if intento_instantanea {
            "falla_igual_instantanea"
        } else {
            "falla_sin_checkpoints"
        };
        let r = serde_json::json!({"guardia_final": estado, "comando": cmd});
        let _ = db.registrar_evento_tarea(&t.sesion, tarea, "guardia_final", &r.to_string());
        return Ok(Some(r));
    };
    // copia del estado actual por si revertir no arregla nada (sin borrar checkpoints de SQLite hasta confirmar `pasa()`)
    let raiz = perfil.proyecto.canonicalize()?;
    let mut respaldo = Vec::new();
    for c in &posteriores {
        let p = destino_seguro_en_proyecto(&raiz, &c.ruta)?;
        respaldo.push((p.clone(), fs::read(&p).ok()));
    }
    let aplicados = aplicar_checkpoints_en_disco(db, tarea, &raiz, desde)?;
    let r = if pasa() {
        let mut archivos = Vec::new();
        for (_, rel) in &aplicados {
            if !archivos.iter().any(|x| x == rel) {
                archivos.push(rel.clone());
            }
        }
        let detalle = serde_json::json!({
            "desde_checkpoint": desde,
            "revertidos": aplicados.len(),
            "archivos": archivos,
        });
        let tx = rusqlite::Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
        tx.execute(
            "DELETE FROM checkpoints WHERE tarea=?1 AND id>=?2",
            params![tarea, desde],
        )?;
        registrar(
            &tx,
            &t.sesion,
            &t.id,
            "rollback",
            &detalle.to_string(),
            ahora(),
        )?;
        tx.commit()?;
        serde_json::json!({"guardia_final": "revertido", "comando": cmd, "archivos": posteriores.len()})
    } else {
        for (p, contenido) in respaldo {
            match contenido {
                Some(b) => {
                    if let Some(padre) = p.parent() {
                        let _ = fs::create_dir_all(padre);
                    }
                    fs::write(&p, b)?;
                }
                None => {
                    let _ = fs::remove_file(&p);
                }
            }
        }
        serde_json::json!({"guardia_final": "falla_igual", "comando": cmd})
    };
    let _ = db.registrar_evento_tarea(&t.sesion, tarea, "guardia_final", &r.to_string());
    Ok(Some(r))
}

/// Instantánea del código del proyecto en la última comprobación verde (`guardia_final`, 2026-12-05): cubre también
/// lo que se edita por bash (`sed -i`, `python3 - <<EOF`), que no deja checkpoints.  Vive fuera del proyecto.
fn dir_instantanea(tarea: &str) -> Option<PathBuf> {
    let base = std::env::var_os("HOME").map(PathBuf::from)?;
    Some(base.join(".cache/harness-vivo/instantaneas").join(tarea))
}

fn archivos_proyecto(raiz: &Path) -> (Vec<PathBuf>, bool) {
    const SALTAR: &[&str] = &["target", ".git", "node_modules", "__pycache__", ".venv"];
    let mut out = Vec::new();
    let mut pila = vec![raiz.to_path_buf()];
    let mut total: u64 = 0;
    let mut truncado = false;
    while let Some(d) = pila.pop() {
        let Ok(it) = fs::read_dir(&d) else { continue };
        let mut entradas: Vec<_> = it.flatten().collect();
        entradas.sort_by_key(|e| e.file_name());
        for e in entradas {
            let p = e.path();
            let nombre = e.file_name().to_string_lossy().to_string();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                // Solo omitir carpetas de datos efímeros en la raíz del proyecto (`./data`, `./data_*`),
                // nunca módulos fuente como `src/data/` o `src/database/`.
                let es_data_raiz = d == raiz && (nombre == "data" || nombre.starts_with("data_"));
                if !SALTAR.contains(&nombre.as_str()) && !es_data_raiz {
                    pila.push(p);
                }
            } else if ft.is_file() {
                let tam = e.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
                if tam <= 2 * 1024 * 1024 {
                    if total + tam <= 64 * 1024 * 1024 {
                        total += tam;
                        out.push(p);
                    } else {
                        truncado = true;
                    }
                }
            }
        }
    }
    (out, truncado)
}

/// Comprueba que ningún directorio padre de `rel` dentro de `raiz` sea un enlace simbólico (S3).
fn padres_sin_symlink(raiz: &Path, rel: &Path) -> bool {
    let mut actual = raiz.to_path_buf();
    let Some(padre) = rel.parent() else {
        return true;
    };
    for comp in padre.components() {
        let Component::Normal(seg) = comp else {
            return false;
        };
        actual.push(seg);
        if let Ok(meta) = fs::symlink_metadata(&actual)
            && meta.file_type().is_symlink()
        {
            return false;
        }
    }
    true
}

/// Guarda la instantánea (reemplaza la anterior).  Se llama tras una comprobación que pasa.
pub fn guardar_instantanea(proyecto: &Path, tarea: &str) -> Result<usize> {
    let dir = dir_instantanea(tarea).context("sin HOME")?;
    let tmp = dir.with_extension("nueva");
    let _ = fs::remove_dir_all(&tmp);
    let raiz = proyecto.canonicalize()?;
    let (archivos, _) = archivos_proyecto(&raiz);
    for p in &archivos {
        let rel = p.strip_prefix(&raiz)?;
        let destino = tmp.join(rel);
        if let Some(padre) = destino.parent() {
            fs::create_dir_all(padre)?;
        }
        fs::copy(p, &destino)?;
    }
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.parent().context("sin padre")?)?;
    fs::create_dir_all(&tmp)?;
    fs::rename(&tmp, &dir)?;
    Ok(archivos.len())
}

/// Deja el proyecto igual a `origen` (copia de archivos): valida todos los destinos ANTES de mutar nada,
/// nunca sigue symlinks intermedios ni borra archivos intactos si la instantánea se truncó a 64 MiB.
fn espejar(origen: &Path, raiz: &Path) -> Result<()> {
    let (lista_origen, truncado_origen) = archivos_proyecto(origen);
    let en_origen: std::collections::HashSet<PathBuf> = lista_origen
        .into_iter()
        .filter_map(|p| p.strip_prefix(origen).ok().map(Path::to_path_buf))
        .collect();
    // Fase 1: pre-validar TODOS los destinos antes de borrar o copiar nada (atomicidad + anti-symlink S3).
    let mut plan: Vec<(PathBuf, PathBuf, bool)> = Vec::with_capacity(en_origen.len());
    for rel in &en_origen {
        let Some(rel_str) = rel.to_str() else {
            continue;
        };
        match destino_seguro_en_proyecto(raiz, rel_str) {
            Ok(d) => plan.push((rel.clone(), d, false)),
            Err(_) => {
                // Solo se permite reemplazar el propio archivo hoja si NINGÚN padre es symlink.
                ensure!(
                    padres_sin_symlink(raiz, rel),
                    "ruta atraviesa symlink intermedio al espejar instantánea: {rel_str}"
                );
                let candidato = raiz.join(rel);
                ensure!(
                    fs::symlink_metadata(&candidato).is_ok_and(|m| m.file_type().is_symlink()),
                    "ruta insegura al espejar instantánea: {rel_str}"
                );
                plan.push((rel.clone(), candidato, true));
            }
        }
    }
    // Fase 2: solo si el origen NO se truncó por el tope de 64 MiB, eliminar sobrantes en `raiz`.
    if !truncado_origen {
        let (actuales, _) = archivos_proyecto(raiz);
        for p in actuales {
            if let Ok(rel) = p.strip_prefix(raiz)
                && !en_origen.contains(rel)
                && padres_sin_symlink(raiz, rel)
            {
                let _ = fs::remove_file(&p);
            }
        }
    }
    // Fase 3: copiar archivos validados (desvinculando primero solo symlinks hoja verificados).
    for (rel, destino, quitar_symlink_hoja) in plan {
        if quitar_symlink_hoja {
            fs::remove_file(&destino)?;
        }
        if let Some(padre) = destino.parent() {
            fs::create_dir_all(padre)?;
        }
        fs::copy(origen.join(&rel), &destino)?;
    }
    Ok(())
}

#[cfg(test)]
mod pruebas_auditoria {
    use super::*;
    use crate::tipos::MotorConfig;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tempfile::tempdir;

    struct VerificadorFalso {
        pasa: AtomicBool,
    }

    impl VerificadorProyecto for VerificadorFalso {
        fn comando(&self, _proyecto: &Path) -> Option<String> {
            Some("cargo test".into())
        }
        fn comprobar(&self, _proyecto: &Path, _comando: &str) -> bool {
            self.pasa.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn archivos_proyecto_conserva_src_data_y_src_database_pero_omite_data_raiz() -> Result<()> {
        let dir = tempdir()?;
        let raiz = dir.path().canonicalize()?;
        fs::create_dir_all(raiz.join("src/data"))?;
        fs::create_dir_all(raiz.join("src/database"))?;
        fs::create_dir_all(raiz.join("data"))?;
        fs::create_dir_all(raiz.join("data_tmp"))?;
        fs::write(raiz.join("src/data/mod.rs"), "pub fn a() {}")?;
        fs::write(raiz.join("src/database/db.rs"), "pub fn b() {}")?;
        fs::write(raiz.join("data/cache.bin"), "efimero")?;
        fs::write(raiz.join("data_tmp/x.bin"), "efimero")?;
        let encontrados: Vec<String> = archivos_proyecto(&raiz)
            .0
            .into_iter()
            .filter_map(|p| {
                p.strip_prefix(&raiz)
                    .ok()
                    .map(|r| r.to_string_lossy().into_owned())
            })
            .collect();
        assert!(
            encontrados.iter().any(|p| p == "src/data/mod.rs"),
            "{encontrados:?}"
        );
        assert!(
            encontrados.iter().any(|p| p == "src/database/db.rs"),
            "{encontrados:?}"
        );
        assert!(
            !encontrados
                .iter()
                .any(|p| p.starts_with("data/") || p.starts_with("data_tmp/")),
            "{encontrados:?}"
        );
        Ok(())
    }

    #[test]
    fn espejar_no_borra_objetivo_externo_con_directorio_symlink_intermedio() -> Result<()> {
        let dir = tempdir()?;
        let origen = dir.path().join("origen");
        let proyecto = dir.path().join("proyecto");
        let externo_dir = dir.path().join("externo_dir");
        let externo_real = dir.path().join("real.txt");
        fs::create_dir_all(origen.join("src"))?;
        fs::create_dir_all(&proyecto)?;
        fs::create_dir_all(&externo_dir)?;
        fs::write(origen.join("src/lib.rs"), "restaurado")?;
        fs::write(&externo_real, "INTACTO")?;
        fs::write(proyecto.join("nuevo.rs"), "debe_sobrevivir_si_falla")?;
        // Directorio `src` dentro del proyecto reemplazado por symlink hacia `externo_dir`,
        // y dentro de `externo_dir` existe un symlink `lib.rs -> externo_real`.
        std::os::unix::fs::symlink(&externo_real, externo_dir.join("lib.rs"))?;
        std::os::unix::fs::symlink(&externo_dir, proyecto.join("src"))?;

        assert!(espejar(&origen, &proyecto.canonicalize()?).is_err());
        // Ni el symlink externo ni `nuevo.rs` deben haber sido borrados (S3).
        assert!(fs::symlink_metadata(externo_dir.join("lib.rs")).is_ok());
        assert!(proyecto.join("nuevo.rs").exists());
        Ok(())
    }

    #[test]
    fn espejar_no_sobrescribe_destino_fuera_del_proyecto_por_symlink() -> Result<()> {
        let dir = tempdir()?;
        let origen = dir.path().join("origen");
        let proyecto = dir.path().join("proyecto");
        let externo = dir.path().join("secreto_externo.txt");
        fs::create_dir_all(origen.join("src"))?;
        fs::create_dir_all(proyecto.join("src"))?;
        fs::write(origen.join("src/lib.rs"), "contenido_restaurado")?;
        fs::write(&externo, "NO_TOCAR")?;
        std::os::unix::fs::symlink(&externo, proyecto.join("src/lib.rs"))?;

        espejar(&origen, &proyecto.canonicalize()?)?;
        // El archivo externo queda intacto y dentro del proyecto se reemplaza por archivo regular.
        assert_eq!(fs::read_to_string(&externo)?, "NO_TOCAR");
        assert!(
            !fs::symlink_metadata(proyecto.join("src/lib.rs"))?
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            fs::read_to_string(proyecto.join("src/lib.rs"))?,
            "contenido_restaurado"
        );
        Ok(())
    }

    #[test]
    fn guardia_final_conserva_checkpoints_si_rollback_no_arregla_y_acepta_mismo_segundo()
    -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("p");
        fs::create_dir_all(proyecto.join("src"))?;
        fs::write(
            proyecto.join("Cargo.toml"),
            "[package]\nname=\"p\"\nversion=\"0.1.0\"\n",
        )?;
        fs::write(proyecto.join("src/lib.rs"), "pub fn ok() -> i32 { 1 }\n")?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(&sesion.id, "compila", 10, 0, ahora(), ahora() + 3600)?;

        // Simula una compilación verde seguida en el MISMO segundo por un checkpoint roto.
        let t_ok = ahora();
        db.db.execute(
            "INSERT INTO eventos(sesion,tarea,tipo,contenido,fecha) VALUES(?1,?2,'herramienta',?3,?4)",
            params![
                sesion.id,
                tarea.id,
                serde_json::json!({"nombre":"bash","argumentos":{"comando":"cargo test"},"salida":"test result: ok. 1 passed"}).to_string(),
                t_ok
            ],
        )?;
        let cp_id = capturar_antes_de_editar(
            &db,
            &tarea,
            &proyecto,
            "editar_archivo",
            &proyecto.join("src/lib.rs"),
        )?
        .expect("checkpoint");
        fs::write(proyecto.join("src/lib.rs"), "ROTO {{{")?;

        // Caso 1: si `pasa()` sigue fallando tras aplicar checkpoints, NO se borran de SQLite.
        let fallo = VerificadorFalso {
            pasa: AtomicBool::new(false),
        };
        let res_fallo = guardia_final_con(&db, &tarea.id, &fallo)?.expect("diagnostico");
        assert_eq!(res_fallo["guardia_final"], "falla_igual");
        assert!(listar(&db, &tarea.id, 10)?.iter().any(|c| c.id == cp_id));

        // Caso 2: ahora `pasa()` confirma tras restaurar (la primera llamada falla, la segunda tras restaurar pasa).
        struct PasaAlRestaurar(std::sync::atomic::AtomicUsize);
        impl VerificadorProyecto for PasaAlRestaurar {
            fn comando(&self, _proyecto: &Path) -> Option<String> {
                Some("cargo test".into())
            }
            fn comprobar(&self, _proyecto: &Path, _comando: &str) -> bool {
                self.0.fetch_add(1, Ordering::Relaxed) >= 1
            }
        }
        let res_ok = guardia_final_con(
            &db,
            &tarea.id,
            &PasaAlRestaurar(std::sync::atomic::AtomicUsize::new(0)),
        )?
        .expect("revertido");
        assert_eq!(res_ok["guardia_final"], "revertido");
        assert_eq!(
            fs::read_to_string(proyecto.join("src/lib.rs"))?,
            "pub fn ok() -> i32 { 1 }\n"
        );
        assert!(listar(&db, &tarea.id, 10)?.is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod pruebas_sin_cambios_tras_verificacion {
    use super::*;
    use crate::tipos::Evento;

    fn ev(id: i64, tipo: &str, contenido: serde_json::Value) -> Evento {
        Evento {
            id,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: tipo.into(),
            contenido: contenido.to_string(),
            fecha: 1000 + id,
        }
    }

    #[test]
    fn verde_sin_ediciones_posteriores_pasa() {
        let pasos = vec![ev(
            5,
            "herramienta",
            serde_json::json!({"nombre":"bash","argumentos":{"comando":"cargo test"},"salida":"ok"}),
        )];
        assert!(sin_cambios_tras_verificacion(
            &pasos,
            5,
            "cargo build --release && cargo test",
            "cargo build --release && cargo test"
        ));
    }

    #[test]
    fn edicion_posterior_invalida_el_atajo() {
        let pasos = vec![
            ev(
                5,
                "herramienta",
                serde_json::json!({"nombre":"bash","argumentos":{"comando":"cargo test"},"salida":"ok"}),
            ),
            ev(
                7,
                "herramienta",
                serde_json::json!({"nombre":"editar_archivo","argumentos":{"ruta":"src/lib.rs"}}),
            ),
        ];
        assert!(!sin_cambios_tras_verificacion(
            &pasos,
            5,
            "cargo build --release && cargo test",
            "cargo build --release && cargo test"
        ));
    }

    #[test]
    fn cmd_ok_parcial_no_cubre_la_guardia() {
        let pasos = vec![ev(
            5,
            "herramienta",
            serde_json::json!({"nombre":"bash","argumentos":{"comando":"cargo check"},"salida":"ok"}),
        )];
        assert!(!sin_cambios_tras_verificacion(
            &pasos,
            5,
            "cargo check",
            "cargo build --release && cargo test"
        ));
    }
}
