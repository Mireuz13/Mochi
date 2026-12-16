use crate::{
    motor::{FabricaMotores, Motor, Solicitud, parsear},
    persistencia::Almacen,
    tipos::*,
};
use anyhow::{Context, Result, ensure};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{borrow::Cow, collections::BTreeSet, io::Write, path::Path, sync::Arc, time::Duration};

pub mod automatico;
mod banco_worker;
pub(crate) mod fallas;
pub mod lecciones;
use banco_worker::{Banco, ComparacionWorker, RenderizadorWorker};
pub use banco_worker::{EvidenciaWorker, OpcionesBancoWorker};
mod pesos;
pub(crate) use pesos::SelloGguf;
pub use pesos::{ArchivosGguf, EvidenciaGguf};
use pesos::{Medicion, MotoresEvaluados, Registro, Rol};

pub fn corregir(db: &Almacen, tarea: &str, respuesta: &str) -> Result<String> {
    texto_valido(respuesta, MAX_SALIDA, "respuesta verificada")?;
    let tarea = db.tarea(tarea)?;
    ensure!(
        matches!(tarea.estado.as_str(), "completa" | "fallida" | "cancelada"),
        "la tarea debe estar cerrada antes de registrar una corrección"
    );
    let sesion = db.sesion(&tarea.sesion)?;
    let id = id_nuevo();
    let id = db.db.query_row(
        "INSERT INTO ejemplos(id,perfil,tarea,entrada,respuesta) VALUES(?1,?2,?3,?4,?5)
         ON CONFLICT(perfil,entrada) DO UPDATE SET tarea=excluded.tarea,respuesta=excluded.respuesta
         RETURNING id",
        params![id, sesion.perfil, tarea.id, tarea.objetivo, respuesta],
        |r| r.get(0),
    )?;
    Ok(id)
}

pub fn resumen(db: &Almacen, perfil: &str) -> Result<serde_json::Value> {
    db.perfil(perfil)?;
    let mut q=db.db.prepare(
        "SELECT e.tipo,count(*) FROM eventos e JOIN sesiones s ON s.id=e.sesion
         WHERE s.perfil=?1 AND e.tipo IN ('fallo_herramienta','error_motor','fallo_verificacion','fallo_observacion','recuperacion') GROUP BY e.tipo")?;
    let fallos = q
        .query_map([perfil], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?))
        })?
        .collect::<rusqlite::Result<std::collections::BTreeMap<_, _>>>()?;
    let ejemplos: i64 = db.db.query_row(
        "SELECT count(*) FROM ejemplos WHERE perfil=?1",
        [perfil],
        |r| r.get(0),
    )?;
    let lecciones: u64 = db.db.query_row(
        "SELECT count(*) FROM lecciones WHERE perfil=?1",
        [perfil],
        |r| r.get(0),
    )?;
    Ok(
        json!({"perfil":perfil,"fallos":fallos,"correcciones_verificadas":ejemplos,"lecciones_verificadas":lecciones}),
    )
}

fn normalizado(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn firma_objetivo(s: &str) -> String {
    hex::encode(Sha256::digest(normalizado(s).as_bytes()))
}

fn va_a_reserva(entrada: &str) -> bool {
    let hash = Sha256::digest(normalizado(entrada).as_bytes());
    u16::from_be_bytes([hash[0], hash[1]]).is_multiple_of(5)
}

pub fn exportar(db: &Almacen, perfil: &str, ruta: &Path) -> Result<usize> {
    exportar_correcciones(db, perfil, ruta, true, None)
}

/// Solo correcciones que no dependían de herramientas u observaciones frescas (las usa `ciclo --evaluar-reserva`).
pub fn exportar_sin_contextuales(db: &Almacen, perfil: &str, ruta: &Path) -> Result<usize> {
    exportar_correcciones(db, perfil, ruta, false, None)
}

pub fn exportar_worker(
    db: &Almacen,
    perfil: &str,
    ruta: &Path,
    politica: crate::contexto::Politica,
) -> Result<usize> {
    exportar_worker_con_formatos(db, perfil, ruta, politica, false)
}

pub fn exportar_worker_con_formatos(
    db: &Almacen,
    perfil: &str,
    ruta: &Path,
    politica: crate::contexto::Politica,
    incluir_directos: bool,
) -> Result<usize> {
    let linaje = db.linaje(perfil)?;
    let bytes = linaje
        .iter()
        .find_map(|p| p.contexto)
        .context("perfil sin presupuesto de contexto")?;
    let motor = linaje
        .iter()
        .find_map(|p| p.motor.clone())
        .context("perfil sin motor")?;
    let renderizador = RenderizadorWorker::nuevo(bytes, politica, motor)?;
    exportar_correcciones(
        db,
        perfil,
        ruta,
        false,
        Some((&renderizador, incluir_directos)),
    )
}

fn prompt_directo(entrada: &str) -> String {
    format!(
        "Devuelve un objeto JSON con accion=finalizar y una respuesta correcta.\n\n{entrada}\n\nRespuesta JSON:\n"
    )
}

fn exportar_correcciones(
    db: &Almacen,
    perfil: &str,
    ruta: &Path,
    incluir_respuestas_contextuales: bool,
    renderizador: Option<(&RenderizadorWorker, bool)>,
) -> Result<usize> {
    let ejemplos = ejemplos_exportables(
        db,
        perfil,
        incluir_respuestas_contextuales,
        renderizador.is_some(),
    )?;
    escribir_exportacion(&ejemplos, ruta, renderizador)
}

struct Ejemplo {
    id: String,
    entrada: String,
    respuesta: String,
}

fn ejemplos_exportables(
    db: &Almacen,
    perfil: &str,
    incluir_respuestas_contextuales: bool,
    solo_worker: bool,
) -> Result<Vec<Ejemplo>> {
    db.perfil(perfil)?;
    let mut fila = db.db.prepare(
        "SELECT e.id,e.entrada,e.respuesta FROM ejemplos e LEFT JOIN criterios c ON c.tarea=e.tarea
         WHERE e.perfil=?1 AND (?2 OR (coalesce(json_array_length(c.datos,'$.herramientas'),0)=0
                                   AND coalesce(json_array_length(c.datos,'$.observaciones'),0)=0))
           AND (NOT ?3 OR NOT EXISTS(SELECT 1 FROM eventos v WHERE v.tarea=e.tarea
                AND v.tipo IN ('herramienta','resultado_hijo')))
         ORDER BY e.id",
    )?;
    let ejemplos = fila
        .query_map(
            params![perfil, incluir_respuestas_contextuales, solo_worker],
            |r| {
                Ok(Ejemplo {
                    id: r.get(0)?,
                    entrada: r.get(1)?,
                    respuesta: r.get(2)?,
                })
            },
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(ejemplos)
}

fn escribir_exportacion(
    ejemplos: &[Ejemplo],
    ruta: &Path,
    renderizador: Option<(&RenderizadorWorker, bool)>,
) -> Result<usize> {
    ensure!(
        !ejemplos.is_empty(),
        "el perfil aún no tiene correcciones verificadas compatibles con esta exportación"
    );
    let dir = ruta
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut out = tempfile::NamedTempFile::new_in(dir)?;
    let mut cantidad = 0;
    for Ejemplo {
        id,
        entrada,
        respuesta,
    } in ejemplos
    {
        let split = if va_a_reserva(entrada) {
            "reserva"
        } else {
            "entrenamiento"
        };
        if let Some((renderizador, true)) = renderizador {
            let principal = renderizador.prompt(entrada)?;
            writeln!(
                out,
                "{}",
                json!({"id":id, "objetivo":entrada,
                "variante":"worker", "entrada":principal, "respuesta":respuesta, "particion":split})
            )?;
            cantidad += 1;
            if split == "entrenamiento" {
                writeln!(
                    out,
                    "{}",
                    json!({"id":id, "objetivo":entrada,
                    "variante":"directa", "entrada":prompt_directo(entrada), "respuesta":respuesta,
                    "particion":split})
                )?;
                cantidad += 1;
            }
        } else {
            let preparada = renderizador.map(|(r, _)| r.prompt(entrada)).transpose()?;
            writeln!(
                out,
                "{}",
                json!({"id":id,"entrada":preparada.as_deref().unwrap_or(entrada),
                "respuesta":respuesta,"particion":split})
            )?;
            cantidad += 1;
        }
    }
    out.as_file().sync_all()?;
    out.persist_noclobber(ruta)?;
    Ok(cantidad)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Caso {
    entrada: String,
    #[serde(default)]
    exacta: Option<String>,
    #[serde(default)]
    contiene: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct Comparacion {
    huella: String,
    base: bool,
    candidata: bool,
}

#[derive(Serialize, Deserialize)]
pub struct Evidencia {
    pub aprobada: bool,
    pub base: MotorConfig,
    pub candidata: MotorConfig,
    pub casos: usize,
    pub aciertos_base: usize,
    pub aciertos_candidata: usize,
    pub regresiones: usize,
    pub huella_casos: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gguf: Option<EvidenciaGguf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub banco_worker: Option<EvidenciaWorker>,
    detalle: Vec<Comparacion>,
}

pub struct Evaluacion<'a> {
    pub perfil: &'a str,
    pub candidata: MotorConfig,
    pub casos: &'a Path,
    pub plazo: Duration,
    pub promover: bool,
    pub gguf: Option<ArchivosGguf<'a>>,
    pub banco_worker: Option<OpcionesBancoWorker<'a>>,
}

pub async fn evaluar(
    db: &Almacen,
    fabrica: &dyn FabricaMotores,
    perfil: &str,
    candidata: MotorConfig,
    ruta: &Path,
    plazo: Duration,
    promover: bool,
) -> Result<Evidencia> {
    evaluar_con_opciones(
        db,
        fabrica,
        Evaluacion {
            perfil,
            candidata,
            casos: ruta,
            plazo,
            promover,
            gguf: None,
            banco_worker: None,
        },
    )
    .await
}

pub async fn evaluar_con_opciones(
    db: &Almacen,
    fabrica: &dyn FabricaMotores,
    opciones: Evaluacion<'_>,
) -> Result<Evidencia> {
    evaluar_con_corpus(db, fabrica, opciones, None).await
}

async fn evaluar_con_corpus(
    db: &Almacen,
    fabrica: &dyn FabricaMotores,
    opciones: Evaluacion<'_>,
    firmas_fijadas: Option<&BTreeSet<String>>,
) -> Result<Evidencia> {
    let Evaluacion {
        perfil,
        candidata,
        casos: ruta,
        plazo,
        promover,
        gguf,
        banco_worker,
    } = opciones;
    candidata.validar()?;
    ensure!(
        !promover || gguf.is_none() || banco_worker.is_some(),
        "promover un GGUF requiere casos de ejecución con --banco-worker"
    );
    let linaje = db.linaje(perfil)?;
    let (origen_motor, activo) = linaje
        .iter()
        .find_map(|p| p.motor.as_ref().map(|m| (&p.id, m)))
        .context("perfil sin modelo base")?;
    let previa = if activo == &candidata && promover && gguf.is_some() {
        promocion_vigente(db, perfil)?.filter(|p| p.gguf.is_some() && p.candidata == candidata)
    } else {
        None
    };
    let base = previa.as_ref().map_or(activo, |p| &p.base);
    ensure!(
        base != &candidata,
        "la candidata debe ser distinta de la base"
    );
    ensure!(
        !matches!(base, MotorConfig::Demo) && !matches!(candidata, MotorConfig::Demo),
        "usa dos modelos evaluables"
    );
    let entrenadas = if let Some(firmas) = firmas_fijadas {
        Cow::Borrowed(firmas)
    } else {
        let ejemplos = db
            .db
            .prepare("SELECT entrada FROM ejemplos WHERE perfil=?1")?
            .query_map([perfil], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Cow::Owned(
            ejemplos
                .iter()
                .filter(|s| !va_a_reserva(s))
                .map(|s| firma_objetivo(s))
                .collect(),
        )
    };
    let meta = std::fs::metadata(ruta)?;
    ensure!(
        meta.is_file() && meta.len() <= 2_000_000,
        "archivo de evaluación inválido o demasiado grande"
    );
    let contenido = std::fs::read_to_string(ruta)?;
    let casos = casos_directos(&contenido, &entrenadas)?;
    let banco = banco_worker
        .as_ref()
        .map(|o| Banco::leer(o.casos))
        .transpose()?;
    if let Some(banco) = &banco {
        validar_banco_worker(banco, &entrenadas)?;
    }
    let prod: Arc<dyn Motor> = Arc::from(fabrica.crear(base)?);
    let cand: Arc<dyn Motor> = Arc::from(fabrica.crear(&candidata)?);
    if previa.is_none()
        && let Some(sello) = sello_del_motor(db, origen_motor, base)?
    {
        sello.verificar(prod.as_ref(), plazo).await?;
    }
    let motores = MotoresEvaluados {
        base: (base, prod.as_ref()),
        candidata: (&candidata, cand.as_ref()),
    };
    let huella_casos = hex::encode(Sha256::digest(contenido.as_bytes()));
    let mut registro = if let Some(archivos) = gguf {
        Some(Registro::abrir(db, perfil, &motores, archivos, &huella_casos, plazo).await?)
    } else {
        None
    };
    if let Some(previa) = previa.as_ref().and_then(|p| p.gguf.as_ref()) {
        ensure!(
            registro
                .as_ref()
                .is_some_and(|r| r.id() == previa.evaluacion),
            "la evaluación previa del modelo activo usó otros pesos, casos o configuración"
        );
    }
    let mut detalle = Vec::new();
    let proyecto = &linaje[0].proyecto;
    for caso in &casos {
        let prompt = if registro.is_some() {
            prompt_directo(&caso.entrada)
        } else {
            format!(
                "Resuelve solo el siguiente caso. Devuelve un objeto JSON con los campos accion=finalizar y respuesta (texto exacto de la respuesta).\n\n{}",
                caso.entrada
            )
        };
        let medir = |r: &str| -> bool {
            let Ok(Decision::Finalizar { respuesta }) = parsear(r) else {
                return false;
            };
            caso.exacta
                .as_ref()
                .is_none_or(|x| x.trim() == respuesta.trim())
                && caso.contiene.iter().all(|x| respuesta.contains(x))
        };
        let solicitud = || Solicitud {
            prompt: &prompt,
            proyecto,
            razonamiento: 2,
            presupuesto: 256,
            plazo,
        };
        let huella = hex::encode(Sha256::digest(caso.entrada.as_bytes()));
        let (a, b) = if let Some(registro) = registro.as_mut() {
            let a = registro
                .medir(
                    db,
                    Medicion {
                        rol: Rol::Base,
                        caso: &huella,
                        motor: prod.as_ref(),
                        solicitud: solicitud(),
                    },
                    medir,
                )
                .await?;
            let b = registro
                .medir(
                    db,
                    Medicion {
                        rol: Rol::Candidata,
                        caso: &huella,
                        motor: cand.as_ref(),
                        solicitud: solicitud(),
                    },
                    medir,
                )
                .await?;
            (a, b)
        } else {
            (
                medir(&tokio::time::timeout(plazo, prod.responder(solicitud())).await??),
                medir(&tokio::time::timeout(plazo, cand.responder(solicitud())).await??),
            )
        };
        detalle.push(Comparacion {
            huella,
            base: a,
            candidata: b,
        });
    }
    let a = detalle.iter().filter(|e| e.base).count();
    let b = detalle.iter().filter(|e| e.candidata).count();
    let regresiones = detalle.iter().filter(|e| e.base && !e.candidata).count();
    let banco_worker = if let Some((banco, opciones)) = banco.zip(banco_worker) {
        let contexto = linaje
            .iter()
            .find_map(|p| p.contexto)
            .context("perfil sin presupuesto de contexto")?;
        let mut detalle = Vec::new();
        for caso in &banco.casos {
            if let Some(r) = &registro {
                r.verificar(Rol::Base, prod.as_ref(), plazo).await?;
            }
            let anterior = caso
                .ejecutar(
                    base,
                    prod.clone(),
                    &opciones.politica,
                    contexto,
                    plazo,
                    registro.as_ref().map(|r| r.sello(Rol::Base)),
                )
                .await?;
            if let Some(r) = &registro {
                r.verificar(Rol::Base, prod.as_ref(), plazo).await?;
                r.verificar(Rol::Candidata, cand.as_ref(), plazo).await?;
            }
            let nuevo = caso
                .ejecutar(
                    &candidata,
                    cand.clone(),
                    &opciones.politica,
                    contexto,
                    plazo,
                    registro.as_ref().map(|r| r.sello(Rol::Candidata)),
                )
                .await?;
            if let Some(r) = &registro {
                r.verificar(Rol::Candidata, cand.as_ref(), plazo).await?;
            }
            detalle.push(ComparacionWorker {
                huella: hex::encode(Sha256::digest(caso.entrada.as_bytes())),
                base: anterior,
                candidata: nuevo,
            });
        }
        Some(EvidenciaWorker {
            huella_casos: banco.huella,
            casos: detalle.len(),
            aciertos_base: detalle.iter().filter(|e| e.base.acierto).count(),
            aciertos_candidata: detalle.iter().filter(|e| e.candidata.acierto).count(),
            regresiones: detalle
                .iter()
                .filter(|e| e.base.acierto && !e.candidata.acierto)
                .count(),
            detalle,
        })
    } else {
        None
    };
    let gguf = if let Some(registro) = registro {
        Some(registro.cerrar(&motores, plazo).await?)
    } else {
        None
    };
    let worker_aprobado = banco_worker
        .as_ref()
        .is_none_or(|w| w.aciertos_candidata == w.casos);
    let mejora = b > a
        || banco_worker
            .as_ref()
            .is_some_and(|w| w.aciertos_candidata > w.aciertos_base);
    let evidencia = Evidencia {
        aprobada: regresiones == 0 && mejora && worker_aprobado,
        base: base.clone(),
        candidata,
        casos: detalle.len(),
        aciertos_base: a,
        aciertos_candidata: b,
        regresiones,
        huella_casos,
        gguf,
        banco_worker,
        detalle,
    };
    if promover {
        if let Some(w) = &evidencia.banco_worker {
            ensure!(
                w.aciertos_candidata == w.casos,
                "la candidata completó {}/{} controles del worker; la promoción exige completar todos",
                w.aciertos_candidata,
                w.casos
            );
        }
        ensure!(
            evidencia.aprobada,
            "la candidata no supera la puerta de evaluación"
        );
        promover_modelo(db, perfil, &evidencia)?;
    }
    Ok(evidencia)
}

fn casos_directos(contenido: &str, entrenadas: &BTreeSet<String>) -> Result<Vec<Caso>> {
    let mut casos = Vec::new();
    let mut vistos = BTreeSet::new();
    for l in contenido.lines().filter(|l| !l.trim().is_empty()) {
        let c: Caso = serde_json::from_str(l)?;
        texto_valido(&c.entrada, 4096, "entrada de evaluación")?;
        ensure!(
            c.exacta.is_some() || !c.contiene.is_empty(),
            "cada caso requiere un criterio verificable"
        );
        if let Some(exacta) = &c.exacta {
            texto_valido(exacta, MAX_SALIDA, "respuesta exacta")?;
        }
        for texto in &c.contiene {
            texto_valido(texto, 4096, "texto esperado")?;
        }
        let firma = firma_objetivo(&c.entrada);
        ensure!(
            !entrenadas.contains(&firma),
            "el conjunto de evaluación solapa con las correcciones guardadas"
        );
        ensure!(vistos.insert(firma), "entrada duplicada en evaluación");
        casos.push(c);
    }
    ensure!(!casos.is_empty(), "la evaluación no tiene casos");
    Ok(casos)
}

fn validar_banco_worker(banco: &Banco, entrenadas: &BTreeSet<String>) -> Result<()> {
    let mut vistos = BTreeSet::new();
    for caso in &banco.casos {
        let firma = firma_objetivo(&caso.entrada);
        ensure!(
            !entrenadas.contains(&firma),
            "el banco del worker solapa con las correcciones guardadas"
        );
        ensure!(
            vistos.insert(firma),
            "entrada duplicada en el banco del worker"
        );
    }
    Ok(())
}

fn promocion_vigente(db: &Almacen, perfil: &str) -> Result<Option<Evidencia>> {
    let evidencia: Option<String> = db.db.query_row(
        "SELECT evidencia FROM promociones WHERE perfil=?1 AND revertida=0 ORDER BY id DESC LIMIT 1",
        [perfil], |r| r.get(0),
    ).optional()?;
    evidencia
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .map_err(Into::into)
}

pub(crate) fn sello_del_motor(
    db: &Almacen,
    perfil: &str,
    motor: &MotorConfig,
) -> Result<Option<SelloGguf>> {
    let fila: Option<(String, Option<String>)> = db
        .db
        .query_row(
            "SELECT candidata,json_extract(evidencia,'$.gguf.sello_candidata') FROM promociones
         WHERE perfil=?1 AND revertida=0 ORDER BY id DESC LIMIT 1",
            [perfil],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    if let Some((candidata, Some(sello))) = fila
        && serde_json::from_str::<MotorConfig>(&candidata)? == *motor
    {
        return Ok(Some(serde_json::from_str(&sello)?));
    }
    Ok(None)
}

fn promover_modelo(db: &Almacen, perfil: &str, e: &Evidencia) -> Result<()> {
    let tx =
        rusqlite::Transaction::new_unchecked(&db.db, rusqlite::TransactionBehavior::Immediate)?;
    let linaje = db.linaje(perfil)?;
    let actual = linaje
        .iter()
        .find_map(|p| p.motor.as_ref())
        .context("perfil sin modelo")?;
    if actual == &e.candidata
        && let Some(gguf) = &e.gguf
        && let Some(previa) = promocion_vigente(db, perfil)?.and_then(|p| p.gguf)
        && previa.evaluacion == gguf.evaluacion
    {
        if previa.sello_candidata != gguf.sello_candidata || e.banco_worker.is_some() {
            tx.execute(
                "UPDATE promociones SET evidencia=?1 WHERE id=(SELECT id FROM promociones
                 WHERE perfil=?2 AND revertida=0 ORDER BY id DESC LIMIT 1)",
                params![serde_json::to_string(e)?, perfil],
            )?;
        }
        tx.commit()?;
        return Ok(());
    }
    ensure!(
        actual == &e.base,
        "el modelo base cambió durante la evaluación"
    );
    let mut p = linaje[0].clone();
    tx.execute(
        "INSERT INTO promociones(perfil,base,candidata,evidencia,fecha) VALUES (?1,?2,?3,?4,?5)",
        params![
            perfil,
            serde_json::to_string(&p.motor)?,
            serde_json::to_string(&e.candidata)?,
            serde_json::to_string(e)?,
            ahora()
        ],
    )?;
    p.motor = Some(e.candidata.clone());
    tx.execute(
        "UPDATE perfiles SET datos=?1 WHERE id=?2",
        params![serde_json::to_string(&p)?, perfil],
    )?;
    tx.commit()?;
    Ok(())
}

pub fn revertir(db: &Almacen, perfil: &str) -> Result<()> {
    let tx =
        rusqlite::Transaction::new_unchecked(&db.db, rusqlite::TransactionBehavior::Immediate)?;
    let mut p = db.perfil(perfil)?;
    let (id,base,candidata):(i64,String,String)=tx.query_row(
        "SELECT id,base,candidata FROM promociones WHERE perfil=?1 AND revertida=0 ORDER BY id DESC LIMIT 1",
        [perfil],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?))).optional()?.context("sin promociones activas")?;
    let candidata: MotorConfig = serde_json::from_str(&candidata)?;
    ensure!(
        p.motor.as_ref() == Some(&candidata),
        "el motor actual difiere de la promoción"
    );
    p.motor = serde_json::from_str(&base)?;
    tx.execute(
        "UPDATE perfiles SET datos=?1 WHERE id=?2",
        params![serde_json::to_string(&p)?, perfil],
    )?;
    tx.execute("UPDATE promociones SET revertida=1 WHERE id=?1", [id])?;
    tx.commit()?;
    Ok(())
}

pub fn exportar_trayectorias(
    db: &Almacen,
    perfil: &str,
    salida: &Path,
    solo_completas: bool,
) -> Result<usize> {
    exportar_trayectorias_con_control(db, perfil, salida, solo_completas, false)
}

/// Exporta trayectorias multi-turno a JSONL. Con `incluir_control = true`, agrega para cada turno
/// del asistente el `documento_control` exacto del harness en ese instante (entrada para HPD 3 vistas).
pub fn exportar_trayectorias_con_control(
    db: &Almacen,
    perfil: &str,
    salida: &Path,
    solo_completas: bool,
    incluir_control: bool,
) -> Result<usize> {
    let linaje = db.linaje(perfil)?;
    let actual = &linaje[0];
    let limite = linaje
        .iter()
        .find_map(|p| p.contexto)
        .context("perfil sin presupuesto de contexto")?;
    let comandos = if actual.bash {
        db.recursos(perfil, "herramienta")?
    } else {
        Vec::new()
    };
    let sistema = crate::contexto::sistema_nativo(actual, &comandos, limite);
    let tools = crate::motor::herramientas_openai(
        &crate::contexto::construir_herramientas_nativas(actual, &comandos),
    );
    let tareas = db.tareas_perfil_para_exportar(perfil, solo_completas)?;
    let dir = salida
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut out = tempfile::NamedTempFile::new_in(dir)?;
    let mut cantidad = 0;
    for t in tareas {
        let mut messages = Vec::new();
        if !sistema.is_empty() {
            messages.push(json!({"role": "system", "content": sistema}));
        }
        messages.push(json!({"role": "user", "content": t.objetivo}));
        let mut pasos = 0usize;
        let mut fallos = 0usize;
        let mut tiene_respuesta = false;
        let mut controles = Vec::new();
        let eventos = db.eventos_tarea(&t.id)?;
        // El razonamiento del turno va en el evento `decision` que se guarda ANTES de sus acciones (tras la llamada al
        // modelo). Solo la primera acción del turno lo lleva: las lecturas en cola del mismo turno no repiten.
        let razonamiento_de = |idx: usize| -> Option<String> {
            let previo = eventos[..idx].iter().rev().find(|e| {
                matches!(
                    e.tipo.as_str(),
                    "decision" | "herramienta" | "fallo_herramienta" | "respuesta"
                )
            })?;
            if previo.tipo != "decision" {
                return None;
            }
            serde_json::from_str::<serde_json::Value>(&previo.contenido)
                .ok()?
                .get("razonamiento_paso")?
                .as_str()
                .map(str::to_owned)
        };
        for (idx_ev, ev) in eventos.iter().enumerate() {
            match ev.tipo.as_str() {
                "herramienta" | "fallo_herramienta" => {
                    let Ok(v) = serde_json::from_str::<serde_json::Value>(&ev.contenido) else {
                        continue;
                    };
                    if ev.tipo == "fallo_herramienta" && v["motivo"] == "respuesta_cortada" {
                        continue;
                    }
                    let Some(nom) = v["nombre"].as_str() else {
                        continue;
                    };
                    if incluir_control
                        && let Some(doc) = crate::contexto::documento_control_desde_eventos(
                            &eventos[..idx_ev],
                            pasos as u32,
                            t.max_pasos,
                        )
                    {
                        controles.push(json!({
                            "indice_mensaje": messages.len(),
                            "paso": pasos,
                            "documento": doc,
                        }));
                    }
                    let nombre = crate::motor::nombre_herramienta_nativa(nom);
                    let args =
                        serde_json::to_string(&v["argumentos"]).unwrap_or_else(|_| "{}".into());
                    let call_id = format!("call_ev_{}", ev.id);
                    let contenido = if ev.tipo == "herramienta" {
                        v["salida"].as_str().unwrap_or_default().to_owned()
                    } else {
                        fallos += 1;
                        format!("ERROR: {}", v["error"].as_str().unwrap_or_default())
                    };
                    let mut asistente = json!({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {"name": nombre, "arguments": args}
                        }]
                    });
                    if let Some(r) = razonamiento_de(idx_ev) {
                        asistente["reasoning_content"] = json!(r);
                    }
                    messages.push(asistente);
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": contenido,
                    }));
                    pasos += 1;
                }
                "respuesta" => {
                    if incluir_control
                        && let Some(doc) = crate::contexto::documento_control_desde_eventos(
                            &eventos[..idx_ev],
                            pasos as u32,
                            t.max_pasos,
                        )
                    {
                        controles.push(json!({
                            "indice_mensaje": messages.len(),
                            "paso": pasos,
                            "documento": doc,
                        }));
                    }
                    let mut asistente = json!({"role": "assistant", "content": ev.contenido});
                    if let Some(r) = razonamiento_de(idx_ev) {
                        asistente["reasoning_content"] = json!(r);
                    }
                    messages.push(asistente);
                    tiene_respuesta = true;
                }
                _ => {}
            }
        }
        if pasos == 0 && !tiene_respuesta {
            continue;
        }
        let particion = if va_a_reserva(&t.objetivo) {
            "reserva"
        } else {
            "entrenamiento"
        };
        let mut fila = json!({
            "tarea": t.id,
            "perfil": perfil,
            "estado": t.estado,
            "particion": particion,
            "pasos": pasos,
            "fallos": fallos,
            "tools": tools,
            "messages": messages,
        });
        if incluir_control {
            fila["controles"] = json!(controles);
        }
        writeln!(out, "{fila}")?;
        cantidad += 1;
    }
    ensure!(
        cantidad > 0,
        "el perfil aún no tiene trayectorias exportables"
    );
    out.as_file().sync_all()?;
    out.persist_noclobber(salida)?;
    Ok(cantidad)
}
