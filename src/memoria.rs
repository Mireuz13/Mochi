use crate::{
    persistencia::{Almacen, consulta_fts},
    tipos::{Evento, cortar},
};
use anyhow::{Context, Result, ensure};
use rusqlite::{Transaction, TransactionBehavior, params, params_from_iter, types::Value};
use serde::Serialize;
use std::{
    cmp::Ordering,
    collections::{BTreeSet, HashMap},
    path::Path,
    sync::Arc,
};

mod compacta;
pub(crate) mod lectura;
pub mod reranker;

pub use reranker::{
    CandidatoPasaje, DEFAULT_TOP_K_CONOCIMIENTO, ENV_RERANKER_ONNX, FiltroFuente,
    MAX_CANDIDATOS_RERANKER, MAX_TOP_K_CONOCIMIENTO, PasajeVisto, RegistroFuentesSesion, Reranker,
    RerankerIdentidad, RerankerLexico, RerankerOnnx, ResultadoRerank, TipoFuente, reranquear,
};

pub(crate) const EVENTOS: &str = "e.tipo IN ('usuario','respuesta','hito','herramienta','fallo_herramienta','resultado_hijo')
    AND CASE WHEN e.tipo='herramienta' AND json_valid(e.contenido)
        THEN coalesce(json_extract(e.contenido,'$.nombre'),'') NOT IN ('buscar_memoria','leer_evento','buscar_conocimiento')
        ELSE 1 END";
/// Eventos indexables en el almacén vectorial E5 (incluye pasajes `conocimiento` de RAG).
const EVENTOS_INDEXABLES: &str = "e.tipo IN ('conocimiento','usuario','respuesta','hito','herramienta','fallo_herramienta','resultado_hijo')
    AND CASE WHEN e.tipo='herramienta' AND json_valid(e.contenido)
        THEN coalesce(json_extract(e.contenido,'$.nombre'),'') NOT IN ('buscar_memoria','leer_evento','buscar_conocimiento')
        ELSE 1 END";
const EVENTOS_CONOCIMIENTO: &str = "e.tipo IN ('conocimiento','usuario','respuesta','hito','herramienta','resultado_hijo')
    AND CASE WHEN e.tipo='herramienta' AND json_valid(e.contenido)
        THEN coalesce(json_extract(e.contenido,'$.nombre'),'') NOT IN ('buscar_memoria','leer_evento','buscar_conocimiento')
        ELSE 1 END";
/// Predicado de `escritura_validada`: excluye trayectorias fallidas, canceladas o cerradas por
/// paso de gracia sin compilar (`cierre_gracia_sin_compilar`). Conserva `conocimiento` curado,
/// mensajes del `usuario` (fuente primaria, no trayectoria del agente) y la tarea activa/verificada.
const FILTRO_TAREA_VERIFICADA: &str = "(e.tipo IN ('conocimiento','usuario') OR e.tarea IS NULL OR (
    NOT EXISTS (SELECT 1 FROM tareas tv WHERE tv.id=e.tarea AND tv.estado IN ('fallida','cancelada'))
    AND NOT EXISTS (SELECT 1 FROM eventos evc WHERE evc.tarea=e.tarea AND evc.tipo='cierre_gracia_sin_compilar')
))";
const CANDIDATOS: usize = 32;
const UMBRAL_INICIAL: f32 = 0.79;

fn clausula_validada() -> &'static str {
    if crate::mejoras::activa("escritura_validada") {
        FILTRO_TAREA_VERIFICADA
    } else {
        "1=1"
    }
}

/// Indica si la tarea `tarea_id` corresponde a una trayectoria verificada (ni fallida/cancelada ni
/// cerrada por gracia sin compilar).
pub fn tarea_verificada(db: &Almacen, tarea_id: &str) -> Result<bool> {
    let invalida: bool = db.db.query_row(
        "SELECT EXISTS(SELECT 1 FROM tareas WHERE id=?1 AND estado IN ('fallida','cancelada'))
             OR EXISTS(SELECT 1 FROM eventos WHERE tarea=?1 AND tipo='cierre_gracia_sin_compilar')",
        [tarea_id],
        |r| r.get(0),
    )?;
    Ok(!invalida)
}

/// Poda vectores de `memoria_vectores`, `memoria_compacta` y `memoria_pendiente` pertenecientes a
/// tareas no verificadas (fallidas, canceladas o sin compilar) dentro del linaje visible de `sesion`.
pub fn podar_vectores_no_verificados(db: &Almacen, sesion: &str) -> Result<usize> {
    let (cte, args) = db.consulta_linaje(sesion)?;
    let tx = Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
    let eliminados = {
        let mut sel = tx.prepare(&format!(
            "{cte} SELECT e.id FROM visible v
             JOIN eventos e ON e.sesion=v.sesion AND e.id<=v.hasta
             WHERE e.tipo NOT IN ('conocimiento','usuario') AND e.tarea IS NOT NULL
               AND NOT {FILTRO_TAREA_VERIFICADA}"
        ))?;
        let ids: Vec<i64> = sel
            .query_map(params_from_iter(args), |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let mut total = 0usize;
        let mut d_vec = tx.prepare("DELETE FROM memoria_vectores WHERE evento=?1")?;
        let mut d_cmp = tx.prepare("DELETE FROM memoria_compacta WHERE evento=?1")?;
        let mut d_pnd = tx.prepare("DELETE FROM memoria_pendiente WHERE evento=?1")?;
        for id in ids {
            total += d_vec.execute([id])?;
            d_cmp.execute([id])?;
            d_pnd.execute([id])?;
        }
        total
    };
    tx.commit()?;
    Ok(eliminados)
}

pub(crate) fn consulta_previa(e: &Evento) -> Option<&'static str> {
    if e.tipo != "herramienta" {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(&e.contenido).ok()?;
    match v["nombre"].as_str()? {
        "buscar_memoria" => Some("buscar_memoria"),
        "leer_evento" => Some("leer_evento"),
        _ => None,
    }
}

pub trait Codificador: Send + Sync {
    fn identidad(&self) -> &str;
    fn codificar(&self, textos: &[&str], consulta: bool) -> Result<Vec<Vec<f32>>>;
}

/// Decorador OOP que cachea embeddings de consultas (`consulta == true`) en memoria acotada.
/// En tareas multi-paso evita re-ejecutar E5 ONNX en CPU sobre el mismo `objetivo` en pasos 2..N.
pub struct CodificadorConCache {
    interno: Arc<dyn Codificador>,
    capacidad: usize,
    cache: std::sync::Mutex<std::collections::VecDeque<(String, Vec<f32>)>>,
}

impl CodificadorConCache {
    pub fn nuevo(interno: Arc<dyn Codificador>, capacidad: usize) -> Self {
        Self {
            interno,
            capacidad: capacidad.max(1),
            cache: std::sync::Mutex::new(std::collections::VecDeque::new()),
        }
    }
}

impl Codificador for CodificadorConCache {
    fn identidad(&self) -> &str {
        self.interno.identidad()
    }

    fn codificar(&self, textos: &[&str], consulta: bool) -> Result<Vec<Vec<f32>>> {
        if !consulta || textos.len() != 1 {
            return self.interno.codificar(textos, consulta);
        }
        let clave = textos[0];
        if let Ok(g) = self.cache.lock()
            && let Some((_, vec)) = g.iter().find(|(k, _)| k == clave)
        {
            return Ok(vec![vec.clone()]);
        }
        let salida = self.interno.codificar(textos, true)?;
        if let Some(vec) = salida.first()
            && let Ok(mut g) = self.cache.lock()
        {
            if g.len() >= self.capacidad {
                g.pop_front();
            }
            g.push_back((clave.to_owned(), vec.clone()));
        }
        Ok(salida)
    }
}

/// El codificador de `ruta`, cargado una sola vez por proceso: abrirlo son ~0,9 s (118 MB con su
/// SHA-256) y el servidor lo pedía de nuevo en cada mensaje. Si el archivo cambia, se vuelve a cargar.
#[cfg(feature = "memoria-onnx")]
fn codificador_compartido(ruta: &Path) -> Result<Arc<dyn Codificador>> {
    use std::{path::PathBuf, sync::Mutex, time::SystemTime};
    type Cargado = (PathBuf, SystemTime, Arc<dyn Codificador>);
    static CARGADO: Mutex<Option<Cargado>> = Mutex::new(None);
    let ruta = ruta
        .canonicalize()
        .with_context(|| format!("no existe el modelo de memoria {}", ruta.display()))?;
    let fecha = std::fs::metadata(ruta.join("model.onnx"))
        .with_context(|| format!("falta model.onnx en {}", ruta.display()))?
        .modified()?;
    // Con el candado tomado durante la carga, dos turnos simultáneos no la hacen dos veces.
    let mut g = CARGADO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((r, f, c)) = g.as_ref()
        && *r == ruta
        && *f == fecha
    {
        return Ok(Arc::clone(c));
    }
    let c: Arc<dyn Codificador> = Arc::new(CodificadorConCache::nuevo(
        Arc::new(e5::E5::abrir(&ruta)?),
        32,
    ));
    *g = Some((ruta, fecha, Arc::clone(&c)));
    Ok(c)
}

#[derive(Clone)]
pub struct Buscador {
    codificador: Option<Arc<dyn Codificador>>,
    umbral: f32,
}

impl Default for Buscador {
    fn default() -> Self {
        Self {
            codificador: None,
            umbral: UMBRAL_INICIAL,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Hallazgo {
    pub id: i64,
    pub tipo: String,
    pub texto: String,
    pub fuente: &'static str,
    pub similitud: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<usize>,
}

impl Hallazgo {
    pub(crate) fn referencia(&self) -> String {
        match self.offset {
            Some(offset) if offset > 0 => format!("#{} [offset={offset}]", self.id),
            _ => format!("#{}", self.id),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Busqueda {
    pub hallazgos: Vec<Hallazgo>,
    pub modo: &'static str,
    pub respaldo: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indice: Option<EstadisticasIndice>,
}

#[derive(Debug, Default, Serialize)]
pub struct EstadisticasIndice {
    pub compactos: usize,
    pub exactos: usize,
    pub pendientes: usize,
}

struct EventoIndexable {
    id: i64,
    contenido: String,
    sesion: String,
    objetivo: Option<String>,
}
impl Buscador {
    pub fn nuevo(codificador: Arc<dyn Codificador>, umbral: f32) -> Result<Self> {
        ensure!(
            umbral.is_finite() && (0.0..=1.0).contains(&umbral),
            "umbral semántico inválido"
        );
        Ok(Self {
            codificador: Some(codificador),
            umbral,
        })
    }

    pub fn abrir(ruta: Option<&Path>, umbral: f32) -> Result<Self> {
        let Some(ruta) = ruta else {
            return Ok(Self::default());
        };
        #[cfg(feature = "memoria-onnx")]
        return Self::nuevo(codificador_compartido(ruta)?, umbral);
        #[cfg(not(feature = "memoria-onnx"))]
        {
            let _ = umbral;
            anyhow::bail!("recompila con memoria-onnx para abrir {}", ruta.display());
        }
    }

    pub fn activo(&self) -> bool {
        self.codificador.is_some()
    }

    pub fn indexar(&self, db: &Almacen, sesion: &str, eventos: usize) -> Result<usize> {
        let c = self
            .codificador
            .as_ref()
            .context("falta el codificador de memoria")?;
        ensure!(
            (1..=32).contains(&eventos),
            "tamaño de lote de 1 a 32 eventos"
        );
        let (cte, args) = db.consulta_linaje(sesion)?;
        let elegir = |cantidad: usize, anteriores_a: Option<i64>| -> Result<Vec<EventoIndexable>> {
            let orden = if anteriores_a.is_some() {
                "ASC"
            } else {
                "DESC"
            };
            let mut args = args.clone();
            args.extend([
                Value::Text(c.identidad().into()),
                Value::Integer(anteriores_a.map_or(i64::MAX, |id| id.saturating_sub(1))),
                Value::Integer(cantidad as i64),
            ]);
            let validada = clausula_validada();
            let mut stmt = db.db.prepare(&format!(
                "{cte} SELECT e.id,e.contenido,e.sesion,CASE WHEN e.tipo='usuario' THEN e.tarea END
                 FROM visible v JOIN eventos e ON e.sesion=v.sesion AND e.id<=v.hasta
                 WHERE {EVENTOS_INDEXABLES} AND {validada} AND length(e.contenido)>0 AND NOT EXISTS
                   (SELECT 1 FROM memoria_vectores m WHERE m.evento=e.id AND m.modelo=?)
                   AND e.id<=?
                 ORDER BY e.id {orden} LIMIT ?"
            ))?;
            Ok(stmt
                .query_map(params_from_iter(args), |r| {
                    Ok(EventoIndexable {
                        id: r.get(0)?,
                        contenido: r.get(1)?,
                        sesion: r.get(2)?,
                        objetivo: r.get(3)?,
                    })
                })?
                .collect::<rusqlite::Result<_>>()?)
        };
        let recientes = if eventos == 1 {
            1
        } else {
            eventos - eventos.div_ceil(4)
        };
        let mut pendientes = elegir(recientes, None)?;
        if eventos > recientes && pendientes.len() == recientes {
            let anterior = pendientes.last().map(|evento| evento.id);
            pendientes.extend(elegir(eventos - recientes, anterior)?);
        }
        if pendientes.is_empty() {
            return Ok(0);
        }
        let pasajes = pendientes
            .iter()
            .flat_map(|evento| {
                segmentos(&evento.contenido)
                    .into_iter()
                    .map(move |(a, b)| (evento, a, b, &evento.contenido[a..b]))
            })
            .collect::<Vec<_>>();
        let mut vectores = Vec::with_capacity(pasajes.len());
        for lote in pasajes.chunks(8) {
            let textos = lote.iter().map(|p| p.3).collect::<Vec<_>>();
            let vecs = c.codificar(&textos, false)?;
            ensure!(vecs.len() == textos.len(), "cuenta de embeddings inválida");
            vectores.extend(vecs.into_iter().map(unitario).collect::<Result<Vec<_>>>()?);
        }
        if !pasajes.is_empty() {
            let dim = vectores[0].len();
            ensure!(
                vectores.iter().all(|v| v.len() == dim),
                "dimensiones de embeddings inconsistentes"
            );
        }
        let tx = db.db.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO memoria_vectores(evento,modelo,comienzo,fin,vector)
                                       VALUES (?1,?2,?3,?4,?5)",
            )?;
            let mut stmt_compacto = tx.prepare(compacta::INSERTAR)?;
            for ((evento, a, b, _), vector) in pasajes.into_iter().zip(vectores) {
                let bytes = vector
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>();
                if stmt.execute(params![evento.id, c.identidad(), a, b, bytes])? == 1 {
                    compacta::Compacto::nuevo(&vector)?.guardar(
                        &mut stmt_compacto,
                        evento.id,
                        c.identidad(),
                        a,
                        &evento.sesion,
                        evento.objetivo.as_deref(),
                    )?;
                }
            }
        }
        tx.commit()?;
        Ok(pendientes.len())
    }

    /// Reutiliza los vectores existentes sin invocar el codificador.
    pub fn compactar_pendientes(&self, db: &Almacen, sesion: &str, limite: usize) -> Result<usize> {
        let modelo = self
            .codificador
            .as_ref()
            .context("falta el codificador de memoria")?
            .identidad();
        ensure!(
            (1..=256).contains(&limite),
            "tamaño de lote de 1 a 256 pasajes"
        );
        let (cte, mut args) = db.consulta_linaje(sesion)?;
        args.extend([Value::Text(modelo.into()), Value::Integer(limite as i64)]);
        let tx = Transaction::new_unchecked(&db.db, TransactionBehavior::Immediate)?;
        let cantidad = {
            let mut leer = tx.prepare(&format!(
                "{cte} SELECT p.evento,p.comienzo,e.sesion,CASE WHEN e.tipo='usuario' THEN e.tarea END,
                     CASE WHEN {EVENTOS_INDEXABLES} THEN m.vector END
                 FROM visible v JOIN memoria_pendiente p ON p.sesion=v.sesion AND p.evento<=v.hasta
                 JOIN eventos e ON e.id=p.evento
                 JOIN memoria_vectores m ON (m.evento,m.modelo,m.comienzo)=(p.evento,p.modelo,p.comienzo)
                 WHERE p.modelo=? LIMIT ?"
            ))?;
            let mut guardar = tx.prepare(compacta::INSERTAR)?;
            let mut descartar = tx.prepare(
                "DELETE FROM memoria_pendiente WHERE modelo=?1 AND evento=?2 AND comienzo=?3",
            )?;
            let mut filas = leer.query(params_from_iter(args))?;
            let mut lote = Vec::new();
            while let Some(r) = filas.next()? {
                let (id, a): (i64, usize) = (r.get(0)?, r.get(1)?);
                let compacto = r
                    .get_ref(4)?
                    .as_blob_or_null()?
                    .map(|bytes| {
                        compacta::floats(bytes).and_then(|v| compacta::Compacto::nuevo(&v))
                    })
                    .transpose()?;
                lote.push((
                    id,
                    a,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    compacto,
                ));
            }
            drop(filas);
            let cantidad = lote.len();
            for (id, a, sesion, objetivo, compacto) in lote {
                if let Some(compacto) = compacto {
                    compacto.guardar(&mut guardar, id, modelo, a, &sesion, objetivo.as_deref())?;
                } else {
                    descartar.execute(params![modelo, id, a])?;
                }
            }
            cantidad
        };
        tx.commit()?;
        Ok(cantidad)
    }

    pub fn buscar(
        &self,
        db: &Almacen,
        sesion: &str,
        consulta: &str,
        omitir_objetivo: Option<&str>,
        max: usize,
    ) -> Result<Busqueda> {
        self.buscar_con_opciones(db, sesion, consulta, omitir_objetivo, false, max)
    }

    /// Igual que [`Self::buscar`], pero excluye en SQL los pasos de la tarea actual antes de
    /// truncar al límite `top_k`, manteniendo estable el archivo en `messages[0]` (caché KV).
    pub(crate) fn buscar_archivo_estable(
        &self,
        db: &Almacen,
        sesion: &str,
        consulta: &str,
        tarea_actual: &str,
        max: usize,
    ) -> Result<Busqueda> {
        self.buscar_con_opciones(db, sesion, consulta, Some(tarea_actual), true, max)
    }

    fn buscar_con_opciones(
        &self,
        db: &Almacen,
        sesion: &str,
        consulta: &str,
        omitir_objetivo: Option<&str>,
        excluir_pasos_tarea: bool,
        max: usize,
    ) -> Result<Busqueda> {
        ensure!(
            (1..=CANDIDATOS).contains(&max),
            "límite de búsqueda de 1 a 32"
        );
        let (cte, args) = db.consulta_linaje(sesion)?;
        let lexico = lexical(
            db,
            &cte,
            &args,
            consulta,
            omitir_objetivo,
            excluir_pasos_tarea,
        )?;
        let Some(c) = &self.codificador else {
            return Ok(solamente_lexico(lexico, max, None));
        };
        match semantica(
            db,
            &cte,
            &args,
            c.as_ref(),
            consulta,
            omitir_objetivo,
            excluir_pasos_tarea,
            false,
            self.umbral,
        ) {
            Ok((s, indice)) => Ok(Busqueda {
                hallazgos: fusionar(lexico, s, max),
                modo: "hibrido",
                respaldo: None,
                indice: Some(indice),
            }),
            Err(_) => Ok(solamente_lexico(
                lexico,
                max,
                Some("indice_semantico_no_disponible"),
            )),
        }
    }

    /// Etapa 1 del pipeline agéntico (`rag_reranker`): recupera hasta `max_recall` (máx. 50)
    /// candidatos combinando FTS5 sobre pasajes `conocimiento` + historial visible y E5 si existe.
    pub fn buscar_conocimiento(
        &self,
        db: &Almacen,
        sesion: &str,
        consulta: &str,
        filtro: FiltroFuente,
        max_recall: usize,
    ) -> Result<Vec<CandidatoPasaje>> {
        let tope = max_recall.clamp(1, MAX_CANDIDATOS_RERANKER);
        let (cte, args) = db.consulta_linaje(sesion)?;

        let mut por_cita: HashMap<String, CandidatoPasaje> = HashMap::new();
        fn incorporar(
            por_cita: &mut HashMap<String, CandidatoPasaje>,
            filtro: FiltroFuente,
            cand: CandidatoPasaje,
        ) {
            if !filtro.admite(cand.tipo_fuente) {
                return;
            }
            por_cita
                .entry(cand.id_cita.clone())
                .and_modify(|prev| {
                    if cand.puntaje_recall > prev.puntaje_recall {
                        *prev = cand.clone();
                    }
                })
                .or_insert(cand);
        }

        let filtro_fts_sql = filtro_sql_conocimiento(filtro, false);
        // 1. Recall léxico FTS5 (hasta `tope` candidatos, incluyendo eventos `conocimiento`).
        if let Some(q) = consulta_fts(consulta) {
            let validada = clausula_validada();
            let mut q_args = args.clone();
            q_args.extend([Value::Text(q), Value::Integer(tope as i64)]);
            let mut stmt = db.db.prepare(&format!(
                "{cte}, matches AS MATERIALIZED (
                    SELECT e.id, bm25(eventos_fts) AS score
                    FROM eventos_fts CROSS JOIN eventos e ON e.id=eventos_fts.rowid
                    WHERE eventos_fts MATCH ? AND {EVENTOS_CONOCIMIENTO} AND {validada}
                      AND {filtro_fts_sql}
                      AND EXISTS (SELECT 1 FROM visible v WHERE e.sesion=v.sesion AND e.id<=v.hasta)
                    ORDER BY score, e.id DESC LIMIT ?
                 )
                 SELECT e.id, e.tipo, e.contenido, m.score
                 FROM matches m JOIN eventos e ON e.id=m.id
                 ORDER BY m.score, e.id DESC"
            ))?;
            let filas = stmt
                .query_map(params_from_iter(q_args), |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, f64>(3)?,
                    ))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            for (idx, (id, tipo, contenido, _bm25)) in filas.into_iter().enumerate() {
                let score = (1.0 / (1.0 + idx as f32 * 0.08)).clamp(0.05, 1.0);
                incorporar(
                    &mut por_cita,
                    filtro,
                    pasaje_desde_evento(id, &tipo, &contenido, score, None),
                );
            }
        }

        // 2. Recall semántico E5 si el codificador está activo (fusión RRF suave).
        if let Some(c) = &self.codificador
            && let Ok((sem, _)) = semantica(
                db,
                &cte,
                &args,
                c.as_ref(),
                consulta,
                None,
                false,
                true,
                self.umbral,
            )
        {
            for h in sem {
                let score = h.similitud.unwrap_or(0.6).clamp(0.0, 1.0);
                let contenido_original = db
                    .evento_visible(sesion, h.id)
                    .ok()
                    .flatten()
                    .map(|e| e.contenido)
                    .unwrap_or(h.texto);
                incorporar(
                    &mut por_cita,
                    filtro,
                    pasaje_desde_evento(h.id, &h.tipo, &contenido_original, score, h.offset),
                );
            }
        }

        // 3. Respaldo sobre pasajes `conocimiento` estructurados visibles si aún hay cupo
        //    (permite al Stage-2 reranker evaluar documentos aunque la consulta use sinónimos).
        if por_cita.len() < tope {
            let faltan = (tope - por_cita.len()) as i64;
            let filtro_conocimiento_sql = filtro_sql_conocimiento(filtro, true);
            let mut k_args = args.clone();
            k_args.push(Value::Integer(faltan));
            let mut stmt = db.db.prepare(&format!(
                "{cte} SELECT e.id, e.tipo, e.contenido
                 FROM visible v JOIN eventos e ON e.sesion=v.sesion AND e.id<=v.hasta
                 WHERE e.tipo='conocimiento' AND {filtro_conocimiento_sql}
                 ORDER BY e.id DESC LIMIT ?"
            ))?;
            let extras = stmt
                .query_map(params_from_iter(k_args), |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            for (idx, (id, tipo, contenido)) in extras.into_iter().enumerate() {
                let score = (0.30 / (1.0 + idx as f32 * 0.1)).clamp(0.01, 0.30);
                incorporar(
                    &mut por_cita,
                    filtro,
                    pasaje_desde_evento(id, &tipo, &contenido, score, None),
                );
            }
        }

        let mut salida: Vec<CandidatoPasaje> = por_cita.into_values().collect();
        salida.sort_by(|a, b| {
            b.puntaje_recall
                .total_cmp(&a.puntaje_recall)
                .then_with(|| a.id_cita.cmp(&b.id_cita))
        });
        salida.truncate(tope);
        Ok(salida)
    }

    /// Pipeline completo en dos etapas: Stage-1 Recall (hasta 50) → Stage-2 [`Reranker`] (top_k).
    pub fn buscar_y_reranquear(
        &self,
        db: &Almacen,
        sesion: &str,
        consulta: &str,
        filtro: FiltroFuente,
        top_k: usize,
        reranker: &dyn Reranker,
    ) -> Result<Vec<ResultadoRerank>> {
        let candidatos =
            self.buscar_conocimiento(db, sesion, consulta, filtro, MAX_CANDIDATOS_RERANKER)?;
        reranker::reranquear(reranker, consulta, candidatos, top_k)
    }
}

/// Persiste un pasaje de conocimiento estructurado (PDF, nota local, MCP web/YouTube) en `Almacen`
/// para que sea indexado automáticamente por FTS5 y recuperable en Etapa 1.
pub fn registrar_pasaje_conocimiento(
    db: &Almacen,
    sesion: &str,
    tarea: &str,
    pasaje: &CandidatoPasaje,
) -> Result<i64> {
    let carga = serde_json::json!({
        "id_cita": pasaje.id_cita,
        "doc_id": pasaje.doc_id,
        "pagina": pasaje.pagina,
        "tipo_fuente": pasaje.tipo_fuente,
        "texto": pasaje.texto,
    });
    db.registrar_evento_tarea(sesion, tarea, "conocimiento", &carga.to_string())
}

fn pasaje_desde_evento(
    id: i64,
    tipo: &str,
    contenido: &str,
    score: f32,
    offset: Option<usize>,
) -> CandidatoPasaje {
    if tipo == "conocimiento"
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(contenido)
        && let (Some(doc), Some(pag), Some(texto)) = (
            v["doc_id"].as_str(),
            v["pagina"].as_str(),
            v["texto"].as_str(),
        )
    {
        let tf = v["tipo_fuente"]
            .as_str()
            .and_then(TipoFuente::desde_str)
            .unwrap_or(TipoFuente::Nota);
        return CandidatoPasaje::nuevo(doc, pag, tf, texto, score).con_evento(id);
    }
    if tipo == "herramienta"
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(contenido)
    {
        let nombre = v["nombre"].as_str().unwrap_or("");
        let texto = v["salida"].as_str().unwrap_or(contenido);
        if nombre.starts_with("mcp__") {
            let low = nombre.to_ascii_lowercase();
            let tf = if low.contains("youtube") {
                TipoFuente::McpYoutube
            } else {
                TipoFuente::McpWeb
            };
            return CandidatoPasaje::nuevo(nombre, format!("ev{id}"), tf, texto, score)
                .con_evento(id);
        }
        if let Some(ruta) = v["argumentos"]["ruta"].as_str() {
            let low = ruta.to_ascii_lowercase();
            let tf = if low.ends_with(".pdf") {
                TipoFuente::Pdf
            } else {
                TipoFuente::Nota
            };
            let pag = v["argumentos"]["desde"]
                .as_u64()
                .map_or_else(|| format!("ev{id}"), |n| format!("l{n}"));
            return CandidatoPasaje::nuevo(ruta, pag, tf, texto, score).con_evento(id);
        }
    }
    let pag = format!("c{}", offset.unwrap_or(0));
    CandidatoPasaje::nuevo(
        format!("ev_{id}"),
        pag,
        TipoFuente::Memoria,
        contenido,
        score,
    )
    .con_evento(id)
}

/// Filtro SQL previo al `LIMIT` para evitar que un tipo de fuente (p. ej. notas) desplace
/// a otro solicitado explícitamente (`FiltroFuente::Pdf`, `McpWeb`, `McpYoutube`) antes del corte.
fn filtro_sql_conocimiento(filtro: FiltroFuente, solo_conocimiento: bool) -> &'static str {
    match filtro {
        FiltroFuente::Todos => "1=1",
        FiltroFuente::Pdf => {
            if solo_conocimiento {
                "json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'')) = 'pdf'"
            } else {
                "((e.tipo='conocimiento' AND json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'')) = 'pdf') \
                  OR (e.tipo='herramienta' AND json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.argumentos.ruta'),'')) LIKE '%.pdf'))"
            }
        }
        FiltroFuente::Nota => {
            if solo_conocimiento {
                "json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'nota')) IN ('nota','notas','note','markdown','')"
            } else {
                "((e.tipo='conocimiento' AND json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'nota')) IN ('nota','notas','note','markdown','')) \
                  OR (e.tipo='herramienta' AND json_valid(e.contenido) AND json_extract(e.contenido,'$.argumentos.ruta') IS NOT NULL AND lower(coalesce(json_extract(e.contenido,'$.argumentos.ruta'),'')) NOT LIKE '%.pdf' AND coalesce(json_extract(e.contenido,'$.nombre'),'') NOT LIKE 'mcp__%'))"
            }
        }
        FiltroFuente::McpWeb => {
            if solo_conocimiento {
                "json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'')) IN ('mcp_web','web')"
            } else {
                "((e.tipo='conocimiento' AND json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'')) IN ('mcp_web','web')) \
                  OR (e.tipo='herramienta' AND json_valid(e.contenido) AND coalesce(json_extract(e.contenido,'$.nombre'),'') LIKE 'mcp__%' AND lower(coalesce(json_extract(e.contenido,'$.nombre'),'')) NOT LIKE '%youtube%'))"
            }
        }
        FiltroFuente::McpYoutube => {
            if solo_conocimiento {
                "json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'')) IN ('mcp_youtube','youtube')"
            } else {
                "((e.tipo='conocimiento' AND json_valid(e.contenido) AND lower(coalesce(json_extract(e.contenido,'$.tipo_fuente'),'')) IN ('mcp_youtube','youtube')) \
                  OR (e.tipo='herramienta' AND json_valid(e.contenido) AND coalesce(json_extract(e.contenido,'$.nombre'),'') LIKE 'mcp__%' AND lower(coalesce(json_extract(e.contenido,'$.nombre'),'')) LIKE '%youtube%'))"
            }
        }
    }
}

fn lexical(
    db: &Almacen,
    cte: &str,
    args: &[Value],
    consulta: &str,
    omitir: Option<&str>,
    excluir_pasos_tarea: bool,
) -> Result<Vec<Hallazgo>> {
    let Some(q) = consulta_fts(consulta) else {
        return Ok(Vec::new());
    };
    let mut args = args.to_vec();
    args.extend([
        Value::Text(q),
        Value::Text(omitir.unwrap_or_default().into()),
        Value::Integer(CANDIDATOS as i64),
    ]);
    let validada = clausula_validada();
    let filtro_tarea = if excluir_pasos_tarea {
        "NOT(e.tarea=? AND e.tipo IN ('usuario','herramienta','fallo_herramienta','cierre_sin_comprobar'))"
    } else {
        "NOT(e.tipo='usuario' AND e.tarea=?)"
    };
    let mut stmt = db.db.prepare(&format!(
        "{cte}, matches AS MATERIALIZED (SELECT e.id,snippet(eventos_fts,0,'','',' … ',42) AS pasaje,
                    bm25(eventos_fts) AS score
         FROM eventos_fts CROSS JOIN eventos e ON e.id=eventos_fts.rowid
         WHERE eventos_fts MATCH ? AND {EVENTOS} AND {validada} AND {filtro_tarea}
           AND EXISTS (SELECT 1 FROM visible v WHERE e.sesion=v.sesion AND e.id<=v.hasta)
         ORDER BY score,e.id DESC LIMIT ?)
         SELECT e.id,e.tipo,m.pasaje,e.contenido FROM matches m JOIN eventos e ON e.id=m.id
         ORDER BY m.score,e.id DESC"
    ))?;
    Ok(stmt
        .query_map(params_from_iter(args), |r| {
            let texto: String = r.get(2)?;
            let original = r.get_ref(3)?.as_str()?;
            let offset = original.find(&texto).or_else(|| {
                let sin_inicio = texto.strip_prefix(" … ").unwrap_or(&texto);
                original.find(sin_inicio.strip_suffix(" … ").unwrap_or(sin_inicio))
            });
            Ok(Hallazgo {
                id: r.get(0)?,
                tipo: r.get(1)?,
                texto,
                fuente: "lexico",
                similitud: None,
                offset,
            })
        })?
        .collect::<rusqlite::Result<_>>()?)
}

#[derive(Clone, Copy)]
struct Pasaje {
    id: i64,
    a: usize,
    b: usize,
    coseno: f32,
}

impl Ord for Pasaje {
    fn cmp(&self, otro: &Self) -> Ordering {
        self.coseno
            .total_cmp(&otro.coseno)
            .then_with(|| self.id.cmp(&otro.id))
            .then_with(|| otro.a.cmp(&self.a))
            .then_with(|| otro.b.cmp(&self.b))
    }
}

impl PartialOrd for Pasaje {
    fn partial_cmp(&self, otro: &Self) -> Option<Ordering> {
        Some(self.cmp(otro))
    }
}

impl PartialEq for Pasaje {
    fn eq(&self, otro: &Self) -> bool {
        self.cmp(otro).is_eq()
    }
}

impl Eq for Pasaje {}

#[derive(Default)]
struct Mejores {
    por_id: HashMap<i64, Pasaje>,
    ordenados: BTreeSet<Pasaje>,
}

impl Mejores {
    fn piso(&self, umbral: f32) -> f32 {
        if self.ordenados.len() >= CANDIDATOS {
            return self.ordenados.first().unwrap().coseno;
        }
        umbral
    }

    fn admitir(&mut self, pasaje: Pasaje, umbral: f32) {
        if !pasaje.coseno.is_finite() || pasaje.coseno < umbral {
            return;
        }
        if let Some(anterior) = self.por_id.get(&pasaje.id) {
            if anterior >= &pasaje {
                return;
            }
            self.ordenados.remove(anterior);
        } else if self.ordenados.len() == CANDIDATOS {
            if self.ordenados.first().unwrap() >= &pasaje {
                return;
            }
            let anterior = self.ordenados.pop_first().unwrap();
            self.por_id.remove(&anterior.id);
        }
        self.ordenados.insert(pasaje);
        self.por_id.insert(pasaje.id, pasaje);
    }
}

fn similitud_exacta(blob: &[u8], consulta: &[f32]) -> Result<f32> {
    ensure!(
        blob.len() == consulta.len() * 4,
        "dimensión del índice no coincide"
    );
    let coseno: f32 = blob
        .as_chunks::<4>()
        .0
        .iter()
        .zip(consulta)
        .map(|(x, y)| f32::from_le_bytes(*x) * y)
        .sum();
    // El desempate histórico trata +0.0 y -0.0 como el mismo puntaje.
    Ok(if coseno == 0.0 { 0.0 } else { coseno })
}

#[allow(clippy::too_many_arguments)]
fn semantica(
    db: &Almacen,
    cte: &str,
    args: &[Value],
    c: &dyn Codificador,
    consulta: &str,
    omitir: Option<&str>,
    excluir_pasos_tarea: bool,
    incluir_conocimiento: bool,
    umbral: f32,
) -> Result<(Vec<Hallazgo>, EstadisticasIndice)> {
    let mut encoded = c.codificar(&[cortar(consulta, 4096)], true)?;
    ensure!(
        encoded.len() == 1,
        "se esperaba un embedding para la consulta"
    );
    let q = unitario(encoded.pop().unwrap())?;
    let consulta = compacta::Consulta::nueva(&q)?;
    let mut args = args.to_vec();
    args.extend([
        Value::Text(c.identidad().into()),
        Value::Text(omitir.unwrap_or_default().into()),
    ]);
    // Ambas lecturas ven la misma instantánea aunque otro proceso esté migrando vectores.
    let tx = db.db.unchecked_transaction()?;
    let (hallazgos, indice) = {
        let mut mejores = Mejores::default();
        let mut indice = EstadisticasIndice::default();
        let validada = clausula_validada();
        let filtro_eventos = if incluir_conocimiento {
            EVENTOS_INDEXABLES
        } else {
            EVENTOS
        };
        let filtro_tarea = if excluir_pasos_tarea {
            "NOT(e.tarea=? AND e.tipo IN ('usuario','herramienta','fallo_herramienta','cierre_sin_comprobar'))"
        } else {
            "(m.objetivo IS NULL OR m.objetivo<>?)"
        };
        let filtro_pend_tarea = if excluir_pasos_tarea {
            "NOT(e.tarea=? AND e.tipo IN ('usuario','herramienta','fallo_herramienta','cierre_sin_comprobar'))"
        } else {
            "NOT(e.tipo='usuario' AND e.tarea=?)"
        };
        let mut leer = tx.prepare(&format!(
            "{cte} SELECT m.evento,m.comienzo,m.escala,m.norma,m.error,m.vector
             FROM visible v JOIN memoria_compacta m ON m.sesion=v.sesion AND m.evento<=v.hasta
             JOIN eventos e ON e.id=m.evento
             WHERE m.modelo=? AND {filtro_tarea} AND {filtro_eventos} AND {validada}"
        ))?;
        let mut exacto = tx.prepare(
            "SELECT fin,vector FROM memoria_vectores WHERE evento=?1 AND modelo=?2 AND comienzo=?3",
        )?;
        let mut filas = leer.query(params_from_iter(&args))?;
        while let Some(r) = filas.next()? {
            indice.compactos += 1;
            let techo =
                consulta.techo(r.get(2)?, r.get(3)?, r.get(4)?, r.get_ref(5)?.as_blob()?)?;
            if techo < f64::from(mejores.piso(umbral)) {
                continue;
            }
            let (id, a): (i64, usize) = (r.get(0)?, r.get(1)?);
            let mut original = exacto.query(params![id, c.identidad(), a])?;
            let original = original.next()?.context("vector original ausente")?;
            let (b, coseno) = (
                original.get(0)?,
                similitud_exacta(original.get_ref(1)?.as_blob()?, &q)?,
            );
            indice.exactos += 1;
            mejores.admitir(Pasaje { id, a, b, coseno }, umbral);
        }
        if tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM memoria_pendiente WHERE modelo=?1)",
            [c.identidad()],
            |r| r.get(0),
        )? {
            let mut leer_pendientes = tx.prepare(&format!(
                "{cte} SELECT p.evento,p.comienzo,m.fin,m.vector
                 FROM visible v JOIN memoria_pendiente p ON p.sesion=v.sesion AND p.evento<=v.hasta
                 JOIN eventos e ON e.id=p.evento
                 JOIN memoria_vectores m ON (m.evento,m.modelo,m.comienzo)=(p.evento,p.modelo,p.comienzo)
                 WHERE p.modelo=? AND {filtro_eventos} AND {validada} AND {filtro_pend_tarea}"
            ))?;
            let mut filas = leer_pendientes.query(params_from_iter(&args))?;
            while let Some(r) = filas.next()? {
                let coseno = similitud_exacta(r.get_ref(3)?.as_blob()?, &q)?;
                indice.exactos += 1;
                indice.pendientes += 1;
                mejores.admitir(
                    Pasaje {
                        id: r.get(0)?,
                        a: r.get(1)?,
                        b: r.get(2)?,
                        coseno,
                    },
                    umbral,
                );
            }
        }
        let mut recuperar = tx.prepare("SELECT tipo,contenido FROM eventos WHERE id=?1")?;
        let hallazgos = mejores
            .ordenados
            .into_iter()
            .rev()
            .map(|p| {
                let (tipo, contenido): (String, String) =
                    recuperar.query_row([p.id], |r| Ok((r.get(0)?, r.get(1)?)))?;
                let texto = contenido
                    .get(p.a..p.b)
                    .context("pasaje inválido")?
                    .to_owned();
                Ok(Hallazgo {
                    id: p.id,
                    tipo,
                    texto,
                    fuente: "semantico",
                    similitud: Some(p.coseno),
                    offset: Some(p.a),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        (hallazgos, indice)
    };
    tx.commit()?;
    Ok((hallazgos, indice))
}

fn solamente_lexico(
    mut hallazgos: Vec<Hallazgo>,
    max: usize,
    respaldo: Option<&'static str>,
) -> Busqueda {
    hallazgos.truncate(max);
    Busqueda {
        hallazgos,
        modo: "lexico",
        respaldo,
        indice: None,
    }
}

fn fusionar(lexico: Vec<Hallazgo>, semantico: Vec<Hallazgo>, max: usize) -> Vec<Hallazgo> {
    let mut scores = HashMap::new();
    for resultados in [lexico, semantico] {
        for (i, mut h) in resultados.into_iter().enumerate() {
            let score = 1.0 / (60.0 + i as f64 + 1.0);
            scores
                .entry(h.id)
                .and_modify(|(s, previo): &mut (f64, Hallazgo)| {
                    *s += score;
                    h.fuente = "ambos";
                    std::mem::swap(previo, &mut h);
                })
                .or_insert((score, h));
        }
    }
    let mut r = scores.into_values().collect::<Vec<_>>();
    r.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| {
                b.1.similitud
                    .unwrap_or(-1.0)
                    .total_cmp(&a.1.similitud.unwrap_or(-1.0))
            })
            .then(b.1.id.cmp(&a.1.id))
    });
    r.into_iter().take(max).map(|(_, h)| h).collect()
}

fn unitario(mut v: Vec<f32>) -> Result<Vec<f32>> {
    ensure!(
        (8..=4096).contains(&v.len()),
        "dimensión de embedding inválida"
    );
    let norma = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    ensure!(
        norma.is_finite() && norma > 0.0,
        "embedding sin norma válida"
    );
    for x in &mut v {
        *x = (f64::from(*x) / norma) as f32;
    }
    Ok(v)
}

fn segmentos(s: &str) -> Vec<(usize, usize)> {
    let mut inicio = 0;
    let mut r = Vec::new();
    while inicio < s.len() {
        let resto = &s[inicio..];
        let prefijo = cortar(resto, 1024);
        if prefijo.len() == resto.len() {
            r.push((inicio, s.len()));
            break;
        }
        let corte = prefijo
            .rfind(char::is_whitespace)
            .filter(|i| *i >= 768)
            .unwrap_or(prefijo.len());
        r.push((inicio, inicio + corte));
        let sig = cortar(resto, corte - 220).len();
        inicio += sig;
    }
    r
}

#[cfg(feature = "memoria-onnx")]
mod e5;

#[cfg(test)]
mod pruebas_cache {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Contador(AtomicUsize);
    impl Codificador for Contador {
        fn identidad(&self) -> &str {
            "contador-v1"
        }
        fn codificar(&self, textos: &[&str], _consulta: bool) -> Result<Vec<Vec<f32>>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(textos.iter().map(|_| vec![0.5; 8]).collect())
        }
    }

    #[test]
    fn codificador_con_cache_evita_recomputar_consulta_repetida() {
        let base = Arc::new(Contador(AtomicUsize::new(0)));
        let cache = CodificadorConCache::nuevo(base.clone(), 4);
        let a = cache.codificar(&["arregla el parser"], true).unwrap();
        let b = cache.codificar(&["arregla el parser"], true).unwrap();
        assert_eq!(a, b);
        assert_eq!(base.0.load(Ordering::SeqCst), 1);
        // Documentos (`consulta=false`) nunca se cachean aquí.
        let _ = cache.codificar(&["arregla el parser"], false).unwrap();
        assert_eq!(base.0.load(Ordering::SeqCst), 2);
    }
}
