//! Experiencia entre tareas: aprender sin entrenar.
//!
//! Al terminar cada tarea, el harness destila de su trayectoria lo que le sirve al mismo modelo la
//! próxima vez, sin pedirle nada al modelo: errores del compilador y la edición que los resolvió,
//! rechazos de las compuertas de cierre (contrato, requisitos, evidencia, compilación), pasos agotados
//! y el flujo de la tarea completada más corta. En las tareas siguientes, las experiencias que más
//! ayudaron van en el contexto (congeladas desde el primer paso, para no romper la caché) y, cuando
//! reaparece un error ya resuelto, la solución anterior va como nota en la salida de la herramienta.
//!
//! Cada experiencia lleva su crédito: cuántas tareas la vieron y en cuántas el problema no volvió (o se
//! resolvió). Las que se ven sin ayudar bajan de prioridad. Ideas: ExpeL (arXiv 2308.10144), Reflexion
//! (2303.11366), Agent Workflow Memory (2409.07429) y la revisión hacia atrás de ReHarness (2610.12668).
//!
//! Además (undécima ronda, idea del ciclo de aprendizaje de Hermes Agent): al cerrar cada tarea el propio
//! modelo reescribe su *habilidad* para esa clase de tarea (procedimiento en orden + trampas con su por
//! qué), a partir de un resumen que arma el harness y de la habilidad anterior. Una sola por modelo y
//! lenguaje, consolidada en cada revisión (la misma lección dos veces es una regla), con crédito por tarea.
//!
//! El almacén es un SQLite aparte (`HARNESS_VIVO_EXPERIENCIA`), compartido entre estados y proyectos,
//! y separado por modelo: lo que aprende un modelo no se le muestra a otro.

use crate::{
    oop::{
        control_memoria::{AsignadorMemoria, Comparacion},
        credito::Cuenta,
    },
    persistencia::Almacen,
    tipos::cortar,
};
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Dueño de las experiencias de alcance usuario: valen para cualquier modelo (docs/mvp.md).
pub const USUARIO: &str = "*";

/// Lo que depende del dominio y del usuario (rechazos de compuertas, errores del compilador y su arreglo)
/// pasa de un modelo a otro; lo que depende del modelo (su habilidad, su flujo, cómo agota pasos) no.
pub fn alcance_de(tipo: &str) -> &'static str {
    match tipo {
        "compuerta" | "error_resuelto" => "usuario",
        _ => "modelo",
    }
}

/// Experiencias que van en el contexto de una tarea nueva.
pub(crate) const EN_CONTEXTO: usize = 6;
/// Bytes máximos de la sección de experiencia en el contexto.
pub(crate) const BYTES_CONTEXTO: usize = 1_800;
/// Marca de la nota reactiva dentro de una salida de herramienta.
pub(crate) const MARCA_EXPERIENCIA: &str = "\n[harness] Experiencia anterior con ";

pub struct Experiencias {
    db: Connection,
    /// `HARNESS_VIVO_EXPERIENCIA_SOLO_LEER`: la tarea usa la experiencia pero no la cambia (ni usos ni crédito
    /// ni lecciones nuevas). Sirve para medir transferencia a una tarea retenida sin aprender de ella.
    solo_lectura: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Experiencia {
    pub id: i64,
    pub clave: String,
    pub tipo: String,
    pub texto: String,
    pub vista: i64,
    pub ayudo: i64,
    /// Conteos descontados (γ = 0,95, n_eff ≤ 20) para el factor de Bayes de `memoria_bf` (2026-12-06).
    pub n_eff: f64,
    pub k_eff: f64,
}

/// Lo que dejó una tarea terminada.
#[derive(Debug, Default, PartialEq)]
pub struct Destilado {
    /// clave → (tipo, lenguaje, texto)
    pub nuevas: BTreeMap<String, (String, String, String)>,
    /// Claves de problemas que aparecieron en la tarea (resueltos o no).
    pub aparecidos: BTreeSet<String>,
    /// Claves de problemas que aparecieron y se resolvieron dentro de la tarea.
    pub resueltos: BTreeSet<String>,
    pub completa: bool,
    pub pasos: u32,
    /// Para el resumen que revisa el modelo: flujo comprimido, errores vistos y conteos.
    pub flujo: String,
    pub errores: BTreeMap<String, String>,
    pub repetidos: usize,
    pub seds: usize,
    pub comprobaciones: usize,
    pub max_pasos: u32,
    pub ultima_comprobacion: String,
    /// Clave del proyecto (`clave_proyecto`): errores resueltos y flujo solo valen dentro de él.
    pub proyecto: String,
    /// Clases de contrato que la SPEC de la tarea dispara (crédito solo si la lección aplicaba).
    pub disparadores: BTreeSet<String>,
    /// Cierres rechazados por las compuertas (un flujo solo reemplaza a otro si la tarea terminó limpia).
    pub rechazos: usize,
}

/// Identifica un proyecto de forma estable entre repeticiones: la primera línea de su SPEC.md (o el nombre de la
/// carpeta si no tiene), resumida en 8 bytes de sha256.
pub fn clave_proyecto(proyecto: &Path) -> String {
    use sha2::{Digest, Sha256};
    // M6: usar `especificacion_publica` (soporta `SPEC.md`, `spec.md`, `especificacion.md`, etc.).
    let spec = crate::contexto::especificacion_publica(proyecto)
        .map(|(_, s)| s)
        .or_else(|| std::fs::read_to_string(proyecto.join("SPEC.md")).ok())
        .unwrap_or_default();
    let base = spec
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            proyecto
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
    hex::encode(&Sha256::digest(base.as_bytes())[..8])
}

/// La clave guardada de una experiencia propia de un proyecto (`rust:E0308@<proyecto>`).
fn con_proyecto(clave: &str, proyecto: &str) -> String {
    if proyecto.is_empty() {
        clave.to_owned()
    } else {
        format!("{clave}@{proyecto}")
    }
}

/// Clases de contrato que una SPEC dispara (aproximación por texto; `literal` siempre).
pub fn disparadores_contrato(spec: &str) -> BTreeSet<String> {
    let s = spec.to_lowercase();
    let mut d = BTreeSet::from(["literal".to_owned()]);
    for (clase, hay) in [
        ("servidor_bind", s.contains("--bind")),
        ("formato_compuesto", s.contains("@<") || s.contains(">@")),
        ("claves_json", s.contains("json")),
        (
            "valor_defecto",
            s.contains("default") || s.contains("por defecto") || s.contains("omisión"),
        ),
        ("opciones", s.contains('|') && s.contains("--")),
    ] {
        if hay {
            d.insert(clase.to_owned());
        }
    }
    d
}

impl Experiencias {
    /// Abre el almacén indicado por `HARNESS_VIVO_EXPERIENCIA`; `None` si no está configurado o la mejora
    /// `experiencia` está apagada.
    pub fn abrir() -> Result<Option<Self>> {
        // El almacén sirve a mejoras independientes: las lecciones (`experiencia`), la habilidad que escribe el
        // modelo (`habilidad`) y el crédito de fuentes verificadas (`rag_reranker`).
        if !crate::mejoras::activa("experiencia")
            && !crate::mejoras::activa("habilidad")
            && !crate::mejoras::activa("rag_reranker")
        {
            return Ok(None);
        }
        match std::env::var_os("HARNESS_VIVO_EXPERIENCIA") {
            Some(ruta) if !ruta.is_empty() => Self::abrir_en(Path::new(&ruta)).map(Some),
            _ => Ok(None),
        }
    }

    pub fn abrir_en(ruta: &Path) -> Result<Self> {
        if let Some(dir) = ruta.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let db = Connection::open(ruta)?;
        db.busy_timeout(std::time::Duration::from_secs(10))?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS experiencias(
                id INTEGER PRIMARY KEY, modelo TEXT NOT NULL, clave TEXT NOT NULL, tipo TEXT NOT NULL,
                lenguaje TEXT NOT NULL, texto TEXT NOT NULL, veces INTEGER NOT NULL DEFAULT 1,
                vista INTEGER NOT NULL DEFAULT 0, ayudo INTEGER NOT NULL DEFAULT 0,
                recurrio INTEGER NOT NULL DEFAULT 0, creada INTEGER NOT NULL, actualizada INTEGER NOT NULL,
                UNIQUE(modelo, clave));
             CREATE TABLE IF NOT EXISTS usos(tarea TEXT NOT NULL, experiencia INTEGER NOT NULL,
                PRIMARY KEY(tarea, experiencia));
             CREATE TABLE IF NOT EXISTS destiladas(tarea TEXT PRIMARY KEY, modelo TEXT NOT NULL,
                fecha INTEGER NOT NULL, completa INTEGER NOT NULL, pasos INTEGER NOT NULL, claves TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS habilidades(id INTEGER PRIMARY KEY, modelo TEXT NOT NULL,
                clave TEXT NOT NULL, tarea TEXT NOT NULL, fecha INTEGER NOT NULL, texto TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS asignadas(tarea TEXT NOT NULL, experiencia INTEGER NOT NULL,
                mostrada INTEGER NOT NULL, bien INTEGER, PRIMARY KEY(tarea, experiencia));
             CREATE TABLE IF NOT EXISTS comparaciones(experiencia INTEGER PRIMARY KEY,
                con_n REAL NOT NULL, con_k REAL NOT NULL, sin_n REAL NOT NULL, sin_k REAL NOT NULL);",
        )?;
        // Alcance (usuario / modelo) y herencia entre modelos; los almacenes anteriores se migran
        // atómicamente (M6) para no dejar columnas a medias ante concurrencia o cortes.
        let tx =
            rusqlite::Transaction::new_unchecked(&db, rusqlite::TransactionBehavior::Immediate)?;
        let columnas: Vec<String> = tx
            .prepare("PRAGMA table_info(experiencias)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .collect::<rusqlite::Result<_>>()?;
        if !columnas.iter().any(|c| c == "alcance") {
            tx.execute_batch(
                "ALTER TABLE experiencias ADD COLUMN alcance TEXT NOT NULL DEFAULT 'modelo';
                 ALTER TABLE experiencias ADD COLUMN heredada_de TEXT;
                 UPDATE OR IGNORE experiencias SET modelo='*', alcance='usuario'
                   WHERE tipo IN ('compuerta','error_resuelto');",
            )?;
        }
        if !columnas.iter().any(|c| c == "n_eff") {
            // Conteos descontados (memoria_bf): se inicializan como si los `vista` usos fueran recientes, con la
            // proporción de aciertos observada (el orden real no se guardó).
            tx.execute_batch(
                "ALTER TABLE experiencias ADD COLUMN n_eff REAL NOT NULL DEFAULT 0;
                 ALTER TABLE experiencias ADD COLUMN k_eff REAL NOT NULL DEFAULT 0;
                 UPDATE experiencias SET n_eff = 20.0 * (1.0 - power(0.95, vista)),
                   k_eff = CASE WHEN vista > 0 THEN 20.0 * (1.0 - power(0.95, vista)) * ayudo / vista ELSE 0 END;",
            )?;
        }
        tx.commit()?;
        let solo_lectura = std::env::var("HARNESS_VIVO_EXPERIENCIA_SOLO_LEER")
            .is_ok_and(|v| !v.is_empty() && v != "0");
        Ok(Self { db, solo_lectura })
    }

    /// Experiencias de estrategia para una tarea nueva de este modelo y lenguaje, de la más útil a la
    /// menos (los errores resueltos van como nota cuando reaparecen). Las que se mostraron 3 veces o más
    /// sin ayudar nunca quedan fuera.
    pub fn para_tarea(&self, modelo: &str, lenguaje: &str) -> Result<Vec<Experiencia>> {
        self.para_tarea_en(modelo, lenguaje, None)
    }

    /// Lista completa de candidatas elegibles (hasta 32, ordenadas por crédito) antes del recorte
    /// de presupuesto. La usa `memoria.recuperar` para puntuar elegidas y no elegidas.
    pub fn candidatas_para_tarea_en(
        &self,
        modelo: &str,
        lenguaje: &str,
        proyecto: Option<&str>,
    ) -> Result<Vec<Experiencia>> {
        self.heredar(modelo)?;
        let filtro = proyecto.map_or(String::new(), |p| {
            let p: String = p.chars().filter(char::is_ascii_hexdigit).collect();
            format!("AND (tipo <> 'flujo' OR clave LIKE '%@{p}')")
        });
        let mut q = self.db.prepare(&format!(
            "SELECT id,clave,tipo,texto,vista,ayudo,n_eff,k_eff FROM experiencias
             WHERE modelo IN (?1,'*') AND lenguaje IN (?2,'general') AND NOT (vista>=3 AND ayudo=0) {filtro}
               AND NOT (tipo='flujo' AND texto LIKE '%con este orden: .')
               AND tipo NOT IN ('error_resuelto','habilidad','fuente_conocimiento')
             ORDER BY (ayudo+1.0)/(vista+2.0) DESC, veces DESC, actualizada DESC, id DESC LIMIT 32"
        ))?;
        Ok(q.query_map(params![modelo, lenguaje], leer)?
            .collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Como `para_tarea`, pero el flujo solo se muestra si es del mismo proyecto (con `Some`).
    pub fn para_tarea_en(
        &self,
        modelo: &str,
        lenguaje: &str,
        proyecto: Option<&str>,
    ) -> Result<Vec<Experiencia>> {
        let filas = self.candidatas_para_tarea_en(modelo, lenguaje, proyecto)?;
        let mut salida = Vec::new();
        let mut bytes = 0;
        for e in filas {
            if salida.len() >= EN_CONTEXTO || bytes + e.texto.len() > BYTES_CONTEXTO {
                continue;
            }
            bytes += e.texto.len();
            salida.push(e);
        }
        Ok(salida)
    }

    pub fn por_ids(&self, ids: &[i64]) -> Result<Vec<Experiencia>> {
        let mut salida = Vec::new();
        for id in ids {
            if let Some(e) = self
                .db
                .query_row(
                    "SELECT id,clave,tipo,texto,vista,ayudo,n_eff,k_eff FROM experiencias WHERE id=?1",
                    [id],
                    leer,
                )
                .optional()?
            {
                salida.push(e);
            }
        }
        Ok(salida)
    }

    pub fn por_clave(&self, modelo: &str, clave: &str) -> Result<Option<Experiencia>> {
        Ok(self
            .db
            .query_row(
                "SELECT id,clave,tipo,texto,vista,ayudo,n_eff,k_eff FROM experiencias WHERE modelo IN (?1,'*')
                 AND clave=?2 ORDER BY modelo=?1 DESC LIMIT 1",
                params![modelo, clave],
                leer,
            )
            .optional()?)
    }

    /// Un modelo que todavía no tiene capa propia hereda "en prueba" la del modelo usado más recientemente:
    /// habilidad, flujo y pasos, con el crédito en cero (si no le sirve, sale sola). Devuelve cuántas heredó.
    pub fn heredar(&self, modelo: &str) -> Result<usize> {
        if self.solo_lectura || modelo == USUARIO {
            return Ok(0);
        }
        let propias: i64 = self.db.query_row(
            "SELECT count(*) FROM experiencias WHERE modelo=?1",
            [modelo],
            |r| r.get(0),
        )?;
        if propias > 0 {
            return Ok(0);
        }
        let Some(origen) = self
            .db
            .query_row(
                "SELECT modelo FROM experiencias WHERE modelo NOT IN (?1,'*') AND alcance='modelo'
                 ORDER BY actualizada DESC LIMIT 1",
                [modelo],
                |r| r.get::<_, String>(0),
            )
            .optional()?
        else {
            return Ok(0);
        };
        let ahora = crate::tipos::ahora();
        Ok(self.db.execute(
            "INSERT OR IGNORE INTO experiencias(modelo,clave,tipo,lenguaje,texto,creada,actualizada,
                alcance,heredada_de)
             SELECT ?1,clave,tipo,lenguaje,texto,?3,?3,'modelo',?2 FROM experiencias
             WHERE modelo=?2 AND alcance='modelo'",
            params![modelo, origen, ahora],
        )?)
    }

    /// La habilidad que el modelo escribió para esta clase de tarea, si existe.
    pub fn habilidad(&self, modelo: &str, lenguaje: &str) -> Result<Option<Experiencia>> {
        self.por_clave(modelo, &format!("habilidad:{lenguaje}"))
    }

    /// Guarda la versión nueva de la habilidad (conserva el crédito del linaje) y su historial.
    pub fn guardar_habilidad(
        &self,
        modelo: &str,
        lenguaje: &str,
        tarea: &str,
        texto: &str,
    ) -> Result<bool> {
        if self.solo_lectura {
            return Ok(false);
        }
        let ahora = crate::tipos::ahora();
        let clave = format!("habilidad:{lenguaje}");
        self.db.execute(
            "INSERT INTO experiencias(modelo,clave,tipo,lenguaje,texto,creada,actualizada)
             VALUES(?1,?2,'habilidad',?3,?4,?5,?5)
             ON CONFLICT(modelo,clave) DO UPDATE SET texto=excluded.texto, veces=veces+1,
                actualizada=excluded.actualizada",
            params![modelo, clave, lenguaje, texto, ahora],
        )?;
        self.db.execute(
            "INSERT INTO habilidades(modelo,clave,tarea,fecha,texto) VALUES(?1,?2,?3,?4,?5)",
            params![modelo, clave, tarea, ahora, texto],
        )?;
        Ok(true)
    }

    /// Anota que la tarea vio estas experiencias (una vez por tarea).
    pub fn registrar_uso(&self, tarea: &str, ids: &[i64]) -> Result<()> {
        if self.solo_lectura {
            return Ok(());
        }
        for id in ids {
            if self.db.execute(
                "INSERT OR IGNORE INTO usos(tarea,experiencia) VALUES(?1,?2)",
                params![tarea, id],
            )? == 1
            {
                self.db
                    .execute("UPDATE experiencias SET vista=vista+1 WHERE id=?1", [id])?;
            }
        }
        Ok(())
    }

    /// Separa las lecciones elegidas en las que ve esta tarea y las que quedan de control. Con `memoria_con_control`
    /// apagada se ven todas y no se anota nada. Una tarea conserva su asignación aunque se vuelva a preguntar.
    pub fn asignar(&self, tarea: &str, elegidas: Vec<Experiencia>) -> Result<Vec<Experiencia>> {
        if !crate::mejoras::activa("memoria_con_control") {
            return Ok(elegidas);
        }
        self.asignar_con(tarea, elegidas, crate::oop::control_memoria::asignador())
    }

    fn asignar_con(
        &self,
        tarea: &str,
        elegidas: Vec<Experiencia>,
        asignador: &dyn AsignadorMemoria,
    ) -> Result<Vec<Experiencia>> {
        let mut vistas = Vec::new();
        for e in elegidas {
            let previa: Option<bool> = self
                .db
                .query_row(
                    "SELECT mostrada FROM asignadas WHERE tarea=?1 AND experiencia=?2",
                    params![tarea, e.id],
                    |r| r.get(0),
                )
                .optional()?;
            let mostrar = match previa {
                Some(m) => m,
                None => {
                    let m = asignador.mostrar(tarea, e.id, &self.comparacion(e.id)?);
                    if !self.solo_lectura {
                        self.db.execute(
                            "INSERT OR IGNORE INTO asignadas(tarea,experiencia,mostrada) VALUES(?1,?2,?3)",
                            params![tarea, e.id, m],
                        )?;
                    }
                    m
                }
            };
            if mostrar {
                vistas.push(e);
            }
        }
        Ok(vistas)
    }

    /// Cómo salieron las tareas sorteadas con esta lección y sin ella.
    pub fn comparacion(&self, id: i64) -> Result<Comparacion> {
        Ok(self
            .db
            .query_row(
                "SELECT con_n,con_k,sin_n,sin_k FROM comparaciones WHERE experiencia=?1",
                [id],
                |r| {
                    Ok(Comparacion {
                        con: Cuenta {
                            n: r.get(0)?,
                            k: r.get(1)?,
                        },
                        sin: Cuenta {
                            n: r.get(2)?,
                            k: r.get(3)?,
                        },
                    })
                },
            )
            .optional()?
            .unwrap_or_default())
    }

    /// Por lección sorteada: (clave, modelo, tareas con ella, bien, tareas sin ella, bien), con conteos sin olvido.
    pub fn efecto(&self) -> Result<Vec<Value>> {
        let mut q = self.db.prepare(
            "SELECT e.clave,e.modelo,e.texto,sum(a.mostrada),sum(a.mostrada AND a.bien),
                    sum(NOT a.mostrada),sum((NOT a.mostrada) AND a.bien)
             FROM asignadas a JOIN experiencias e ON e.id=a.experiencia WHERE a.bien IS NOT NULL
             GROUP BY e.id ORDER BY count(*) DESC, e.id",
        )?;
        let filas = q.query_map([], |r| {
            Ok(serde_json::json!({
                "clave": r.get::<_, String>(0)?,
                "modelo": r.get::<_, String>(1)?,
                "texto": r.get::<_, String>(2)?,
                "con": {"tareas": r.get::<_, i64>(3)?, "bien": r.get::<_, i64>(4)?},
                "sin": {"tareas": r.get::<_, i64>(5)?, "bien": r.get::<_, i64>(6)?},
            }))
        })?;
        Ok(filas.collect::<rusqlite::Result<_>>()?)
    }

    /// Guarda lo destilado de una tarea y da crédito a las experiencias que vio. Idempotente por tarea.
    pub fn guardar(&self, tarea: &str, modelo: &str, d: &Destilado) -> Result<bool> {
        if self.solo_lectura {
            return Ok(false);
        }
        let ahora = crate::tipos::ahora();
        let claves = serde_json::to_string(&d.aparecidos)?;
        // M6: envolver idempotencia + crédito + inserciones en una sola transacción SQLite IMMEDIATE.
        let tx = rusqlite::Transaction::new_unchecked(
            &self.db,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        if tx.execute(
            "INSERT OR IGNORE INTO destiladas(tarea,modelo,fecha,completa,pasos,claves) VALUES(?1,?2,?3,?4,?5,?6)",
            params![tarea, modelo, ahora, d.completa, d.pasos, claves],
        )? == 0
        {
            return Ok(false);
        }
        // Crédito: una experiencia ayudó si su problema no apareció en la tarea o se resolvió en ella;
        // flujo, habilidad y compuertas de cierre/contrato/pasos solo reciben crédito si la tarea completó limpia.
        let vistas: Vec<(i64, String)> = tx
            .prepare(
                "SELECT e.id,e.clave FROM usos u JOIN experiencias e ON e.id=u.experiencia WHERE u.tarea=?1",
            )?
            .query_map([tarea], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (id, clave) in vistas {
            let clave = clave.split('@').next().unwrap_or(&clave).to_owned();
            // Una lección de contrato que esta SPEC no dispara no aplicaba: ni ayudó ni recurrió,
            // y deshacemos su incremento de `vista` para que no se autoexpulse por tareas ajenas.
            if let Some(clase) = clave.strip_prefix("contrato:")
                && !d.disparadores.is_empty()
                && !d.disparadores.contains(clase)
            {
                tx.execute(
                    "UPDATE experiencias SET vista=MAX(0, vista-1) WHERE id=?1",
                    [id],
                )?;
                tx.execute(
                    "DELETE FROM usos WHERE tarea=?1 AND experiencia=?2",
                    params![tarea, id],
                )?;
                continue;
            }
            let ayudo = salio_bien(&clave, d);
            acreditar(&tx, id, ayudo, false)?;
        }
        comparar(&tx, tarea, d)?;
        // Con `habilidad` sola se registra la tarea (para revisar la habilidad una vez), pero no se guardan lecciones.
        let lecciones = crate::mejoras::activa("experiencia");
        let (_, evaluadas) = crate::nucleo::puntuar_escribir(modelo, d);
        let permitidas: BTreeSet<&str> = evaluadas
            .iter()
            .filter(|(_, p)| p.elegido)
            .map(|(c, _)| c.clave.as_str())
            .collect();
        for (clave, (tipo, lenguaje, texto)) in d
            .nuevas
            .iter()
            .filter(|(clave, _)| lecciones && permitidas.contains(clave.as_str()))
        {
            let alcance = alcance_de(tipo);
            let modelo = if alcance == "usuario" {
                USUARIO
            } else {
                modelo
            };
            // Errores resueltos y flujo son de su proyecto: en otro proyecto confunden (abexp-r2).
            let clave = &if matches!(tipo.as_str(), "error_resuelto" | "flujo") {
                con_proyecto(clave, &d.proyecto)
            } else {
                clave.clone()
            };
            // El flujo solo se reemplaza por uno más corto de una tarea que terminó limpia (sin rechazos).
            if let Some(pasos) = clave
                .strip_prefix("flujo:")
                .and(self.por_clave(modelo, clave)?)
                .and_then(|e| pasos_de_flujo(&e.texto))
                && (pasos <= d.pasos || d.rechazos > 0)
            {
                tx.execute(
                    "UPDATE experiencias SET veces=veces+1, actualizada=?3 WHERE modelo=?1 AND clave=?2",
                    params![modelo, clave, ahora],
                )?;
                continue;
            }
            tx.execute(
                "INSERT INTO experiencias(modelo,clave,tipo,lenguaje,texto,creada,actualizada,alcance)
                 VALUES(?1,?2,?3,?4,?5,?6,?6,?7)
                 ON CONFLICT(modelo,clave) DO UPDATE SET texto=excluded.texto, veces=veces+1,
                    actualizada=excluded.actualizada",
                params![modelo, clave, tipo, lenguaje, texto, ahora, alcance],
            )?;
        }
        tx.commit()?;
        Ok(true)
    }

    /// Registra crédito anonimizado (`vista` / `ayudo`) por fuente recuperada y verificada en
    /// `CompuertaEvidencia`, sin guardar rutas personales ni texto sensible. Idempotente por tarea.
    pub fn acreditar_fuentes(
        &self,
        tarea: &str,
        atribuciones: &[crate::cierre::AtribucionFuente],
    ) -> Result<usize> {
        if self.solo_lectura || atribuciones.is_empty() {
            return Ok(0);
        }
        let ahora = crate::tipos::ahora();
        let mut acreditadas = 0usize;
        for a in atribuciones {
            if !a.vista {
                continue;
            }
            let clave = format!("fuente:{}", a.clave_anonima);
            let texto = format!("fuente {} ({})", a.clave_anonima, a.tipo_fuente.as_str());
            self.db.execute(
                "INSERT INTO experiencias(modelo,clave,tipo,lenguaje,texto,creada,actualizada,alcance)
                 VALUES(?1,?2,'fuente_conocimiento','general',?3,?4,?4,'usuario')
                 ON CONFLICT(modelo,clave) DO UPDATE SET veces=veces+1, actualizada=excluded.actualizada",
                params![USUARIO, clave, texto, ahora],
            )?;
            let id: i64 = self.db.query_row(
                "SELECT id FROM experiencias WHERE modelo=?1 AND clave=?2",
                params![USUARIO, clave],
                |r| r.get(0),
            )?;
            if self.db.execute(
                "INSERT OR IGNORE INTO usos(tarea,experiencia) VALUES(?1,?2)",
                params![tarea, id],
            )? == 1
            {
                acreditar(&self.db, id, a.ayudo, true)?;
                acreditadas += 1;
            }
        }
        Ok(acreditadas)
    }

    /// Devuelve `(vista, ayudo)` acumulados para una fuente anonimizada (`clave_anonima`).
    pub fn credito_fuente(&self, clave_anonima: &str) -> Result<Option<(i64, i64)>> {
        let clave = format!("fuente:{clave_anonima}");
        Ok(self
            .db
            .query_row(
                "SELECT vista,ayudo FROM experiencias WHERE modelo=?1 AND clave=?2 AND tipo='fuente_conocimiento'",
                params![USUARIO, clave],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?)
    }
}

/// Si la tarea salió bien en lo que esta lección busca: su problema no apareció o se resolvió. Flujo, habilidad y
/// compuertas de cierre, contrato o pasos piden además que la tarea se completara limpia.
fn salio_bien(clave: &str, d: &Destilado) -> bool {
    // Cerrar en el paso de gracia no cuenta como completar: se agotaron los pasos.
    let agotada = es_agotada(d.completa, d.pasos, d.max_pasos);
    if clave.starts_with("flujo:") || clave.starts_with("habilidad:") {
        d.completa && !agotada && d.rechazos == 0
    } else if clave.starts_with("cierre:")
        || clave.starts_with("contrato:")
        || clave == "pasos:agotados"
    {
        // M6: en tareas fallidas (sin llegar a cierre), no dar crédito positivo falso a cierre/contrato/pasos.
        d.completa && !agotada && (!d.aparecidos.contains(clave) || d.resueltos.contains(clave))
    } else {
        !d.aparecidos.contains(clave) || d.resueltos.contains(clave)
    }
}

/// Cierra las lecciones sorteadas de la tarea: cada rama se juzga con la misma regla ([`salio_bien`]).
fn comparar(tx: &Connection, tarea: &str, d: &Destilado) -> Result<()> {
    let asignadas: Vec<(i64, bool, String)> = tx
        .prepare(
            "SELECT e.id,a.mostrada,e.clave FROM asignadas a JOIN experiencias e ON e.id=a.experiencia
             WHERE a.tarea=?1 AND a.bien IS NULL",
        )?
        .query_map([tarea], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (id, mostrada, clave) in asignadas {
        let clave = clave.split('@').next().unwrap_or(&clave);
        // Una lección de contrato que esta SPEC no dispara no dice nada, se haya mostrado o no.
        if let Some(clase) = clave.strip_prefix("contrato:")
            && !d.disparadores.is_empty()
            && !d.disparadores.contains(clase)
        {
            continue;
        }
        let bien = salio_bien(clave, d);
        tx.execute(
            "UPDATE asignadas SET bien=?3 WHERE tarea=?1 AND experiencia=?2",
            params![tarea, id, bien],
        )?;
        let g = crate::oop::credito::GAMMA;
        let (n, k) = if mostrada {
            ("con_n", "con_k")
        } else {
            ("sin_n", "sin_k")
        };
        tx.execute(
            "INSERT OR IGNORE INTO comparaciones VALUES(?1,0,0,0,0)",
            [id],
        )?;
        tx.execute(
            &format!("UPDATE comparaciones SET {n}=?2*{n}+1, {k}=?2*{k}+?3 WHERE experiencia=?1"),
            params![id, g, f64::from(u8::from(bien))],
        )?;
    }
    Ok(())
}

/// Un uso más de la experiencia `id`: suma a `ayudo` o `recurrio` (y a `vista` si `sumar_vista`) y actualiza los
/// conteos descontados del factor de Bayes: n ← γ·n + 1, k ← γ·k + y, con γ = `BF_GAMMA`.
fn acreditar(db: &Connection, id: i64, ayudo: bool, sumar_vista: bool) -> Result<()> {
    let campo = if ayudo { "ayudo" } else { "recurrio" };
    let vista = if sumar_vista { "vista=vista+1, " } else { "" };
    db.execute(
        &format!(
            "UPDATE experiencias SET {vista}{campo}={campo}+1, n_eff=?2*n_eff+1, k_eff=?2*k_eff+?3 WHERE id=?1"
        ),
        params![id, BF_GAMMA, if ayudo { 1.0 } else { 0.0 }],
    )?;
    Ok(())
}

fn leer(r: &rusqlite::Row<'_>) -> rusqlite::Result<Experiencia> {
    Ok(Experiencia {
        id: r.get(0)?,
        clave: r.get(1)?,
        tipo: r.get(2)?,
        texto: r.get(3)?,
        vista: r.get(4)?,
        ayudo: r.get(5)?,
        n_eff: r.get(6)?,
        k_eff: r.get(7)?,
    })
}

fn pasos_de_flujo(texto: &str) -> Option<u32> {
    texto
        .split("se completó en ")
        .nth(1)?
        .split(' ')
        .next()?
        .parse()
        .ok()
}

/// Determina si una tarea terminada agotó su presupuesto de pasos (`t.paso` ya refleja los pasos ejecutados).
pub(crate) fn es_agotada(completa: bool, pasos: u32, max_pasos: u32) -> bool {
    max_pasos > 0
        && pasos >= max_pasos
        && (!completa || (max_pasos > 1 && crate::mejoras::activa("paso_gracia")))
}

/// Nombre del modelo con el que se separa la experiencia (`HARNESS_VIVO_EXPERIENCIA_MODELO` lo fija).
pub fn modelo_de(motor: Option<&crate::tipos::MotorConfig>) -> String {
    if let Ok(m) = std::env::var("HARNESS_VIVO_EXPERIENCIA_MODELO")
        && !m.is_empty()
    {
        return m;
    }
    use crate::tipos::MotorConfig::*;
    match motor {
        Some(Local { modelo, .. } | Polystrata { modelo, .. }) => modelo.clone(),
        Some(Codex { modelo }) => format!("codex:{}", modelo.as_deref().unwrap_or("")),
        Some(Claude { modelo }) => format!("claude:{}", modelo.as_deref().unwrap_or("")),
        Some(Demo) | None => "demo".into(),
    }
}

/// Lenguaje del proyecto: decide qué experiencias le sirven.
pub fn lenguaje_de(proyecto: &Path, objetivo: &str) -> &'static str {
    let o = objetivo.to_lowercase();
    if proyecto.join("Cargo.toml").is_file() || o.contains("cargo") || o.contains("rust") {
        "rust"
    } else if proyecto.join("pyproject.toml").is_file()
        || o.contains("python")
        || o.contains("pytest")
    {
        "python"
    } else {
        "general"
    }
}

/// Compuerta MDL de memoria (2026-12-05, versión reducida de la mezcla de Solomonoff): un recuerdo solo entra
/// si su historial le gana a la hipótesis nula (no inyectar nada), pagando su largo en bits.
///   p̂ = (k + α0·p0) / (n + α0)        (Beta-Binomial, prior conservador α0 = 2)
///   Score = n·log2(p̂ / p0) − β·log2(1 + L_tok)        (β = 0,25; L_tok ≈ bytes / 4)
/// n = veces mostrada (`vista`), k = veces que ayudó (`ayudo`), p0 = tasa base sin recuerdo.
pub(crate) const MDL_ALFA0: f64 = 2.0;
pub(crate) const MDL_BETA: f64 = 0.25;
pub(crate) const MDL_MAX_INYECTADAS: usize = 2;
/// Exploración controlada: sin evidencia suficiente (n < 3) entra como mucho un recuerdo dentro de este largo.
/// 98 tokens (392 B) cubre las 5 clases destiladas y, verificado en `scripts/verificacion_formulas.py §E`,
/// en (3/3) ya supera 0 bits tanto en MDL v1 como en `memoria_bf` con p0 = 0,5 (cero zona muerta).
pub(crate) const MDL_EXPLORA_MAX_TOK: usize = 98;

/// `memoria_bf` (2026-12-06, verificada en scripts/verificacion_formulas.py §A): factor de Bayes Beta-Binomial
/// unilateral en bits, H1: p ~ U(p0, 1) frente a H0: p = p0, sobre conteos descontados (k, n reales):
///   BF = log2( [1/(1-p0)] ∫_{p0}^{1} p^k (1-p)^(n-k) dp / (p0^k (1-p0)^(n-k)) ),  Simpson de 16 puntos.
pub(crate) const BF_GAMMA: f64 = crate::oop::credito::GAMMA;

pub(crate) fn bf_bits(k: f64, n: f64, p0: f64) -> f64 {
    const PUNTOS: usize = 16;
    let k = k.max(0.0);
    let n = n.max(k);
    let h = (1.0 - p0) / PUNTOS as f64;
    let f = |p: f64| p.powf(k) * (1.0 - p).powf(n - k);
    let mut s = f(p0) + f(1.0);
    for i in 1..PUNTOS {
        s += if i % 2 == 1 { 4.0 } else { 2.0 } * f(p0 + i as f64 * h);
    }
    let integral = s * h / 3.0;
    (integral / (1.0 - p0) / (p0.powf(k) * (1.0 - p0).powf(n - k))).log2()
}

/// MDL con factor de Bayes: BF(k_eff, n_eff) − β·log2(1 + L_tok).
pub(crate) fn puntaje_bf(n_eff: f64, k_eff: f64, l_tok: usize, p0: f64) -> f64 {
    bf_bits(k_eff, n_eff, p0) - MDL_BETA * (1.0 + l_tok as f64).log2()
}

/// Contrato polimórfico de una compuerta de memoria: puntúa en bits si una experiencia merece entrar al contexto
/// (> 0 entra). Implementaciones: [`CompuertaMdl`] (v1, conteos crudos) y [`CompuertaBayes`] (`memoria_bf`).
pub trait CompuertaMemoria: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn puntaje(&self, e: &Experiencia) -> f64;
    /// Decide si una habilidad (texto largo, 150..2000 B) entra al contexto (verificado en
    /// `scripts/verificacion_formulas.py §E`): pasa si su puntaje es positivo, si aún no se probó (`vista == 0`)
    /// o si mantiene 100 % de éxitos sin ningún fallo mientras acumula evidencia suficiente para pagar su largo.
    /// Un solo fallo antes de cruzar 0 bits la expulsa de inmediato.
    fn pasa_habilidad(&self, h: &Experiencia) -> bool {
        self.puntaje(h) > 0.0 || h.vista == 0 || (h.vista > 0 && h.ayudo >= h.vista)
    }
}

/// MDL v1: n·log2(p̂/p0) − β·log2(1 + L_tok) con p̂ Beta-Binomial (α0 = 2) sobre `vista`/`ayudo`.
pub struct CompuertaMdl {
    pub p0: f64,
}

impl CompuertaMemoria for CompuertaMdl {
    fn nombre(&self) -> &'static str {
        "memoria_mdl"
    }
    fn puntaje(&self, e: &Experiencia) -> f64 {
        puntaje_mdl(e.vista, e.ayudo, tokens_aprox(&e.texto), self.p0)
    }
}

/// Factor de Bayes unilateral sobre conteos descontados (`n_eff`, `k_eff`) menos el costo de largo.
pub struct CompuertaBayes {
    pub p0: f64,
}

impl CompuertaMemoria for CompuertaBayes {
    fn nombre(&self) -> &'static str {
        "memoria_bf"
    }
    fn puntaje(&self, e: &Experiencia) -> f64 {
        puntaje_bf(e.n_eff, e.k_eff, tokens_aprox(&e.texto), self.p0)
    }
    fn pasa_habilidad(&self, h: &Experiencia) -> bool {
        if self.puntaje(h) > 0.0 || h.vista == 0 {
            return true;
        }
        h.vista > 0 && h.ayudo >= h.vista && (h.n_eff <= 0.0 || h.k_eff + 1e-9 >= h.n_eff)
    }
}

/// La compuerta que corresponde a los interruptores (`memoria_bf` elige la de Bayes) con la tasa base dada.
pub fn compuerta_memoria(p0: f64) -> Box<dyn CompuertaMemoria> {
    if crate::mejoras::activa("memoria_bf") {
        Box::new(CompuertaBayes { p0 })
    } else {
        Box::new(CompuertaMdl { p0 })
    }
}

pub(crate) fn tokens_aprox(texto: &str) -> usize {
    texto.len().div_ceil(4)
}

pub(crate) fn puntaje_mdl(vista: i64, ayudo: i64, l_tok: usize, p0: f64) -> f64 {
    let n = vista.max(0) as f64;
    let k = (ayudo.max(0) as f64).min(n);
    let p_hat = (k + MDL_ALFA0 * p0) / (n + MDL_ALFA0);
    n * (p_hat / p0).log2() - MDL_BETA * (1.0 + l_tok as f64).log2()
}

/// Tasa base p0 (`HARNESS_VIVO_MDL_P0`, por omisión 0,5; se acota a [0,05; 0,95]).
pub(crate) fn p0_mdl() -> f64 {
    std::env::var("HARNESS_VIVO_MDL_P0")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|p| p.is_finite())
        .map_or(0.5, |p| p.clamp(0.05, 0.95))
}

/// La habilidad (texto largo) se prueba sin evidencia y se mantiene mientras no falle ni una vez hasta
/// superar el umbral positivo; un fallo antes de cruzar 0 bits la saca de inmediato.
pub(crate) fn habilidad_pasa_mdl(h: &Experiencia, compuerta: &dyn CompuertaMemoria) -> bool {
    compuerta.pasa_habilidad(h)
}

/// Elige como mucho `MDL_MAX_INYECTADAS` recuerdos con Score > 0 (mayor primero) dentro del presupuesto de bytes;
/// si queda cupo, a lo más uno en exploración (`n < 3`, sin haber fallado 2 de 2, y `<= MDL_EXPLORA_MAX_TOK`).
pub(crate) fn seleccion_mdl(
    filas: Vec<Experiencia>,
    compuerta: &dyn CompuertaMemoria,
) -> Vec<Experiencia> {
    let mut probadas: Vec<(f64, Experiencia)> = Vec::new();
    let mut exploracion: Option<Experiencia> = None;
    for e in filas {
        let l = tokens_aprox(&e.texto);
        let s = compuerta.puntaje(&e);
        if s > 0.0 {
            probadas.push((s, e));
        } else if exploracion.is_none()
            && e.vista < 3
            && !(e.vista >= 2 && e.ayudo == 0)
            && l <= MDL_EXPLORA_MAX_TOK
        {
            exploracion = Some(e);
        }
    }
    probadas.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.id.cmp(&b.1.id)));
    let mut salida = Vec::new();
    let mut bytes = 0;
    for (_, e) in probadas {
        if salida.len() >= MDL_MAX_INYECTADAS {
            break;
        }
        if bytes + e.texto.len() <= BYTES_CONTEXTO {
            bytes += e.texto.len();
            salida.push(e);
        }
    }
    if salida.len() < MDL_MAX_INYECTADAS
        && let Some(e) = exploracion
        && bytes + e.texto.len() <= BYTES_CONTEXTO
    {
        salida.push(e);
    }
    salida
}

/// Texto de la sección del contexto.
pub fn renderizar(exps: &[Experiencia]) -> String {
    exps.iter()
        .map(|e| {
            // Con grupo de control, «ayudó en 87 de 104» sobra: solo dice que esas tareas salieron bien.
            if e.vista > 0 && !crate::mejoras::activa("memoria_con_control") {
                format!(
                    "- {} (vista en {} tareas, ayudó en {})",
                    e.texto, e.vista, e.ayudo
                )
            } else {
                format!("- {}", e.texto)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Códigos de error en una salida de compilador o intérprete, con su mensaje: `rust:E0499` →
/// "cannot borrow ...", `py:NameError` → "name 'x' is not defined".
pub fn codigos_error(salida: &str) -> BTreeMap<String, String> {
    errores_con_archivo(salida)
        .into_iter()
        .map(|(k, (msg, _))| (k, msg))
        .collect()
}

/// Como `codigos_error`, con el archivo donde apareció cada código (si la salida lo dice: formato corto
/// `src/a.rs:3:5: error[E..]`, línea `--> src/a.rs:3:5` o `File "a.py", line 3`).
pub fn errores_con_archivo(salida: &str) -> BTreeMap<String, (String, Option<String>)> {
    let mut out: BTreeMap<String, (String, Option<String>)> = BTreeMap::new();
    let mut pendiente: Option<String> = None;
    let mut archivo_py: Option<String> = None;
    for linea in salida.lines() {
        let l = linea.trim_start();
        if let Some(loc) = l.strip_prefix("--> ") {
            if let Some(codigo) = pendiente.take()
                && let Some((_, (_, archivo))) = out.iter_mut().find(|(k, _)| **k == codigo)
                && archivo.is_none()
            {
                *archivo = loc.split(':').next().map(str::to_owned);
            }
            continue;
        }
        if let Some(resto) = l.strip_prefix("File \"") {
            archivo_py = resto.split('"').next().map(str::to_owned);
            continue;
        }
        if let Some(i) = linea.find("error[E") {
            let resto = &linea[i + 7..];
            let digitos: String = resto.chars().take_while(char::is_ascii_digit).collect();
            if digitos.len() == 4 && resto[4..].starts_with(']') {
                let msg = resto[5..].trim_start_matches(':').trim();
                let codigo = format!("rust:E{digitos}");
                let archivo = linea[..i]
                    .trim_end_matches(": ")
                    .split(':')
                    .next()
                    .filter(|a| !a.is_empty())
                    .map(str::to_owned);
                if archivo.is_none() {
                    pendiente = Some(codigo.clone());
                }
                out.entry(codigo)
                    .or_insert_with(|| (cortar(msg, 140).to_owned(), archivo));
            }
            continue;
        }
        let l = linea.trim_start();
        if let Some((tipo, msg)) = l.split_once(": ")
            && (tipo.ends_with("Error") || tipo.ends_with("Exception"))
            && tipo.len() <= 40
            && tipo.chars().all(|c| c.is_ascii_alphanumeric() || c == '.')
            && tipo.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        {
            let tipo = tipo.rsplit('.').next().unwrap_or(tipo);
            out.entry(format!("py:{tipo}"))
                .or_insert_with(|| (cortar(msg.trim(), 140).to_owned(), archivo_py.clone()));
        }
    }
    out
}

/// La parte de una salida que viene del compilador: sin notas del harness, salvo la compilación
/// automática (que sí trae errores reales).
pub(crate) fn texto_de_comprobacion(texto: &str) -> String {
    let mut s = crate::trabajador::sin_notas(texto).to_owned();
    if let Some(i) = texto.find("Compilé el proyecto por ti") {
        let resto = &texto[i..];
        let fin = resto.find("Código alrededor").unwrap_or(resto.len());
        s.push('\n');
        s.push_str(&resto[..fin]);
    }
    s
}

/// Un cambio de código: archivos que toca, descripción y si es preciso (una edición o un `sed` de una
/// línea; reescribir el archivo o un script no enseñan cuál fue el arreglo).
#[derive(Debug, Clone, Default)]
struct Cambio {
    rutas: Vec<String>,
    texto: String,
    preciso: bool,
}

fn cambio(nombre: &str, a: &Value) -> Option<Cambio> {
    let texto = describir_cambio(nombre, a)?;
    let (rutas, preciso) = match nombre {
        "editar_archivo" => (vec![a["ruta"].as_str()?.to_owned()], true),
        "escribir_archivo" => (vec![a["ruta"].as_str()?.to_owned()], false),
        _ => {
            let c = a["comando"].as_str()?;
            let rutas = c
                .split(|ch: char| {
                    !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '/' | '-'))
                })
                .filter(|t| {
                    t.contains('.')
                        && t.len() > 3
                        && crate::contexto::cambia_codigo(
                            "escribir_archivo",
                            &serde_json::json!({"ruta": t}),
                        )
                })
                .map(str::to_owned)
                .collect();
            (
                rutas,
                c.trim_start().starts_with("sed ") && !c.trim().contains('\n'),
            )
        }
    };
    Some(Cambio {
        rutas,
        texto,
        preciso,
    })
}

/// Descripción corta de un cambio de código, para citarlo como solución.
fn describir_cambio(nombre: &str, a: &Value) -> Option<String> {
    match nombre {
        "editar_archivo" => {
            let ruta = a["ruta"].as_str()?;
            let viejo = a["texto_viejo"].as_str().unwrap_or("");
            let nuevo = a["texto_nuevo"].as_str().unwrap_or("");
            let una = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
            Some(format!(
                "en `{ruta}` cambiar `{}` por `{}`",
                cortar(&una(viejo), 100),
                cortar(&una(nuevo), 160)
            ))
        }
        "escribir_archivo" => Some(format!("reescribir `{}` completo", a["ruta"].as_str()?)),
        "bash" => {
            let c = a["comando"].as_str()?;
            Some(format!("`{}`", cortar(c.trim(), 160)))
        }
        _ => None,
    }
}

/// Clase general de una falla de contrato, para que la experiencia sirva en otro proyecto.
fn clase_contrato(linea: &str) -> (&'static str, &'static str) {
    let l = linea.to_lowercase();
    if l.contains("--bind") || l.contains("escuch") || l.contains("puerto") {
        (
            "servidor_bind",
            "el servidor debe escuchar exactamente en la dirección de `--bind` (no en un puerto fijo)",
        )
    } else if l.contains('@') || l.contains("compuest") {
        (
            "formato_compuesto",
            "los valores compuestos de un flag (`<tipo>@<n>`) se aceptan con el separador literal de la especificación",
        )
    } else if l.contains("clave") || l.contains("json") {
        (
            "claves_json",
            "la salida JSON lleva exactamente las claves del ejemplo de la especificación",
        )
    } else if l.contains("omisión") || l.contains("default") || l.contains("defecto") {
        (
            "valor_defecto",
            "cada flag con valor por omisión funciona sin pasarlo",
        )
    } else if l.contains("opci") {
        (
            "opciones",
            "cada opción `<a|b|c>` de la especificación se acepta tal cual",
        )
    } else {
        (
            "literal",
            "el programa acepta los comandos de ejemplo de la especificación tal cual",
        )
    }
}

/// Destila la trayectoria de una tarea terminada.
pub fn destilar(db: &Almacen, tarea: &str, lenguaje: &str) -> Result<Destilado> {
    let t = db.tarea(tarea)?;
    let mut d = Destilado {
        completa: t.estado == "completa",
        pasos: t.paso,
        ..Default::default()
    };
    let eventos: Vec<(i64, String, String)> = db
        .db
        .prepare("SELECT id,tipo,contenido FROM eventos WHERE tarea=?1 ORDER BY id")?
        .query_map([tarea], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;

    // Errores abiertos: código → (mensaje, cambios hechos desde que apareció).
    let mut abiertos: BTreeMap<String, (String, Option<String>, Vec<Cambio>)> = BTreeMap::new();
    let mut flujo: Vec<String> = Vec::new();
    let (mut repetidos, mut seds, mut comprobaciones) = (0usize, 0usize, 0usize);
    for (_, tipo, contenido) in &eventos {
        let v: Value = serde_json::from_str(contenido).unwrap_or_default();
        match tipo.as_str() {
            "herramienta" | "fallo_herramienta" => {
                let nombre = v["nombre"].as_str().unwrap_or_default();
                let a = &v["argumentos"];
                let comando = a["comando"].as_str().unwrap_or_default();
                let intervenciones = v["intervenciones"].as_array().cloned().unwrap_or_default();
                if intervenciones
                    .iter()
                    .any(|x| x == "repeticion" || x == "repeticion_escalada")
                    || v["motivo"] == "repeticion_consecutiva"
                {
                    repetidos += 1;
                }
                let auto = intervenciones.iter().any(|x| x == "compilacion_auto");
                let es_check = nombre == "bash" && crate::contexto::es_comprobacion_pub(comando);
                if comando.contains("sed -i") {
                    seds += 1;
                }
                if tipo == "herramienta"
                    && crate::contexto::cambia_codigo(nombre, a)
                    && let Some(c) = cambio(nombre, a)
                {
                    for (_, _, cambios) in abiertos.values_mut() {
                        cambios.push(c.clone());
                    }
                }
                if es_check || auto {
                    comprobaciones += 1;
                    let texto = v["salida"].as_str().or(v["error"].as_str()).unwrap_or("");
                    let ahora = errores_con_archivo(&texto_de_comprobacion(texto));
                    d.ultima_comprobacion = cortar(texto_de_comprobacion(texto).trim(), 500).into();
                    for (codigo, (msg, archivo)) in &ahora {
                        if d.errores.len() < 12 {
                            d.errores
                                .entry(codigo.clone())
                                .or_insert_with(|| msg.clone());
                        }
                        d.aparecidos.insert(codigo.clone());
                        abiertos
                            .entry(codigo.clone())
                            .or_insert_with(|| (msg.clone(), archivo.clone(), Vec::new()));
                    }
                    // Un error que estaba y ya no sale: lo resolvieron los cambios de entremedio.
                    let resueltos: Vec<String> = abiertos
                        .keys()
                        .filter(|k| !ahora.contains_key(*k))
                        .cloned()
                        .collect();
                    for codigo in resueltos {
                        let Some((msg, archivo, cambios)) = abiertos.remove(&codigo) else {
                            continue;
                        };
                        if cambios.is_empty() {
                            continue;
                        }
                        d.resueltos.insert(codigo.clone());
                        // Solo cambios precisos sobre el archivo del error: si no, no se sabe cuál lo arregló.
                        let en_archivo: Vec<&Cambio> = cambios
                            .iter()
                            .filter(|c| {
                                c.preciso
                                    && archivo.as_ref().is_some_and(|a| {
                                        c.rutas.iter().any(|r| {
                                            r.ends_with(a.as_str()) || a.ends_with(r.as_str())
                                        })
                                    })
                            })
                            .collect();
                        // Si el mensaje nombra identificadores (`migrated`), el arreglo debe tocar alguno.
                        let nombres: Vec<&str> = msg
                            .split('`')
                            .skip(1)
                            .step_by(2)
                            .filter(|n| n.len() >= 2 && n.chars().any(char::is_alphanumeric))
                            .collect();
                        let en_archivo: Vec<&Cambio> = if nombres.is_empty() {
                            en_archivo
                        } else {
                            en_archivo
                                .into_iter()
                                .filter(|c| nombres.iter().any(|n| c.texto.contains(n)))
                                .collect()
                        };
                        if en_archivo.is_empty() {
                            continue;
                        }
                        let visible = codigo.split(':').nth(1).unwrap_or(&codigo);
                        let ultimos: Vec<&str> = en_archivo
                            .iter()
                            .rev()
                            .take(2)
                            .rev()
                            .map(|c| c.texto.as_str())
                            .collect();
                        let texto = format!(
                            "`{visible}` ({msg}): se resolvió {}.",
                            ultimos.join(" y luego ")
                        );
                        d.nuevas.insert(
                            codigo.clone(),
                            (
                                "error_resuelto".into(),
                                lenguaje.into(),
                                cortar(&texto, 420).into(),
                            ),
                        );
                    }
                }
                let paso = if es_check {
                    comando
                        .split_whitespace()
                        .take(2)
                        .collect::<Vec<_>>()
                        .join(" ")
                } else {
                    nombre.to_owned()
                };
                if !paso.is_empty() {
                    flujo.push(paso);
                }
            }
            "cierre_sin_comprobar" => {
                d.rechazos += 1;
                let motivo = v["motivo"].as_str().unwrap_or_default();
                if v["contrato"] == true {
                    for linea in motivo.lines().filter(|l| l.trim_start().starts_with('-')) {
                        let (clase, consejo) = clase_contrato(linea);
                        let clave = format!("contrato:{clase}");
                        d.aparecidos.insert(clave.clone());
                        d.nuevas.entry(clave).or_insert_with(|| {
                            (
                                "compuerta".into(),
                                "general".into(),
                                format!(
                                    "Antes de cerrar, el harness corre el programa con lo literal de SPEC.md: {consejo}. \
                                     Una tarea anterior falló así: {}",
                                    cortar(linea.trim().trim_start_matches('-').trim(), 180)
                                ),
                            )
                        });
                    }
                } else if v["requisitos"] == true {
                    d.aparecidos.insert("cierre:requisitos".into());
                    d.nuevas.entry("cierre:requisitos".into()).or_insert_with(|| {
                        ("compuerta".into(), "general".into(),
                         "Antes de finalizar, repasa uno por uno los requisitos y la sección de verificación de \
                          SPEC.md y comprueba cada uno con un comando: un cierre sin eso fue rechazado.".into())
                    });
                } else if v["evidencia"] == true {
                    d.aparecidos.insert("cierre:evidencia".into());
                    d.nuevas.entry("cierre:evidencia".into()).or_insert_with(|| {
                        ("compuerta".into(), "general".into(),
                         "Después del último cambio de código vuelve a correr la compilación y las pruebas, y cita \
                          solo esa salida al finalizar: un cierre que citó comandos viejos fue rechazado.".into())
                    });
                } else {
                    d.aparecidos.insert("cierre:sin_comprobar".into());
                    d.nuevas.entry("cierre:sin_comprobar".into()).or_insert_with(|| {
                        ("compuerta".into(), "general".into(),
                         "No finalices con código que no compila o con la última prueba fallando: el harness \
                          rechaza ese cierre y se pierden pasos.".into())
                    });
                }
            }
            _ => {}
        }
    }
    d.flujo = cortar(&comprimir_flujo(&flujo), 700).into();
    (d.repetidos, d.seds, d.comprobaciones, d.max_pasos) =
        (repetidos, seds, comprobaciones, t.max_pasos);
    // `t.paso` ya fue incrementado al cerrar el paso: solo se agotó si llegó a `t.max_pasos` sin
    // completar limpiamente (o en el paso de gracia cuando `paso_gracia` está activa y `max_pasos > 1`).
    let agotada = es_agotada(d.completa, t.paso, t.max_pasos);
    if agotada {
        d.aparecidos.insert("pasos:agotados".into());
        d.nuevas.insert(
            "pasos:agotados".into(),
            (
                "pasos".into(),
                lenguaje.into(),
                format!(
                    "Una tarea anterior agotó sus {} pasos sin terminar: {repetidos} pasos repitieron llamadas, \
                     {seds} fueron ediciones con sed y hubo {comprobaciones} compilaciones o pruebas. Escribe cada \
                     módulo completo con escribir_archivo, compila después de cada archivo y, si un arreglo no \
                     sale en dos intentos, reescribe esa función entera.",
                    t.max_pasos
                ),
            ),
        );
    }
    // Solo un cierre limpio es un ejemplo de flujo: uno aceptado tras rechazos de las compuertas se aceptó para no
    // encerrar al modelo, no porque estuviera hecho (Pampa, 20-12: un turno cerró con 44 de 203 casos y la última prueba
    // fallando, y su flujo quedó como «una tarea parecida se completó»).
    // Sin una sola llamada (una pregunta respondida en un paso) no hay orden que mostrar.
    if d.completa && !agotada && t.paso > 0 && d.rechazos == 0 && !flujo.is_empty() {
        d.nuevas.insert(
            format!("flujo:{lenguaje}"),
            (
                "flujo".into(),
                lenguaje.into(),
                format!(
                    "Una tarea parecida se completó en {} pasos con este orden: {}.",
                    t.paso,
                    cortar(&comprimir_flujo(&flujo), 300)
                ),
            ),
        );
    }
    Ok(d)
}

/// Lo que deja una tarea recién destilada: lo necesario para pedirle al modelo que revise su habilidad.
pub struct Cierre {
    pub destilado: Destilado,
    pub modelo: String,
    pub lenguaje: &'static str,
    pub objetivo: String,
    pub proyecto: std::path::PathBuf,
    pub motor: Option<crate::tipos::MotorConfig>,
}

/// Destila y guarda una tarea terminada en el almacén configurado. `None` si no hay almacén, la tarea
/// no terminó o ya estaba destilada.
pub fn destilar_cierre(db: &Almacen, tarea: &str, forzar: bool) -> Result<Option<Cierre>> {
    let Some(exps) = Experiencias::abrir()? else {
        return Ok(None);
    };
    let t = db.tarea(tarea)?;
    if !forzar && !matches!(t.estado.as_str(), "completa" | "fallida" | "cancelada") {
        return Ok(None);
    }
    let sesion = db.sesion(&t.sesion)?;
    let linaje = db.linaje(&sesion.perfil)?;
    let motor = linaje.iter().find_map(|p| p.motor.clone());
    let modelo = modelo_de(motor.as_ref());
    let lenguaje = lenguaje_de(&linaje[0].proyecto, &t.objetivo);
    let mut d = destilar(db, tarea, lenguaje)?;
    d.proyecto = clave_proyecto(&linaje[0].proyecto);
    let spec_txt = crate::contexto::especificacion_publica(&linaje[0].proyecto)
        .map(|(_, s)| s)
        .or_else(|| std::fs::read_to_string(linaje[0].proyecto.join("SPEC.md")).ok())
        .unwrap_or_default();
    d.disparadores = disparadores_contrato(&spec_txt);
    if !exps.guardar(tarea, &modelo, &d)? {
        return Ok(None);
    }
    if crate::mejoras::activa("rag_reranker") {
        let eventos_atr = db.recientes_tarea(tarea, "atribucion_fuentes", 16)?;
        for ev in eventos_atr {
            if let Ok(v) = serde_json::from_str::<Value>(&ev.contenido)
                && let Ok(atribs) = serde_json::from_value::<Vec<crate::cierre::AtribucionFuente>>(
                    v["atribuciones"].clone(),
                )
            {
                let _ = exps.acreditar_fuentes(tarea, &atribs);
            }
        }
    }
    Ok(Some(Cierre {
        destilado: d,
        modelo,
        lenguaje,
        objetivo: t.objetivo.clone(),
        proyecto: linaje[0].proyecto.clone(),
        motor,
    }))
}

/// Como `destilar_cierre`, pero devuelve cuántas experiencias dejó la tarea.
pub fn destilar_tarea(db: &Almacen, tarea: &str, forzar: bool) -> Result<Option<usize>> {
    Ok(destilar_cierre(db, tarea, forzar)?.map(|c| c.destilado.nuevas.len()))
}

/// Largo máximo de una habilidad (va completa en el contexto de cada tarea).
const LARGO_HABILIDAD: usize = 1_600;

/// El pedido de revisión: un resumen de la tarea armado por el harness (no la conversación entera, que
/// no cabría) y la habilidad actual, con las reglas de forma del ciclo de aprendizaje de Hermes Agent.
pub fn pedido_revision(c: &Cierre, actual: Option<&str>) -> String {
    let d = &c.destilado;
    let mut r = String::new();
    r.push_str(&format!("Tarea: {}\n", cortar(c.objetivo.trim(), 300)));
    r.push_str(&format!(
        "Resultado: {}, {} de {} pasos{}.\n",
        if d.completa {
            "completa"
        } else {
            "NO completa"
        },
        d.pasos,
        d.max_pasos,
        if es_agotada(d.completa, d.pasos, d.max_pasos) {
            " (agotó los pasos)"
        } else {
            ""
        }
    ));
    r.push_str(&format!("Herramientas en orden: {}\n", d.flujo));
    r.push_str(&format!(
        "Compilaciones o pruebas: {}; pasos que repitieron una llamada: {}; ediciones con sed: {}.\n",
        d.comprobaciones, d.repetidos, d.seds
    ));
    if !d.errores.is_empty() {
        r.push_str("Errores del compilador que aparecieron:\n");
        for (codigo, msg) in &d.errores {
            let visible = codigo.split(':').nth(1).unwrap_or(codigo);
            let estado = if d.resueltos.contains(codigo) {
                "resuelto"
            } else if d.completa {
                "ya no aparece"
            } else {
                "sin resolver"
            };
            r.push_str(&format!("- `{visible}` {}: {estado}\n", cortar(msg, 140)));
        }
    }
    let rechazos: Vec<&str> = d
        .aparecidos
        .iter()
        .filter(|k| k.starts_with("contrato:") || k.starts_with("cierre:"))
        .map(String::as_str)
        .collect();
    if !rechazos.is_empty() {
        r.push_str(&format!(
            "El harness rechazó cierres por: {}.\n",
            rechazos.join(", ")
        ));
    }
    let lecciones: Vec<&str> = d
        .nuevas
        .values()
        .filter(|(tipo, _, _)| tipo == "compuerta" || tipo == "pasos")
        .map(|(_, _, texto)| texto.as_str())
        .collect();
    if !lecciones.is_empty() {
        r.push_str("Lo que anotó el harness:\n");
        for l in lecciones {
            r.push_str(&format!("- {}\n", cortar(l, 300)));
        }
    }
    if !d.ultima_comprobacion.is_empty() {
        // Sin rutas de la máquina: el proyecto se nombra como "." y lo demás de /home se quita.
        let salida = d
            .ultima_comprobacion
            .replace(&*c.proyecto.to_string_lossy(), ".")
            .lines()
            .filter(|l| !l.contains("/home/"))
            .collect::<Vec<_>>()
            .join("\n");
        r.push_str(&format!(
            "Salida de la última compilación o prueba:\n```\n{salida}\n```\n"
        ));
    }
    let reglas_forma = format!(
        "- Las trampas van pegadas al paso que afectan: una regla en imperativo más su porqué en una \
           frase (el mecanismo, no la anécdota).\n\
         - Nada propio de este proyecto (nombres de archivos, funciones, tipos o datos del dominio): \
           sirve para cualquier proyecto {lenguaje} desde una especificación.\n\
         - No conviertas intentos fallidos en procedimiento: si algo no funcionó, no lo recomiendes.\n",
        lenguaje = c.lenguaje
    );
    let Some(actual) = actual else {
        return format!(
            "Eres un programador que mejora su propio método de trabajo. Acabas de terminar una tarea de \
             programación ({lenguaje}). Abajo está el resumen que hizo el harness. Escribe tu HABILIDAD: las \
             instrucciones que seguirás en cada tarea de esta clase (implementar un proyecto {lenguaje} \
             completo desde una especificación), para que la próxima salga bien al primer intento:\n\
             - Pasos numerados en el orden en que se hacen, con los comandos y herramientas concretos que \
               funcionaron.\n{reglas_forma}\
             - Máximo {LARGO_HABILIDAD} caracteres. Responde solo con la lista numerada, sin preámbulo.\n\n\
             ## Resumen de la tarea\n{r}",
            lenguaje = c.lenguaje,
        );
    };
    // Con habilidad existente: deltas, no reescritura (ACE, arXiv 2510.04618: reescribir entero erosiona
    // los detalles con cada revisión).
    format!(
        "Eres un programador que mejora su propio método de trabajo. Acabas de terminar una tarea de \
         programación ({lenguaje}). Abajo está el resumen que hizo el harness y tu HABILIDAD actual, con sus \
         reglas numeradas. Actualízala con lo que enseñó esta tarea, sin reescribirla:\n\
         - Una lección que ya está es UNA regla: refuérzala o corrígela en su lugar, no la agregues de \
           nuevo. Si una regla te llevó mal, corrígela.\n{reglas_forma}\n\
         Responde SOLO con operaciones, una por línea:\n\
         `+ texto` agrega una regla nueva\n\
         `~N texto` reemplaza la regla N por una versión mejor\n\
         `-N` borra la regla N (solo si resultó falsa)\n\
         `=` si esta tarea no enseñó nada nuevo\n\n\
         ## Resumen de la tarea\n{r}\n## Tu habilidad actual\n{actual}\n",
        lenguaje = c.lenguaje,
    )
}

/// Las reglas de una habilidad, sin la numeración ni viñetas.
fn reglas_de(texto: &str) -> Vec<String> {
    texto
        .lines()
        .map(|l| {
            let l = l.trim();
            let sin_num = l.trim_start_matches(|ch: char| ch.is_ascii_digit());
            let l = if sin_num.len() < l.len() {
                sin_num.trim_start_matches(['.', ')'])
            } else {
                l.trim_start_matches(['-', '*'])
            };
            l.trim().to_owned()
        })
        .filter(|l| !l.is_empty())
        .collect()
}

fn numerar(reglas: &[String]) -> String {
    reglas
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{}. {r}", i + 1))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Aplica las operaciones del revisor (`+`, `~N`, `-N`, `=`) a la habilidad actual. `None` si la
/// respuesta no trae ninguna operación válida; la habilidad actual se conserva si solo dice `=`.
pub fn aplicar_deltas(actual: &str, respuesta: &str) -> Option<String> {
    let mut reglas: Vec<Option<String>> = reglas_de(actual).into_iter().map(Some).collect();
    let mut nuevas = Vec::new();
    let mut validas = 0;
    let respuesta = respuesta
        .rfind("</think>")
        .map_or(respuesta, |i| &respuesta[i + 8..]);
    for linea in respuesta.lines().map(|l| l.trim().trim_matches('`').trim()) {
        if linea == "=" {
            validas += 1;
        } else if let Some(t) = linea.strip_prefix('+') {
            let t = t.trim();
            if t.len() >= 12 && !t.contains("/home/") {
                nuevas.push(crate::tipos::cortar(t, 300).to_owned());
                validas += 1;
            }
        } else if let Some(resto) = linea.strip_prefix('~').or_else(|| linea.strip_prefix('-')) {
            let borrar = linea.starts_with('-');
            let digitos: String = resto.chars().take_while(char::is_ascii_digit).collect();
            let Ok(n) = digitos.parse::<usize>() else {
                continue;
            };
            let Some(regla) = n.checked_sub(1).and_then(|i| reglas.get_mut(i)) else {
                continue;
            };
            let texto = resto[digitos.len()..]
                .trim()
                .trim_start_matches([':', '.'])
                .trim();
            if borrar {
                *regla = None;
                validas += 1;
            } else if texto.len() >= 12 && !texto.contains("/home/") {
                *regla = Some(crate::tipos::cortar(texto, 300).to_owned());
                validas += 1;
            }
        }
    }
    if validas == 0 {
        return None;
    }
    let mut finales: Vec<String> = reglas.into_iter().flatten().collect();
    for n in nuevas {
        if numerar(&finales).len() + n.len() + 6 > LARGO_HABILIDAD {
            break;
        }
        finales.push(n);
    }
    let texto = numerar(&finales);
    (texto.len() >= 150).then_some(texto)
}

/// Limpia la respuesta del revisor; `None` si no sirve como habilidad.
pub fn limpiar_habilidad(texto: &str) -> Option<String> {
    let mut t = texto.trim();
    if let Some(i) = t.rfind("</think>") {
        t = t[i + 8..].trim();
    }
    let t = t
        .trim_start_matches("```markdown")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    if t.starts_with('{') || crate::bucle::detectar(t).is_some() {
        return None;
    }
    // Sin rutas absolutas de la máquina: la habilidad no lleva datos del entorno.
    let lineas: Vec<&str> = t
        .lines()
        .filter(|l| !l.contains("/home/") && !l.contains("/tmp/"))
        .collect();
    let mut salida = String::new();
    for l in lineas {
        if salida.len() + l.len() + 1 > LARGO_HABILIDAD {
            break;
        }
        salida.push_str(l);
        salida.push('\n');
    }
    let salida = salida.trim().to_owned();
    (salida.len() >= 150).then_some(salida)
}

/// Pide al modelo que reescriba su habilidad para esta clase de tarea y la guarda. `false` si la mejora
/// está apagada, no hay almacén, es una tarea retenida (solo lectura) o la respuesta no sirvió.
pub async fn revisar_habilidad(
    c: &Cierre,
    tarea: &str,
    motor: &dyn crate::motor::Motor,
) -> Result<bool> {
    if !crate::mejoras::activa("habilidad") {
        return Ok(false);
    }
    let Some(exps) = Experiencias::abrir()? else {
        return Ok(false);
    };
    if exps.solo_lectura {
        return Ok(false);
    }
    let actual = exps.habilidad(&c.modelo, c.lenguaje)?.map(|e| e.texto);
    let pedido = pedido_revision(c, actual.as_deref());
    let respuesta = motor
        .responder(crate::motor::Solicitud {
            prompt: &pedido,
            proyecto: &c.proyecto,
            razonamiento: 1,
            presupuesto: 1_024,
            plazo: std::time::Duration::from_secs(300),
        })
        .await?;
    let nueva = match actual.as_deref() {
        Some(a) => aplicar_deltas(a, &respuesta),
        None => limpiar_habilidad(&respuesta).map(|t| numerar(&reglas_de(&t))),
    };
    let Some(nueva) = nueva else {
        return Ok(false);
    };
    if actual.as_deref() == Some(nueva.as_str()) {
        return Ok(false);
    }
    exps.guardar_habilidad(&c.modelo, c.lenguaje, tarea, &nueva)
}

/// `escribir_archivo, escribir_archivo, cargo build` → `escribir_archivo ×2 → cargo build`.
fn comprimir_flujo(pasos: &[String]) -> String {
    let mut out: Vec<(String, usize)> = Vec::new();
    for p in pasos {
        match out.last_mut() {
            Some((ultimo, n)) if ultimo == p => *n += 1,
            _ => out.push((p.clone(), 1)),
        }
    }
    out.into_iter()
        .map(|(p, n)| if n > 1 { format!("{p} ×{n}") } else { p })
        .collect::<Vec<_>>()
        .join(" → ")
}

/// Nota para la salida de una comprobación con errores ya resueltos en tareas anteriores. Solo la
/// primera vez que cada código aparece en la tarea (`previas`: salidas anteriores de la tarea).
pub fn nota_reactiva(
    exps: &Experiencias,
    modelo: &str,
    proyecto: &str,
    salida: &str,
    previas: &[String],
) -> Result<Option<(String, Vec<String>)>> {
    let mut nota = String::new();
    let mut claves = Vec::new();
    for codigo in codigos_error(&texto_de_comprobacion(salida)).into_keys() {
        let visible = codigo.split(':').nth(1).unwrap_or(&codigo).to_owned();
        let marca = format!("{MARCA_EXPERIENCIA}`{visible}`");
        let marca_sin_salto = marca.trim_start_matches('\n');
        // M6: deduplicar tanto en texto plano como en eventos JSON donde `\n` aparece escapado.
        if previas
            .iter()
            .any(|p| p.contains(&marca) || p.contains(marca_sin_salto))
        {
            continue;
        }
        let guardada = con_proyecto(&codigo, proyecto);
        if let Some(e) = exps.por_clave(modelo, &guardada)?
            && e.tipo == "error_resuelto"
        {
            nota.push_str(&format!("{marca}: {}", e.texto));
            claves.push(guardada);
        }
        if claves.len() >= 2 {
            break;
        }
    }
    Ok((!nota.is_empty()).then_some((nota, claves)))
}

#[cfg(test)]
mod pruebas_mdl {
    use super::*;

    fn exp(id: i64, texto: &str, vista: i64, ayudo: i64) -> Experiencia {
        Experiencia {
            id,
            clave: format!("c{id}"),
            tipo: "estrategia".into(),
            texto: texto.into(),
            vista,
            ayudo,
            n_eff: 0.0,
            k_eff: 0.0,
        }
    }

    #[test]
    fn formula_mdl_valores_de_referencia() {
        // n=0: nunca gana (solo paga el largo).
        assert!(puntaje_mdl(0, 0, 20, 0.5) < 0.0);
        // n=4, k=4, 20 tokens: p̂ = 5/6 → 4·log2(5/3) − 0,25·log2(21) ≈ 2,948 − 1,098 = 1,850.
        assert!(
            (puntaje_mdl(4, 4, 20, 0.5) - 1.850).abs() < 1e-3,
            "{}",
            puntaje_mdl(4, 4, 20, 0.5)
        );
        // Falla 2 de 2: p̂ = 1/4 → −2 − largo.
        assert!(puntaje_mdl(2, 0, 10, 0.5) < -2.0);
        // Larga (150 tokens) con 1 de 1: p̂ = 2/3 → 0,415 − 1,810 < 0 → necesita más evidencia.
        assert!(puntaje_mdl(1, 1, 150, 0.5) < 0.0);
        // Esa misma larga con 6 de 6 ya paga su costo.
        assert!(puntaje_mdl(6, 6, 150, 0.5) > 0.0);
        // Con p0 alto (el modelo ya acierta solo) el mismo historial vale menos.
        assert!(puntaje_mdl(4, 3, 20, 0.8) < puntaje_mdl(4, 3, 20, 0.5));
        // ayudo > vista (dato inconsistente) se acota a n.
        assert_eq!(puntaje_mdl(2, 5, 10, 0.5), puntaje_mdl(2, 2, 10, 0.5));
    }

    #[test]
    fn seleccion_mdl_respeta_cupo_orden_y_exploracion() {
        let filas = vec![
            exp(
                1,
                "receta larga y frágil que nunca ayudó a nada útil en realidad",
                2,
                0,
            ),
            exp(2, "corta probada", 5, 5),
            exp(3, "otra probada", 4, 4),
            exp(4, "tercera probada", 6, 5),
            exp(5, "nueva corta", 0, 0),
        ];
        let sel = seleccion_mdl(filas.clone(), &CompuertaMdl { p0: 0.5 });
        let ids: Vec<i64> = sel.iter().map(|e| e.id).collect();
        assert_eq!(ids.len(), MDL_MAX_INYECTADAS);
        assert!(!ids.contains(&1) && !ids.contains(&5), "{ids:?}");
        // Mayor puntaje primero.
        let p: Vec<f64> = sel
            .iter()
            .map(|e| puntaje_mdl(e.vista, e.ayudo, tokens_aprox(&e.texto), 0.5))
            .collect();
        assert!(p[0] >= p[1]);
        // Sin probadas: entra solo una de exploración, corta y con n < 3.
        let solo_nuevas = vec![
            exp(1, &"x".repeat(400), 0, 0),
            exp(5, "nueva corta", 1, 0),
            exp(6, "otra nueva", 0, 0),
        ];
        let sel = seleccion_mdl(solo_nuevas, &CompuertaMdl { p0: 0.5 });
        assert_eq!(sel.iter().map(|e| e.id).collect::<Vec<_>>(), vec![5]);
        // Habilidad: se prueba con n = 0, sale tras fallar, y vuelve con evidencia suficiente.
        let larga = "h".repeat(600);
        assert!(habilidad_pasa_mdl(
            &exp(9, &larga, 0, 0),
            &CompuertaMdl { p0: 0.5 }
        ));
        assert!(!habilidad_pasa_mdl(
            &exp(9, &larga, 1, 0),
            &CompuertaMdl { p0: 0.5 }
        ));
        assert!(!habilidad_pasa_mdl(
            &exp(9, &larga, 2, 1),
            &CompuertaMdl { p0: 0.5 }
        ));
        assert!(habilidad_pasa_mdl(
            &exp(9, &larga, 8, 8),
            &CompuertaMdl { p0: 0.5 }
        ));
        // Nada elegible: vacío.
        assert!(
            seleccion_mdl(
                vec![exp(1, &"x".repeat(400), 2, 0)],
                &CompuertaMdl { p0: 0.5 }
            )
            .is_empty()
        );
    }

    #[test]
    fn bf_bits_coincide_con_la_verificacion_en_python() {
        // valores de scripts/verificacion_formulas.py::bf_bits (Simpson-16), la versión verificada matemáticamente
        for (k, n, esperado) in [
            (4.0, 4.0, 2.632268688914),
            (1.0, 1.0, 0.584962500721),
            (6.0, 6.0, 4.181335424783),
            (0.0, 2.0, -1.584962500721),
            (3.2, 5.7, -0.772206247041),
            (12.5, 19.9, -0.182519586049),
            (0.0, 0.0, 0.0),
            (7.0, 10.0, 0.460165575945),
        ] {
            let b = bf_bits(k, n, 0.5);
            assert!(
                (b - esperado).abs() < 1e-9,
                "k={k} n={n}: {b} vs {esperado}"
            );
        }
    }

    #[test]
    fn seleccion_con_bf_saca_rapido_lo_que_dejo_de_servir() {
        // Buena con historia (n_eff 20, k_eff 18) entra; la misma tras 6 fallos seguidos ya no; tras 1 fallo sí.
        let mut n: f64 = 0.0;
        let mut k: f64 = 0.0;
        for i in 0..50 {
            n = BF_GAMMA * n + 1.0;
            k = BF_GAMMA * k + if i >= 10 { 1.0 } else { 0.0 };
        }
        let con = |n: f64, k: f64| Experiencia {
            n_eff: n,
            k_eff: k,
            ..exp(
                1,
                "corre cargo test antes de cerrar y revisa los flags pedidos",
                50,
                40,
            )
        };
        assert_eq!(
            seleccion_mdl(vec![con(n, k)], &CompuertaBayes { p0: 0.5 }).len(),
            1
        );
        let (mut n1, mut k1) = (BF_GAMMA * n + 1.0, BF_GAMMA * k);
        assert_eq!(
            seleccion_mdl(vec![con(n1, k1)], &CompuertaBayes { p0: 0.5 }).len(),
            1,
            "un fallo aislado no la saca"
        );
        for _ in 0..5 {
            n1 = BF_GAMMA * n1 + 1.0;
            k1 *= BF_GAMMA;
        }
        assert!(
            seleccion_mdl(vec![con(n1, k1)], &CompuertaBayes { p0: 0.5 }).is_empty(),
            "6 fallos seguidos la sacan"
        );
        // Con v1 (vista/ayudo crudos) esa misma lección sigue entrando: es la rigidez que memoria_bf corrige.
        assert_eq!(
            seleccion_mdl(vec![con(n1, k1)], &CompuertaMdl { p0: 0.5 }).len(),
            1
        );
    }

    #[test]
    fn migracion_y_credito_de_conteos_descontados() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let ruta = dir.path().join("exp.sqlite");
        {
            // almacén con el esquema anterior (sin n_eff/k_eff) y una fila con historia
            let c = Connection::open(&ruta)?;
            c.execute_batch(
                "CREATE TABLE experiencias(id INTEGER PRIMARY KEY, modelo TEXT NOT NULL, clave TEXT NOT NULL,
                   tipo TEXT NOT NULL, lenguaje TEXT NOT NULL, texto TEXT NOT NULL, veces INTEGER NOT NULL DEFAULT 1,
                   vista INTEGER NOT NULL DEFAULT 0, ayudo INTEGER NOT NULL DEFAULT 0,
                   recurrio INTEGER NOT NULL DEFAULT 0, creada INTEGER NOT NULL, actualizada INTEGER NOT NULL,
                   UNIQUE(modelo, clave));
                 INSERT INTO experiencias(modelo,clave,tipo,lenguaje,texto,vista,ayudo,creada,actualizada)
                   VALUES('m','estrategia:x','estrategia','rust','t',4,3,0,0);",
            )?;
        }
        let x = Experiencias::abrir_en(&ruta)?;
        let e = x.por_clave("m", "estrategia:x")?.unwrap();
        let n0 = 20.0 * (1.0 - 0.95f64.powi(4));
        assert!(
            (e.n_eff - n0).abs() < 1e-9 && (e.k_eff - n0 * 0.75).abs() < 1e-9,
            "{} {}",
            e.n_eff,
            e.k_eff
        );
        acreditar(&x.db, e.id, true, true)?;
        acreditar(&x.db, e.id, false, false)?;
        let e2 = x.por_clave("m", "estrategia:x")?.unwrap();
        let n_esp = 0.95 * (0.95 * n0 + 1.0) + 1.0;
        let k_esp = 0.95 * (0.95 * n0 * 0.75 + 1.0);
        assert!((e2.n_eff - n_esp).abs() < 1e-9 && (e2.k_eff - k_esp).abs() < 1e-9);
        assert_eq!((e2.vista, e2.ayudo), (5, 4));
        Ok(())
    }

    #[test]
    fn seleccion_mdl_respeta_presupuesto_de_bytes() {
        let grande = "y".repeat(BYTES_CONTEXTO - 10);
        let sel = seleccion_mdl(
            vec![exp(1, &grande, 50, 50), exp(2, "probada corta", 50, 50)],
            &CompuertaMdl { p0: 0.5 },
        );
        let bytes: usize = sel.iter().map(|e| e.texto.len()).sum();
        assert!(bytes <= BYTES_CONTEXTO);
    }

    #[test]
    fn habilidad_no_entra_en_deadlock_tras_primer_exito_y_expulsa_al_primer_fallo() {
        let larga = "h".repeat(600);
        let mdl = CompuertaMdl { p0: 0.5 };
        let bf = CompuertaBayes { p0: 0.5 };
        // 1/1, 2/2, 3/3 deben pasar (sin deadlock) tanto en MDL como en Bayes.
        for (n, ne) in [(1, 1.0), (2, 1.95), (3, 2.8525)] {
            let e = Experiencia {
                n_eff: ne,
                k_eff: ne,
                ..exp(1, &larga, n, n)
            };
            assert!(habilidad_pasa_mdl(&e, &mdl), "MDL deadlock en {n}/{n}");
            assert!(habilidad_pasa_mdl(&e, &bf), "BF deadlock en {n}/{n}");
        }
        // 1er fallo antes de cruzar 0 bits expulsa inmediatamente.
        let fallo_1 = Experiencia {
            n_eff: 1.0,
            k_eff: 0.0,
            ..exp(1, &larga, 1, 0)
        };
        let fallo_2 = Experiencia {
            n_eff: 1.95,
            k_eff: 0.95,
            ..exp(1, &larga, 2, 1)
        };
        assert!(!habilidad_pasa_mdl(&fallo_1, &mdl) && !habilidad_pasa_mdl(&fallo_1, &bf));
        assert!(!habilidad_pasa_mdl(&fallo_2, &mdl) && !habilidad_pasa_mdl(&fallo_2, &bf));
    }

    #[test]
    fn seleccion_mdl_explora_clases_destiladas_y_bloquea_fallo_dos_de_dos() {
        let mdl = CompuertaMdl { p0: 0.5 };
        let clases = [
            "Antes de finalizar, repasa uno por uno los requisitos y la sección de verificación de SPEC.md y comprueba cada uno con un comando: un cierre sin eso fue rechazado.",
            "Después del último cambio de código vuelve a correr la compilación y las pruebas, y cita solo esa salida al finalizar: un cierre que citó comandos viejos fue rechazado.",
            "Una tarea anterior agotó sus 90 pasos sin terminar: 0 pasos repitieron llamadas, 0 fueron ediciones con sed y hubo 5 compilaciones o pruebas. Escribe cada módulo completo con escribir_archivo, compila después de cada archivo y, si un arreglo no sale en dos intentos, reescribe esa función entera.",
        ];
        for (i, txt) in clases.iter().enumerate() {
            let sel = seleccion_mdl(vec![exp(i as i64 + 1, txt, 0, 0)], &mdl);
            assert_eq!(
                sel.len(),
                1,
                "clase destilada {i} bloqueada: {} bytes",
                txt.len()
            );
        }
        // Una receta que ya falló 2 de 2 NO entra en exploración.
        let mala = exp(99, "receta corta que fallo dos veces", 2, 0);
        assert!(seleccion_mdl(vec![mala], &mdl).is_empty());
    }

    #[test]
    fn es_agotada_y_contrato_inaplicable_no_autoexpulsa() -> Result<()> {
        assert!(
            !es_agotada(true, 89, 90),
            "89 de 90 completada NO es agotada"
        );
        assert!(!es_agotada(true, 1, 1), "1 de 1 completada NO es agotada");
        assert!(
            es_agotada(false, 90, 90),
            "90 de 90 no completada SÍ es agotada"
        );

        let dir = tempfile::tempdir()?;
        let x = Experiencias::abrir_en(&dir.path().join("e.sqlite"))?;
        let mut d0 = Destilado::default();
        d0.nuevas.insert(
            "contrato:servidor_bind".into(),
            ("compuerta".into(), "general".into(), "usa --bind".into()),
        );
        x.guardar("t0", "m", &d0)?;
        let id = x.por_clave("m", "contrato:servidor_bind")?.unwrap().id;
        // 4 tareas sin `--bind` ven la lección: no debe incrementar `vista` ni expulsarla.
        for i in 1..=4 {
            let tid = format!("t{i}");
            x.registrar_uso(&tid, &[id])?;
            let d = Destilado {
                completa: true,
                disparadores: BTreeSet::from(["literal".to_owned()]),
                ..Default::default()
            };
            x.guardar(&tid, "m", &d)?;
        }
        let post = x.por_clave("m", "contrato:servidor_bind")?.unwrap();
        assert_eq!(post.vista, 0, "lección inaplicable no debe acumular vista");
        assert!(!x.para_tarea("m", "rust")?.is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn lee_codigos_de_rust_y_python() {
        let rust = "src/a.rs:3:5: error[E0499]: cannot borrow `x` as mutable more than once\n\
                    error[E0308]: mismatched types\nerror: could not compile `a`";
        let c = codigos_error(rust);
        assert_eq!(
            c.keys().cloned().collect::<Vec<_>>(),
            ["rust:E0308", "rust:E0499"]
        );
        assert!(c["rust:E0499"].starts_with("cannot borrow"));
        let py = "Traceback (most recent call last):\n  File \"a.py\", line 1\nNameError: name 'x' is not defined";
        assert_eq!(
            codigos_error(py).get("py:NameError").map(String::as_str),
            Some("name 'x' is not defined")
        );
        assert!(codigos_error("todo bien: 3 tests").is_empty());
    }

    #[test]
    fn comprime_el_flujo() {
        let p = [
            "leer_archivo",
            "escribir_archivo",
            "escribir_archivo",
            "cargo build",
        ]
        .map(String::from);
        assert_eq!(
            comprimir_flujo(&p),
            "leer_archivo → escribir_archivo ×2 → cargo build"
        );
    }

    #[test]
    fn credito_y_orden() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let x = Experiencias::abrir_en(&dir.path().join("e.sqlite"))?;
        let mut d = Destilado::default();
        d.nuevas.insert(
            "pasos:agotados".into(),
            ("pasos".into(), "rust".into(), "agotó pasos".into()),
        );
        d.nuevas.insert(
            "rust:E0499".into(),
            (
                "error_resuelto".into(),
                "rust".into(),
                "`E0499`: se resolvió así.".into(),
            ),
        );
        d.nuevas.insert(
            "contrato:servidor_bind".into(),
            ("compuerta".into(), "general".into(), "bind".into()),
        );
        assert!(x.guardar("t1", "m", &d)?);
        assert!(!x.guardar("t1", "m", &d)?, "idempotente por tarea");
        let vistas = x.para_tarea("m", "rust")?;
        assert_eq!(vistas.len(), 2, "el error resuelto no va al contexto");
        // Otro modelo: ve lo del usuario (el contrato) y hereda lo del modelo en prueba (pasos agotados).
        let mut otro: Vec<String> = x
            .para_tarea("otro", "rust")?
            .into_iter()
            .map(|e| e.clave)
            .collect();
        otro.sort();
        assert_eq!(otro, ["contrato:servidor_bind", "pasos:agotados"]);
        let ids: Vec<i64> = vistas.iter().map(|e| e.id).collect();
        // Tres tareas las ven; el bind vuelve a fallar siempre, los pasos no se agotan.
        for t in ["t2", "t3", "t4"] {
            x.registrar_uso(t, &ids)?;
            let mut d = Destilado {
                completa: true,
                ..Default::default()
            };
            d.aparecidos.insert("contrato:servidor_bind".into());
            x.guardar(t, "m", &d)?;
        }
        let ahora = x.para_tarea("m", "rust")?;
        assert_eq!(ahora.len(), 1, "la que nunca ayudó sale tras 3 vistas");
        assert_eq!(ahora[0].clave, "pasos:agotados");
        assert_eq!((ahora[0].vista, ahora[0].ayudo), (3, 3));
        Ok(())
    }

    #[test]
    fn el_control_compara_con_la_misma_regla_y_conserva_la_asignacion() -> Result<()> {
        struct Pares;
        impl AsignadorMemoria for Pares {
            fn mostrar(&self, tarea: &str, _: i64, _: &Comparacion) -> bool {
                tarea.ends_with(['0', '2', '4', '6', '8'])
            }
        }
        struct Nunca;
        impl AsignadorMemoria for Nunca {
            fn mostrar(&self, _: &str, _: i64, _: &Comparacion) -> bool {
                false
            }
        }
        let dir = tempfile::tempdir()?;
        let x = Experiencias::abrir_en(&dir.path().join("e.sqlite"))?;
        let mut d = Destilado::default();
        d.nuevas.insert(
            "cierre:sin_comprobar".into(),
            ("compuerta".into(), "general".into(), "comprueba".into()),
        );
        x.guardar("semilla", "m", &d)?;
        let e = x.por_clave("m", "cierre:sin_comprobar")?.unwrap();
        for i in 0..6 {
            let t = format!("t{i}");
            let vistas = x.asignar_con(&t, vec![e.clone()], &Pares)?;
            assert_eq!(vistas.len(), usize::from(i % 2 == 0));
            // Preguntar de nuevo, aunque la regla cambie, no mueve la tarea de rama.
            assert_eq!(x.asignar_con(&t, vec![e.clone()], &Nunca)?, vistas);
            let mut d = Destilado {
                completa: true,
                ..Default::default()
            };
            // Con la lección el problema no vuelve; sin ella vuelve siempre.
            if i % 2 == 1 {
                d.aparecidos.insert("cierre:sin_comprobar".into());
            }
            x.guardar(&t, "m", &d)?;
        }
        let c = x.comparacion(e.id)?;
        assert!((c.con.n - c.con.k).abs() < 1e-9 && c.con.n > 2.8, "{c:?}");
        assert!(c.sin.k == 0.0 && c.sin.n > 2.8, "{c:?}");
        let ef = x.efecto()?;
        assert_eq!(
            (&ef[0]["con"], &ef[0]["sin"]),
            (
                &serde_json::json!({"tareas": 3, "bien": 3}),
                &serde_json::json!({"tareas": 3, "bien": 0})
            )
        );
        Ok(())
    }

    #[test]
    fn un_flujo_sin_pasos_no_se_muestra() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let x = Experiencias::abrir_en(&dir.path().join("e.sqlite"))?;
        let mut d = Destilado::default();
        d.nuevas.insert(
            "flujo:general".into(),
            (
                "flujo".into(),
                "general".into(),
                "Una tarea parecida se completó en 1 pasos con este orden: .".into(),
            ),
        );
        x.guardar("t", "m", &d)?;
        assert!(x.para_tarea("m", "rust")?.is_empty());
        Ok(())
    }

    #[test]
    fn solo_lectura_usa_sin_cambiar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let ruta = dir.path().join("e.sqlite");
        let x = Experiencias::abrir_en(&ruta)?;
        let mut d = Destilado::default();
        d.nuevas.insert(
            "cierre:requisitos".into(),
            ("compuerta".into(), "general".into(), "repasa".into()),
        );
        x.guardar("t1", "m", &d)?;
        let mut r = Experiencias::abrir_en(&ruta)?;
        r.solo_lectura = true;
        let vistas = r.para_tarea("m", "rust")?;
        assert_eq!(vistas.len(), 1, "la retenida sí ve la experiencia");
        r.registrar_uso("retenida", &[vistas[0].id])?;
        let mut otra = Destilado::default();
        otra.nuevas.insert(
            "pasos:agotados".into(),
            ("pasos".into(), "rust".into(), "agotó".into()),
        );
        assert!(!r.guardar("retenida", "m", &otra)?);
        let despues = x.para_tarea("m", "rust")?;
        assert_eq!(despues.len(), 1, "no aprendió de la retenida");
        assert_eq!((despues[0].vista, despues[0].ayudo), (0, 0));
        Ok(())
    }

    #[test]
    fn la_habilidad_se_limpia_guarda_y_acredita() -> Result<()> {
        let larga = "1. Lee SPEC.md entera.\n2. Escribe cada módulo completo con escribir_archivo.\n\
                     3. Compila con cargo build tras cada archivo y corrige el primer error.\n\
                     - Trampa: no edites con sed a ciegas; lee las líneas antes.\n";
        assert_eq!(limpiar_habilidad(r#"{"accion":"finalizar"}"#), None);
        assert_eq!(limpiar_habilidad("corta"), None);
        let h = limpiar_habilidad(&format!(
            "<think>pienso</think>```markdown\n{larga}Usa /home/x/proyecto\n```"
        ))
        .expect("habilidad");
        assert!(h.starts_with("1. Lee SPEC.md") && !h.contains("/home/") && !h.contains("```"));

        let dir = tempfile::tempdir()?;
        let x = Experiencias::abrir_en(&dir.path().join("e.sqlite"))?;
        assert!(x.guardar_habilidad("m", "rust", "t1", &h)?);
        let guardada = x.habilidad("m", "rust")?.expect("guardada");
        assert!(
            x.para_tarea("m", "rust")?.is_empty(),
            "la habilidad va aparte"
        );
        // La ve una tarea que se completa y otra que no: crédito como el flujo.
        for (t, completa) in [("t2", true), ("t3", false)] {
            x.registrar_uso(t, &[guardada.id])?;
            let d = Destilado {
                completa,
                ..Default::default()
            };
            x.guardar(t, "m", &d)?;
        }
        let e = x.habilidad("m", "rust")?.unwrap();
        assert_eq!((e.vista, e.ayudo), (2, 1));
        // Una versión nueva conserva el crédito y queda en el historial.
        assert!(x.guardar_habilidad("m", "rust", "t3", &format!("{h}\n4. Corre cargo test."))?);
        let e = x.habilidad("m", "rust")?.unwrap();
        assert!(e.texto.ends_with("cargo test.") && e.vista == 2);
        let versiones: i64 =
            x.db.query_row("SELECT count(*) FROM habilidades", [], |r| r.get(0))?;
        assert_eq!(versiones, 2);
        Ok(())
    }

    #[test]
    fn los_deltas_actualizan_la_habilidad_sin_reescribirla() {
        let actual = "1. Lee SPEC.md completo antes de escribir código.\n\
                      2. Escribe cada módulo completo con escribir_archivo.\n\
                      3. Compila con cargo build tras cada archivo y corrige el primer error.\n\
                      4. Usa sed para todo cambio chico.";
        let r = "<think>x</think>\n~3 Compila con cargo check tras cada archivo; si un error no sale en dos \
                 intentos, reescribe la función entera.\n-4\n+ Corre cargo test antes de cerrar y cita solo esa salida.\n\
                 texto suelto que se ignora\n~9 regla inexistente que no aplica";
        let n = aplicar_deltas(actual, r).expect("deltas");
        let reglas: Vec<&str> = n.lines().collect();
        assert_eq!(reglas.len(), 4, "{n}");
        assert!(reglas[0].starts_with("1. Lee SPEC.md"));
        assert!(
            reglas[2].starts_with("3. Compila con cargo check")
                && reglas[2].contains("dos intentos")
        );
        assert!(
            reglas[3].starts_with("4. Corre cargo test"),
            "la 4 vieja (sed) se borró"
        );
        assert_eq!(
            aplicar_deltas(actual, "=").as_deref(),
            Some(numerar(&reglas_de(actual)).as_str())
        );
        assert_eq!(aplicar_deltas(actual, "no entendí la tarea"), None);
    }

    #[test]
    fn lo_del_usuario_pasa_a_otro_modelo_y_lo_del_modelo_se_hereda_en_prueba() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let x = Experiencias::abrir_en(&dir.path().join("e.sqlite"))?;
        let mut d = Destilado {
            completa: true,
            pasos: 30,
            max_pasos: 90,
            ..Default::default()
        };
        d.nuevas.insert(
            "contrato:servidor_bind".into(),
            ("compuerta".into(), "general".into(), "usa --bind".into()),
        );
        d.nuevas.insert(
            "flujo:rust".into(),
            (
                "flujo".into(),
                "rust".into(),
                "Una tarea parecida se completó en 30 pasos con este orden: x.".into(),
            ),
        );
        x.guardar("t1", "modelo-local", &d)?;
        x.guardar_habilidad(
            "modelo-local",
            "rust",
            "t1",
            "1. Lee la SPEC entera antes de escribir código.",
        )?;
        // Otro modelo: ve el contrato (usuario) y hereda flujo y habilidad con crédito en cero.
        let vistas = x.para_tarea("qwen", "rust")?;
        let claves: Vec<&str> = vistas.iter().map(|e| e.clave.as_str()).collect();
        assert!(
            claves.contains(&"contrato:servidor_bind") && claves.contains(&"flujo:rust"),
            "{claves:?}"
        );
        let h = x.habilidad("qwen", "rust")?.expect("heredada");
        assert_eq!((h.vista, h.ayudo), (0, 0));
        let de: Option<String> = x.db.query_row(
            "SELECT heredada_de FROM experiencias WHERE modelo='qwen' AND clave='habilidad:rust'",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(de.as_deref(), Some("modelo-local"));
        assert_eq!(x.heredar("qwen")?, 0, "solo la primera vez");
        let dueno: String = x.db.query_row(
            "SELECT modelo FROM experiencias WHERE clave='contrato:servidor_bind'",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(dueno, USUARIO);
        Ok(())
    }
    #[test]
    fn un_cierre_aceptado_tras_rechazos_no_deja_flujo() -> Result<()> {
        use crate::persistencia::Almacen;
        use crate::tipos::MotorConfig;
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        let sesion = db.crear_sesion("raiz", None)?;
        let ahora = 1_800_000_000;
        let tarea = db.encolar(
            &sesion.id,
            "Arregla el intérprete",
            20,
            1,
            ahora,
            ahora + 600,
        )?;
        let paso = serde_json::json!({"nombre": "bash", "argumentos": {"comando": "python3 -m pampa x.pampa"},
                                      "salida": "ok"})
        .to_string();
        db.registrar_evento_tarea(&sesion.id, &tarea.id, "herramienta", &paso)?;
        db.db.execute(
            "UPDATE tareas SET estado='completa', paso=3 WHERE id=?1",
            [&tarea.id],
        )?;
        assert!(
            destilar(&db, &tarea.id, "python")?
                .nuevas
                .contains_key("flujo:python"),
            "cierre limpio"
        );
        db.registrar_evento_tarea(
            &sesion.id,
            &tarea.id,
            "cierre_sin_comprobar",
            r#"{"motivo":"la última prueba falló"}"#,
        )?;
        assert!(
            !destilar(&db, &tarea.id, "python")?
                .nuevas
                .contains_key("flujo:python"),
            "con un rechazo"
        );
        Ok(())
    }
}
