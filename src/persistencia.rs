use crate::{aprendizaje::lecciones, memoria::lectura::Lectura, temporal, tipos::*};
use anyhow::{Context, Result, bail, ensure};
use rusqlite::{Connection, OptionalExtension, Row, TransactionBehavior, params};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, DirBuilder, OpenOptions},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    time::Duration,
};

const CAMPOS_TAREA: &str = "id,sesion,objetivo,estado,paso,max_pasos,reintentos,max_reintentos,disponible,limite,pendiente,resultado,espera_hijo,espera_hasta,control_pendiente";
const LECTURA_FIJADA: &str = "tipo='herramienta' AND CASE WHEN json_valid(contenido) THEN
    json_type(contenido,'$.lectura')='object' ELSE 0 END";

pub struct Almacen {
    pub(crate) db: Connection,
    ruta: PathBuf,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct EstadisticasMantenimiento {
    pub wal_busy: i64,
    pub wal_log: i64,
    pub wal_checkpointed: i64,
    pub page_count: i64,
    pub freelist_count: i64,
    pub page_size: i64,
    pub db_bytes: u64,
    pub wal_bytes: u64,
    pub eventos_total: i64,
    pub tareas_total: i64,
}

#[derive(Debug, Clone)]
pub struct Reserva {
    pub tarea: Tarea,
    token: String,
}

struct PasoGuardado<'a> {
    tipo: &'a str,
    contenido: &'a str,
    finaliza: bool,
    espera: u32,
    capturas: temporal::Capturas,
}

impl Almacen {
    pub fn ruta(&self) -> &Path {
        &self.ruta
    }

    pub fn abrir(ruta: &Path) -> Result<Self> {
        ensure!(ruta.file_name().is_some(), "indica un archivo SQLite");
        let directorio = ruta
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(directorio)?;
        let ruta = directorio.canonicalize()?.join(ruta.file_name().unwrap());
        if !ruta.exists() {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&ruta)
            {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.into()),
            }
        }
        let meta = fs::symlink_metadata(&ruta)?;
        ensure!(
            meta.is_file() && meta.permissions().mode() & 0o077 == 0,
            "la base SQLite debe ser un archivo privado con modo 0600"
        );
        let db = Connection::open(&ruta)?;
        db.busy_timeout(Duration::from_secs(30))?;
        db.pragma_update(None, "foreign_keys", "ON")?;
        let modo: String = db.pragma_query_value(None, "journal_mode", |r| r.get(0))?;
        if !modo.eq_ignore_ascii_case("wal") {
            db.pragma_update(None, "journal_mode", "WAL")?;
        }
        db.pragma_update(None, "synchronous", "FULL")?;
        // Límites explícitos de RAM/WAL por conexión: evita crecimiento sin techo en tareas largas.
        db.pragma_update(None, "cache_size", -16_000)?;
        db.pragma_update(None, "temp_store", "MEMORY")?;
        db.pragma_update(None, "wal_autocheckpoint", 1000)?;
        db.pragma_update(None, "journal_size_limit", 33_554_432i64)?;
        let version_actual: i64 = db.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version_actual != 12 {
            let tx = rusqlite::Transaction::new_unchecked(&db, TransactionBehavior::Immediate)?;
            let version: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
            match version {
                0 => tx.execute_batch(include_str!("esquema.sql"))?,
                1 => tx.execute_batch(
                    "ALTER TABLE tareas ADD COLUMN origen TEXT REFERENCES tareas(id);
                     CREATE INDEX IF NOT EXISTS tareas_origen ON tareas(origen);",
                )?,
                2..=12 => {}
                _ => bail!("versión SQLite del harness no compatible ({version})"),
            }
            if version < 3 {
                tx.execute_batch(include_str!("criterios.sql"))?;
            }
            if version < 4 {
                tx.execute_batch(include_str!("memoria.sql"))?;
            }
            if version < 5 {
                tx.execute_batch(include_str!("temporal.sql"))?;
            }
            if version < 6 {
                tx.execute_batch(
                    "ALTER TABLE tareas ADD COLUMN espera_hijo TEXT REFERENCES tareas(id);
                     ALTER TABLE tareas ADD COLUMN espera_hasta INTEGER
                       CHECK((espera_hijo IS NULL)=(espera_hasta IS NULL));",
                )?;
            }
            if version < 7 {
                tx.execute_batch(
                    "ALTER TABLE tareas ADD COLUMN control_pendiente TEXT
                      CHECK(control_pendiente IN ('pausar','cancelar'));",
                )?;
            }
            if version < 8 {
                tx.execute_batch(include_str!("lecciones.sql"))?;
            }
            if version < 9 {
                tx.execute_batch(include_str!("memoria_compacta.sql"))?;
            }
            if version < 10 {
                tx.execute_batch(include_str!("evaluaciones.sql"))?;
            }
            if version < 11 {
                tx.execute_batch(&format!(
                    "CREATE INDEX IF NOT EXISTS eventos_lectura_fijada
                     ON eventos(tarea,id DESC) WHERE {LECTURA_FIJADA};"
                ))?;
            }
            if version < 12 {
                tx.execute_batch(include_str!("checkpoints.sql"))?;
                tx.pragma_update(None, "user_version", 12)?;
            }
            tx.commit()?;
        }
        // `tareas.modelo`: el modelo que corrió cada tarea, para que `conductas --contrastar-modelos` no la
        // atribuya al modelo que el perfil tenga hoy. Columna opcional sin subir `user_version`: un binario
        // anterior sigue abriendo la base y simplemente no la llena.
        let tiene_modelo: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('tareas') WHERE name='modelo')",
            [],
            |r| r.get(0),
        )?;
        if !tiene_modelo {
            db.execute_batch("ALTER TABLE tareas ADD COLUMN modelo TEXT")?;
        }
        Ok(Self { db, ruta })
    }

    /// Ejecuta mantenimiento seguro de SQLite (`wal_checkpoint(TRUNCATE)` + `PRAGMA optimize`)
    /// y devuelve métricas de tamaño, páginas libres y volumen de eventos/tareas.
    pub fn mantener(&self) -> Result<EstadisticasMantenimiento> {
        let (wal_busy, wal_log, wal_checkpointed): (i64, i64, i64) = self
            .db
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .unwrap_or((0, 0, 0));
        let _ = self.db.execute_batch("PRAGMA optimize;");
        let page_count: i64 = self
            .db
            .pragma_query_value(None, "page_count", |r| r.get(0))
            .unwrap_or(0);
        let freelist_count: i64 = self
            .db
            .pragma_query_value(None, "freelist_count", |r| r.get(0))
            .unwrap_or(0);
        let page_size: i64 = self
            .db
            .pragma_query_value(None, "page_size", |r| r.get(0))
            .unwrap_or(4096);
        let eventos_total: i64 = self
            .db
            .query_row("SELECT COUNT(*) FROM eventos", [], |r| r.get(0))
            .unwrap_or(0);
        let tareas_total: i64 = self
            .db
            .query_row("SELECT COUNT(*) FROM tareas", [], |r| r.get(0))
            .unwrap_or(0);
        let db_bytes = fs::metadata(&self.ruta).map(|m| m.len()).unwrap_or(0);
        let mut wal_path = self.ruta.as_os_str().to_os_string();
        wal_path.push("-wal");
        let wal_bytes = fs::metadata(PathBuf::from(wal_path))
            .map(|m| m.len())
            .unwrap_or(0);
        Ok(EstadisticasMantenimiento {
            wal_busy,
            wal_log,
            wal_checkpointed,
            page_count,
            freelist_count,
            page_size,
            db_bytes,
            wal_bytes,
            eventos_total,
            tareas_total,
        })
    }

    /// Lista todos los identificadores de sesiones registradas (para mantenimiento y ciclo diario).
    pub fn listar_sesiones(&self) -> Result<Vec<String>> {
        let mut q = self
            .db
            .prepare("SELECT id FROM sesiones ORDER BY rowid DESC")?;
        let rows = q.query_map([], |r| r.get::<_, String>(0))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Cuenta tareas activas o en cola en la base.
    pub fn tareas_ocupadas(&self) -> Result<usize> {
        let n: i64 = self.db.query_row(
            "SELECT COUNT(*) FROM tareas WHERE estado IN ('activa','en_cola')",
            [],
            |r| r.get(0),
        )?;
        Ok(n.max(0) as usize)
    }

    pub fn crear_raiz(
        &self,
        id: &str,
        proyecto: &Path,
        motor: MotorConfig,
        contexto: usize,
        bash: bool,
        puede_hijos: bool,
    ) -> Result<Perfil> {
        self.crear_raiz_con_opciones(
            id,
            proyecto,
            motor,
            contexto,
            bash,
            puede_hijos,
            OpcionesPerfil::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn crear_raiz_con_opciones(
        &self,
        id: &str,
        proyecto: &Path,
        motor: MotorConfig,
        contexto: usize,
        bash: bool,
        puede_hijos: bool,
        opciones: OpcionesPerfil,
    ) -> Result<Perfil> {
        nombre(id)?;
        motor.validar()?;
        if let Some(rol) = opciones.instrucciones_rol.as_deref() {
            texto_valido(rol, 2048, "rol del perfil")?;
        }
        ensure!(
            (8192..=MAX_BYTES).contains(&contexto),
            "presupuesto de contexto fuera de rango"
        );
        let proyecto = self.carpeta_de_trabajo(proyecto)?;
        let perfil = Perfil {
            id: id.into(),
            padre: None,
            proyecto,
            motor: Some(motor),
            contexto: Some(contexto),
            bash,
            puede_hijos,
            especializacion: None,
            memoria_autonoma: opciones.memoria_autonoma,
            instrucciones_rol: opciones.instrucciones_rol,
        };
        self.insertar_perfil(&perfil)?;
        Ok(perfil)
    }

    fn insertar_perfil(&self, p: &Perfil) -> Result<()> {
        self.db.execute(
            "INSERT INTO perfiles(id,padre,datos) VALUES (?1,?2,?3)",
            params![p.id, p.padre, serde_json::to_string(p)?],
        )?;
        Ok(())
    }

    pub fn perfil(&self, id: &str) -> Result<Perfil> {
        let datos: String = self
            .db
            .query_row("SELECT datos FROM perfiles WHERE id=?1", [id], |r| r.get(0))
            .optional()?
            .with_context(|| format!("perfil inexistente: {id}"))?;
        Ok(serde_json::from_str(&datos)?)
    }

    pub fn linaje(&self, id: &str) -> Result<Vec<Perfil>> {
        let mut perfiles = Vec::new();
        let mut cursor = Some(id.to_owned());
        while let Some(id) = cursor {
            ensure!(
                perfiles.len() < MAX_DEPTH,
                "linaje de perfiles inválido o demasiado profundo"
            );
            let p = self.perfil(&id)?;
            cursor = p.padre.clone();
            perfiles.push(p);
        }
        Ok(perfiles)
    }

    pub fn derivar(
        &self,
        padre: &str,
        id: &str,
        solo_lectura: bool,
        puede_hijos: bool,
    ) -> Result<Perfil> {
        self.derivar_con_opciones(
            padre,
            id,
            solo_lectura,
            puede_hijos,
            OpcionesPerfil::default(),
        )
    }

    pub fn derivar_con_opciones(
        &self,
        padre: &str,
        id: &str,
        solo_lectura: bool,
        puede_hijos: bool,
        opciones: OpcionesPerfil,
    ) -> Result<Perfil> {
        self.derivar_con_especializacion(padre, id, solo_lectura, puede_hijos, None, opciones)
    }

    pub fn crear_especialista_cierre(&self, padre: &str) -> Result<Perfil> {
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let id = format!("{padre}.cierre-verificable");
        let especialista = match self.especialista_cierre(padre)? {
            Some(p) => p,
            None => self.derivar_con_especializacion(
                padre,
                &id,
                false,
                false,
                Some(Especializacion::CierreVerificable),
                OpcionesPerfil::default(),
            )?,
        };
        tx.commit()?;
        Ok(especialista)
    }

    pub(crate) fn especialista_cierre(&self, padre: &str) -> Result<Option<Perfil>> {
        let datos: Option<String> = self
            .db
            .query_row(
                "SELECT datos FROM perfiles WHERE padre=?1 AND id=?2",
                params![padre, format!("{padre}.cierre-verificable")],
                |r| r.get(0),
            )
            .optional()?;
        let perfil = datos
            .as_deref()
            .map(serde_json::from_str::<Perfil>)
            .transpose()?;
        Ok(perfil.filter(|p| p.especializacion == Some(Especializacion::CierreVerificable)))
    }

    fn derivar_con_especializacion(
        &self,
        padre: &str,
        id: &str,
        solo_lectura: bool,
        puede_hijos: bool,
        especializacion: Option<Especializacion>,
        opciones: OpcionesPerfil,
    ) -> Result<Perfil> {
        nombre(id)?;
        if let Some(m) = opciones.motor.as_ref() {
            m.validar()?;
        }
        if let Some(rol) = opciones.instrucciones_rol.as_deref() {
            texto_valido(rol, 2048, "rol del perfil")?;
        }
        let linaje = self.linaje(padre)?;
        ensure!(
            linaje.len() < MAX_DEPTH,
            "se agotó la profundidad del linaje"
        );
        let p = &linaje[0];
        let hijo = Perfil {
            id: id.into(),
            padre: Some(padre.into()),
            proyecto: p.proyecto.clone(),
            motor: opciones.motor,
            contexto: None,
            bash: p.bash && !solo_lectura,
            puede_hijos: p.puede_hijos && puede_hijos,
            especializacion,
            memoria_autonoma: opciones.memoria_autonoma && !solo_lectura,
            instrucciones_rol: opciones.instrucciones_rol,
        };
        self.insertar_perfil(&hijo)?;
        Ok(hijo)
    }

    pub fn derivar_autonomo(&self, padre: &str, alias: &str) -> Result<Perfil> {
        nombre(alias)?;
        ensure!(
            self.perfil(padre)?.puede_hijos,
            "el perfil no habilita crear hijos desde el modelo"
        );
        let id = format!("{padre}.{alias}");
        let existe: bool = self.db.query_row(
            "SELECT EXISTS(SELECT 1 FROM perfiles WHERE id=?1)",
            [&id],
            |r| r.get(0),
        )?;
        if existe {
            let perfil = self.perfil(&id)?;
            ensure!(
                perfil.padre.as_deref() == Some(padre)
                    && !perfil.bash
                    && !perfil.puede_hijos
                    && !perfil.memoria_autonoma,
                "el identificador ya existe con otra política de delegación"
            );
            return Ok(perfil);
        }
        let cantidad: i64 = self.db.query_row(
            "SELECT count(*) FROM perfiles WHERE padre=?1",
            [padre],
            |r| r.get(0),
        )?;
        ensure!(cantidad < 16, "límite de perfiles hijos alcanzado");
        self.derivar(padre, &id, true, false)
    }

    pub fn crear_sesion(&self, perfil: &str, padre: Option<&str>) -> Result<Sesion> {
        let linaje = self.linaje(perfil)?;
        let hasta = if let Some(padre) = padre {
            let s = self.sesion(padre)?;
            ensure!(
                linaje.iter().any(|p| p.id == s.perfil),
                "la sesión está fuera del linaje del perfil"
            );
            ensure!(
                self.linaje_sesion(padre)?.len() < MAX_DEPTH,
                "se agotó la profundidad de sesiones"
            );
            self.db.query_row(
                "SELECT coalesce(max(id),0) FROM eventos WHERE sesion=?1",
                [padre],
                |r| r.get(0),
            )?
        } else {
            0
        };
        let sesion = Sesion {
            id: id_nuevo(),
            perfil: perfil.into(),
            padre: padre.map(str::to_owned),
            hasta,
        };
        self.db.execute(
            "INSERT INTO sesiones(id,perfil,padre,hasta) VALUES(?1,?2,?3,?4)",
            params![sesion.id, sesion.perfil, sesion.padre, sesion.hasta],
        )?;
        Ok(sesion)
    }

    pub fn delegar(
        &self,
        principal: &Tarea,
        alias: &str,
        objetivo: Option<&str>,
    ) -> Result<serde_json::Value> {
        let now = ahora();
        if let Some(objetivo) = objetivo {
            texto_valido(objetivo, 4096, "objetivo hijo")?;
            ensure!(
                principal.limite > now && principal.paso + 1 < principal.max_pasos,
                "la tarea principal agotó su presupuesto"
            );
        }
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let padre = self.sesion(&principal.sesion)?;
        let perfil = self.derivar_autonomo(&padre.perfil, alias)?;
        let huella = hex::encode(Sha256::digest(serde_json::to_vec(&[
            padre.id.as_str(),
            perfil.id.as_str(),
        ])?));
        let sesion_id = &huella[..32];
        if self.sesion(sesion_id).is_err() {
            ensure!(
                self.linaje_sesion(&padre.id)?.len() < MAX_DEPTH,
                "se agotó la profundidad de sesiones"
            );
            let max: i64 = tx.query_row(
                "SELECT coalesce(max(id),0) FROM eventos WHERE sesion=?1",
                [&padre.id],
                |r| r.get(0),
            )?;
            tx.execute(
                "INSERT INTO sesiones(id,perfil,padre,hasta) VALUES(?1,?2,?3,?4)",
                params![sesion_id, perfil.id, padre.id, max],
            )?;
        }
        let mut tarea_hijo = None;
        if let Some(objetivo) = objetivo {
            let huella = hex::encode(Sha256::digest(serde_json::to_vec(&(
                principal.id.as_str(),
                sesion_id,
                objetivo,
            ))?));
            let id = &huella[..32];
            let existe: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM tareas WHERE id=?1)",
                [id],
                |r| r.get(0),
            )?;
            if !existe {
                let hijos: i64 = tx.query_row(
                    "SELECT count(*) FROM tareas WHERE origen=?1",
                    [&principal.id],
                    |r| r.get(0),
                )?;
                ensure!(hijos < 8, "esta tarea agotó su presupuesto de delegación");
                const MAX_HIJOS_ACTIVOS: i64 = 3;
                let activos: i64 = tx.query_row(
                    "SELECT count(*) FROM tareas WHERE origen=?1 AND estado IN ('en_cola','activa','pausada')",
                    [&principal.id],
                    |r| r.get(0),
                )?;
                ensure!(
                    activos < MAX_HIJOS_ACTIVOS,
                    "límite de subagentes simultáneos alcanzado ({MAX_HIJOS_ACTIVOS}); espera a que termine uno antes de delegar otro"
                );
                tx.execute("INSERT INTO tareas(id,sesion,objetivo,estado,max_pasos,max_reintentos,disponible,limite,origen)
                    VALUES (?1,?2,?3,'en_cola',?4,?5,?6,?7,?8)",
                    params![id,sesion_id,objetivo,24.min(principal.max_pasos-principal.paso-1),
                        3.min(principal.max_reintentos),now,principal.limite,principal.id])?;
                registrar(&tx, sesion_id, id, "usuario", objetivo, now)?;
            }
            tarea_hijo = Some(id.to_owned());
        }
        tx.commit()?;
        Ok(serde_json::json!({"perfil":perfil.id,"sesion":sesion_id,"tarea":tarea_hijo}))
    }

    pub fn tarea_delegada(&self, principal: &str, id: &str) -> Result<Tarea> {
        self.db
            .query_row(
                &format!("SELECT {CAMPOS_TAREA} FROM tareas WHERE id=?1 AND origen=?2"),
                [id, principal],
                cargar_tarea,
            )
            .optional()?
            .context("la tarea consultada no fue delegada por esta tarea")
    }

    /// Cantidad de subagentes activos (`en_cola`, `activa`, `pausada`) originados por `principal`.
    pub fn hijos_activos(&self, principal: &str) -> Result<usize> {
        let activos: i64 = self.db.query_row(
            "SELECT count(*) FROM tareas WHERE origen=?1 AND estado IN ('en_cola','activa','pausada')",
            [principal],
            |r| r.get(0),
        )?;
        Ok(usize::try_from(activos.max(0)).unwrap_or(0))
    }

    /// Delega una subtarea a un especialista profundo con perfil derivado (`motor`/LoRA dedicado,
    /// `solo_lectura` y presupuesto propio), respetando el tope estricto de 3 hijos activos simultáneos.
    pub fn delegar_especialista(
        &self,
        principal: &Tarea,
        alias: &str,
        objetivo: &str,
        solo_lectura: bool,
        presupuesto_pasos: u32,
        opciones: OpcionesPerfil,
    ) -> Result<serde_json::Value> {
        nombre(alias)?;
        texto_valido(objetivo, 4096, "objetivo especialista")?;
        let now = ahora();
        ensure!(
            principal.limite > now,
            "la tarea principal agotó su plazo de ejecución"
        );
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let padre = self.sesion(&principal.sesion)?;
        let id_perfil = format!("{}.esp-{alias}", padre.perfil);
        nombre(&id_perfil)?;
        let existe_perfil: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM perfiles WHERE id=?1)",
            [&id_perfil],
            |r| r.get(0),
        )?;
        let perfil_padre = self.perfil(&padre.perfil)?;
        let perfil = if existe_perfil {
            let p = self.perfil(&id_perfil)?;
            ensure!(
                p.padre.as_deref() == Some(padre.perfil.as_str()) && !p.puede_hijos,
                "el perfil de especialista {id_perfil} ya existe con otro linaje"
            );
            // M4: comparar contra permisos atenuados reales (`perfil_padre.bash && !solo_lectura` y
            // `memoria_autonoma`) en vez de `!solo_lectura`, que fallaba en la 2.ª llamada bajo padre sin bash.
            let bash_esperado = perfil_padre.bash && !solo_lectura;
            let mem_esperada = perfil_padre.memoria_autonoma && opciones.memoria_autonoma;
            ensure!(
                p.bash == bash_esperado
                    && p.memoria_autonoma == mem_esperada
                    && p.motor == opciones.motor
                    && p.instrucciones_rol == opciones.instrucciones_rol,
                "el perfil de especialista {id_perfil} ya existe con permisos, motor o rol distintos"
            );
            p
        } else {
            let cantidad: i64 = tx.query_row(
                "SELECT count(*) FROM perfiles WHERE padre=?1",
                [&padre.perfil],
                |r| r.get(0),
            )?;
            ensure!(cantidad < 16, "límite de perfiles hijos alcanzado");
            self.derivar_con_especializacion(
                &padre.perfil,
                &id_perfil,
                solo_lectura,
                false,
                None,
                opciones,
            )?
        };
        let huella_sesion = hex::encode(Sha256::digest(serde_json::to_vec(&[
            padre.id.as_str(),
            perfil.id.as_str(),
        ])?));
        let sesion_id = &huella_sesion[..32];
        if self.sesion(sesion_id).is_err() {
            ensure!(
                self.linaje_sesion(&padre.id)?.len() < MAX_DEPTH,
                "se agotó la profundidad de sesiones"
            );
            let max: i64 = tx.query_row(
                "SELECT coalesce(max(id),0) FROM eventos WHERE sesion=?1",
                [&padre.id],
                |r| r.get(0),
            )?;
            tx.execute(
                "INSERT INTO sesiones(id,perfil,padre,hasta) VALUES(?1,?2,?3,?4)",
                params![sesion_id, perfil.id, padre.id, max],
            )?;
        }
        let huella_tarea = hex::encode(Sha256::digest(serde_json::to_vec(&(
            principal.id.as_str(),
            sesion_id,
            objetivo,
        ))?));
        let id = &huella_tarea[..32];
        let existe_tarea: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM tareas WHERE id=?1)",
            [id],
            |r| r.get(0),
        )?;
        if !existe_tarea {
            let hijos: i64 = tx.query_row(
                "SELECT count(*) FROM tareas WHERE origen=?1",
                [&principal.id],
                |r| r.get(0),
            )?;
            ensure!(hijos < 8, "esta tarea agotó su presupuesto de delegación");
            const MAX_HIJOS_ACTIVOS: i64 = 3;
            let activos: i64 = tx.query_row(
                "SELECT count(*) FROM tareas WHERE origen=?1 AND estado IN ('en_cola','activa','pausada')",
                [&principal.id],
                |r| r.get(0),
            )?;
            ensure!(
                activos < MAX_HIJOS_ACTIVOS,
                "límite de subagentes simultáneos alcanzado ({MAX_HIJOS_ACTIVOS}); espera a que termine uno antes de delegar otro"
            );
            let max_pasos = presupuesto_pasos.clamp(1, 24);
            tx.execute(
                "INSERT INTO tareas(id,sesion,objetivo,estado,max_pasos,max_reintentos,disponible,limite,origen)
                 VALUES (?1,?2,?3,'en_cola',?4,?5,?6,?7,?8)",
                params![
                    id,
                    sesion_id,
                    objetivo,
                    max_pasos,
                    3.min(principal.max_reintentos.max(1)),
                    now,
                    principal.limite,
                    principal.id
                ],
            )?;
            registrar(&tx, sesion_id, id, "usuario", objetivo, now)?;
        }
        tx.commit()?;
        Ok(serde_json::json!({
            "perfil": perfil.id,
            "sesion": sesion_id,
            "tarea": id
        }))
    }

    /// Registra un evento al final del historial de la tarea (sin mutar el prefijo del sistema).
    pub fn registrar_evento_tarea(
        &self,
        sesion: &str,
        tarea: &str,
        tipo: &str,
        contenido: &str,
    ) -> Result<i64> {
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        registrar(&tx, sesion, tarea, tipo, contenido, ahora())?;
        let id = tx.last_insert_rowid();
        tx.commit()?;
        Ok(id)
    }

    /// Anota el modelo con que corre la tarea la primera vez que se le pide un paso (no lo pisa después).
    pub fn anotar_modelo_tarea(&self, tarea: &str, modelo: &str) -> Result<()> {
        self.db.execute(
            "UPDATE tareas SET modelo=?2 WHERE id=?1 AND modelo IS NULL",
            params![tarea, modelo],
        )?;
        Ok(())
    }

    pub fn sesion(&self, id: &str) -> Result<Sesion> {
        self.db
            .query_row(
                "SELECT id,perfil,padre,hasta FROM sesiones WHERE id=?1",
                [id],
                |r| {
                    Ok(Sesion {
                        id: r.get(0)?,
                        perfil: r.get(1)?,
                        padre: r.get(2)?,
                        hasta: r.get(3)?,
                    })
                },
            )
            .optional()?
            .with_context(|| format!("sesión inexistente: {id}"))
    }

    pub fn linaje_sesion(&self, id: &str) -> Result<Vec<(String, i64)>> {
        let mut out = Vec::new();
        let mut cursor = Some(id.to_owned());
        let mut hasta = i64::MAX;
        while let Some(id) = cursor {
            ensure!(out.len() < MAX_DEPTH, "linaje de sesión inválido");
            let s = self.sesion(&id)?;
            out.push((id, hasta));
            cursor = s.padre;
            hasta = s.hasta;
        }
        Ok(out)
    }

    pub(crate) fn consulta_linaje(
        &self,
        sesion: &str,
    ) -> Result<(String, Vec<rusqlite::types::Value>)> {
        use rusqlite::types::Value;
        let rama = self.linaje_sesion(sesion)?;
        let huecos = std::iter::repeat_n("(?,?,?)", rama.len())
            .collect::<Vec<_>>()
            .join(",");
        let valores = rama
            .into_iter()
            .enumerate()
            .flat_map(|(n, (id, hasta))| {
                [
                    Value::Text(id),
                    Value::Integer(hasta),
                    Value::Integer(n as i64),
                ]
            })
            .collect();
        Ok((
            format!("WITH visible(sesion,hasta,profundidad) AS (VALUES {huecos})"),
            valores,
        ))
    }

    pub fn recurso(
        &self,
        perfil: &str,
        tipo: &str,
        clave: &str,
        cuerpo: Option<&str>,
        descripcion: &str,
    ) -> Result<i64> {
        nombre(clave)?;
        ensure!(
            matches!(
                tipo,
                "memoria" | "skill" | "herramienta" | "observacion" | "cuaderno"
            ),
            "tipo de recurso inválido"
        );
        if let Some(cuerpo) = cuerpo {
            texto_valido(cuerpo, if tipo == "skill" { 65_536 } else { 8192 }, tipo)?;
        }
        ensure!(descripcion.len() <= 1024, "descripción excede 1024 bytes");
        let clave_normalizada;
        let clave = if tipo == "observacion" {
            clave_normalizada = clave.to_ascii_lowercase();
            &clave_normalizada
        } else {
            clave
        };
        let rev = self.db.query_row(
            "INSERT INTO recursos(perfil,tipo,clave,revision,cuerpo,descripcion)
             SELECT ?1,?2,?3,coalesce(max(revision),0)+1,?4,?5 FROM recursos
             WHERE perfil=?1 AND tipo=?2 AND clave=?3 RETURNING revision",
            params![perfil, tipo, clave, cuerpo, descripcion],
            |r| r.get(0),
        )?;
        Ok(rev)
    }

    pub fn recursos(&self, perfil: &str, tipo: &str) -> Result<Vec<Recurso>> {
        let mut salida = BTreeMap::new();
        let mut q = self.db.prepare(
            "SELECT perfil,tipo,clave,revision,cuerpo,descripcion FROM recursos r
             WHERE perfil=?1 AND tipo=?2 AND revision=(SELECT max(revision) FROM recursos
                  WHERE perfil=r.perfil AND tipo=r.tipo AND clave=r.clave)",
        )?;
        for p in self.linaje(perfil)? {
            let filas = q.query_map(params![p.id, tipo], |r| {
                Ok(Recurso {
                    perfil: r.get(0)?,
                    tipo: r.get(1)?,
                    clave: r.get(2)?,
                    revision: r.get(3)?,
                    cuerpo: r.get(4)?,
                    descripcion: r.get(5)?,
                })
            })?;
            for fila in filas {
                let r = fila?;
                salida.entry(r.clave.clone()).or_insert(r);
            }
        }
        Ok(salida
            .into_values()
            .filter(|r| r.cuerpo.is_some())
            .collect())
    }

    pub(crate) fn recurso_revision(
        &self,
        perfil: &str,
        tipo: &str,
        clave: &str,
        revision: i64,
    ) -> Result<Option<Recurso>> {
        Ok(self
            .db
            .query_row(
                "SELECT perfil,tipo,clave,revision,cuerpo,descripcion FROM recursos
                 WHERE perfil=?1 AND tipo=?2 AND clave=?3 AND revision=?4",
                params![perfil, tipo, clave, revision],
                |r| {
                    Ok(Recurso {
                        perfil: r.get(0)?,
                        tipo: r.get(1)?,
                        clave: r.get(2)?,
                        revision: r.get(3)?,
                        cuerpo: r.get(4)?,
                        descripcion: r.get(5)?,
                    })
                },
            )
            .optional()?)
    }

    pub fn encolar(
        &self,
        sesion: &str,
        objetivo: &str,
        max_pasos: u32,
        reintentos: u32,
        disponible: i64,
        limite: i64,
    ) -> Result<Tarea> {
        self.encolar_con_criterio(
            sesion,
            objetivo,
            PresupuestoTarea {
                max_pasos,
                reintentos,
                disponible,
                limite,
            },
            None,
        )
    }

    pub fn encolar_con_criterio(
        &self,
        sesion: &str,
        objetivo: &str,
        presupuesto: PresupuestoTarea,
        criterio: Option<&Criterio>,
    ) -> Result<Tarea> {
        let PresupuestoTarea {
            max_pasos,
            reintentos,
            disponible,
            limite,
        } = presupuesto;
        if let Some(c) = criterio {
            c.validar()?;
        }
        texto_valido(objetivo, crate::tipos::MAX_OBJETIVO, "objetivo")?;
        ensure!(
            (1..=50_000).contains(&max_pasos) && reintentos <= 20,
            "límites de pasos/reintentos inválidos"
        );
        let ahora = ahora();
        ensure!(
            limite > disponible.max(ahora) && limite <= ahora + 31 * 86400,
            "plazo inválido, máximo 31 días"
        );
        let id = id_nuevo();
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO tareas(id,sesion,objetivo,estado,max_pasos,max_reintentos,disponible,limite)
            VALUES (?1,?2,?3,'en_cola',?4,?5,?6,?7)", params![id,sesion,objetivo,max_pasos,reintentos,disponible,limite])?;
        if let Some(c) = criterio {
            tx.execute(
                "INSERT INTO criterios(tarea,datos) VALUES (?1,?2)",
                params![id, serde_json::to_string(c)?],
            )?;
        }
        registrar(&tx, sesion, &id, "usuario", objetivo, ahora)?;
        tx.commit()?;
        self.tarea(&id)
    }

    pub fn criterio(&self, tarea: &str) -> Result<Option<Criterio>> {
        let datos: Option<String> = self
            .db
            .query_row("SELECT datos FROM criterios WHERE tarea=?1", [tarea], |r| {
                r.get(0)
            })
            .optional()?;
        Ok(datos.as_deref().map(serde_json::from_str).transpose()?)
    }

    pub fn criterios_pendientes(&self, tarea: &str, respuesta: &str) -> Result<Vec<String>> {
        let Some(c) = self.criterio(tarea)? else {
            return Ok(Vec::new());
        };
        let mut faltantes = self.evidencias_pendientes(tarea, &c)?;
        if !c.acepta(respuesta) {
            faltantes.push("el texto de la respuesta no satisface el criterio".into());
        }
        Ok(faltantes)
    }

    pub(crate) fn evidencias_pendientes(&self, tarea: &str, c: &Criterio) -> Result<Vec<String>> {
        let mut faltantes = Vec::new();
        let mut comprobar = self.db.prepare(
            "SELECT EXISTS(SELECT 1 FROM eventos WHERE tarea=?1 AND tipo=?2
             AND CASE WHEN json_valid(contenido) THEN json_extract(contenido,?3)=?4 ELSE 0 END)",
        )?;
        for nombre in &c.herramientas {
            let existe: bool = comprobar
                .query_row(params![tarea, "herramienta", "$.nombre", nombre], |r| {
                    r.get(0)
                })?;
            if !existe {
                faltantes.push(format!("falta ejecutar {nombre} con éxito en esta tarea"));
            }
        }
        for clave in &c.observaciones {
            let existe: bool = comprobar.query_row(
                params![
                    tarea,
                    "observacion_confirmada",
                    "$.clave",
                    clave.to_ascii_lowercase()
                ],
                |r| r.get(0),
            )?;
            if !existe {
                faltantes.push(format!("falta observar {clave} en esta tarea"));
            }
        }
        Ok(faltantes)
    }

    pub fn tarea(&self, id: &str) -> Result<Tarea> {
        self.db
            .query_row(
                &format!("SELECT {CAMPOS_TAREA} FROM tareas WHERE id=?1"),
                [id],
                cargar_tarea,
            )
            .optional()?
            .with_context(|| format!("tarea inexistente: {id}"))
    }

    pub fn tareas(&self, perfil: &str) -> Result<Vec<Tarea>> {
        let mut stmt = self.db.prepare(&format!(
            "SELECT {CAMPOS_TAREA} FROM tareas WHERE sesion IN (SELECT id FROM sesiones WHERE perfil=?1)
             ORDER BY rowid DESC LIMIT 100"))?;
        Ok(stmt
            .query_map([perfil], cargar_tarea)?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub(crate) fn tareas_perfil_para_exportar(
        &self,
        perfil: &str,
        solo_completas: bool,
    ) -> Result<Vec<Tarea>> {
        let filtro = if solo_completas {
            "estado='completa'"
        } else {
            "estado IN ('completa','fallida')"
        };
        let mut stmt = self.db.prepare(&format!(
            "SELECT {CAMPOS_TAREA} FROM tareas
             WHERE sesion IN (SELECT id FROM sesiones WHERE perfil=?1) AND {filtro}
             ORDER BY rowid ASC"
        ))?;
        Ok(stmt
            .query_map([perfil], cargar_tarea)?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub(crate) fn eventos_tarea(&self, tarea: &str) -> Result<Vec<Evento>> {
        let mut stmt = self.db.prepare(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1 ORDER BY id ASC",
        )?;
        Ok(stmt
            .query_map([tarea], cargar_evento)?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn historial(
        &self,
        sesion: &str,
        consulta: Option<&str>,
        max: usize,
    ) -> Result<Vec<Evento>> {
        ensure!((1..=500).contains(&max), "límite de historial de 1 a 500");
        let (cte, mut valores) = self.consulta_linaje(sesion)?;
        let desde = if let Some(q) = consulta {
            // M10: sanear la consulta FTS5 con `consulta_fts(q)` para que guiones (`foo-bar`),
            // dos puntos (`err:1`) o comillas nunca rompan `eventos_fts MATCH ?`.
            let Some(q_fts) = consulta_fts(q) else {
                return Ok(Vec::new());
            };
            valores.push(rusqlite::types::Value::Text(q_fts));
            "FROM eventos_fts CROSS JOIN eventos e ON e.id=eventos_fts.rowid
             WHERE eventos_fts MATCH ?
               AND EXISTS (SELECT 1 FROM visible v WHERE e.sesion=v.sesion AND e.id<=v.hasta)
             ORDER BY bm25(eventos_fts),e.id DESC"
        } else {
            "FROM eventos e JOIN visible v ON e.sesion=v.sesion AND e.id<=v.hasta
             ORDER BY e.id DESC"
        };
        valores.push(rusqlite::types::Value::Integer(max as i64));
        let mut stmt = self.db.prepare(&format!(
            "{cte} SELECT e.id,e.sesion,e.tarea,e.tipo,e.contenido,e.fecha {desde} LIMIT ?"
        ))?;
        Ok(stmt
            .query_map(rusqlite::params_from_iter(valores), cargar_evento)?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn evento_visible(&self, sesion: &str, id: i64) -> Result<Option<Evento>> {
        let e = self
            .db
            .query_row(
                "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE id=?1",
                [id],
                cargar_evento,
            )
            .optional()?;
        let linaje = self.linaje_sesion(sesion)?;
        Ok(e.filter(|e| {
            linaje
                .iter()
                .any(|(s, limite)| e.sesion == *s && e.id <= *limite)
        }))
    }

    pub fn recientes_tarea(&self, tarea: &str, tipo: &str, tope: usize) -> Result<Vec<Evento>> {
        Ok(self.db.prepare(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1 AND tipo=?2 ORDER BY id DESC LIMIT ?3"
        )?.query_map(params![tarea,tipo,tope], cargar_evento)?.collect::<rusqlite::Result<_>>()?)
    }

    /// Contenido del evento más nuevo de `tipo` que guarda un estado para `modelo` con los pesos `red`.
    pub(crate) fn ultimo_evento_de_modelo(
        &self,
        tipo: &str,
        modelo: &str,
        red: &str,
    ) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row(
                "SELECT contenido FROM eventos WHERE tipo=?1 AND json_extract(contenido,'$.modelo')=?2
                 AND json_extract(contenido,'$.red')=?3 ORDER BY id DESC LIMIT 1",
                params![tipo, modelo, red],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub(crate) fn lecturas_fijadas(&self, tarea: &str) -> Result<Vec<Lectura>> {
        let mut consulta = self.db.prepare(&format!(
            "SELECT json_extract(contenido,'$.lectura') FROM eventos
             WHERE tarea=?1 AND {LECTURA_FIJADA} ORDER BY id DESC"
        ))?;
        let mut filas = consulta.query([tarea])?;
        let mut lecturas = Vec::new();
        while let Some(fila) = filas.next()? {
            let lectura = serde_json::from_str::<Lectura>(fila.get_ref(0)?.as_str()?)?;
            if !lecturas.contains(&lectura) {
                lecturas.push(lectura);
                if lecturas.len() == 4 {
                    break;
                }
            }
        }
        Ok(lecturas)
    }

    pub(crate) fn ultimo_paso(&self, tarea: &str) -> Result<Option<Evento>> {
        Ok(self
            .db
            .query_row(
                "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1
             AND tipo IN ('hito','resultado_hijo','herramienta','fallo_herramienta',
                          'fallo_verificacion','fallo_observacion','error_motor')
             ORDER BY id DESC LIMIT 1",
                [tarea],
                cargar_evento,
            )
            .optional()?)
    }

    pub(crate) fn secuencia_busquedas(&self, tarea: &str) -> Result<Vec<Evento>> {
        let desde = self.db.query_row(
            "SELECT id FROM eventos WHERE tarea=?1 AND (tipo IN ('hito','resultado_hijo') OR
             (tipo='herramienta' AND CASE WHEN json_valid(contenido)
                THEN coalesce(json_extract(contenido,'$.nombre'),'') NOT IN ('buscar','buscar_memoria')
                ELSE 1 END)) ORDER BY id DESC LIMIT 1",
            [tarea], |r| r.get::<_, i64>(0),
        ).optional()?.unwrap_or_default();
        let mut q = self.db.prepare(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1 AND id>?2
             AND tipo IN ('herramienta','fallo_herramienta') AND CASE WHEN json_valid(contenido) THEN
                json_extract(contenido,'$.nombre')=?3 AND
                (tipo='herramienta' OR json_extract(contenido,'$.motivo')='busqueda_estancada') END
             ORDER BY id DESC LIMIT 8",
        )?;
        let mut eventos = Vec::new();
        for nombre in ["buscar", "buscar_memoria"] {
            let filas = q.query_map(params![tarea, desde, nombre], cargar_evento)?;
            eventos.extend(filas.collect::<rusqlite::Result<Vec<_>>>()?);
        }
        eventos.sort_unstable_by_key(|e| e.id);
        Ok(eventos)
    }

    /// Sólo una herramienta exitosa o un hito explícito cambia la secuencia de repetición.
    /// Último evento que puede cortar una cola de lecturas: cualquier paso, fallo o mensaje nuevo.
    pub(crate) fn ultimo_para_cola(&self, tarea: &str) -> Result<Option<Evento>> {
        Ok(self
            .db
            .prepare(
                "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1
             AND tipo IN ('decision','herramienta','fallo_herramienta','hito','usuario',
                          'resultado_hijo','fallo_verificacion','fallo_observacion','error_motor')
             ORDER BY id DESC LIMIT 1",
            )?
            .query_map([tarea], cargar_evento)?
            .next()
            .transpose()?)
    }

    /// Tokens de salida por segundo de motor en las últimas llamadas dominadas por generación (decode).
    pub(crate) fn velocidad_salida(&self, tarea: &str) -> Result<Option<f64>> {
        let (tokens, ms): (Option<f64>, Option<f64>) = self.db.query_row(
            "SELECT SUM(s), SUM(m) FROM (SELECT
               json_extract(contenido,'$.ajuste_modelo.salida_reportada') AS s,
               json_extract(contenido,'$.tiempos.motor_ms') AS m
             FROM eventos WHERE tarea=?1 AND tipo='decision' AND json_valid(contenido)
               AND json_extract(contenido,'$.ajuste_modelo.salida_reportada')>=300
               AND json_extract(contenido,'$.tiempos.motor_ms')>0
               AND (
                 (json_extract(contenido,'$.ajuste_modelo.entrada_cache') IS NOT NULL
                  AND max(0, coalesce(
                        json_extract(contenido,'$.ajuste_modelo.entrada_reportada'),
                        json_extract(contenido,'$.ajuste_modelo.entrada_tokens'),
                        0
                      ) - json_extract(contenido,'$.ajuste_modelo.entrada_cache'))
                      <= json_extract(contenido,'$.ajuste_modelo.salida_reportada') * 4)
                 OR
                 (json_extract(contenido,'$.ajuste_modelo.entrada_cache') IS NULL
                  AND json_extract(contenido,'$.ajuste_modelo.salida_reportada')>=1000)
               )
             ORDER BY id DESC LIMIT 6)",
            [tarea],
            |f| Ok((f.get(0)?, f.get(1)?)),
        )?;
        Ok(match (tokens, ms) {
            (Some(t), Some(m)) if m > 0.0 => Some(t / (m / 1000.0)),
            _ => None,
        })
    }

    /// Primera decisión registrada en la tarea después de `desde_id` (para congelar `messages[0]` sin límite de 64).
    pub(crate) fn primera_decision_desde(
        &self,
        tarea: &str,
        desde_id: i64,
    ) -> Result<Option<Evento>> {
        Ok(self
            .db
            .query_row(
                "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos
                 WHERE tarea=?1 AND tipo='decision' AND id>?2
                 ORDER BY id ASC LIMIT 1",
                params![tarea, desde_id],
                cargar_evento,
            )
            .optional()?)
    }

    /// Cuántos de los últimos pasos de la tarea fueron respuestas cortadas seguidas.
    pub(crate) fn cortes_seguidos(&self, tarea: &str) -> Result<usize> {
        let mut stmt = self.db.prepare(
            "SELECT tipo,contenido FROM eventos WHERE tarea=?1
             AND tipo IN ('herramienta','fallo_herramienta','hito') ORDER BY id DESC LIMIT 16",
        )?;
        let filas = stmt
            .query_map([tarea], |f| {
                Ok((f.get::<_, String>(0)?, f.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(filas
            .iter()
            .take_while(|(tipo, c)| {
                tipo == "fallo_herramienta"
                    && serde_json::from_str::<serde_json::Value>(c)
                        .is_ok_and(|v| v["motivo"] == "respuesta_cortada")
            })
            .count())
    }

    /// Cuántos de los últimos pasos fallaron seguidos sin que la tarea se moviera (`contexto::fallo_que_avanza` corta la cuenta).
    pub(crate) fn fallos_seguidos(&self, tarea: &str) -> Result<usize> {
        let mut stmt = self.db.prepare(
            "SELECT tipo,contenido FROM eventos WHERE tarea=?1
             AND tipo IN ('herramienta','fallo_herramienta','hito') ORDER BY id DESC LIMIT 16",
        )?;
        let filas = stmt
            .query_map([tarea], |f| {
                Ok((f.get::<_, String>(0)?, f.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(filas
            .iter()
            .take_while(|(tipo, c)| {
                tipo == "fallo_herramienta"
                    && !serde_json::from_str(c).is_ok_and(|v| crate::contexto::fallo_que_avanza(&v))
            })
            .count())
    }

    /// IDs de las llamadas con esta huella y este mismo resultado entre los últimos `ventana` pasos de
    /// la tarea, de la más reciente a la más antigua. `campo` es "salida" (llamadas exitosas) o
    /// "error" (fallidas: repetir una edición cuyo texto no aparece también es un ciclo).
    pub(crate) fn repeticiones_iguales(
        &self,
        tarea: &str,
        huella: &str,
        resultado: &str,
        campo: &str,
        ventana: usize,
    ) -> Result<Vec<i64>> {
        let tipo = if campo == "salida" {
            "herramienta"
        } else {
            "fallo_herramienta"
        };
        let forma = crate::trabajador::forma_salida(crate::trabajador::sin_notas(resultado));
        Ok(self
            .ultimos_pasos(tarea, ventana)?
            .into_iter()
            .filter(|e| {
                e.tipo == tipo
                    && serde_json::from_str::<serde_json::Value>(&e.contenido).is_ok_and(|v| {
                        // El resultado guardado puede traer notas del harness: se compara sin ellas,
                        // y sin duraciones ni IDs de hilo, que cambian aunque nada haya cambiado.
                        v["huella"] == huella
                            && v[campo].as_str().is_some_and(|g| {
                                crate::trabajador::forma_salida(crate::trabajador::sin_notas(g))
                                    == forma
                            })
                    })
            })
            .map(|e| e.id)
            .collect())
    }

    /// Fecha del primer evento de la tarea: cuándo empezó a correr su plazo.
    pub(crate) fn inicio_tarea(&self, tarea: &str) -> Result<Option<i64>> {
        Ok(self.db.query_row(
            // Por orden y no la menor fecha: `recuperacion` se anotaba un minuto atrasada, y la consola creía que la tarea
            // era de otro turno (2026-12-14).
            "SELECT (SELECT fecha FROM eventos WHERE tarea=?1 ORDER BY id LIMIT 1)",
            [tarea],
            |f| f.get(0),
        )?)
    }

    /// Los últimos pasos de herramienta (éxito o fallo) de la tarea, del más reciente al más antiguo.
    pub(crate) fn ultimos_pasos(&self, tarea: &str, tope: usize) -> Result<Vec<Evento>> {
        Ok(self
            .db
            .prepare(
                "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1
                 AND tipo IN ('herramienta','fallo_herramienta') ORDER BY id DESC LIMIT ?2",
            )?
            .query_map(rusqlite::params![tarea, tope as i64], cargar_evento)?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// IDs de los pasos de herramienta de la tarea posteriores a `desde`, en orden cronológico.
    pub(crate) fn ids_pasos_tarea(&self, tarea: &str, desde: i64) -> Result<Vec<i64>> {
        Ok(self
            .db
            .prepare(
                "SELECT id FROM eventos WHERE tarea=?1 AND id>?2
                 AND tipo IN ('herramienta','fallo_herramienta') ORDER BY id",
            )?
            .query_map(rusqlite::params![tarea, desde], |f| f.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// Decisiones del tramo actual (`id`, `razonamiento_paso`, `texto_asistente`, `aviso_turno`)
    /// ordenadas por `id`. Permite reconstruir lotes multi-llamada en un solo mensaje `assistant`,
    /// reenviar `reasoning_content` y el aviso del turno anterior sin duplicar datos en los eventos
    /// `herramienta` ni migrar el esquema SQLite (`user_version = 12`).
    /// Los razonamientos de los últimos `tope` pasos de la sesión, del más viejo al más nuevo (vacíos incluidos). El
    /// tope adaptativo los usa desde el primer paso de cada turno: en el proyecto continuo cada turno es una tarea nueva,
    /// y con solo los del tramo el tope de siempre regía justo en los primeros pasos, donde se concentraban los cortes.
    pub(crate) fn razonamientos_de_sesion(&self, sesion: &str, tope: usize) -> Result<Vec<String>> {
        let mut v: Vec<String> = self
            .db
            .prepare(
                "SELECT CASE WHEN json_valid(contenido) THEN json_extract(contenido, '$.razonamiento_paso') END
                 FROM eventos WHERE sesion=?1 AND tipo='decision' ORDER BY id DESC LIMIT ?2",
            )?
            .query_map(rusqlite::params![sesion, tope], |f| {
                f.get::<_, Option<String>>(0)
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect();
        v.reverse();
        Ok(v)
    }

    pub(crate) fn decisiones_del_tramo(
        &self,
        tarea: &str,
        desde: i64,
    ) -> Result<Vec<(i64, Option<String>, Option<String>, Option<String>)>> {
        Ok(self
            .db
            .prepare(
                "SELECT id,
                        CASE WHEN json_valid(contenido) THEN json_extract(contenido, '$.razonamiento_paso') END,
                        CASE WHEN json_valid(contenido) THEN json_extract(contenido, '$.texto_asistente') END,
                        CASE WHEN json_valid(contenido) THEN json_extract(contenido, '$.aviso_turno') END
                 FROM eventos
                 WHERE tarea=?1 AND id>?2 AND tipo='decision'
                 ORDER BY id ASC",
            )?
            .query_map(rusqlite::params![tarea, desde], |f| {
                Ok((f.get(0)?, f.get(1)?, f.get(2)?, f.get(3)?))
            })?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// Indica si existen eventos recuperables por `memoria.buscar` fuera del tramo nativo actual de la
    /// tarea (p. ej. hitos, otras tareas de la sesión o del linaje, o resultados de hijos). Cuando es
    /// `false`, `modo_nativo` filtraría todos los hallazgos y puede omitir E5 sin cambiar un byte del prompt.
    pub(crate) fn hay_archivo_fuera_de_tramo(
        &self,
        sesion: &str,
        tarea: &str,
        ultimo_hito_id: i64,
    ) -> Result<bool> {
        let (cte, mut args) = self.consulta_linaje(sesion)?;
        args.extend([
            rusqlite::types::Value::Text(tarea.to_owned()),
            rusqlite::types::Value::Text(tarea.to_owned()),
            rusqlite::types::Value::Integer(ultimo_hito_id),
        ]);
        let sql = format!(
            "{cte} SELECT EXISTS(
                SELECT 1 FROM visible v JOIN eventos e ON e.sesion=v.sesion AND e.id<=v.hasta
                WHERE {}
                  AND NOT (e.tipo='usuario' AND e.tarea=?)
                  AND NOT (e.tarea=? AND e.id>? AND e.tipo IN ('herramienta','fallo_herramienta'))
            )",
            crate::memoria::EVENTOS
        );
        Ok(self
            .db
            .query_row(&sql, rusqlite::params_from_iter(args), |r| {
                r.get::<_, i64>(0)
            })?
            != 0)
    }

    #[allow(dead_code)]
    pub(crate) fn ultimos_pasos_herramienta(&self, tarea: &str) -> Result<Vec<Evento>> {
        Ok(self
            .db
            .prepare(
                "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1
             AND tipo IN ('herramienta','hito') ORDER BY id DESC LIMIT 2",
            )?
            .query_map([tarea], cargar_evento)?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn reclamar(&mut self, tiempo: i64, vigencia: i64) -> Result<Option<Reserva>> {
        self.reclamar_con_filtro(None, tiempo, vigencia)
    }

    /// Reclama específicamente una tarea concreta por su ID (evita que `servidor.rs` secuestre tareas de otras sesiones).
    pub fn reclamar_tarea(
        &mut self,
        tarea_id: &str,
        tiempo: i64,
        vigencia: i64,
    ) -> Result<Option<Reserva>> {
        self.reclamar_con_filtro(Some(tarea_id), tiempo, vigencia)
    }

    fn reclamar_con_filtro(
        &mut self,
        solo_tarea: Option<&str>,
        tiempo: i64,
        vigencia: i64,
    ) -> Result<Option<Reserva>> {
        ensure!(vigencia > 0, "la reserva debe tener una duración positiva");
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        barrer_en(&tx, tiempo)?;
        let token = id_nuevo();
        let mut tarea = if let Some(id_objetivo) = solo_tarea {
            tx.query_row(
                &format!(
                    "UPDATE tareas SET estado='activa',dueno=?1,lease=?2
              WHERE id=(SELECT t.id FROM tareas t WHERE t.id=?4 AND t.estado='en_cola' AND t.disponible<=?3
              AND NOT EXISTS(SELECT 1 FROM tareas a WHERE a.sesion=t.sesion AND a.estado='activa')
              AND (t.espera_hijo IS NULL OR t.espera_hasta<=?3 OR EXISTS(
                   SELECT 1 FROM tareas hija WHERE hija.id=t.espera_hijo
                   AND hija.estado IN ('completa','fallida','cancelada')))
              LIMIT 1) RETURNING {CAMPOS_TAREA}"
                ),
                params![token, tiempo.saturating_add(vigencia), tiempo, id_objetivo],
                cargar_tarea,
            )
            .optional()?
        } else {
            tx.query_row(
                &format!(
                    "UPDATE tareas SET estado='activa',dueno=?1,lease=?2
              WHERE id=(SELECT t.id FROM tareas t WHERE t.estado='en_cola' AND t.disponible<=?3
              AND NOT EXISTS(SELECT 1 FROM tareas a WHERE a.sesion=t.sesion AND a.estado='activa')
              AND (t.espera_hijo IS NULL OR t.espera_hasta<=?3 OR EXISTS(
                   SELECT 1 FROM tareas hija WHERE hija.id=t.espera_hijo
                   AND hija.estado IN ('completa','fallida','cancelada')))
              ORDER BY t.disponible,t.paso,t.rowid LIMIT 1) RETURNING {CAMPOS_TAREA}"
                ),
                params![token, tiempo.saturating_add(vigencia), tiempo],
                cargar_tarea,
            )
            .optional()?
        };
        if let Some(t) = tarea.as_mut()
            && let Some(hijo) = t.espera_hijo.take()
        {
            let (estado, resultado): (String, Option<String>) = tx.query_row(
                "SELECT estado,resultado FROM tareas WHERE id=?1 AND origen=?2",
                params![hijo, t.id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            let entrega = if matches!(estado.as_str(), "completa" | "fallida" | "cancelada") {
                "resultado_disponible"
            } else {
                "plazo_de_espera_agotado"
            };
            let detalle = serde_json::json!({
              "tarea":hijo,"estado":estado,"entrega":entrega,
              "resultado":resultado.as_deref().map(|s|cortar(s,1800)),
            });
            registrar(
                &tx,
                &t.sesion,
                &t.id,
                "resultado_hijo",
                &detalle.to_string(),
                tiempo,
            )?;
            asegurar_uno(tx.execute(
                "UPDATE tareas SET espera_hijo=NULL,espera_hasta=NULL WHERE id=?1 AND dueno=?2",
                params![t.id, token],
            )?)?;
            t.espera_hasta = None;
        }
        tx.commit()?;
        Ok(tarea.map(|tarea| Reserva { tarea, token }))
    }

    /// Guarda el hito y libera la reserva mientras se espera un descendiente directo.
    pub fn esperar_hijo(
        &self,
        r: &Reserva,
        hija: &str,
        hito: &str,
        max_espera: Option<u32>,
    ) -> Result<()> {
        texto_valido(hito, 4096, "hito")?;
        let now = ahora();
        let hijo = self.tarea_delegada(&r.tarea.id, hija)?;
        ensure!(
            r.tarea.paso + 1 < r.tarea.max_pasos && now < r.tarea.limite - 1,
            "la tarea principal necesita un paso y tiempo para continuar tras la espera"
        );
        ensure!(
            max_espera != Some(0),
            "la espera necesita al menos un segundo"
        );
        let hasta = max_espera
            .map(|s| now.saturating_add(i64::from(s)))
            .unwrap_or(i64::MAX)
            .min(r.tarea.limite - 1)
            .min(hijo.limite);
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        asegurar_uno(tx.execute(
            "UPDATE tareas SET estado='en_cola',paso=paso+1,disponible=?1,pendiente=NULL,
               efecto=0,lease=NULL,dueno=NULL,reintentos=0,resultado=NULL,espera_hijo=?2,espera_hasta=?3
             WHERE id=?4 AND dueno=?5 AND estado='activa' AND lease>?1",
            params![now,hija,hasta,r.tarea.id,r.token])?)?;
        registrar(&tx, &r.tarea.sesion, &r.tarea.id, "hito", hito, now)?;
        registrar(
            &tx,
            &r.tarea.sesion,
            &r.tarea.id,
            "espera_hijo",
            &serde_json::json!({"tarea":hija,"hasta":hasta}).to_string(),
            now,
        )?;
        aplicar_control_pendiente(&tx, &r.tarea.id, &r.tarea.sesion, now)?;
        tx.commit()?;
        Ok(())
    }

    /// Vence las tareas de la consola, para que el próximo barrido las cierre. Solo al arrancar el servidor, que es quien las corre:
    /// si quedó una, es de un proceso que murió. Esperar a que venciera la reserva dejaba la conversación «ocupada» varios minutos, y
    /// una `en_cola` (esperaba al motor) no la retomaba nadie.
    pub fn vencer_reservas_de_la_consola(&self) -> Result<usize> {
        Ok(self.db.execute(
            "UPDATE tareas SET estado='activa',lease=0 WHERE estado IN ('activa','en_cola')
             AND sesion IN (SELECT id FROM sesiones WHERE substr(perfil,1,3)='ui_')",
            [],
        )?)
    }

    /// Recupera las reservas vencidas sin reclamar nada (devuelve cuántas). Antes este barrido solo
    /// corría como efecto secundario de reclamar otra tarea: si el servidor moría a mitad de un paso,
    /// la fila quedaba `activa` hasta que alguien mandara otro mensaje.
    pub fn barrer_vencidas(&mut self, tiempo: i64) -> Result<usize> {
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let n = barrer_en(&tx, tiempo)?;
        tx.commit()?;
        Ok(n)
    }

    /// Alarga la reserva `r` a `ahora + vigencia` (nunca la acorta). Vale aunque ya haya vencido
    /// mientras nadie la haya recuperado: el token de `dueno` es único, así que sigue siendo suya.
    /// `false` si la tarea ya no pertenece a esta reserva.
    pub fn renovar(&self, r: &Reserva, vigencia: i64) -> Result<bool> {
        ensure!(vigencia > 0, "la reserva debe tener una duración positiva");
        Ok(self.db.execute(
            "UPDATE tareas SET lease=MAX(lease,?1) WHERE id=?2 AND dueno=?3 AND estado='activa'",
            params![ahora().saturating_add(vigencia), r.tarea.id, r.token],
        )? == 1)
    }

    /// Si pidieron cancelar esta tarea mientras su paso corre.
    pub fn cancelacion_pedida(&self, id: &str) -> Result<bool> {
        Ok(self.db.query_row(
            "SELECT EXISTS(SELECT 1 FROM tareas WHERE id=?1 AND control_pendiente='cancelar')",
            [id],
            |f| f.get(0),
        )?)
    }

    /// Suelta el paso en curso y aplica el control pendiente (cancelar/pausar) de la reserva `r`.
    pub fn ceder_a_control(&self, r: &Reserva) -> Result<()> {
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let propia: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM tareas WHERE id=?1 AND dueno=?2 AND estado='activa')",
            params![r.tarea.id, r.token],
            |f| f.get(0),
        )?;
        if propia {
            aplicar_control_pendiente(&tx, &r.tarea.id, &r.tarea.sesion, ahora())?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Lo que se pidió antes en la misma sesión, del más viejo al más nuevo (los `n` últimos).
    pub(crate) fn pedidos_anteriores(&self, t: &Tarea, n: usize) -> Result<Vec<String>> {
        let mut stmt = self.db.prepare(
            "SELECT objetivo FROM tareas WHERE sesion=?1 AND origen IS NULL
             AND rowid < (SELECT rowid FROM tareas WHERE id=?2) ORDER BY rowid DESC LIMIT ?3",
        )?;
        let mut pedidos = stmt
            .query_map(params![t.sesion, t.id, n as i64], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<String>>>()?;
        pedidos.reverse();
        Ok(pedidos)
    }

    /// Las revisiones de otras tareas de `modelo` que dejaron alguna regla, de la más nueva a la más vieja.
    pub(crate) fn eventos_con_reglas(
        &self,
        excepto: &str,
        modelo: &str,
        tope: usize,
    ) -> Result<Vec<Evento>> {
        Ok(self.db.prepare(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tipo='revision' AND tarea<>?1
             AND json_extract(contenido,'$.modelo')=?2 AND json_array_length(contenido,'$.reglas')>0 ORDER BY id DESC LIMIT ?3"
        )?.query_map(params![excepto, modelo, tope], cargar_evento)?.collect::<rusqlite::Result<_>>()?)
    }

    /// Cómo pidió la persona que se revisaran los pedidos de la conversación, hasta este: cuántos en privado y cuántos sin elegir.
    pub(crate) fn modos_de_revision(&self, t: &Tarea) -> Result<(u32, u32)> {
        Ok(self.db.query_row(
            "SELECT coalesce(sum(p=1),0), coalesce(sum(p IS NULL),0) FROM (
                SELECT (SELECT json_extract(contenido,'$.privado') FROM eventos
                        WHERE tarea=t.id AND tipo='modo_revision' ORDER BY id DESC LIMIT 1) AS p
                FROM tareas t WHERE t.sesion=?1 AND t.origen IS NULL AND t.rowid <= (SELECT rowid FROM tareas WHERE id=?2))",
            params![t.sesion, t.id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?)
    }

    /// Cierra en `fallida` una tarea `en_cola` cuyo turno ya no tiene tiempo, diciendo por qué.
    /// Antes el servidor la cancelaba, y la consola lo mostraba como «cancelado por el usuario».
    pub fn agotar_plazo(&self, id: &str, sesion: &str, detalle: &str) -> Result<bool> {
        let now = ahora();
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let n = tx.execute(
            "UPDATE tareas SET estado='fallida',resultado=?1,pendiente=NULL,espera_hijo=NULL,
             espera_hasta=NULL WHERE id=?2 AND estado='en_cola'",
            params![cortar(detalle, 2048), id],
        )?;
        if n == 1 {
            registrar(&tx, sesion, id, "agotada", cortar(detalle, 2048), now)?;
        }
        tx.commit()?;
        Ok(n == 1)
    }

    /// Cambia el resultado de una tarea ya `fallida` por uno que informa más (`rescate.rs`). No reabre ni cierra nada.
    pub(crate) fn completar_resultado_fallida(&self, t: &Tarea, texto: &str) -> Result<bool> {
        let texto = cortar(texto, 6000);
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let n = tx.execute(
            "UPDATE tareas SET resultado=?1 WHERE id=?2 AND estado='fallida'",
            params![texto, t.id],
        )?;
        if n == 1 {
            registrar(&tx, &t.sesion, &t.id, "cierre_rescate", texto, ahora())?;
        }
        tx.commit()?;
        Ok(n == 1)
    }

    /// Reencola el paso porque el motor aún no atiende (cargando o reiniciándose), sin gastar un reintento:
    /// el modelo no hizo nada mal. Devuelve `false` sin tocar la tarea si ya esperó `tope` segundos seguidos
    /// o si no queda plazo; ahí corresponde `fallo`.
    pub(crate) fn esperar_motor(
        &self,
        r: &Reserva,
        detalle: &str,
        cada: i64,
        tope: i64,
    ) -> Result<bool> {
        let now = ahora();
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        // La espera en curso empezó en el primer aviso posterior a la última decisión del modelo. Un `error_motor` no la reinicia:
        // con el motor apagado se esperaba el tope dos veces, 6 minutos en total (2026-12-14).
        let desde: Option<i64> = tx.query_row(
            "SELECT MIN(fecha) FROM eventos WHERE tarea=?1 AND tipo='motor_no_disponible' AND id>
             (SELECT COALESCE(MAX(id),0) FROM eventos WHERE tarea=?1 AND tipo='decision')",
            [&r.tarea.id],
            |f| f.get(0),
        )?;
        if now - desde.unwrap_or(now) >= tope || now + cada >= r.tarea.limite {
            return Ok(false);
        }
        asegurar_uno(tx.execute(
            "UPDATE tareas SET estado='en_cola',disponible=?1,pendiente=NULL,efecto=0,lease=NULL,dueno=NULL
             WHERE id=?2 AND dueno=?3 AND estado='activa' AND lease>?4",
            params![now + cada, r.tarea.id, r.token, now],
        )?)?;
        if desde.is_none() {
            registrar(
                &tx,
                &r.tarea.sesion,
                &r.tarea.id,
                "motor_no_disponible",
                cortar(detalle, 500),
                now,
            )?;
        }
        aplicar_control_pendiente(&tx, &r.tarea.id, &r.tarea.sesion, now)?;
        tx.commit()?;
        Ok(true)
    }

    /// La última tarea de `sesion`, en cualquier estado (para que un cliente que perdió la conexión
    /// pueda recuperar el resultado).
    pub fn ultima_tarea_de_sesion(&self, sesion: &str) -> Result<Option<Tarea>> {
        Ok(self
            .db
            .query_row(
                &format!(
                    "SELECT {CAMPOS_TAREA} FROM tareas WHERE sesion=?1 ORDER BY rowid DESC LIMIT 1"
                ),
                [sesion],
                cargar_tarea,
            )
            .optional()?)
    }

    /// Devuelve false si una orden de control detuvo el turno antes de ejecutar la decisión.
    pub fn preparar(
        &self,
        r: &Reserva,
        d: &Decision,
        efecto: bool,
        contexto: &str,
    ) -> Result<bool> {
        let now = ahora();
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let modificado = tx.execute(
            "UPDATE tareas SET pendiente=?1,efecto=?2 WHERE id=?3 AND dueno=?4 AND estado='activa'
             AND lease>?5 AND control_pendiente IS NULL",
            params![serde_json::to_string(d)?, efecto, r.tarea.id, r.token, now],
        )?;
        if modificado == 0 {
            let retenida: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM tareas WHERE id=?1 AND dueno=?2 AND estado='activa'
                 AND lease>?3 AND control_pendiente IS NOT NULL)",
                params![r.tarea.id, r.token, now],
                |r| r.get(0),
            )?;
            ensure!(retenida, "la reserva perdió su vigencia o cambió el estado");
            aplicar_control_pendiente(&tx, &r.tarea.id, &r.tarea.sesion, now)?;
            tx.commit()?;
            return Ok(false);
        }
        asegurar_uno(modificado)?;
        if !contexto.is_empty() {
            registrar(&tx, &r.tarea.sesion, &r.tarea.id, "decision", contexto, now)?;
        }
        tx.commit()?;
        Ok(true)
    }

    pub fn completar(
        &self,
        r: &Reserva,
        tipo: &str,
        contenido: &str,
        finaliza: bool,
        espera: u32,
    ) -> Result<()> {
        self.completar_con_capturas(
            r,
            tipo,
            contenido,
            finaliza,
            espera,
            temporal::Capturas::default(),
        )
    }

    pub(crate) fn completar_con_capturas(
        &self,
        r: &Reserva,
        tipo: &str,
        contenido: &str,
        finaliza: bool,
        espera: u32,
        capturas: temporal::Capturas,
    ) -> Result<()> {
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        if finaliza {
            let faltantes = self.criterios_pendientes(&r.tarea.id, contenido)?;
            ensure!(
                faltantes.is_empty(),
                "criterios pendientes: {}",
                faltantes.join(" · ")
            );
        }
        self.completar_en(
            &tx,
            r,
            PasoGuardado {
                tipo,
                contenido,
                finaliza,
                espera,
                capturas,
            },
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Corre el tope de pasos de la tarea: más lejos si avanza, o hasta el paso que viene si solo queda cerrar. Su plazo no cambia.
    /// `motivo` es por qué se miró: "avance" o "fallos".
    pub(crate) fn mover_tope(&self, r: &Reserva, tope: u32, motivo: &str) -> Result<Reserva> {
        let mut nueva = r.clone();
        nueva.tarea.max_pasos = tope;
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        asegurar_uno(tx.execute(
            "UPDATE tareas SET max_pasos=?1 WHERE id=?2 AND dueno=?3 AND estado='activa'",
            params![tope, r.tarea.id, r.token],
        )?)?;
        let registro = serde_json::json!({"paso": r.tarea.paso, "antes": r.tarea.max_pasos, "max_pasos": tope, "motivo": motivo});
        registrar(
            &tx,
            &r.tarea.sesion,
            &r.tarea.id,
            "tramo",
            &registro.to_string(),
            ahora(),
        )?;
        tx.commit()?;
        Ok(nueva)
    }

    pub(crate) fn cerrar_respuesta(&self, r: &Reserva, respuesta: &str) -> Result<()> {
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let mut faltantes = Vec::new();
        let mut sin_evidencia = false;
        if let Some(c) = self.criterio(&r.tarea.id)? {
            let perfil = self.sesion(&r.tarea.sesion)?.perfil;
            let linaje = self.linaje(&perfil)?;
            let especializado =
                crate::cierre::candidato(self, &linaje, &r.tarea.id)?.is_some_and(|c| c.activo);
            faltantes = crate::cierre::evidencias(self, &r.tarea, &c, especializado)?;
            sin_evidencia = !faltantes.is_empty();
            if !c.acepta(respuesta) {
                faltantes.push("el texto de la respuesta no satisface el criterio".into());
            }
        }
        if faltantes.is_empty() {
            self.completar_en(
                &tx,
                r,
                PasoGuardado {
                    tipo: "respuesta",
                    contenido: respuesta,
                    finaliza: true,
                    espera: 0,
                    capturas: temporal::Capturas::default(),
                },
            )?;
        } else {
            Self::fallo_en(
                &tx,
                r,
                "fallo_verificacion",
                &faltantes.join(" · "),
                sin_evidencia,
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn completar_en(
        &self,
        tx: &rusqlite::Transaction<'_>,
        r: &Reserva,
        guardado: PasoGuardado<'_>,
    ) -> Result<()> {
        let PasoGuardado {
            tipo,
            contenido,
            finaliza,
            espera,
            capturas,
        } = guardado;
        let now = ahora();
        let paso = r.tarea.paso + 1;
        // B15 (2026-12-05): un cierre en el paso de gracia (último paso permitido cuando `paso_gracia` está
        // activa y `max_pasos > 1`) es un resumen final sin compuertas, no una tarea terminada: queda `fallida`
        // con marca `[agotada]` para no entrar en memoria validada ni en ejemplos/lecciones.
        let agotada = finaliza
            && r.tarea.max_pasos > 1
            && crate::mejoras::activa("paso_gracia")
            && paso >= r.tarea.max_pasos;
        let estado = if finaliza && !agotada {
            "completa"
        } else if agotada || paso >= r.tarea.max_pasos || now >= r.tarea.limite {
            "fallida"
        } else {
            "en_cola"
        };
        let causa = if crate::contexto::solo_queda_cerrar(self, &r.tarea)? {
            "se acabó el tiempo".to_owned()
        } else if crate::contexto::demasiados_fallos(self, &r.tarea.id)? {
            "demasiadas llamadas seguidas sin resultado".to_owned()
        } else {
            format!("límite de {} pasos", r.tarea.max_pasos)
        };
        let texto_agotada = format!("[agotada: {causa}; resumen del modelo]\n\n{contenido}");
        let resultado = match estado {
            "completa" => Some(contenido),
            "fallida" if agotada => Some(texto_agotada.as_str()),
            "fallida" => Some("límite de pasos o plazo agotado"),
            _ => None,
        };
        if agotada {
            registrar(
                tx,
                &r.tarea.sesion,
                &r.tarea.id,
                "agotada",
                &format!("{{\"paso\":{paso}}}"),
                now,
            )?;
        }
        asegurar_uno(tx.execute(
            "UPDATE tareas SET estado=?1,paso=?2,disponible=?3,pendiente=NULL,efecto=0,lease=NULL,dueno=NULL,reintentos=0,resultado=?4
             WHERE id=?5 AND dueno=?6 AND estado='activa' AND lease>?7",
            params![estado,paso,now+i64::from(espera),resultado,r.tarea.id,r.token,now])?)?;
        registrar(tx, &r.tarea.sesion, &r.tarea.id, tipo, contenido, now)?;
        let evidencia = tx.last_insert_rowid();
        for c in capturas.datos {
            let desde = c.desde.unwrap_or(now);
            let vigente = temporal::consultar(
                self,
                &r.tarea.sesion,
                &c.clave,
                desde,
                temporal::Conocimiento::default(),
            )?;
            let igual = vigente.hecho.filter(|h| {
                h.valor.as_deref() == Some(&c.valor)
                    && h.asunto == c.asunto
                    && (c.desde.is_none() || h.desde == desde)
            });
            let publicacion = if let Some(h) = igual {
                h.publicacion
            } else {
                temporal::insertar(
                    tx,
                    &r.tarea.sesion,
                    &r.tarea.id,
                    &temporal::NuevoHecho {
                        clave: &c.clave,
                        asunto: &c.asunto,
                        valor: Some(&c.valor),
                        desde,
                        evidencia,
                    },
                    now,
                )?
                .publicacion
            };
            registrar(tx,&r.tarea.sesion,&r.tarea.id,"observacion_confirmada",
                &serde_json::json!({"clave":c.clave,"evidencia":evidencia,"publicacion":publicacion,
                    "perfil_observacion":c.perfil,"revision_observacion":c.revision}).to_string(),now)?;
        }

        if !capturas.errores.is_empty() {
            registrar(
                tx,
                &r.tarea.sesion,
                &r.tarea.id,
                "fallo_observacion",
                &capturas.errores.join("\n"),
                now,
            )?;
        }

        if estado == "completa"
            && let Some(c) = self.criterio(&r.tarea.id)?.filter(|c| c.aprender)
        {
            tx.execute("INSERT INTO ejemplos(id,perfil,tarea,entrada,respuesta)
                SELECT ?1,s.perfil,?2,?3,?4 FROM sesiones s WHERE s.id=?5 AND EXISTS
                (SELECT 1 FROM eventos WHERE tarea=?2 AND tipo IN ('error_motor','fallo_herramienta','fallo_verificacion'))
                ON CONFLICT(perfil,entrada) DO NOTHING",
                params![id_nuevo(),r.tarea.id,r.tarea.objetivo,contenido,r.tarea.sesion])?;
            lecciones::aprender(tx, &r.tarea, &c, evidencia)?;
        }
        aplicar_control_pendiente(tx, &r.tarea.id, &r.tarea.sesion, now)
    }

    pub fn fallo(&self, r: &Reserva, etiqueta: &str, detalle: &str) -> Result<()> {
        self.fallo_explicado(r, etiqueta, detalle, detalle)
    }

    /// Como [`Self::fallo`], con otro texto para la persona si la tarea termina aquí. `detalle` queda en el evento, que lee el modelo.
    pub(crate) fn fallo_explicado(
        &self,
        r: &Reserva,
        etiqueta: &str,
        detalle: &str,
        explicacion: &str,
    ) -> Result<()> {
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        Self::fallo_en(&tx, r, etiqueta, detalle, false)?;
        if explicacion != detalle {
            tx.execute(
                "UPDATE tareas SET resultado=?1 WHERE id=?2 AND estado='fallida'",
                params![cortar(explicacion, 2048), r.tarea.id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn fallo_en(
        tx: &rusqlite::Transaction<'_>,
        r: &Reserva,
        etiqueta: &str,
        detalle: &str,
        sin_evidencia: bool,
    ) -> Result<()> {
        let now = ahora();
        let reintentos = r.tarea.reintentos + 1;
        let espera = 1_i64 << reintentos.min(10);
        let estado = if reintentos <= r.tarea.max_reintentos && now + espera < r.tarea.limite {
            "en_cola"
        } else {
            "fallida"
        };
        asegurar_uno(tx.execute(
            "UPDATE tareas SET estado=?1,reintentos=?2,disponible=?3,pendiente=NULL,efecto=0,lease=NULL,dueno=NULL,resultado=?4
             WHERE id=?5 AND dueno=?6 AND estado='activa' AND lease>?7",
            params![estado,reintentos,now+espera,cortar(detalle,2048),r.tarea.id,r.token,now])?)?;
        registrar(
            tx,
            &r.tarea.sesion,
            &r.tarea.id,
            etiqueta,
            cortar(detalle, 2048),
            now,
        )?;
        if sin_evidencia {
            registrar(
                tx,
                &r.tarea.sesion,
                &r.tarea.id,
                "cierre_sin_evidencia",
                "",
                now,
            )?;
        }
        aplicar_control_pendiente(tx, &r.tarea.id, &r.tarea.sesion, now)
    }

    /// Cierra en `fallida` una tarea que sigue en `activa` cuando su reserva ya no es válida
    /// (p. ej. un paso con una llamada lenta —navegador, motor— superó su arriendo antes de
    /// poder `preparar`/`completar`). A diferencia de `fallo`, no exige que `dueno`/`lease`
    /// coincidan con una reserva concreta —solo que el estado siga `activa`— porque se llama
    /// precisamente cuando esa coincidencia ya falló; sin esto la tarea queda huérfana en
    /// `activa` para siempre (visto 2026-12-11: servidor.rs propagaba el error de `preparar`
    /// con `?` sin marcar la tarea fallida). Si la tarea ya cambió de estado por otra vía, no
    /// hace nada (no hay reserva propia que forzar).
    pub fn fallo_huerfano(
        &self,
        id: &str,
        sesion: &str,
        etiqueta: &str,
        detalle: &str,
    ) -> Result<()> {
        let now = ahora();
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let n = tx.execute(
            "UPDATE tareas SET estado='fallida',disponible=?1,pendiente=NULL,efecto=0,lease=NULL,dueno=NULL,resultado=?2
             WHERE id=?3 AND estado='activa'",
            params![now, cortar(detalle, 2048), id],
        )?;
        if n == 1 {
            registrar(&tx, sesion, id, etiqueta, cortar(detalle, 2048), now)?;
            aplicar_control_pendiente(&tx, id, sesion, now)?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn control(&self, id: &str, accion: &str, revisar: bool) -> Result<()> {
        let now = ahora();
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let t = self.tarea(id)?;
        if t.estado == "activa" && matches!(accion, "pausar" | "cancelar") {
            ensure!(
                !(t.control_pendiente.as_deref() == Some("cancelar") && accion == "pausar"),
                "la cancelación ya está solicitada"
            );
            if t.control_pendiente.as_deref() != Some(accion) {
                asegurar_uno(tx.execute(
                    "UPDATE tareas SET control_pendiente=?1 WHERE id=?2 AND estado='activa'",
                    params![accion, id],
                )?)?;
                registrar(&tx, &t.sesion, id, "control_solicitado", accion, now)?;
            }
            tx.commit()?;
            return Ok(());
        }
        let (nuevo, permitido) = match accion {
            "pausar" => ("pausada", t.estado == "en_cola"),
            "cancelar" => (
                "cancelada",
                matches!(t.estado.as_str(), "en_cola" | "pausada"),
            ),
            "reanudar" => ("en_cola", t.estado == "pausada" && t.limite > now),
            _ => bail!("acción inválida"),
        };
        ensure!(
            permitido,
            "transición no disponible desde {} (un paso activo debe cerrar primero)",
            t.estado
        );
        let efecto: bool =
            tx.query_row("SELECT efecto FROM tareas WHERE id=?1", [id], |r| r.get(0))?;
        ensure!(
            !(efecto && accion == "reanudar" && !revisar),
            "revisa el efecto interrumpido y usa --revisado para continuar"
        );
        asegurar_uno(tx.execute(
            "UPDATE tareas SET estado=?1,disponible=?2,pendiente=CASE WHEN efecto=1 THEN NULL ELSE pendiente END,
             efecto=0,resultado=NULL,
             espera_hijo=CASE WHEN ?1='cancelada' THEN NULL ELSE espera_hijo END,
             espera_hasta=CASE WHEN ?1='cancelada' THEN NULL ELSE espera_hasta END
             WHERE id=?3 AND estado=?4",
            params![nuevo,now,id,t.estado])?)?;
        registrar(&tx, &t.sesion, id, "control", accion, now)?;
        tx.commit()?;
        Ok(())
    }

    /// La carpeta donde va a trabajar el modelo: tiene que existir y no abarcar la carpeta personal ni los datos del harness.
    fn carpeta_de_trabajo(&self, pedida: &Path) -> Result<PathBuf> {
        let carpeta = pedida
            .canonicalize()
            .with_context(|| format!("la carpeta «{}» no existe", pedida.display()))?;
        ensure!(
            carpeta.is_dir() && carpeta.to_str().is_some(),
            "«{}» no es una carpeta",
            carpeta.display()
        );
        let casa = std::env::var_os("HOME").and_then(|h| PathBuf::from(h).canonicalize().ok());
        ensure!(
            carpeta != Path::new("/")
                && casa.as_ref() != Some(&carpeta)
                && !self.ruta.starts_with(&carpeta),
            "«{}» es demasiado amplia: adentro están todos tus archivos. Elige la carpeta del proyecto, por ejemplo ~/ai/trabajo",
            carpeta.display()
        );
        Ok(carpeta)
    }

    /// Garantiza que exista la sesión interactiva `sesion_id` en SQLite sin migrar `user_version = 12`.
    /// Si ya existe y pertenece a un perfil no gestionado (`!ui_*`), se reutiliza intacta.
    /// Si pertenece a `ui_*` y cambió `proyecto` o `motor`, actualiza el perfil validando seguridad.
    pub fn asegurar_sesion_interactiva(
        &self,
        sesion_id: &str,
        proyecto: &Path,
        motor: &MotorConfig,
    ) -> Result<Sesion> {
        ensure!(
            !sesion_id.is_empty()
                && sesion_id.len() <= 64
                && sesion_id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')),
            "id de sesión interactiva inválido"
        );
        motor.validar()?;
        let proyecto = self.carpeta_de_trabajo(proyecto)?;

        let mut perfil_id = if sesion_id.len() <= 60 {
            format!("ui_{sesion_id}")
        } else {
            let h = hex::encode(Sha256::digest(sesion_id.as_bytes()));
            format!("ui_{}_{}", &sesion_id[..44], &h[..12])
        };
        perfil_id.truncate(64);
        let tx = rusqlite::Transaction::new_unchecked(&self.db, TransactionBehavior::Immediate)?;
        let existe_sesion: Option<(String, Option<String>, i64)> = tx
            .query_row(
                "SELECT perfil,padre,hasta FROM sesiones WHERE id=?1",
                [sesion_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        if let Some((perfil, padre, hasta)) = existe_sesion {
            if perfil.starts_with("ui_")
                && let Some(datos_p) = tx
                    .query_row("SELECT datos FROM perfiles WHERE id=?1", [&perfil], |r| {
                        r.get::<_, String>(0)
                    })
                    .optional()?
                && let Ok(mut perf) = serde_json::from_str::<Perfil>(&datos_p)
                && (perf.proyecto != proyecto || perf.motor.as_ref() != Some(motor))
            {
                perf.proyecto = proyecto;
                perf.motor = Some(motor.clone());
                tx.execute(
                    "UPDATE perfiles SET datos=?1 WHERE id=?2",
                    params![serde_json::to_string(&perf)?, perf.id],
                )?;
            }
            tx.commit()?;
            return Ok(Sesion {
                id: sesion_id.to_owned(),
                perfil,
                padre,
                hasta,
            });
        }

        let existe_perfil: Option<String> = tx
            .query_row(
                "SELECT datos FROM perfiles WHERE id=?1",
                [&perfil_id],
                |r| r.get(0),
            )
            .optional()?;
        match existe_perfil {
            Some(datos_p) => {
                if let Ok(mut perf) = serde_json::from_str::<Perfil>(&datos_p)
                    && (perf.proyecto != proyecto || perf.motor.as_ref() != Some(motor))
                {
                    perf.proyecto = proyecto;
                    perf.motor = Some(motor.clone());
                    tx.execute(
                        "UPDATE perfiles SET datos=?1 WHERE id=?2",
                        params![serde_json::to_string(&perf)?, perf.id],
                    )?;
                }
            }
            None => {
                let perf = Perfil {
                    id: perfil_id.clone(),
                    padre: None,
                    proyecto,
                    motor: Some(motor.clone()),
                    contexto: Some(24_000),
                    bash: true,
                    puede_hijos: false,
                    especializacion: None,
                    memoria_autonoma: false,
                    instrucciones_rol: None,
                };
                tx.execute(
                    "INSERT INTO perfiles(id,padre,datos) VALUES(?1,?2,?3)",
                    params![perf.id, perf.padre, serde_json::to_string(&perf)?],
                )?;
            }
        }
        let sesion = Sesion {
            id: sesion_id.to_owned(),
            perfil: perfil_id,
            padre: None,
            hasta: 0,
        };
        tx.execute(
            "INSERT INTO sesiones(id,perfil,padre,hasta) VALUES(?1,?2,?3,?4)",
            params![sesion.id, sesion.perfil, sesion.padre, sesion.hasta],
        )?;
        tx.commit()?;
        Ok(sesion)
    }

    /// Devuelve el ID de la tarea activa (prioritaria) o en cola más reciente de `sesion`.
    pub fn tarea_activa_de_sesion(&self, sesion: &str) -> Result<Option<String>> {
        self.db
            .query_row(
                "SELECT id FROM tareas WHERE sesion=?1 AND estado IN ('activa','en_cola')
                 ORDER BY CASE estado WHEN 'activa' THEN 0 ELSE 1 END, disponible DESC, rowid DESC LIMIT 1",
                [sesion],
                |r| r.get(0),
            )
            .optional()
            .map_err(Into::into)
    }

    /// Devuelve todos los pasos de herramienta del tramo actual en 1 sola consulta SQL (elimina N+1).
    pub fn pasos_tramo(&self, tarea_id: &str, despues_id: i64) -> Result<Vec<Evento>> {
        let mut st = self.db.prepare(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos
             WHERE tarea=?1 AND id>?2 AND tipo IN ('herramienta','fallo_herramienta')
             ORDER BY id ASC",
        )?;
        let mut out = Vec::new();
        for row in st.query_map(params![tarea_id, despues_id], |r| {
            Ok(Evento {
                id: r.get(0)?,
                sesion: r.get(1)?,
                tarea: r.get(2)?,
                tipo: r.get(3)?,
                contenido: r.get(4)?,
                fecha: r.get(5)?,
            })
        })? {
            out.push(row?);
        }
        Ok(out)
    }

    /// Recupera en lote múltiples eventos visibles del linaje de `sesion`, preservando el orden de `ids`.
    pub fn eventos_visibles_por_ids(&self, sesion: &str, ids: &[i64]) -> Result<Vec<Evento>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let linaje: std::collections::HashMap<String, i64> =
            self.linaje_sesion(sesion)?.into_iter().collect();
        let placeholders = (0..ids.len())
            .map(|i| format!("?{}", i + 1))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE id IN ({placeholders})"
        );
        let mut st = self.db.prepare(&sql)?;
        let mut mapa = std::collections::HashMap::with_capacity(ids.len());
        let rows = st.query_map(rusqlite::params_from_iter(ids.iter().copied()), |r| {
            Ok(Evento {
                id: r.get(0)?,
                sesion: r.get(1)?,
                tarea: r.get(2)?,
                tipo: r.get(3)?,
                contenido: r.get(4)?,
                fecha: r.get(5)?,
            })
        })?;
        for row in rows {
            let ev = row?;
            if let Some(&hasta) = linaje.get(&ev.sesion)
                && (hasta == 0 || ev.id <= hasta)
            {
                mapa.insert(ev.id, ev);
            }
        }
        Ok(ids.iter().filter_map(|id| mapa.remove(id)).collect())
    }

    /// Devuelve eventos de una tarea posteriores a `despues_id` en orden cronológico.
    pub fn eventos_tarea_desde(&self, tarea_id: &str, despues_id: i64) -> Result<Vec<Evento>> {
        let mut st = self.db.prepare(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos
             WHERE tarea=?1 AND id>?2 ORDER BY id ASC",
        )?;
        let mut out = Vec::new();
        for row in st.query_map(params![tarea_id, despues_id], |r| {
            Ok(Evento {
                id: r.get(0)?,
                sesion: r.get(1)?,
                tarea: r.get(2)?,
                tipo: r.get(3)?,
                contenido: r.get(4)?,
                fecha: r.get(5)?,
            })
        })? {
            out.push(row?);
        }
        Ok(out)
    }
}

/// Consume la orden en la misma transacción que abre, confirma o recupera un paso.
/// Devuelve a la cola (o a `pausada` si había un efecto a medias) las tareas con la reserva vencida,
/// y cierra las encoladas cuyo plazo pasó. Las de la consola (`ui_*`) se cierran en `fallida`: quien
/// las corría era el turno HTTP que murió, nadie más las va a retomar.
fn barrer_en(tx: &rusqlite::Transaction<'_>, tiempo: i64) -> Result<usize> {
    let recuperadas = {
        let mut q = tx.prepare(
            "UPDATE tareas SET estado=CASE
               WHEN control_pendiente IS NULL AND sesion IN
                    (SELECT id FROM sesiones WHERE substr(perfil,1,3)='ui_') THEN 'fallida'
               WHEN efecto=1 THEN 'pausada' ELSE 'en_cola' END,
             resultado=CASE
               WHEN control_pendiente IS NULL AND sesion IN
                    (SELECT id FROM sesiones WHERE substr(perfil,1,3)='ui_')
                    THEN 'el turno se interrumpió (el servidor se detuvo o perdió el paso): revisa el proyecto y vuelve a pedirlo'
               WHEN efecto=1 THEN 'efecto interrumpido: revisar el proyecto antes de continuar'
               ELSE resultado END,
             lease=NULL,dueno=NULL WHERE estado='activa' AND lease<=?1
             RETURNING id,sesion,estado",
        )?;
        q.query_map([tiempo], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?
    };
    let n = recuperadas.len();
    for (id, sesion, estado) in recuperadas {
        registrar(
            tx,
            &sesion,
            &id,
            "recuperacion",
            &estado,
            tiempo.max(ahora()),
        )?;
        aplicar_control_pendiente(tx, &id, &sesion, tiempo)?;
    }
    tx.execute(
        "UPDATE tareas SET estado='fallida',resultado='plazo agotado',pendiente=NULL,
                          espera_hijo=NULL,espera_hasta=NULL
         WHERE estado='en_cola' AND limite<=?1",
        [tiempo],
    )?;
    Ok(n)
}

fn aplicar_control_pendiente(db: &Connection, id: &str, sesion: &str, fecha: i64) -> Result<()> {
    let (estado, control): (String, Option<String>) = db.query_row(
        "SELECT estado,control_pendiente FROM tareas WHERE id=?1",
        [id],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    let Some(accion) = control else {
        return Ok(());
    };
    let terminal = matches!(estado.as_str(), "completa" | "fallida" | "cancelada");
    let nuevo = if terminal {
        estado.as_str()
    } else if accion == "cancelar" {
        "cancelada"
    } else {
        "pausada"
    };
    asegurar_uno(db.execute(
        "UPDATE tareas SET estado=?1,control_pendiente=NULL,lease=NULL,dueno=NULL,
         pendiente=CASE WHEN ?1='cancelada' THEN NULL ELSE pendiente END,
         espera_hijo=CASE WHEN ?1='cancelada' THEN NULL ELSE espera_hijo END,
         espera_hasta=CASE WHEN ?1='cancelada' THEN NULL ELSE espera_hasta END
         WHERE id=?2",
        params![nuevo, id],
    )?)?;
    registrar(
        db,
        sesion,
        id,
        "control_aplicado",
        &serde_json::json!({"accion":accion,"estado":nuevo,"ya_terminal":terminal}).to_string(),
        fecha,
    )?;
    Ok(())
}

fn cargar_tarea(r: &Row<'_>) -> rusqlite::Result<Tarea> {
    Ok(Tarea {
        id: r.get(0)?,
        sesion: r.get(1)?,
        objetivo: r.get(2)?,
        estado: r.get(3)?,
        paso: r.get(4)?,
        max_pasos: r.get(5)?,
        reintentos: r.get(6)?,
        max_reintentos: r.get(7)?,
        disponible: r.get(8)?,
        limite: r.get(9)?,
        pendiente: r.get(10)?,
        resultado: r.get(11)?,
        espera_hijo: r.get(12)?,
        espera_hasta: r.get(13)?,
        control_pendiente: r.get(14)?,
    })
}

fn cargar_evento(r: &Row<'_>) -> rusqlite::Result<Evento> {
    Ok(Evento {
        id: r.get(0)?,
        sesion: r.get(1)?,
        tarea: r.get(2)?,
        tipo: r.get(3)?,
        contenido: r.get(4)?,
        fecha: r.get(5)?,
    })
}

pub(crate) fn registrar(
    db: &Connection,
    sesion: &str,
    tarea: &str,
    tipo: &str,
    contenido: &str,
    fecha: i64,
) -> Result<()> {
    db.execute(
        "INSERT INTO eventos(sesion,tarea,tipo,contenido,fecha) VALUES(?1,?2,?3,?4,?5)",
        params![
            sesion,
            tarea,
            tipo,
            acotar_evento(contenido, MAX_SALIDA).as_ref(),
            fecha
        ],
    )?;
    Ok(())
}

/// Acota el contenido de un evento a `max` bytes SIN romper el JSON (2026-12-05): antes se cortaba el texto crudo y
/// un `escribir_archivo` de más de 32 KB dejaba el evento con JSON inválido; una lectura estricta posterior tumbaba el
/// worker (LedgerPulse quedó "activa" en el paso 43). Si es JSON, se recortan los textos más largos de adentro con una
/// marca; si no es JSON (o no alcanza), se corta como antes.
pub(crate) fn acotar_evento(contenido: &str, max: usize) -> std::borrow::Cow<'_, str> {
    if contenido.len() <= max {
        return std::borrow::Cow::Borrowed(contenido);
    }
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(contenido) else {
        return std::borrow::Cow::Borrowed(cortar(contenido, max));
    };
    fn mas_largo_sin_cola(v: &mut serde_json::Value) -> Option<&mut serde_json::Value> {
        match v {
            serde_json::Value::String(_) => Some(v),
            serde_json::Value::Array(xs) => xs
                .iter_mut()
                .filter_map(mas_largo_sin_cola)
                .max_by_key(|x| largo(x)),
            serde_json::Value::Object(m) => m
                .iter_mut()
                // P0: jamás truncar código dentro de `en_cola` (se escribe literalmente a disco en el paso siguiente).
                .filter(|(k, _)| k.as_str() != "en_cola")
                .filter_map(|(_, val)| mas_largo_sin_cola(val))
                .max_by_key(|x| largo(x)),
            _ => None,
        }
    }
    fn largo(v: &serde_json::Value) -> usize {
        v.as_str().map_or(0, str::len)
    }
    for _ in 0..32 {
        let texto = v.to_string();
        if texto.len() <= max {
            return std::borrow::Cow::Owned(texto);
        }
        let sobra = texto.len() - max;
        if let Some(hoja) = mas_largo_sin_cola(&mut v)
            && largo(hoja) >= 200
        {
            let actual = hoja.as_str().unwrap_or_default().to_owned();
            let deja = actual
                .len()
                .saturating_sub(sobra + 120)
                .max(actual.len() / 4)
                .min(actual.len() - 100);
            let marca = format!(
                "\n[… recortado por el harness: {} de {} bytes]",
                actual.len() - cortar(&actual, deja).len(),
                actual.len()
            );
            *hoja = serde_json::Value::String(format!("{}{marca}", cortar(&actual, deja)));
            continue;
        }
        // Si lo que excede está en `en_cola`, descartar llamadas del final en vez de corromper archivos en disco.
        let nueva_len = v
            .get_mut("en_cola")
            .and_then(serde_json::Value::as_array_mut)
            .and_then(|arr| {
                if arr.is_empty() {
                    None
                } else {
                    arr.pop();
                    Some(arr.len())
                }
            });
        if let Some(len_cola) = nueva_len {
            if let Some(ord) = v
                .get_mut("orden_argumentos_cola")
                .and_then(serde_json::Value::as_array_mut)
                && ord.len() > len_cola
            {
                ord.truncate(len_cola);
            }
            continue;
        }
        break;
    }
    // Sin un texto largo que recortar (muchos textos cortos, como la foto de `mundo` con 203 casos), cortar el JSON
    // crudo dejaba un evento inválido, y `json_extract` sobre él tumbaba cada turno siguiente (21-12, brazo «mundo»).
    // Queda un evento válido que dice cuánto se perdió.
    std::borrow::Cow::Owned(
        serde_json::json!({"recortado_por_el_harness": contenido.len()}).to_string(),
    )
}

fn asegurar_uno(n: usize) -> Result<()> {
    ensure!(n == 1, "la reserva perdió su vigencia o cambió el estado");
    Ok(())
}

pub(crate) fn terminos(texto: &str) -> Vec<String> {
    let mut vistos = BTreeSet::new();
    texto
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| (3..=60).contains(&t.len()))
        .map(str::to_lowercase)
        .filter(|t| {
            !matches!(
                t.as_str(),
                "para"
                    | "con"
                    | "del"
                    | "que"
                    | "una"
                    | "por"
                    | "este"
                    | "como"
                    | "the"
                    | "and"
                    | "for"
                    | "qué"
                    | "quién"
                    | "quiénes"
                    | "cuál"
                    | "cuáles"
                    | "cómo"
                    | "dónde"
                    | "cuándo"
                    | "cuánto"
                    | "cuántos"
                    | "hay"
                    | "era"
                    | "fue"
                    | "son"
                    | "los"
                    | "las"
                    | "uno"
                    | "sus"
                    | "eso"
                    | "esa"
                    | "ese"
                    | "sobre"
            )
        })
        .filter(|t| vistos.insert(t.clone()))
        .take(20)
        .collect()
}

pub fn consulta_fts(texto: &str) -> Option<String> {
    let palabras = terminos(texto)
        .into_iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>();
    (!palabras.is_empty()).then(|| palabras.join(" OR "))
}

#[cfg(test)]
mod pruebas_acotar_evento {
    use super::acotar_evento;

    #[test]
    fn json_grande_queda_valido_y_bajo_el_tope() {
        let archivo = "fn x() {}\n".repeat(12_000); // ~120 KB, como un escribir_archivo grande
        let ev = serde_json::json!({"nombre":"escribir_archivo","argumentos":{"ruta":"src/http.rs","contenido":archivo},
                                    "huella":"abc","salida":"escrito"}).to_string();
        let r = acotar_evento(&ev, 32_768);
        assert!(r.len() <= 32_768, "{}", r.len());
        let v: serde_json::Value = serde_json::from_str(&r).expect("JSON válido");
        assert_eq!(v["nombre"], "escribir_archivo");
        assert_eq!(v["argumentos"]["ruta"], "src/http.rs");
        assert_eq!(v["salida"], "escrito");
        assert!(
            v["argumentos"]["contenido"]
                .as_str()
                .unwrap()
                .contains("recortado por el harness")
        );
    }

    #[test]
    fn chico_o_no_json_como_antes() {
        assert_eq!(acotar_evento("{\"a\":1}", 32_768), "{\"a\":1}");
        let texto = "ñ".repeat(40_000);
        let r = acotar_evento(&texto, 32_768);
        assert!(r.len() <= 32_768 && r.chars().all(|c| c == 'ñ'));
        // Varios textos grandes: recorta los necesarios y sigue siendo JSON.
        let ev =
            serde_json::json!({"a":"x".repeat(30_000),"b":"y".repeat(30_000),"c":"z"}).to_string();
        let v: serde_json::Value = serde_json::from_str(&acotar_evento(&ev, 32_768)).unwrap();
        assert_eq!(v["c"], "z");
    }

    #[test]
    fn muchos_textos_cortos_quedan_como_json_valido() {
        let casos: serde_json::Map<String, serde_json::Value> = (0..400)
            .map(|i| (format!("caso_{i:03}"), serde_json::json!("m".repeat(150))))
            .collect();
        let ev = serde_json::json!({"proyecto": "pampa", "memoria": {"casos": casos}}).to_string();
        let r = acotar_evento(&ev, 32_768);
        assert!(r.len() <= 32_768);
        let v: serde_json::Value = serde_json::from_str(&r).expect("JSON válido");
        assert_eq!(v["recortado_por_el_harness"], ev.len());
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn la_velocidad_de_salida_ignora_misses_grandes_de_cache_kv() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        let sesion = db.crear_sesion("raiz", None)?;
        let tarea = db.encolar(
            &sesion.id,
            "Compila el módulo",
            20,
            1,
            ahora(),
            ahora() + 600,
        )?;

        let guardar_decision = |ajuste: Value, motor_ms: u64| -> Result<()> {
            let dec = json!({
                "ajuste_modelo": ajuste,
                "tiempos": { "motor_ms": motor_ms }
            })
            .to_string();
            registrar(&db.db, &sesion.id, &tarea.id, "decision", &dec, ahora())
        };

        // Solo un miss grande de caché (45k entrada, 1.6k caché, 447 salida en 110 s): se ignora.
        guardar_decision(
            json!({
                "entrada_reportada": 45000,
                "entrada_cache": 1600,
                "salida_reportada": 447
            }),
            110_000,
        )?;
        assert_eq!(db.velocidad_salida(&tarea.id)?, None);

        // Turno sin telemetría de caché con salida corta (< 1000): tampoco distorsiona la medición.
        guardar_decision(json!({ "salida_reportada": 447 }), 50_000)?;
        assert_eq!(db.velocidad_salida(&tarea.id)?, None);

        // Turno con caché caliente (400 tokens nuevos para 447 de salida en 7 s): ~63.8 tok/s.
        guardar_decision(
            json!({
                "entrada_reportada": 20000,
                "entrada_cache": 19600,
                "salida_reportada": 447
            }),
            7_000,
        )?;
        let vel = db.velocidad_salida(&tarea.id)?.unwrap();
        assert!((vel - (447.0 / 7.0)).abs() < 0.01, "{vel}");

        // Sin telemetría de caché pero salida larga (>= 1000): sí entra al promedio.
        guardar_decision(json!({ "salida_reportada": 1200 }), 20_000)?;
        let vel2 = db.velocidad_salida(&tarea.id)?.unwrap();
        let esperada = (447.0 + 1200.0) / 27.0;
        assert!((vel2 - esperada).abs() < 0.01, "{vel2}");
        Ok(())
    }

    #[test]
    fn fallo_huerfano_cierra_una_tarea_activa_sin_exigir_que_la_reserva_siga_vigente() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        let sesion = db.crear_sesion("raiz", None)?;
        let tarea = db.encolar(&sesion.id, "Tarea de prueba", 20, 1, ahora(), ahora() + 600)?;

        // Se reclama como si fuera a procesar un paso (lo que hace servidor.rs antes de llamar a
        // `procesar_reserva_con_orquestacion`) y luego se simula que esa reserva ya venció mientras
        // el paso corría (p. ej. una llamada lenta al navegador superó el arriendo): justo el caso
        // en el que antes `preparar`/`completar` fallaban con "la reserva perdió su vigencia o
        // cambió el estado" y la tarea quedaba huérfana en `activa` para siempre (visto
        // 2026-12-11, LedgerPulse qwen-hero: 9 horas sin que nadie la cerrara).
        let _r = db
            .reclamar_tarea(&tarea.id, ahora(), 60)?
            .expect("reclamar");
        db.db.execute(
            "UPDATE tareas SET lease=?1 WHERE id=?2",
            params![ahora() - 1, tarea.id],
        )?;

        db.fallo_huerfano(
            &tarea.id,
            &sesion.id,
            "error_motor",
            "la reserva perdió su vigencia o cambió el estado",
        )?;

        let t = db.tarea(&tarea.id)?;
        assert_eq!(t.estado, "fallida");
        assert_eq!(
            t.resultado.as_deref(),
            Some("la reserva perdió su vigencia o cambió el estado")
        );
        let (lease, dueno): (Option<i64>, Option<String>) = db.db.query_row(
            "SELECT lease,dueno FROM tareas WHERE id=?1",
            [&tarea.id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        assert_eq!(lease, None);
        assert_eq!(dueno, None);

        // Si para entonces ya no está `activa` (otra vía ya la resolvió), no hace nada ni se queja:
        // no hay reserva propia que forzar.
        db.fallo_huerfano(&tarea.id, &sesion.id, "error_motor", "otro intento")?;
        let t2 = db.tarea(&tarea.id)?;
        assert_eq!(
            t2.resultado.as_deref(),
            Some("la reserva perdió su vigencia o cambió el estado")
        );
        Ok(())
    }

    #[test]
    fn acotar_evento_no_corrompe_codigo_en_cola_sino_descarta_cola_sobrante() {
        let codigo_a = "fn a() {\n".to_owned() + &"    let x = 1;\n".repeat(400) + "}\n";
        let codigo_b = "fn b() {\n".to_owned() + &"    let y = 2;\n".repeat(400) + "}\n";
        let ev = json!({
            "nombre": "escribir_archivo",
            "argumentos": {"ruta": "a.rs", "contenido": "ok"},
            "salida": "escrito",
            "en_cola": [
                {"accion": "herramienta", "nombre": "escribir_archivo", "argumentos": {"ruta": "m1.rs", "contenido": codigo_a}},
                {"accion": "herramienta", "nombre": "escribir_archivo", "argumentos": {"ruta": "m2.rs", "contenido": codigo_b}},
            ],
            "orden_argumentos_cola": [["ruta", "contenido"], ["ruta", "contenido"]]
        })
        .to_string();
        let acotado = acotar_evento(&ev, 7000);
        let parsed: Value = serde_json::from_str(&acotado).expect("JSON válido tras acotar");
        let cola = parsed["en_cola"].as_array().unwrap();
        assert_eq!(cola.len(), 1, "debe descartar la llamada sobrante al final");
        assert_eq!(
            cola[0]["argumentos"]["contenido"].as_str().unwrap(),
            codigo_a
        );
        assert!(
            !cola[0]["argumentos"]["contenido"]
                .as_str()
                .unwrap()
                .contains("recortado por el harness"),
            "nunca debe inyectar marcas de recorte dentro de código en_cola"
        );
    }
}
