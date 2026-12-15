use crate::{
    motor::{ArtefactoServido, Motor, Solicitud},
    persistencia::Almacen,
    tipos::{MotorConfig, ahora},
};
use anyhow::{Context, Result, ensure};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{Metadata, OpenOptions},
    io::{BufReader, Read},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::Duration,
};

pub struct ArchivosGguf<'a> {
    pub base: &'a Path,
    pub candidata: &'a Path,
    pub max_salida: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenciaGguf {
    pub evaluacion: String,
    pub sha256_base: String,
    pub sha256_candidata: String,
    pub mediciones_reutilizadas: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) sello_candidata: Option<SelloGguf>,
}

#[derive(Clone, Copy)]
pub(super) enum Rol {
    Base,
    Candidata,
}

impl Rol {
    fn nombre(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Candidata => "candidata",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct IdentidadArchivo {
    dev: u64,
    ino: u64,
    largo: u64,
    modificado: (i64, i64),
    cambiado: (i64, i64),
}

impl From<Metadata> for IdentidadArchivo {
    fn from(meta: Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            largo: meta.len(),
            modificado: (meta.mtime(), meta.mtime_nsec()),
            cambiado: (meta.ctime(), meta.ctime_nsec()),
        }
    }
}

struct Archivo {
    ruta: PathBuf,
    identidad: IdentidadArchivo,
    sha256: String,
}

impl Archivo {
    fn abrir(ruta: &Path) -> Result<Self> {
        let ruta = ruta.canonicalize()?;
        let archivo = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&ruta)?;
        let meta = archivo.metadata()?;
        ensure!(
            meta.is_file(),
            "los pesos GGUF deben ser un archivo regular"
        );
        let identidad = IdentidadArchivo::from(meta);
        let mut lector = BufReader::with_capacity(1024 * 1024, archivo);
        let mut cabecera = [0; 4];
        lector.read_exact(&mut cabecera)?;
        ensure!(
            &cabecera == b"GGUF",
            "el archivo de pesos no tiene cabecera GGUF"
        );
        let mut sha = Sha256::new();
        sha.update(cabecera);
        std::io::copy(&mut lector, &mut sha)?;
        let artefacto = Self {
            ruta,
            identidad,
            sha256: hex::encode(sha.finalize()),
        };
        ensure!(
            artefacto.identidad == lector.get_ref().metadata()?.into(),
            "el GGUF cambió al calcular la huella"
        );
        verificar_archivo(&artefacto.ruta, &artefacto.identidad)?;
        Ok(artefacto)
    }
}

fn verificar_archivo(ruta: &Path, identidad: &IdentidadArchivo) -> Result<()> {
    let meta = ruta.symlink_metadata()?;
    ensure!(
        meta.is_file() && identidad == &meta.into(),
        "los pesos GGUF cambiaron desde la comprobación"
    );
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct SelloGguf {
    ruta: PathBuf,
    identidad: IdentidadArchivo,
    activo: ArtefactoServido,
}

impl SelloGguf {
    pub(crate) fn etiqueta_anonima(&self) -> String {
        let nombre = self
            .ruta
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("gguf");
        format!("{nombre}:{}", self.identidad.largo)
    }

    pub(crate) async fn verificar(&self, motor: &dyn Motor, plazo: Duration) -> Result<()> {
        let activo = motor.artefacto_servido(plazo).await?;
        ensure!(
            activo.as_ref() == Some(&self.activo) && self.activo.ruta.canonicalize()? == self.ruta,
            "el servidor cambió de pesos o configuración desde la comprobación"
        );
        verificar_archivo(&self.ruta, &self.identidad)
    }
}

struct Servido {
    sha256: String,
    sello: SelloGguf,
}

impl Servido {
    async fn fijar(ruta: &Path, motor: &dyn Motor, plazo: Duration) -> Result<Self> {
        let activo = motor
            .artefacto_servido(plazo)
            .await?
            .context("el servidor no identifica el GGUF del modelo solicitado")?;
        let ruta = ruta.canonicalize()?;
        ensure!(
            activo.ruta.canonicalize()? == ruta,
            "la ruta servida difiere del archivo GGUF indicado"
        );
        let archivo = tokio::task::spawn_blocking(move || Archivo::abrir(&ruta)).await??;
        Ok(Self {
            sha256: archivo.sha256,
            sello: SelloGguf {
                ruta: archivo.ruta,
                identidad: archivo.identidad,
                activo,
            },
        })
    }
}

pub(super) struct MotoresEvaluados<'a> {
    pub base: (&'a MotorConfig, &'a dyn Motor),
    pub candidata: (&'a MotorConfig, &'a dyn Motor),
}

pub(super) struct Registro {
    base: Servido,
    candidata: Servido,
    evidencia: EvidenciaGguf,
    max_salida: u32,
}

pub(super) struct Medicion<'a> {
    pub rol: Rol,
    pub caso: &'a str,
    pub motor: &'a dyn Motor,
    pub solicitud: Solicitud<'a>,
}

impl Registro {
    pub(super) fn sello(&self, rol: Rol) -> SelloGguf {
        match rol {
            Rol::Base => self.base.sello.clone(),
            Rol::Candidata => self.candidata.sello.clone(),
        }
    }

    pub(super) async fn verificar(
        &self,
        rol: Rol,
        motor: &dyn Motor,
        plazo: Duration,
    ) -> Result<()> {
        let servido = match rol {
            Rol::Base => &self.base,
            Rol::Candidata => &self.candidata,
        };
        servido.sello.verificar(motor, plazo).await
    }

    pub(super) fn id(&self) -> &str {
        &self.evidencia.evaluacion
    }

    pub(super) async fn abrir(
        db: &Almacen,
        perfil: &str,
        motores: &MotoresEvaluados<'_>,
        archivos: ArchivosGguf<'_>,
        huella_casos: &str,
        plazo: Duration,
    ) -> Result<Self> {
        ensure!(
            (64..=4096).contains(&archivos.max_salida),
            "límite de salida GGUF fuera de rango"
        );
        let (base, candidata) = tokio::try_join!(
            Servido::fijar(archivos.base, motores.base.1, plazo),
            Servido::fijar(archivos.candidata, motores.candidata.1, plazo),
        )?;
        ensure!(
            base.sha256 != candidata.sha256,
            "la candidata tiene los mismos pesos que la base"
        );
        let datos = serde_json::json!({
            "contrato": "chat_json_lora_r2_v1",
            "perfil": perfil,
            "casos": huella_casos,
            "max_salida": archivos.max_salida,
            "base": [motores.base.0, base.sha256, base.sello.activo.huella_configuracion],
            "candidata": [motores.candidata.0, candidata.sha256, candidata.sello.activo.huella_configuracion],
        });
        let identidad = serde_json::to_string(&datos)?;
        let id = hex::encode(Sha256::digest(identidad.as_bytes()));
        db.db.execute(
            "INSERT OR IGNORE INTO evaluaciones_gguf(id,perfil,identidad,creada) VALUES (?1,?2,?3,?4)",
            params![id, perfil, identidad, ahora()],
        )?;
        let evidencia = EvidenciaGguf {
            evaluacion: id,
            sha256_base: base.sha256.clone(),
            sha256_candidata: candidata.sha256.clone(),
            mediciones_reutilizadas: 0,
            sello_candidata: Some(candidata.sello.clone()),
        };
        Ok(Self {
            base,
            candidata,
            evidencia,
            max_salida: archivos.max_salida,
        })
    }

    pub(super) async fn medir(
        &mut self,
        db: &Almacen,
        medicion: Medicion<'_>,
        acepta: impl FnOnce(&str) -> bool,
    ) -> Result<bool> {
        let Medicion {
            rol,
            caso,
            motor,
            mut solicitud,
        } = medicion;
        let parametros = params![self.evidencia.evaluacion, caso, rol.nombre()];
        let medir = || -> Result<Option<bool>> {
            Ok(db.db.query_row(
                "SELECT acierto FROM mediciones_gguf WHERE evaluacion=?1 AND caso=?2 AND rol=?3",
                parametros, |r| r.get(0),
            ).optional()?)
        };
        if let Some(acierto) = medir()? {
            self.evidencia.mediciones_reutilizadas += 1;
            return Ok(acierto);
        }
        let servido = match rol {
            Rol::Base => &self.base,
            Rol::Candidata => &self.candidata,
        };
        let plazo = solicitud.plazo;
        solicitud.presupuesto = solicitud.presupuesto.min(self.max_salida / 3);
        servido.sello.verificar(motor, plazo).await?;
        let respuesta =
            tokio::time::timeout(plazo, motor.responder_acotado(solicitud, self.max_salida))
                .await??
                .texto;
        servido.sello.verificar(motor, plazo).await?;
        let acierto = acepta(&respuesta);
        db.db.execute(
            "INSERT OR IGNORE INTO mediciones_gguf(evaluacion,caso,rol,acierto,huella_respuesta)
             VALUES (?1,?2,?3,?4,?5)",
            params![
                self.evidencia.evaluacion,
                caso,
                rol.nombre(),
                acierto,
                hex::encode(Sha256::digest(respuesta.as_bytes()))
            ],
        )?;
        medir()?.context("no se pudo recuperar la medición registrada")
    }

    pub(super) async fn cerrar(
        self,
        motores: &MotoresEvaluados<'_>,
        plazo: Duration,
    ) -> Result<EvidenciaGguf> {
        tokio::try_join!(
            self.base.sello.verificar(motores.base.1, plazo),
            self.candidata.sello.verificar(motores.candidata.1, plazo),
        )?;
        Ok(self.evidencia)
    }
}
