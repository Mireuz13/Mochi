//! Ciclo de calificación supervisable para un perfil y un conjunto de bancos.
use super::{
    ArchivosGguf, Banco, Evaluacion, Evidencia, OpcionesBancoWorker, RenderizadorWorker,
    casos_directos, ejemplos_exportables, escribir_exportacion, evaluar_con_corpus, firma_objetivo,
    va_a_reserva, validar_banco_worker,
};
use crate::{
    contexto::Politica,
    motor::{FabricaMotores, Motores},
    persistencia::Almacen,
    tipos::{MotorConfig, id_nuevo},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    process::{Child, Command},
    time::{Instant, sleep, timeout},
};

const MAX_CASOS: usize = 2_000_000;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub salida: PathBuf,
    pub ciclos_lora: Option<PathBuf>,
    pub python: PathBuf,
    pub base_hf: PathBuf,
    pub base_gguf: PathBuf,
    pub conversor: PathBuf,
    pub llama_server: PathBuf,
    pub casos: PathBuf,
    pub banco_worker: PathBuf,
    #[serde(default)]
    pub ajuste: Ajuste,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ajuste {
    pub min_cambios: usize,
    pub min_reserva: usize,
    pub epocas: u32,
    pub rango: u32,
    pub tasa: f64,
    pub max_tokens: u32,
    pub max_salida: u32,
    pub contexto_servidor: u32,
    pub hilos_servidor: u32,
    pub capas_gpu: u32,
    pub dispositivo: Dispositivo,
    pub plazo_turno_segundos: u64,
    pub plazo_etapa_segundos: u64,
}

impl Default for Ajuste {
    fn default() -> Self {
        Self {
            min_cambios: 8,
            min_reserva: 3,
            epocas: 2,
            rango: 8,
            tasa: 0.0002,
            max_tokens: 2048,
            max_salida: 96,
            contexto_servidor: 4096,
            hilos_servidor: 4,
            capas_gpu: 0,
            dispositivo: Dispositivo::Cpu,
            plazo_turno_segundos: 90,
            plazo_etapa_segundos: 86_400,
        }
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dispositivo {
    Cpu,
    Cuda,
}

impl Dispositivo {
    fn nombre(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

impl Plan {
    pub fn leer(ruta: &Path) -> Result<Self> {
        let mut plan: Self = leer_json(ruta)?;
        let padre = ruta
            .canonicalize()?
            .parent()
            .context("plan sin directorio")?
            .to_owned();
        plan.salida = padre.join(&plan.salida);
        if let Some(path) = &mut plan.ciclos_lora {
            *path = padre.join(&*path);
        }
        plan.python = padre.join(&plan.python); // Conserva el punto de entrada del venv.
        ensure!(plan.python.is_file(), "intérprete Python no encontrado");
        for path in [
            &mut plan.base_hf,
            &mut plan.base_gguf,
            &mut plan.conversor,
            &mut plan.llama_server,
            &mut plan.casos,
            &mut plan.banco_worker,
        ] {
            *path = padre.join(&*path).canonicalize()?;
        }
        ensure!(plan.base_hf.is_dir(), "la base HF debe ser un directorio");
        let a = &plan.ajuste;
        ensure!(
            a.min_cambios > 0
                && a.min_reserva > 0
                && (1..=100).contains(&a.epocas)
                && (1..=256).contains(&a.rango)
                && a.tasa.is_finite()
                && a.tasa > 0.0
                && (128..=131_072).contains(&a.max_tokens)
                && (64..=2048).contains(&a.max_salida)
                && (512..=262_144).contains(&a.contexto_servidor)
                && (1..=128).contains(&a.hilos_servidor)
                && (1..=3600).contains(&a.plazo_turno_segundos)
                && (1..=604_800).contains(&a.plazo_etapa_segundos),
            "parámetros de autoajuste fuera de rango"
        );
        Ok(plan)
    }

    fn sellos(&self) -> Result<String> {
        let mut entradas = BTreeMap::new();
        for p in [
            &self.base_gguf,
            &self.conversor,
            &self.llama_server,
            &self.python,
        ] {
            entradas.insert(p.clone(), metadata_archivo(p)?);
        }
        for dir in [self.base_hf.clone(), self.base_hf.join("chat_templates")] {
            if dir.is_dir() {
                for e in fs::read_dir(dir)? {
                    let p = e?.path();
                    if p.is_file() {
                        entradas.insert(p.clone(), metadata_archivo(&p)?);
                    }
                }
            }
        }
        firma_json(&entradas)
    }
}

type Familias = BTreeMap<String, String>;

#[derive(Default, Serialize, Deserialize)]
struct Estado {
    anterior: Option<Version>,
    pendiente: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Version {
    familias: Familias,
    #[serde(default)]
    reserva_sha256: String,
    bancos: [String; 2],
    archivos_base: String,
    motor: MotorConfig,
}

#[derive(Serialize, Deserialize)]
struct EntradaFijada {
    version: Version,
    datos_sha256: String,
    puerto: u16,
    entrada_worker: usize,
}

#[derive(Serialize, Deserialize)]
struct CicloLora {
    ciclo: PathBuf,
    candidata: PathBuf,
    dictamen: PathBuf,
    aprobada: bool,
}

#[derive(Serialize, Deserialize)]
struct Conversion {
    pesos_sha256: String,
    ciclo: PathBuf,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Informe {
    pub estado: String,
    pub cambios: usize,
    pub entrenamiento: usize,
    pub reserva: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corrida: Option<PathBuf>,
}

pub struct Coordinador {
    plan: Plan,
    perfil: String,
    directorio: PathBuf,
    politica: Politica,
    bloqueo: File,
}

impl Drop for Coordinador {
    /// Cerrar el archivo no basta: un proceso recién lanzado por otro hilo conserva una copia hasta su `exec`.
    fn drop(&mut self) {
        let _ = self.bloqueo.unlock();
    }
}

impl Coordinador {
    pub fn abrir(db: &Almacen, perfil: &str, plan: Plan, politica: Politica) -> Result<Self> {
        db.perfil(perfil)?;
        fs::create_dir_all(&plan.salida)?;
        let dir = plan.salida.canonicalize()?;
        let id = firma_json(&(1, db.ruta(), perfil, &plan))?;
        let directorio = dir.join(id);
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        match builder.create(&directorio) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        let meta = directorio.symlink_metadata()?;
        ensure!(
            meta.is_dir() && meta.permissions().mode() & 0o077 == 0,
            "el directorio de campaña debe ser privado"
        );
        let bloqueo = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(directorio.join(".lock"))?;
        bloqueo
            .try_lock()
            .map_err(|e| anyhow::anyhow!("hay otro coordinador para esta campaña: {e}"))?;
        Ok(Self {
            plan,
            perfil: perfil.into(),
            directorio,
            politica,
            bloqueo,
        })
    }

    pub async fn avanzar(&self, db: &Almacen) -> Result<Informe> {
        let ruta = self.directorio.join("estado.json");
        let mut estado: Estado = leer_opcional(&ruta)?.unwrap_or_default();
        let dir = if let Some(pendiente) = &estado.pendiente {
            ensure!(
                pendiente.len() == 32 && pendiente.bytes().all(|x| x.is_ascii_hexdigit()),
                "id de autoajuste inválido"
            );
            self.directorio.join(pendiente)
        } else {
            let (motor, contexto) = self.base(db)?;
            let ejemplos = ejemplos_exportables(db, &self.perfil, false, true)?;
            let (familias, reservadas) = resumen(&ejemplos)?;
            let reserva = reservadas.len();
            let reserva_sha256 = firma_json(&reservadas)?;
            let n = familias.len();
            let cambios = cambios(&familias, estado.anterior.as_ref().map(|p| &p.familias));
            let directo = casos(&self.plan.casos)?;
            let worker = casos(&self.plan.banco_worker)?;
            let bancos = [sha(&directo), sha(&worker)];
            let archivos_base = self.plan.sellos()?;
            let entorno_nuevo = estado.anterior.as_ref().is_some_and(|p| {
                p.bancos != bancos
                    || p.archivos_base != archivos_base
                    || p.motor != motor
                    || p.reserva_sha256 != reserva_sha256
            });
            if n == 0
                || reserva < self.plan.ajuste.min_reserva
                || (cambios < self.plan.ajuste.min_cambios && !entorno_nuevo)
            {
                return Ok(Informe {
                    estado: if cambios == 0 && !entorno_nuevo && estado.anterior.is_some() {
                        "sin_novedades"
                    } else {
                        "espera"
                    }
                    .into(),
                    cambios,
                    entrenamiento: n,
                    reserva,
                    corrida: None,
                });
            }
            ensure!(
                matches!(
                    motor,
                    MotorConfig::Local { .. } | MotorConfig::Polystrata { .. }
                ),
                "autoajuste requiere un motor base GGUF local"
            );
            let firmas = familias.keys().cloned().collect::<BTreeSet<_>>();
            casos_directos(std::str::from_utf8(&directo)?, &firmas)?;
            validar_banco_worker(&Banco::desde(std::str::from_utf8(&worker)?)?, &firmas)?;
            let preparado = tempfile::tempdir_in(&self.directorio)?;
            let id = id_nuevo();
            let dir = self.directorio.join(&id);
            let render = RenderizadorWorker::nuevo(contexto, self.politica.clone(), motor.clone())?;
            let datos = preparado.path().join("datos.jsonl");
            escribir_exportacion(&ejemplos, &datos, Some((&render, true)))?;
            escribir(&preparado.path().join("directos.jsonl"), &directo)?;
            escribir(&preparado.path().join("worker.jsonl"), &worker)?;
            let fijos = EntradaFijada {
                version: Version {
                    familias,
                    reserva_sha256,
                    bancos,
                    archivos_base,
                    motor,
                },
                datos_sha256: sha_archivo(&datos)?,
                puerto: puerto_disponible()?,
                entrada_worker: reserva,
            };
            guardar(&preparado.path().join("entrada.json"), &fijos)?;
            fs::rename(preparado.path(), &dir)?;
            File::open(&self.directorio)?.sync_all()?;
            estado.pendiente = Some(id);
            guardar(&ruta, &estado)?;
            dir
        };

        let mut entrada: EntradaFijada = leer_json(&dir.join("entrada.json"))?;
        let finalizado = dir.join("resultado.json");
        let salida = if let Some(preexistente) = leer_opcional::<Informe>(&finalizado)? {
            preexistente
        } else {
            let cambios = cambios(
                &entrada.version.familias,
                estado.anterior.as_ref().map(|p| &p.familias),
            );
            let tipo = self.ejecutar(db, &dir, &mut entrada).await?;
            let informe = Informe {
                estado: tipo.into(),
                cambios,
                entrenamiento: entrada.version.familias.len(),
                reserva: entrada.entrada_worker,
                corrida: Some(dir.clone()),
            };
            guardar(&finalizado, &informe)?;
            informe
        };
        estado.anterior = Some(entrada.version);
        estado.pendiente = None;
        guardar(&ruta, &estado)?;
        Ok(salida)
    }

    fn base(&self, db: &Almacen) -> Result<(MotorConfig, usize)> {
        let linaje = db.linaje(&self.perfil)?;
        let motor = linaje
            .iter()
            .find_map(|p| p.motor.clone())
            .context("perfil sin motor")?;
        let bytes = linaje
            .iter()
            .find_map(|p| p.contexto)
            .context("perfil sin presupuesto de contexto")?;
        Ok((motor, bytes))
    }

    async fn ejecutar(
        &self,
        db: &Almacen,
        dir: &Path,
        entrada: &mut EntradaFijada,
    ) -> Result<&'static str> {
        if self.base(db)?.0 != entrada.version.motor
            || self.plan.sellos()? != entrada.version.archivos_base
        {
            return Ok("base_cambio");
        }
        ensure!(
            matches!(
                entrada.version.motor,
                MotorConfig::Local { .. } | MotorConfig::Polystrata { .. }
            ),
            "autoajuste requiere un motor base GGUF local"
        );
        let datos = dir.join("datos.jsonl");
        let directo = dir.join("directos.jsonl");
        let worker = dir.join("worker.jsonl");
        ensure!(
            sha_archivo(&datos)? == entrada.datos_sha256
                && sha_archivo(&directo)? == entrada.version.bancos[0]
                && sha_archivo(&worker)? == entrada.version.bancos[1],
            "cambiaron los datos de una corrida fijada"
        );
        let etapa = dir.join("entrenamiento.json");
        let ciclo = if let Some(recibo) = leer_opcional::<CicloLora>(&etapa)? {
            // Revalida las huellas de un ciclo ya entrenado antes de reutilizar sus pesos.
            self.entrenar(dir, Some(&recibo.ciclo)).await?
        } else {
            let generado = self.entrenar(dir, None).await?;
            guardar(&etapa, &generado)?;
            generado
        };
        if !ciclo.aprobada {
            return Ok("rechazada_reserva");
        }
        let gguf = dir.join("candidata.gguf");
        self.convertir(dir, &gguf, &ciclo).await?;
        if self.base(db)?.0 != entrada.version.motor
            || self.plan.sellos()? != entrada.version.archivos_base
        {
            return Ok("base_cambio");
        }
        let eval = dir.join("evaluacion.json");
        let evidencia = if let Some(evidencia) = leer_opcional::<Evidencia>(&eval)? {
            evidencia
        } else {
            if TcpListener::bind(("127.0.0.1", entrada.puerto)).is_err() {
                entrada.puerto = puerto_disponible()?;
                guardar(&dir.join("entrada.json"), entrada)?;
            }
            let motor = MotorConfig::Local {
                url: format!("http://127.0.0.1:{}/v1", entrada.puerto),
                modelo: "candidata".into(),
            };
            let mut servidor = self.servidor(dir, &gguf, entrada.puerto).await?;
            let opciones = Evaluacion {
                perfil: &self.perfil,
                candidata: motor,
                casos: &directo,
                plazo: Duration::from_secs(self.plan.ajuste.plazo_turno_segundos),
                promover: false,
                gguf: Some(ArchivosGguf {
                    base: &self.plan.base_gguf,
                    candidata: &gguf,
                    max_salida: self.plan.ajuste.max_salida,
                }),
                banco_worker: Some(OpcionesBancoWorker {
                    casos: &worker,
                    politica: self.politica.clone(),
                }),
            };
            let firmas = entrada
                .version
                .familias
                .keys()
                .cloned()
                .collect::<BTreeSet<_>>();
            let medida = evaluar_con_corpus(db, &Motores, opciones, Some(&firmas)).await;
            if servidor.try_wait()?.is_none() {
                servidor.kill().await?;
            }
            let evidencia = medida?;
            guardar(&eval, &evidencia)?;
            evidencia
        };
        if self.base(db)?.0 != entrada.version.motor
            || self.plan.sellos()? != entrada.version.archivos_base
        {
            return Ok("base_cambio");
        }
        Ok(if evidencia.aprobada {
            "calificada"
        } else {
            "rechazada_worker"
        })
    }

    async fn entrenar(&self, dir: &Path, reanudar: Option<&Path>) -> Result<CicloLora> {
        let scripts = tempfile::tempdir()?;
        let entrenador = scripts.path().join("lora.py");
        fs::write(&entrenador, include_bytes!("../../scripts/lora.py"))?;
        fs::write(
            scripts.path().join("lora_ciclo.py"),
            include_bytes!("../../scripts/lora_ciclo.py"),
        )?;
        let mut cmd = Command::new(&self.plan.python);
        cmd.arg(entrenador);
        let a = &self.plan.ajuste;
        if matches!(a.dispositivo, Dispositivo::Cpu) {
            cmd.env("CUDA_VISIBLE_DEVICES", "");
        }
        if let Some(ciclo) = reanudar {
            cmd.arg("reanudar-ciclo").arg("--ciclo").arg(ciclo);
        } else {
            let por_defecto = self.directorio.join("ciclos");
            cmd.arg("ciclo")
                .arg("--base")
                .arg(&self.plan.base_hf)
                .arg("--datos")
                .arg(dir.join("datos.jsonl"))
                .arg("--salida")
                .arg(self.plan.ciclos_lora.as_ref().unwrap_or(&por_defecto))
                .args([
                    "--formato",
                    "worker",
                    "--evaluar-reserva",
                    "--dispositivo",
                    a.dispositivo.nombre(),
                ])
                .args(["--modulos", "q_proj", "k_proj", "v_proj", "o_proj"])
                .arg("--epocas")
                .arg(a.epocas.to_string())
                .arg("--rango")
                .arg(a.rango.to_string())
                .arg("--tasa")
                .arg(a.tasa.to_string())
                .arg("--max-tokens")
                .arg(a.max_tokens.to_string())
                .arg("--max-generacion")
                .arg(a.max_salida.to_string())
                .arg("--min-reserva")
                .arg(a.min_reserva.to_string());
        }
        let log = dir.join("entrenamiento.log");
        correr(cmd, &log, a.plazo_etapa_segundos).await?;
        let mut resultado = None;
        for linea in BufReader::new(File::open(log)?).lines() {
            if let Ok(recibo) = serde_json::from_str::<CicloLora>(&linea?) {
                resultado = Some(recibo);
            }
        }
        resultado.context("el ciclo LoRA no devolvió su dictamen")
    }

    async fn convertir(&self, dir: &Path, gguf: &Path, ciclo: &CicloLora) -> Result<()> {
        let recibo = dir.join("conversion.json");
        if let Some(r) = leer_opcional::<Conversion>(&recibo)? {
            ensure!(
                r.ciclo == ciclo.ciclo && sha_archivo(gguf)? == r.pesos_sha256,
                "la publicación GGUF cambió"
            );
            return Ok(());
        }
        let temporal = tempfile::NamedTempFile::new_in(dir)?;
        let mut cmd = Command::new(&self.plan.python);
        cmd.env("CUDA_VISIBLE_DEVICES", "")
            .arg(&self.plan.conversor)
            .arg(&ciclo.candidata)
            .arg("--outfile")
            .arg(temporal.path())
            .args(["--outtype", "f16"]);
        correr(
            cmd,
            &dir.join("conversion.log"),
            self.plan.ajuste.plazo_etapa_segundos,
        )
        .await?;
        ensure!(
            temporal.as_file().metadata()?.len() > 4,
            "la conversión GGUF quedó vacía"
        );
        let mut cabecera = [0; 4];
        File::open(temporal.path())?.read_exact(&mut cabecera)?;
        ensure!(
            &cabecera == b"GGUF",
            "la conversión produjo un archivo sin cabecera GGUF"
        );
        temporal.as_file().sync_all()?;
        let pesos_sha256 = sha_archivo(temporal.path())?;
        temporal.persist(gguf)?;
        guardar(
            &recibo,
            &Conversion {
                pesos_sha256,
                ciclo: ciclo.ciclo.clone(),
            },
        )
    }

    async fn servidor(&self, dir: &Path, gguf: &Path, puerto: u16) -> Result<Child> {
        let log = dir.join("servidor.log");
        let a = &self.plan.ajuste;
        let mut cmd = Command::new(&self.plan.llama_server);
        if a.capas_gpu == 0 {
            cmd.env("CUDA_VISIBLE_DEVICES", "");
        }
        cmd.arg("-m")
            .arg(gguf)
            .args(["--alias", "candidata", "--host", "127.0.0.1"])
            .arg("--port")
            .arg(puerto.to_string())
            .arg("--n-gpu-layers")
            .arg(a.capas_gpu.to_string())
            .arg("--ctx-size")
            .arg(a.contexto_servidor.to_string())
            .arg("--threads")
            .arg(a.hilos_servidor.to_string())
            .arg("--threads-batch")
            .arg(a.hilos_servidor.to_string())
            .args([
                "--parallel",
                "1",
                "--no-warmup",
                "--no-webui",
                "--no-context-shift",
                "--jinja",
            ]);
        let mut proceso = procesar(cmd, &log)?;
        let config = MotorConfig::Local {
            url: format!("http://127.0.0.1:{puerto}/v1"),
            modelo: "candidata".into(),
        };
        let motor = Motores.crear(&config)?;
        let fin = Instant::now() + Duration::from_secs(180);
        while Instant::now() < fin {
            ensure!(
                proceso.try_wait()?.is_none(),
                "terminó el servidor candidato, consulta {}",
                log.display()
            );
            if let Ok(Some(artefacto)) = motor.artefacto_servido(Duration::from_secs(2)).await
                && artefacto.ruta.canonicalize()? == gguf
            {
                return Ok(proceso);
            }
            sleep(Duration::from_millis(200)).await;
        }
        bail!("el servidor candidato no cargó los pesos dentro del plazo");
    }
}

fn resumen(ejemplos: &[super::Ejemplo]) -> Result<(Familias, Familias)> {
    let mut familias = Familias::new();
    let mut reserva = Familias::new();
    for e in ejemplos {
        let grupo = if va_a_reserva(&e.entrada) {
            &mut reserva
        } else {
            &mut familias
        };
        let nuevo = sha(e.respuesta.as_bytes());
        ensure!(
            grupo
                .insert(firma_objetivo(&e.entrada), nuevo.clone())
                .is_none_or(|otro| otro == nuevo),
            "hay más de una corrección para el mismo objetivo normalizado"
        );
    }
    Ok((familias, reserva))
}

fn cambios(actual: &Familias, anterior: Option<&Familias>) -> usize {
    let Some(anterior) = anterior else {
        return actual.len();
    };
    actual
        .iter()
        .filter(|(id, h)| anterior.get(*id) != Some(*h))
        .count()
        + anterior
            .keys()
            .filter(|id| !actual.contains_key(*id))
            .count()
}

fn casos(ruta: &Path) -> Result<Vec<u8>> {
    let archivo = File::open(ruta)?;
    ensure!(
        archivo.metadata()?.is_file(),
        "el banco debe ser un archivo regular"
    );
    let mut datos = Vec::new();
    archivo.take(MAX_CASOS as u64 + 1).read_to_end(&mut datos)?;
    ensure!(
        !datos.is_empty() && datos.len() <= MAX_CASOS,
        "banco vacío o demasiado grande"
    );
    Ok(datos)
}

fn metadata_archivo(ruta: &Path) -> Result<(u64, u64, u64, i64, i64)> {
    let m = ruta.metadata()?;
    ensure!(m.is_file(), "recurso del plan inválido: {}", ruta.display());
    Ok((m.dev(), m.ino(), m.len(), m.ctime(), m.ctime_nsec()))
}

fn sha(datos: &[u8]) -> String {
    hex::encode(Sha256::digest(datos))
}
fn firma_json<T: Serialize>(datos: &T) -> Result<String> {
    Ok(sha(&serde_json::to_vec(datos)?))
}

fn sha_archivo(ruta: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(
        &mut BufReader::with_capacity(1024 * 1024, File::open(ruta)?),
        &mut hash,
    )?;
    Ok(hex::encode(hash.finalize()))
}

fn leer_opcional<T: DeserializeOwned>(ruta: &Path) -> Result<Option<T>> {
    match fs::read(ruta) {
        Ok(bytes) => Ok(Some(
            serde_json::from_slice(&bytes).with_context(|| format!("leer {}", ruta.display()))?,
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn leer_json<T: DeserializeOwned>(ruta: &Path) -> Result<T> {
    leer_opcional(ruta)?.with_context(|| format!("falta {}", ruta.display()))
}

fn escribir(ruta: &Path, datos: &[u8]) -> Result<()> {
    let dir = ruta.parent().context("archivo sin directorio")?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(datos)?;
    temp.as_file().sync_all()?;
    temp.persist(ruta)?;
    File::open(dir)?.sync_all()?;
    Ok(())
}

fn guardar<T: Serialize>(ruta: &Path, datos: &T) -> Result<()> {
    escribir(ruta, &serde_json::to_vec_pretty(datos)?)
}

fn puerto_disponible() -> Result<u16> {
    Ok(TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port())
}

fn procesar(mut cmd: Command, log: &Path) -> Result<Child> {
    let out = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(log)?;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(out.try_clone()?))
        .stderr(Stdio::from(out))
        .kill_on_drop(true);
    let padre = std::process::id() as i32;
    // Solo syscalls entre fork y exec. Si cae el coordinador se libera el proceso de esta etapa.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) == -1 {
                return Err(io::Error::last_os_error());
            }
            if libc::getppid() != padre {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
    Ok(cmd.spawn()?)
}

async fn correr(cmd: Command, log: &Path, segundos: u64) -> Result<()> {
    let mut hijo = procesar(cmd, log)?;
    let estado = timeout(Duration::from_secs(segundos), hijo.wait()).await;
    match estado {
        Ok(r) => ensure!(r?.success(), "falló la etapa, consulta {}", log.display()),
        Err(_) => {
            hijo.kill().await?;
            bail!("venció el plazo de la etapa, consulta {}", log.display());
        }
    }
    Ok(())
}
