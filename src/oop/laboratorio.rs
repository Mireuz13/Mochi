//! Laboratorio efímero de exploración y depuración (`Sistema 0` + sub-contexto aislado).
//!
//! Resuelve el ciclo *"probar en un entorno aislado sin manchar el contexto principal ni el árbol
//! real → promover o escribir la solución limpia y optimizada en forma real"*:
//!
//! 1. **Entorno efímero en disco dentro de `$HOME/.cache/harness-vivo/lab`:**
//!    - Compatible al 100 % con `aislamiento::comando` (`bwrap --unshare-all`, que exige que el
//!      proyecto esté dentro de `$HOME`).
//!    - Copia únicamente los archivos fuente regulares (excluye `.git/`, `target/`, `node_modules/`,
//!      `__pycache__/`, `.venv/`, symlinks y rutas protegidas como `.env`, `*.key`, `*.pem`) y
//!      calcula simultáneamente un manifiesto base SHA-256 de cada archivo.
//!    - Se elimina automáticamente al caer (`Drop` de `TempDir`).
//! 2. **Sub-contexto completamente aislado (`lab.sqlite` efímero):**
//!    - El sub-contexto corre sobre su propia base SQLite temporal (cero migración sobre
//!      `user_version = 12` del padre, cero contención de locks, cero contaminación en FTS5,
//!      `experiencia`, `temporal` ni en el prefijo KV del contexto principal).
//!    - Al padre solo vuelve un [`InformeLaboratorio`] compacto (`resumen`, `diff_compacto`,
//!      archivos cambiados, residuos de debug y salida de verificación): los N intentos fallidos
//!      de compilación/depuración desaparecen con el sub-contexto.
//! 3. **Tres modos de promoción ([`ModoPromocion`]):**
//!    - `SoloInforme`: explora, depura y verifica; devuelve el diagnóstico y diff mínimo para que
//!      el contexto principal escriba la solución final optimizada sin ruido previo.
//!    - `PromoverSiVerde`: exige compuertas *fail-closed* antes de tocar el proyecto real:
//!      (a) verificación verde en `bwrap`, (b) anti-TOCTOU SHA-256 contra ediciones concurrentes
//!      en el árbol real, (c) cero escapes de ruta/symlinks/rutas protegidas, (d) cero residuos
//!      de debug si `rechazar_residuos_debug = true`, (e) cero contaminación externa no corroborada,
//!      y (f) escritura atómica con checkpoints y rollback total ante cualquier fallo.
//!    - `LimpiarYPromover`: tras lograr pruebas en verde, guarda un snapshot verde y ejecuta hasta
//!      2 pasos breves de limpieza/optimización dentro del mismo laboratorio efímero; re-verifica
//!      en `bwrap` y promueve la versión optimizada si sigue verde (o revierte automáticamente al
//!      snapshot verde verificado si la limpieza rompió algo).

use crate::{
    aislamiento, checkpoints,
    contexto::Politica,
    herramientas,
    motor::FabricaMotores,
    oop::{Herramienta, OrigenEvidencia},
    persistencia::Almacen,
    tipos::{MotorConfig, Tarea, ahora, cortar},
    trabajador::{Trabajador, con_toolchains},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tempfile::TempDir;
use tokio::{process::Command, time::timeout};

/// Límites duros de tamaño para clonar un proyecto en el laboratorio efímero.
const MAX_ARCHIVOS_LAB: usize = 10_000;
const MAX_BYTES_LAB: u64 = 128 * 1024 * 1024;
const MAX_ARCHIVO_PROMOCION_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DIFF_COMPACTO_BYTES: usize = 4096;
const MAX_SALIDA_VERIFICACION_BYTES: usize = 1600;
const PASOS_LIMPIEZA_OPTIMIZACION: u32 = 2;

const DIRECTORIOS_OMITIDOS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".harness-lab",
];

/// Cómo se entregan al proyecto real los hallazgos del laboratorio efímero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModoPromocion {
    /// Solo devuelve diagnóstico destilado + diff verificado; el contexto principal escribe la solución real.
    #[default]
    SoloInforme,
    /// Promueve atómicamente al proyecto real si la verificación pasa verde y cumple todas las compuertas.
    PromoverSiVerde,
    /// Tras lograr verde, corre una pasada corta de limpieza/optimización en el mismo lab antes de promover.
    LimpiarYPromover,
}

/// Petición para lanzar una corrida exploratoria o de depuración en el laboratorio efímero.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolicitudLaboratorio {
    pub objetivo: String,
    pub verificacion: Option<String>,
    pub modo: ModoPromocion,
    pub max_pasos: u32,
    pub plazo_segundos: u64,
    pub rechazar_residuos_debug: bool,
}

impl SolicitudLaboratorio {
    pub fn nueva(objetivo: impl Into<String>) -> Self {
        Self {
            objetivo: objetivo.into(),
            verificacion: None,
            modo: ModoPromocion::SoloInforme,
            max_pasos: 6,
            plazo_segundos: 90,
            rechazar_residuos_debug: true,
        }
    }

    pub fn con_verificacion(mut self, cmd: impl Into<String>) -> Self {
        self.verificacion = Some(cmd.into());
        self
    }

    pub fn con_modo(mut self, modo: ModoPromocion) -> Self {
        self.modo = modo;
        self
    }

    pub fn con_limites(mut self, max_pasos: u32, plazo_segundos: u64) -> Self {
        self.max_pasos = max_pasos.clamp(2, 12);
        self.plazo_segundos = plazo_segundos.clamp(10, 180);
        self
    }

    pub fn con_rechazar_residuos_debug(mut self, rechazar: bool) -> Self {
        self.rechazar_residuos_debug = rechazar;
        self
    }

    pub fn desde_json(args: &Value) -> Result<Self> {
        let objetivo = args
            .get("objetivo")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("falta 'objetivo' para ensayar_en_laboratorio")?
            .to_owned();
        ensure!(
            objetivo.len() <= 4096,
            "'objetivo' excede 4096 bytes en ensayar_en_laboratorio"
        );
        let verificacion = args
            .get("verificacion")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if let Some(v) = &verificacion {
            ensure!(v.len() <= 2048, "'verificacion' excede 2048 bytes");
        }
        let promover = args
            .get("promover")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let optimizar = args
            .get("optimizar")
            .and_then(Value::as_bool)
            .unwrap_or(promover);
        let modo = match (promover, optimizar) {
            (false, _) => ModoPromocion::SoloInforme,
            (true, false) => ModoPromocion::PromoverSiVerde,
            (true, true) => ModoPromocion::LimpiarYPromover,
        };
        let max_pasos = args
            .get("max_pasos")
            .and_then(Value::as_u64)
            .map_or(6, |n| (n as u32).clamp(2, 12));
        let plazo_segundos = args
            .get("plazo_segundos")
            .and_then(Value::as_u64)
            .map_or(90, |n| n.clamp(10, 180));
        let rechazar_residuos_debug = args
            .get("rechazar_residuos_debug")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        Ok(Self {
            objetivo,
            verificacion,
            modo,
            max_pasos,
            plazo_segundos,
            rechazar_residuos_debug,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstadoArchivoCambio {
    Agregado,
    Modificado,
    Eliminado,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchivoCambiado {
    pub ruta: String,
    pub estado: EstadoArchivoCambio,
    pub lineas_agregadas: usize,
    pub lineas_eliminadas: usize,
}

/// Cambio detectado dentro del clon efímero respecto al manifiesto base SHA-256.
#[derive(Debug, Clone)]
pub struct CambiosLaboratorio {
    pub archivos: Vec<ArchivoCambiado>,
    pub residuos_debug: Vec<String>,
    pub diff_compacto: String,
}

impl CambiosLaboratorio {
    pub fn vacio(&self) -> bool {
        self.archivos.is_empty()
    }
}

/// Informe destilado que vuelve al contexto principal (descartando el ruido intermedio del lab).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InformeLaboratorio {
    pub resuelto: bool,
    pub verificacion_ok: bool,
    pub promovido: bool,
    pub optimizado: bool,
    pub modo: ModoPromocion,
    pub pasos_usados: u32,
    pub duracion_ms: u128,
    pub resumen_modelo: String,
    pub salida_verificacion: String,
    pub archivos: Vec<ArchivoCambiado>,
    pub residuos_debug: Vec<String>,
    pub diff_compacto: String,
    pub motivo_no_promocion: Option<String>,
}

impl InformeLaboratorio {
    /// Formato compacto de alta señal listo para inyectarse en la cola del contexto principal.
    pub fn a_texto_para_modelo(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "[LABORATORIO EFÍMERO · modo={:?} · resuelto={} · verificacion_ok={} · promovido={} · optimizado={} · pasos={} · {} ms]\n",
            self.modo,
            self.resuelto,
            self.verificacion_ok,
            self.promovido,
            self.optimizado,
            self.pasos_usados,
            self.duracion_ms
        ));
        if !self.resumen_modelo.trim().is_empty() {
            out.push_str("Diagnóstico / solución destilada:\n");
            out.push_str(cortar(self.resumen_modelo.trim(), 1200));
            out.push('\n');
        }
        if !self.archivos.is_empty() {
            out.push_str("Archivos tocados en el laboratorio:\n");
            for a in &self.archivos {
                out.push_str(&format!(
                    "- {:?} {} (+{} / -{})\n",
                    a.estado, a.ruta, a.lineas_agregadas, a.lineas_eliminadas
                ));
            }
        }
        if !self.residuos_debug.is_empty() {
            out.push_str("Residuos de depuración detectados:\n");
            for r in self.residuos_debug.iter().take(8) {
                out.push_str(&format!("- {r}\n"));
            }
        }
        if let Some(motivo) = &self.motivo_no_promocion {
            out.push_str(&format!("Promoción omitida/bloqueada: {motivo}\n"));
        }
        if !self.salida_verificacion.trim().is_empty() {
            out.push_str("Verificación en bwrap:\n");
            out.push_str(cortar(self.salida_verificacion.trim(), 900));
            out.push('\n');
        }
        if !self.promovido && !self.diff_compacto.trim().is_empty() {
            out.push_str("Diff mínimo verificado (el árbol real NO fue modificado todavía):\n");
            out.push_str(cortar(&self.diff_compacto, MAX_DIFF_COMPACTO_BYTES));
            out.push('\n');
        }
        out
    }
}

/// Resultado de ejecutar un sub-contexto sobre un [`EntornoLabEfimero`].
#[derive(Debug, Clone)]
pub struct ResultadoSubcontexto {
    pub completado: bool,
    pub pasos_usados: u32,
    pub resumen: String,
    pub contaminado_externo: bool,
}

/// Contrato polimórfico OOP para ejecutar el sub-contexto efímero sobre el directorio clonado.
pub trait EjecutorSubcontexto: Send + Sync {
    fn ejecutar<'a>(
        &'a self,
        entorno: &'a EntornoLabEfimero,
        instruccion: &'a str,
        max_pasos: u32,
        plazo: Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ResultadoSubcontexto>> + 'a>>;
}

/// Ejecutor real que levanta un [`Trabajador`] sobre `lab.sqlite` efímero (sin recursión y sin
/// tocar la base SQLite ni la caché KV del padre).
pub struct EjecutorTrabajadorEfimero {
    fabrica: Arc<dyn FabricaMotores>,
    motor_cfg: MotorConfig,
    limite_contexto: usize,
}

impl EjecutorTrabajadorEfimero {
    pub fn nuevo(
        fabrica: Arc<dyn FabricaMotores>,
        motor_cfg: MotorConfig,
        limite_contexto: usize,
    ) -> Self {
        Self {
            fabrica,
            motor_cfg,
            limite_contexto: limite_contexto.max(4096),
        }
    }
}

impl EjecutorSubcontexto for EjecutorTrabajadorEfimero {
    fn ejecutar<'a>(
        &'a self,
        entorno: &'a EntornoLabEfimero,
        instruccion: &'a str,
        max_pasos: u32,
        plazo: Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ResultadoSubcontexto>> + 'a>>
    {
        let fabrica = Arc::clone(&self.fabrica);
        let motor_cfg = self.motor_cfg.clone();
        let limite_ctx = self.limite_contexto;
        let db_path = entorno.db_path().to_path_buf();
        let proyecto = entorno.proyecto_dir().to_path_buf();
        let prompt = instruccion.to_owned();
        Box::pin(async move {
            let mut db_lab = Almacen::abrir(&db_path)?;
            let perfil_id = "lab_efimero";
            if db_lab.perfil(perfil_id).is_err() {
                db_lab.crear_raiz(perfil_id, &proyecto, motor_cfg, limite_ctx, true, false)?;
            }
            let sesion = db_lab.crear_sesion(perfil_id, None)?.id;
            let now = ahora();
            let tarea = db_lab.encolar(
                &sesion,
                &prompt,
                max_pasos.clamp(1, 12),
                0,
                now,
                now + plazo.as_secs().max(10) as i64,
            )?;
            let politica = Politica::nueva(None, 50)?;
            let worker = Trabajador::nuevo(fabrica, politica, plazo)?.en_laboratorio(true);
            let inicio_sub = Instant::now();
            let mut final_t = tarea;
            let tope_iter = max_pasos.clamp(1, 12).saturating_add(4);
            for _ in 0..tope_iter {
                let resto = plazo.saturating_sub(inicio_sub.elapsed());
                if resto < Duration::from_secs(2) {
                    break;
                }
                match tokio::time::timeout(resto, Box::pin(worker.procesar_uno(&mut db_lab))).await
                {
                    Ok(Ok(Some(t_act))) => {
                        let terminada = matches!(
                            t_act.estado.as_str(),
                            "completa" | "fallida" | "cancelada" | "agotada"
                        );
                        final_t = t_act;
                        if terminada {
                            break;
                        }
                    }
                    Ok(Ok(None)) => break,
                    Ok(Err(e)) => return Err(e),
                    Err(_) => break,
                }
            }

            // Comprobar si algún evento del sub-contexto introdujo procedencia externa no confiable.
            let contaminado_externo = db_lab
                .historial(&sesion, None, 256)?
                .iter()
                .any(|e| OrigenEvidencia::desde_evento(&e.tipo, &e.contenido).es_externo());

            let completado = final_t.estado == "completa";
            let resumen = final_t.resultado.clone().unwrap_or_default();
            Ok(ResultadoSubcontexto {
                completado,
                pasos_usados: final_t.paso,
                resumen: cortar(&resumen, 2000).to_owned(),
                contaminado_externo,
            })
        })
    }
}

/// Clon aislado en disco + manifiesto base SHA-256 + `lab.sqlite` temporal (limpieza RAII al caer).
pub struct EntornoLabEfimero {
    _tmp: TempDir,
    origen: PathBuf,
    proyecto_dir: PathBuf,
    db_path: PathBuf,
    manifiesto_base: BTreeMap<String, (u64, String)>,
    contenido_base: BTreeMap<String, Vec<u8>>,
}

impl EntornoLabEfimero {
    /// Prepara un entorno temporal dentro de `$HOME/.cache/harness-vivo/lab` (para compatibilidad
    /// estricta con `aislamiento::carpeta_valida` / `bwrap --unshare-all`).
    pub fn preparar(origen: &Path) -> Result<Self> {
        let raiz_labs = directorio_raiz_labs(origen)?;
        Self::preparar_en(origen, &raiz_labs)
    }

    /// Variante con carpeta base explícita (útil para pruebas deterministas y políticas personalizadas).
    pub fn preparar_en(origen: &Path, raiz_labs: &Path) -> Result<Self> {
        ensure!(
            origen.is_dir(),
            "el proyecto origen del laboratorio no es un directorio: {}",
            origen.display()
        );
        let origen_canon = origen
            .canonicalize()
            .with_context(|| format!("no se pudo resolver proyecto origen {}", origen.display()))?;
        fs::create_dir_all(raiz_labs).with_context(|| {
            format!(
                "no se pudo crear carpeta raíz de laboratorios {}",
                raiz_labs.display()
            )
        })?;
        let tmp = tempfile::Builder::new()
            .prefix("lab-")
            .tempdir_in(raiz_labs)
            .context("no se pudo crear directorio efímero de laboratorio")?;
        let proyecto_dir = tmp.path().join("proyecto");
        fs::create_dir_all(&proyecto_dir)?;
        let mut manifiesto_base = BTreeMap::new();
        let mut contenido_base = BTreeMap::new();
        let mut archivos = 0usize;
        let mut bytes = 0u64;
        copiar_fuente_y_manifiesto(
            &origen_canon,
            &origen_canon,
            &proyecto_dir,
            &mut manifiesto_base,
            &mut contenido_base,
            &mut archivos,
            &mut bytes,
        )?;
        let db_path = tmp.path().join("lab.sqlite");
        Ok(Self {
            _tmp: tmp,
            origen: origen_canon,
            proyecto_dir,
            db_path,
            manifiesto_base,
            contenido_base,
        })
    }

    pub fn origen(&self) -> &Path {
        &self.origen
    }

    pub fn proyecto_dir(&self) -> &Path {
        &self.proyecto_dir
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn archivos_base(&self) -> usize {
        self.manifiesto_base.len()
    }

    /// Captura un snapshot en memoria del estado actual del clon (para rollback interno en `LimpiarYPromover`).
    pub fn capturar_snapshot(&self) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut snap = BTreeMap::new();
        recolectar_archivos_lab(&self.proyecto_dir, &self.proyecto_dir, &mut snap)?;
        Ok(snap)
    }

    /// Restaura el clon exacto al snapshot guardado (borrando archivos nuevos no presentes en el snapshot).
    pub fn restaurar_snapshot(&self, snap: &BTreeMap<String, Vec<u8>>) -> Result<()> {
        let actual = self.capturar_snapshot()?;
        for rel in actual.keys() {
            if !snap.contains_key(rel) {
                let p = destino_seguro(&self.proyecto_dir, rel)?;
                let _ = fs::remove_file(p);
            }
        }
        for (rel, datos) in snap {
            let p = destino_seguro(&self.proyecto_dir, rel)?;
            if let Some(padre) = p.parent() {
                fs::create_dir_all(padre)?;
            }
            fs::write(p, datos)?;
        }
        Ok(())
    }

    /// Ejecuta el comando de verificación estrictamente dentro de `bwrap --unshare-all` (fail-closed).
    pub async fn verificar_en_bwrap(
        &self,
        comando: &str,
        plazo: Duration,
    ) -> Result<(bool, String)> {
        let cwd = self
            .proyecto_dir
            .to_str()
            .context("ruta del laboratorio no UTF-8")?
            .to_owned();
        // Evita falsos verdes por caché `.pyc` cuando la pasada de limpieza reescribe un `.py`
        // con el mismo tamaño dentro del mismo segundo que la verificación anterior.
        let cmd_str = format!("export PYTHONDONTWRITEBYTECODE=1; {comando}");
        let (argv, entorno) =
            tokio::task::spawn_blocking(move || aislamiento::comando(&cmd_str, &cwd, None))
                .await
                .context("falló hilo de preparación de aislamiento")?
                .map_err(|(_, msg)| anyhow::anyhow!("aislamiento bwrap no disponible: {msg}"))?;
        let argv = con_toolchains(argv);
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..]).env_clear().envs(entorno);
        let out = timeout(plazo, cmd.output())
            .await
            .context("plazo de verificación en laboratorio agotado")?
            .context("falló ejecución de verificación aislada")?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let mut combinado = String::new();
        if !stdout.trim().is_empty() {
            combinado.push_str(stdout.trim());
        }
        if !stderr.trim().is_empty() {
            if !combinado.is_empty() {
                combinado.push_str("\nstderr:\n");
            }
            combinado.push_str(stderr.trim());
        }
        let ok =
            out.status.success() && !crate::contexto::salida_fallo_comprobacion_pub(&combinado);
        Ok((
            ok,
            cortar(&combinado, MAX_SALIDA_VERIFICACION_BYTES).to_owned(),
        ))
    }

    /// Compara el estado actual del laboratorio contra el manifiesto base SHA-256.
    pub fn detectar_cambios(&self) -> Result<CambiosLaboratorio> {
        let actuales = self.capturar_snapshot()?;
        let mut rutas = BTreeSet::new();
        for k in self.manifiesto_base.keys() {
            rutas.insert(k.clone());
        }
        for k in actuales.keys() {
            rutas.insert(k.clone());
        }

        let mut archivos = Vec::new();
        let mut residuos_debug = Vec::new();
        let mut diff_partes = Vec::new();

        for rel in rutas {
            if es_artefacto_temporal(&rel) {
                continue;
            }
            match (self.manifiesto_base.get(&rel), actuales.get(&rel)) {
                (None, Some(nuevo)) => {
                    let texto_nuevo = String::from_utf8_lossy(nuevo);
                    let l_add = texto_nuevo.lines().count();
                    buscar_residuos_debug(&rel, "", &texto_nuevo, &mut residuos_debug);
                    archivos.push(ArchivoCambiado {
                        ruta: rel.clone(),
                        estado: EstadoArchivoCambio::Agregado,
                        lineas_agregadas: l_add,
                        lineas_eliminadas: 0,
                    });
                    diff_partes.push(resumen_diff_archivo(&rel, None, Some(&texto_nuevo)));
                }
                (Some(_), None) => {
                    let viejo_bytes = self
                        .contenido_base
                        .get(&rel)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let l_del = String::from_utf8_lossy(viejo_bytes).lines().count();
                    archivos.push(ArchivoCambiado {
                        ruta: rel.clone(),
                        estado: EstadoArchivoCambio::Eliminado,
                        lineas_agregadas: 0,
                        lineas_eliminadas: l_del,
                    });
                    diff_partes.push(format!("--- a/{rel}\n+++ /dev/null\n(-{l_del} líneas)\n"));
                }
                (Some((_, sha_base)), Some(nuevo)) => {
                    let sha_nuevo = sha256_hex(nuevo);
                    if &sha_nuevo == sha_base {
                        continue;
                    }
                    let viejo_bytes = self
                        .contenido_base
                        .get(&rel)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let texto_viejo = String::from_utf8_lossy(viejo_bytes);
                    let texto_nuevo = String::from_utf8_lossy(nuevo);
                    let (l_add, l_del) = contar_delta_lineas(&texto_viejo, &texto_nuevo);
                    buscar_residuos_debug(&rel, &texto_viejo, &texto_nuevo, &mut residuos_debug);
                    archivos.push(ArchivoCambiado {
                        ruta: rel.clone(),
                        estado: EstadoArchivoCambio::Modificado,
                        lineas_agregadas: l_add,
                        lineas_eliminadas: l_del,
                    });
                    diff_partes.push(resumen_diff_archivo(
                        &rel,
                        Some(&texto_viejo),
                        Some(&texto_nuevo),
                    ));
                }
                (None, None) => {}
            }
        }

        let diff_unido = diff_partes.join("\n");
        let diff_compacto = cortar(&diff_unido, MAX_DIFF_COMPACTO_BYTES).to_owned();
        Ok(CambiosLaboratorio {
            archivos,
            residuos_debug,
            diff_compacto,
        })
    }

    /// Promueve de forma atómica y *fail-closed* los cambios verificados del laboratorio al árbol
    /// origen: valida anti-TOCTOU SHA-256, rutas seguras, ausencia de symlinks/rutas protegidas,
    /// residuos de debug, checkpoints y rollback total ante fallo intermedio.
    pub fn promover_a_origen(
        &self,
        cambios: &CambiosLaboratorio,
        padre_checkpoint: Option<(&Almacen, &Tarea)>,
        rechazar_residuos_debug: bool,
    ) -> Result<()> {
        ensure!(
            !cambios.vacio(),
            "no hay cambios verificados para promover al proyecto real"
        );
        if rechazar_residuos_debug && !cambios.residuos_debug.is_empty() {
            bail!(
                "promoción bloqueada por residuos de depuración: {}",
                cambios.residuos_debug.join("; ")
            );
        }

        // Fase 1: pre-validación completa y chequeo anti-TOCTOU SHA-256 sobre el origen real.
        let origen_str = self.origen.to_str().context("proyecto origen no UTF-8")?;
        let mut plan: Vec<(String, EstadoArchivoCambio, PathBuf, Option<Vec<u8>>)> = Vec::new();
        for cambio in &cambios.archivos {
            let destino = destino_seguro(&self.origen, &cambio.ruta)?;
            if let Err(e) = herramientas::ruta(&destino.to_string_lossy(), origen_str) {
                bail!(
                    "ruta protegida bloqueada en promoción ({}): {e:?}",
                    cambio.ruta
                );
            }
            match cambio.estado {
                EstadoArchivoCambio::Agregado => {
                    ensure!(
                        !destino.exists(),
                        "anti-TOCTOU: el archivo '{}' fue creado en el proyecto real mientras corría el laboratorio",
                        cambio.ruta
                    );
                    let src = destino_seguro(&self.proyecto_dir, &cambio.ruta)?;
                    let bytes = fs::read(&src)?;
                    ensure!(
                        (bytes.len() as u64) <= MAX_ARCHIVO_PROMOCION_BYTES,
                        "el archivo '{}' excede el límite de promoción",
                        cambio.ruta
                    );
                    plan.push((cambio.ruta.clone(), cambio.estado, destino, Some(bytes)));
                }
                EstadoArchivoCambio::Modificado => {
                    let (_, sha_esperado) = self
                        .manifiesto_base
                        .get(&cambio.ruta)
                        .with_context(|| format!("falta hash base para '{}'", cambio.ruta))?;
                    let actual_bytes = fs::read(&destino).with_context(|| {
                        format!(
                            "anti-TOCTOU: '{}' desapareció del proyecto real",
                            cambio.ruta
                        )
                    })?;
                    ensure!(
                        &sha256_hex(&actual_bytes) == sha_esperado,
                        "anti-TOCTOU: '{}' cambió en el proyecto real mientras corría el laboratorio; promoción abortada sin sobrescribir",
                        cambio.ruta
                    );
                    let src = destino_seguro(&self.proyecto_dir, &cambio.ruta)?;
                    let bytes = fs::read(&src)?;
                    ensure!(
                        (bytes.len() as u64) <= MAX_ARCHIVO_PROMOCION_BYTES,
                        "el archivo '{}' excede el límite de promoción",
                        cambio.ruta
                    );
                    plan.push((cambio.ruta.clone(), cambio.estado, destino, Some(bytes)));
                }
                EstadoArchivoCambio::Eliminado => {
                    let (_, sha_esperado) = self
                        .manifiesto_base
                        .get(&cambio.ruta)
                        .with_context(|| format!("falta hash base para '{}'", cambio.ruta))?;
                    let actual_bytes = fs::read(&destino).with_context(|| {
                        format!(
                            "anti-TOCTOU: '{}' ya fue eliminado en el proyecto real",
                            cambio.ruta
                        )
                    })?;
                    ensure!(
                        &sha256_hex(&actual_bytes) == sha_esperado,
                        "anti-TOCTOU: '{}' cambió en el proyecto real antes de eliminarse",
                        cambio.ruta
                    );
                    plan.push((cambio.ruta.clone(), cambio.estado, destino, None));
                }
            }
        }

        // Fase 2: respaldos para rollback atómico + checkpoints en SQLite del padre (si existe).
        let mut respaldos: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::with_capacity(plan.len());
        for (_, _, destino, _) in &plan {
            let previo = if destino.exists() {
                Some(fs::read(destino)?)
            } else {
                None
            };
            if let Some((db, tarea)) = padre_checkpoint {
                let _ = checkpoints::capturar_antes_de_editar(
                    db,
                    tarea,
                    &self.origen,
                    "laboratorio_efimero",
                    destino,
                )?;
            }
            respaldos.push((destino.clone(), previo));
        }

        // Fase 3: aplicar cambios atómicamente con rollback inverso ante cualquier error.
        let mut aplicados = 0usize;
        let resultado: Result<()> = (|| {
            for (_, estado, destino, contenido) in &plan {
                match estado {
                    EstadoArchivoCambio::Agregado | EstadoArchivoCambio::Modificado => {
                        if let Some(padre) = destino.parent() {
                            fs::create_dir_all(padre)?;
                        }
                        let tmp = destino
                            .with_extension(format!("labtmp.{}", uuid::Uuid::new_v4().simple()));
                        fs::write(&tmp, contenido.as_deref().unwrap_or(&[]))?;
                        fs::rename(&tmp, destino)?;
                    }
                    EstadoArchivoCambio::Eliminado => {
                        if destino.exists() {
                            fs::remove_file(destino)?;
                        }
                    }
                }
                aplicados += 1;
            }
            Ok(())
        })();

        if let Err(err) = resultado {
            for (destino, previo) in respaldos.into_iter().take(aplicados).rev() {
                match previo {
                    Some(bytes) => {
                        let _ = fs::write(&destino, bytes);
                    }
                    None => {
                        let _ = fs::remove_file(&destino);
                    }
                }
            }
            return Err(err);
        }

        Ok(())
    }
}

/// Orquestador OOP del laboratorio efímero.
pub struct LaboratorioEfimero {
    ejecutor: Arc<dyn EjecutorSubcontexto>,
    raiz_labs: Option<PathBuf>,
}

impl LaboratorioEfimero {
    pub fn nuevo(ejecutor: Arc<dyn EjecutorSubcontexto>) -> Self {
        Self {
            ejecutor,
            raiz_labs: None,
        }
    }

    pub fn con_raiz_labs(mut self, raiz: impl Into<PathBuf>) -> Self {
        self.raiz_labs = Some(raiz.into());
        self
    }

    /// Ejecuta la sesión efímera completa: clonar → sub-contexto exploratorio/depuración →
    /// verificar en `bwrap` → (opcional limpieza/optimización con fallback al snapshot verde) →
    /// promover o devolver informe compacto destilado.
    pub async fn ejecutar(
        &self,
        origen: &Path,
        solicitud: &SolicitudLaboratorio,
        padre_checkpoint: Option<(&Almacen, &Tarea)>,
    ) -> Result<InformeLaboratorio> {
        let inicio = Instant::now();
        let plazo_total = Duration::from_secs(solicitud.plazo_segundos.clamp(10, 180));
        let entorno = match &self.raiz_labs {
            Some(r) => EntornoLabEfimero::preparar_en(origen, r)?,
            None => EntornoLabEfimero::preparar(origen)?,
        };

        let comando_verif = solicitud
            .verificacion
            .clone()
            .or_else(|| detectar_verificacion_por_defecto(entorno.proyecto_dir()));

        let prompt_sub = construir_prompt_subcontexto(solicitud, comando_verif.as_deref());
        let plazo_sub = plazo_total
            .saturating_mul(3)
            .checked_div(4)
            .unwrap_or(plazo_total)
            .max(Duration::from_secs(5));

        let res_sub = self
            .ejecutor
            .ejecutar(&entorno, &prompt_sub, solicitud.max_pasos, plazo_sub)
            .await?;

        let mut pasos_usados = res_sub.pasos_usados;
        let mut resumen_modelo = res_sub.resumen.clone();
        let mut contaminado_externo = res_sub.contaminado_externo;

        let mut cambios = entorno.detectar_cambios()?;
        let (mut verificacion_ok, mut salida_verificacion) = match &comando_verif {
            Some(cmd) => {
                let rest = plazo_total
                    .saturating_sub(inicio.elapsed())
                    .max(Duration::from_secs(5));
                entorno.verificar_en_bwrap(cmd, rest).await?
            }
            None => (res_sub.completado, String::new()),
        };

        let mut optimizado = false;

        // Fase opcional `LimpiarYPromover`: si el laboratorio quedó verde y realmente conviene
        // limpiar/optimizar (tiene residuos de debug o cambios no triviales >= 25 líneas / >= 2 archivos),
        // corre una pasada acotada de limpieza/optimización con fallback automático al snapshot verde.
        // Si el fix ya es mínimo y sin residuos, evita gastar 2 rondas extra de GPU.
        if solicitud.modo == ModoPromocion::LimpiarYPromover
            && verificacion_ok
            && !cambios.vacio()
            && necesita_pasada_limpieza(&cambios)
            && plazo_total.saturating_sub(inicio.elapsed()) >= Duration::from_secs(8)
        {
            let snap_verde = entorno.capturar_snapshot()?;
            let prompt_limpieza = construir_prompt_limpieza(&cambios, comando_verif.as_deref());
            let rest = plazo_total.saturating_sub(inicio.elapsed());
            if let Ok(res_limp) = self
                .ejecutor
                .ejecutar(
                    &entorno,
                    &prompt_limpieza,
                    PASOS_LIMPIEZA_OPTIMIZACION,
                    rest.min(Duration::from_secs(45)),
                )
                .await
            {
                pasos_usados = pasos_usados.saturating_add(res_limp.pasos_usados);
                contaminado_externo |= res_limp.contaminado_externo;
                let cambios_opt = entorno.detectar_cambios()?;
                let (opt_ok, opt_salida) = match &comando_verif {
                    Some(cmd) => {
                        let r2 = plazo_total
                            .saturating_sub(inicio.elapsed())
                            .max(Duration::from_secs(5));
                        entorno.verificar_en_bwrap(cmd, r2).await?
                    }
                    None => (res_limp.completado, String::new()),
                };
                if opt_ok
                    && (!solicitud.rechazar_residuos_debug || cambios_opt.residuos_debug.is_empty())
                {
                    cambios = cambios_opt;
                    verificacion_ok = true;
                    salida_verificacion = opt_salida;
                    optimizado = true;
                    if !res_limp.resumen.trim().is_empty() {
                        resumen_modelo = res_limp.resumen;
                    }
                } else {
                    // Fallback fail-safe al snapshot verde verificado (`guardia_final` dentro del lab).
                    entorno.restaurar_snapshot(&snap_verde)?;
                    cambios = entorno.detectar_cambios()?;
                }
            }
        }

        let mut promovido = false;
        let mut motivo_no_promocion = None;

        if matches!(
            solicitud.modo,
            ModoPromocion::PromoverSiVerde | ModoPromocion::LimpiarYPromover
        ) {
            if !verificacion_ok {
                motivo_no_promocion = Some(
                    "la verificación en bwrap no pasó en verde; cambios retenidos en el informe"
                        .into(),
                );
            } else if cambios.vacio() {
                motivo_no_promocion = Some("el laboratorio no produjo cambios de archivos".into());
            } else if contaminado_externo && comando_verif.is_none() {
                motivo_no_promocion = Some(
                    "aduana externa: el sub-contexto consumió datos externos sin comando de verificación en sandbox"
                        .into(),
                );
            } else {
                match entorno.promover_a_origen(
                    &cambios,
                    padre_checkpoint,
                    solicitud.rechazar_residuos_debug,
                ) {
                    Ok(()) => promovido = true,
                    Err(e) => motivo_no_promocion = Some(e.to_string()),
                }
            }
        }

        Ok(InformeLaboratorio {
            resuelto: res_sub.completado && verificacion_ok,
            verificacion_ok,
            promovido,
            optimizado,
            modo: solicitud.modo,
            pasos_usados,
            duracion_ms: inicio.elapsed().as_millis(),
            resumen_modelo,
            salida_verificacion,
            archivos: cambios.archivos,
            residuos_debug: cambios.residuos_debug,
            diff_compacto: cambios.diff_compacto,
            motivo_no_promocion,
        })
    }
}

/// Adaptador OOP para registrar `ensayar_en_laboratorio` bajo demanda en `CatalogoHerramientas`.
pub struct HerramientaLaboratorioEfimero {
    proyecto: PathBuf,
    fabrica: Arc<dyn FabricaMotores>,
    motor_cfg: MotorConfig,
    limite_contexto: usize,
}

impl HerramientaLaboratorioEfimero {
    pub fn nueva(
        proyecto: impl Into<PathBuf>,
        fabrica: Arc<dyn FabricaMotores>,
        motor_cfg: MotorConfig,
        limite_contexto: usize,
    ) -> Self {
        Self {
            proyecto: proyecto.into(),
            fabrica,
            motor_cfg,
            limite_contexto,
        }
    }
}

impl Herramienta for HerramientaLaboratorioEfimero {
    fn nombre(&self) -> &str {
        "ensayar_en_laboratorio"
    }

    fn ejecutar(&self, entrada: &str) -> String {
        let args: Value = match serde_json::from_str(entrada) {
            Ok(v) => v,
            Err(e) => return format!("error: JSON inválido para ensayar_en_laboratorio: {e}"),
        };
        let sol = match SolicitudLaboratorio::desde_json(&args) {
            Ok(s) => s,
            Err(e) => return format!("error: {e}"),
        };
        let ejecutor = Arc::new(EjecutorTrabajadorEfimero::nuevo(
            Arc::clone(&self.fabrica),
            self.motor_cfg.clone(),
            self.limite_contexto,
        ));
        let lab = LaboratorioEfimero::nuevo(ejecutor);
        let proyecto = self.proyecto.clone();
        let res = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt.block_on(lab.ejecutar(&proyecto, &sol, None)),
            Err(e) => Err(e.into()),
        };
        match res {
            Ok(inf) => serde_json::to_string_pretty(&json!({
                "resuelto": inf.resuelto,
                "verificacion_ok": inf.verificacion_ok,
                "promovido": inf.promovido,
                "optimizado": inf.optimizado,
                "pasos_usados": inf.pasos_usados,
                "duracion_ms": inf.duracion_ms,
                "archivos": inf.archivos,
                "residuos_debug": inf.residuos_debug,
                "motivo_no_promocion": inf.motivo_no_promocion,
                "informe": inf.a_texto_para_modelo(),
            }))
            .unwrap_or_else(|_| inf.a_texto_para_modelo()),
            Err(e) => format!("error: {e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers deterministas (Sistema 0)
// ---------------------------------------------------------------------------

fn directorio_raiz_labs(origen: &Path) -> Result<PathBuf> {
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
        && home.trim() != "/"
    {
        return Ok(PathBuf::from(home).join(".cache/harness-vivo/lab"));
    }
    Ok(origen
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(".harness-lab"))
}

fn detectar_verificacion_por_defecto(proyecto: &Path) -> Option<String> {
    if proyecto.join("Cargo.toml").is_file() {
        Some("cargo test".to_owned())
    } else if proyecto.join("pytest.ini").is_file() || proyecto.join("pyproject.toml").is_file() {
        Some("pytest -q".to_owned())
    } else {
        None
    }
}

fn construir_prompt_subcontexto(sol: &SolicitudLaboratorio, verif: Option<&str>) -> String {
    let mut s = format!(
        "SUB-CONTEXTO EFÍMERO DE EXPLORACIÓN Y DEPURACIÓN (copia aislada; el proyecto real NO se toca aquí).\n\
         Objetivo: {}\n",
        sol.objetivo
    );
    if let Some(cmd) = verif {
        s.push_str(&format!("Comando de verificación esperado: `{cmd}`.\n"));
    }
    s.push_str(
        "Reglas: reproduce y depura rápido, llega a una solución mínima y limpia sin dejar \
         prints/dbg! de depuración, verifica con pruebas y cierra con un resumen conciso de \
         causa raíz y cambios exactos.",
    );
    s
}

fn construir_prompt_limpieza(cambios: &CambiosLaboratorio, verif: Option<&str>) -> String {
    let rutas: Vec<&str> = cambios.archivos.iter().map(|a| a.ruta.as_str()).collect();
    let mut s = format!(
        "PASADA DE LIMPIEZA Y OPTIMIZACIÓN (máx. {PASOS_LIMPIEZA_OPTIMIZACION} pasos).\n\
         La solución actual pasa las pruebas. Revisa únicamente los archivos modificados ({}) \
         para eliminar residuos de depuración ({:?}), quitar código muerto y dejar la solución \
         mínima y limpia.",
        rutas.join(", "),
        cambios.residuos_debug
    );
    if let Some(cmd) = verif {
        s.push_str(&format!(" Re-ejecuta `{cmd}` antes de cerrar."));
    }
    s
}

fn copiar_fuente_y_manifiesto(
    raiz_origen: &Path,
    actual: &Path,
    destino: &Path,
    manifiesto: &mut BTreeMap<String, (u64, String)>,
    contenido: &mut BTreeMap<String, Vec<u8>>,
    archivos: &mut usize,
    bytes: &mut u64,
) -> Result<()> {
    let origen_str = raiz_origen.to_string_lossy();
    let mut entradas: Vec<_> = fs::read_dir(actual)?.collect::<std::io::Result<Vec<_>>>()?;
    entradas.sort_by_key(|e| e.file_name());

    for ent in entradas {
        let nombre = ent.file_name().to_string_lossy().into_owned();
        let src = ent.path();
        let meta = fs::symlink_metadata(&src)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() && DIRECTORIOS_OMITIDOS.contains(&nombre.as_str()) {
            continue;
        }
        if herramientas::ruta(&src.to_string_lossy(), &origen_str).is_err() {
            continue;
        }
        let dst = destino.join(&nombre);
        if meta.is_dir() {
            fs::create_dir_all(&dst)?;
            copiar_fuente_y_manifiesto(
                raiz_origen,
                &src,
                &dst,
                manifiesto,
                contenido,
                archivos,
                bytes,
            )?;
        } else if meta.is_file() {
            *archivos += 1;
            ensure!(
                *archivos <= MAX_ARCHIVOS_LAB,
                "el proyecto supera el límite de {MAX_ARCHIVOS_LAB} archivos para el laboratorio efímero"
            );
            let tam = meta.len();
            *bytes = bytes.saturating_add(tam);
            ensure!(
                *bytes <= MAX_BYTES_LAB,
                "el proyecto supera el límite de {} MiB para el laboratorio efímero",
                MAX_BYTES_LAB / (1024 * 1024)
            );
            let datos = fs::read(&src)?;
            fs::write(&dst, &datos)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let modo = meta.permissions().mode();
                if modo & 0o111 != 0 {
                    let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(modo & 0o755));
                }
            }
            let rel = src
                .strip_prefix(raiz_origen)?
                .to_string_lossy()
                .replace('\\', "/");
            manifiesto.insert(rel.clone(), (tam, sha256_hex(&datos)));
            if tam <= MAX_ARCHIVO_PROMOCION_BYTES {
                contenido.insert(rel, datos);
            }
        }
    }
    Ok(())
}

fn recolectar_archivos_lab(
    raiz: &Path,
    actual: &Path,
    salida: &mut BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    let mut entradas: Vec<_> = fs::read_dir(actual)?.collect::<std::io::Result<Vec<_>>>()?;
    entradas.sort_by_key(|e| e.file_name());
    for ent in entradas {
        let nombre = ent.file_name().to_string_lossy().into_owned();
        let p = ent.path();
        let meta = fs::symlink_metadata(&p)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if DIRECTORIOS_OMITIDOS.contains(&nombre.as_str()) {
                continue;
            }
            recolectar_archivos_lab(raiz, &p, salida)?;
        } else if meta.is_file() {
            let rel = p.strip_prefix(raiz)?.to_string_lossy().replace('\\', "/");
            if es_artefacto_temporal(&rel) {
                continue;
            }
            if meta.len() <= MAX_ARCHIVO_PROMOCION_BYTES {
                salida.insert(rel, fs::read(&p)?);
            }
        }
    }
    Ok(())
}

fn es_artefacto_temporal(rel: &str) -> bool {
    let low = rel.to_ascii_lowercase();
    let nombre = Path::new(rel)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    low.starts_with("target/")
        || low.starts_with(".git/")
        || low.contains("/__pycache__/")
        || low.starts_with("__pycache__/")
        || nombre.ends_with(".pyc")
        || nombre.ends_with(".tmp")
        || nombre.ends_with(".swp")
        || nombre.contains(".labtmp.")
        || nombre == ".ds_store"
        || nombre.starts_with("lab.sqlite")
}

fn destino_seguro(raiz: &Path, rel: &str) -> Result<PathBuf> {
    ensure!(!rel.is_empty(), "ruta vacía en laboratorio");
    let mut ruta = raiz.to_path_buf();
    for comp in Path::new(rel).components() {
        let Component::Normal(seg) = comp else {
            bail!("ruta insegura en laboratorio: {rel}");
        };
        ruta.push(seg);
        if let Ok(meta) = fs::symlink_metadata(&ruta) {
            ensure!(
                !meta.file_type().is_symlink(),
                "ruta con enlace simbólico bloqueada en laboratorio: {rel}"
            );
        }
    }
    Ok(ruta)
}

fn sha256_hex(datos: &[u8]) -> String {
    hex::encode(Sha256::digest(datos))
}

fn contar_delta_lineas(viejo: &str, nuevo: &str) -> (usize, usize) {
    let v: Vec<&str> = viejo.lines().collect();
    let n: Vec<&str> = nuevo.lines().collect();
    let mut pref = 0;
    while pref < v.len() && pref < n.len() && v[pref] == n[pref] {
        pref += 1;
    }
    let mut suf = 0;
    while suf < (v.len() - pref)
        && suf < (n.len() - pref)
        && v[v.len() - 1 - suf] == n[n.len() - 1 - suf]
    {
        suf += 1;
    }
    let del = v.len() - pref - suf;
    let add = n.len() - pref - suf;
    (add, del)
}

fn resumen_diff_archivo(rel: &str, viejo: Option<&str>, nuevo: Option<&str>) -> String {
    let mut s = format!("--- a/{rel}\n+++ b/{rel}\n");
    let v: Vec<&str> = viejo.map(|t| t.lines().collect()).unwrap_or_default();
    let n: Vec<&str> = nuevo.map(|t| t.lines().collect()).unwrap_or_default();
    let mut pref = 0;
    while pref < v.len() && pref < n.len() && v[pref] == n[pref] {
        pref += 1;
    }
    let mut suf = 0;
    while suf < (v.len() - pref)
        && suf < (n.len() - pref)
        && v[v.len() - 1 - suf] == n[n.len() - 1 - suf]
    {
        suf += 1;
    }
    let v_fin = v.len() - suf;
    let n_fin = n.len() - suf;
    let ctx_ini = pref.saturating_sub(2);
    s.push_str(&format!(
        "@@ -{},{} +{},{} @@\n",
        ctx_ini + 1,
        v_fin.saturating_sub(ctx_ini),
        ctx_ini + 1,
        n_fin.saturating_sub(ctx_ini)
    ));
    for l in &v[ctx_ini..pref] {
        s.push_str(&format!(" {l}\n"));
    }
    for l in v[pref..v_fin].iter().take(24) {
        s.push_str(&format!("-{l}\n"));
    }
    if v_fin - pref > 24 {
        s.push_str(&format!("-... ({} líneas omitidas)\n", v_fin - pref - 24));
    }
    for l in n[pref..n_fin].iter().take(32) {
        s.push_str(&format!("+{l}\n"));
    }
    if n_fin - pref > 32 {
        s.push_str(&format!("+... ({} líneas omitidas)\n", n_fin - pref - 32));
    }
    s
}

/// Evita gastar 2 rondas extra de GPU en `LimpiarYPromover` cuando la solución ya es mínima y sin
/// residuos de depuración; activa la limpieza ante cualquier residuo debug o cambio no trivial.
fn necesita_pasada_limpieza(cambios: &CambiosLaboratorio) -> bool {
    if !cambios.residuos_debug.is_empty() || cambios.archivos.len() >= 2 {
        return true;
    }
    let total_lineas: usize = cambios
        .archivos
        .iter()
        .map(|a| a.lineas_agregadas + a.lineas_eliminadas)
        .sum();
    total_lineas >= 25
}

/// Detecta marcadores típicos de depuración introducidos *nuevamente* en las líneas añadidas.
fn buscar_residuos_debug(rel: &str, viejo: &str, nuevo: &str, salida: &mut Vec<String>) {
    const MARCADORES: &[&str] = &[
        "dbg!(",
        "pdb.set_trace(",
        "breakpoint()",
        "println!(\"DEBUG",
        "eprintln!(\"DEBUG",
        "console.log(\"DEBUG",
        "TODO_DEBUG",
    ];
    for (idx, linea) in nuevo.lines().enumerate() {
        for &m in MARCADORES {
            if linea.contains(m) && !viejo.contains(linea) {
                salida.push(format!("{rel}:{} contiene `{m}`", idx + 1));
            }
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    struct EjecutorSimulado {
        accion: Arc<dyn Fn(&EntornoLabEfimero, &str) -> Result<ResultadoSubcontexto> + Send + Sync>,
    }

    impl EjecutorSubcontexto for EjecutorSimulado {
        fn ejecutar<'a>(
            &'a self,
            entorno: &'a EntornoLabEfimero,
            instruccion: &'a str,
            _max_pasos: u32,
            _plazo: Duration,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ResultadoSubcontexto>> + 'a>>
        {
            let res = (self.accion)(entorno, instruccion);
            Box::pin(async move { res })
        }
    }

    fn raiz_lab_en_home() -> Result<TempDir> {
        let base = directorio_raiz_labs(Path::new("."))?;
        fs::create_dir_all(&base)?;
        Ok(tempfile::Builder::new()
            .prefix("test-lab-")
            .tempdir_in(&base)?)
    }

    #[tokio::test]
    async fn modo_solo_informe_aisla_pruebas_y_no_toca_origen_ni_secretos() -> Result<()> {
        if !crate::aislamiento::estado().0 {
            eprintln!("sin bubblewrap: se omite");
            return Ok(());
        }
        let base_home = raiz_lab_en_home()?;
        let origen = base_home.path().join("proy");
        fs::create_dir_all(&origen)?;
        fs::write(
            origen.join("app.py"),
            "def sumar(a, b):\n    return a - b\n",
        )?;
        fs::write(origen.join(".env"), "API_KEY=SECRETO_PROHIBIDO\n")?;

        let ejec = Arc::new(EjecutorSimulado {
            accion: Arc::new(|ent, _| {
                // El laboratorio NO debe haber copiado `.env`.
                assert!(!ent.proyecto_dir().join(".env").exists());
                fs::write(
                    ent.proyecto_dir().join("app.py"),
                    "def sumar(a, b):\n    return a + b\n",
                )?;
                Ok(ResultadoSubcontexto {
                    completado: true,
                    pasos_usados: 3,
                    resumen: "Corregido signo en sumar".into(),
                    contaminado_externo: false,
                })
            }),
        });

        let lab = LaboratorioEfimero::nuevo(ejec).con_raiz_labs(base_home.path().join("labs"));
        let sol = SolicitudLaboratorio::nueva("Arreglar sumar")
            .con_verificacion("python3 -c 'import app; assert app.sumar(2,3)==5'")
            .con_modo(ModoPromocion::SoloInforme);
        let inf = lab.ejecutar(&origen, &sol, None).await?;

        assert!(inf.resuelto);
        assert!(inf.verificacion_ok);
        assert!(!inf.promovido);
        assert_eq!(inf.archivos.len(), 1);
        assert!(inf.diff_compacto.contains("+    return a + b"));
        // El archivo real NO fue tocado.
        assert_eq!(
            fs::read_to_string(origen.join("app.py"))?,
            "def sumar(a, b):\n    return a - b\n"
        );
        Ok(())
    }

    #[tokio::test]
    async fn promover_bloquea_antitoctou_y_residuos_debug_y_limpiar_optimiza() -> Result<()> {
        if !crate::aislamiento::estado().0 {
            eprintln!("sin bubblewrap: se omite");
            return Ok(());
        }
        let base_home = raiz_lab_en_home()?;
        let origen = base_home.path().join("proy2");
        fs::create_dir_all(&origen)?;
        fs::write(origen.join("app.py"), "def doble(x):\n    return x\n")?;

        // 1. Con `LimpiarYPromover`, la primera pasada deja `breakpoint()` y la 2ª pasada lo limpia.
        let contador = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c_clon = Arc::clone(&contador);
        let ejec = Arc::new(EjecutorSimulado {
            accion: Arc::new(move |ent, _prompt| {
                let n = c_clon.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    fs::write(
                        ent.proyecto_dir().join("app.py"),
                        "def doble(x):\n    # breakpoint()\n    return x * 2\n",
                    )?;
                    Ok(ResultadoSubcontexto {
                        completado: true,
                        pasos_usados: 2,
                        resumen: "Primera solución con rastro de debug".into(),
                        contaminado_externo: false,
                    })
                } else {
                    fs::write(
                        ent.proyecto_dir().join("app.py"),
                        "def doble(x):\n    return x * 2\n",
                    )?;
                    Ok(ResultadoSubcontexto {
                        completado: true,
                        pasos_usados: 1,
                        resumen: "Solución optimizada y sin residuos de depuración".into(),
                        contaminado_externo: false,
                    })
                }
            }),
        });

        let lab = LaboratorioEfimero::nuevo(ejec).con_raiz_labs(base_home.path().join("labs"));
        let sol = SolicitudLaboratorio::nueva("Arreglar doble")
            .con_verificacion("python3 -c 'import app; assert app.doble(4)==8'")
            .con_modo(ModoPromocion::LimpiarYPromover);
        let inf = lab.ejecutar(&origen, &sol, None).await?;

        assert!(inf.verificacion_ok);
        assert!(inf.optimizado);
        assert!(inf.promovido);
        assert!(inf.residuos_debug.is_empty());
        assert_eq!(
            fs::read_to_string(origen.join("app.py"))?,
            "def doble(x):\n    return x * 2\n"
        );

        // 2. Anti-TOCTOU: si alguien edita `app.py` en el origen mientras corre el lab, NO sobrescribe.
        let origen_clon = origen.clone();
        let ejec_toctou = Arc::new(EjecutorSimulado {
            accion: Arc::new(move |ent, _| {
                fs::write(
                    ent.proyecto_dir().join("app.py"),
                    "def doble(x):\n    return x + x\n",
                )?;
                // Edición concurrente en el árbol real antes de promover:
                fs::write(
                    origen_clon.join("app.py"),
                    "def doble(x):\n    return x * 3  # edicion humana concurrente\n",
                )?;
                Ok(ResultadoSubcontexto {
                    completado: true,
                    pasos_usados: 1,
                    resumen: "cambio".into(),
                    contaminado_externo: false,
                })
            }),
        });
        let lab2 =
            LaboratorioEfimero::nuevo(ejec_toctou).con_raiz_labs(base_home.path().join("labs"));
        let sol2 = SolicitudLaboratorio::nueva("Refactor")
            .con_verificacion("python3 -c 'import app; assert app.doble(4)==8'")
            .con_modo(ModoPromocion::PromoverSiVerde);
        let inf2 = lab2.ejecutar(&origen, &sol2, None).await?;
        assert!(!inf2.promovido);
        assert!(
            inf2.motivo_no_promocion
                .as_deref()
                .unwrap_or("")
                .contains("anti-TOCTOU")
        );
        assert!(
            fs::read_to_string(origen.join("app.py"))?.contains("edicion humana concurrente"),
            "anti-TOCTOU debe proteger la edición concurrente en el árbol real"
        );

        Ok(())
    }

    #[tokio::test]
    async fn limpiar_y_promover_revierte_al_snapshot_verde_si_la_limpieza_rompe_pruebas()
    -> Result<()> {
        if !crate::aislamiento::estado().0 {
            eprintln!("sin bubblewrap: se omite");
            return Ok(());
        }
        let base_home = raiz_lab_en_home()?;
        let origen = base_home.path().join("proy3");
        fs::create_dir_all(&origen)?;
        fs::write(origen.join("calc.py"), "def suma(a, b):\n    return 0\n")?;
        fs::write(origen.join("extra.py"), "VAL = 0\n")?;

        let paso = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let p_clon = Arc::clone(&paso);
        let ejec = Arc::new(EjecutorSimulado {
            accion: Arc::new(move |ent, _| {
                let n = p_clon.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    // Pasada 1: 2 archivos -> dispara limpieza, ambos limpios y pruebas en verde.
                    fs::write(
                        ent.proyecto_dir().join("calc.py"),
                        "def suma(a, b):\n    return a + b\n",
                    )?;
                    fs::write(ent.proyecto_dir().join("extra.py"), "VAL = 1\n")?;
                } else {
                    // Pasada 2 (limpieza): rompe la lógica accidentalmente.
                    fs::write(
                        ent.proyecto_dir().join("calc.py"),
                        "def suma(a, b):\n    return a * b\n",
                    )?;
                }
                Ok(ResultadoSubcontexto {
                    completado: true,
                    pasos_usados: 1,
                    resumen: format!("paso {n}"),
                    contaminado_externo: false,
                })
            }),
        });

        let lab = LaboratorioEfimero::nuevo(ejec).con_raiz_labs(base_home.path().join("labs"));
        let sol = SolicitudLaboratorio::nueva("Arreglar suma")
            .con_verificacion("python3 -c 'import calc; assert calc.suma(2,5)==7'")
            .con_modo(ModoPromocion::LimpiarYPromover);
        let inf = lab.ejecutar(&origen, &sol, None).await?;

        assert!(inf.verificacion_ok);
        assert!(inf.promovido, "debe promover el snapshot verde de respaldo");
        assert!(
            !inf.optimizado,
            "la pasada rota no debe marcarse como optimizada"
        );
        assert_eq!(
            fs::read_to_string(origen.join("calc.py"))?,
            "def suma(a, b):\n    return a + b\n"
        );
        Ok(())
    }
}
