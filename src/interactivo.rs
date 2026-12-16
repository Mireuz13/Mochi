//! Capacidades interactivas OOP de `harness-vivo`:
//! - [`ListaTareas`]: lista estructurada de tareas de sesión (`[ ]`, `[~]`, `[x]`, `[-]`).
//! - [`GestorProcesos`]: procesos en segundo plano acotados al proyecto con búfer circular y limpieza RAII.
//! - [`ClasificadorEfecto`] / [`RegistroConfirmaciones`]: clasificación polimórfica de efectos
//!   (`Seguro`, `RequiereConfirmacion`, `Vetado`) con tickets de aprobación/rechazo interactivos.
//! - [`CatalogoHerramientas`]: registro polimórfico (`Arc<dyn Herramienta>`) con carga bajo demanda
//!   (`cargar_herramientas`) para mantener el prompt mínimo y preservar la caché KV.

use crate::{
    herramientas::{bash_protegido, normpath},
    memoria::{
        Buscador, DEFAULT_TOP_K_CONOCIMIENTO, FiltroFuente, MAX_TOP_K_CONOCIMIENTO, PasajeVisto,
        RegistroFuentesSesion, Reranker,
    },
    motor::HerramientaNativa,
    oop::{Guardia, GuardiaVetos, Herramienta},
    persistencia::Almacen,
    tipos::{ahora, cortar},
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    io::Read,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use uuid::Uuid;

/// Límite de bytes retenidos en memoria por cada proceso en segundo plano.
pub const MAX_BUFFER_PROCESO: usize = 64 * 1024;
/// Límite de espera síncrona en `GestorProcesos::esperar`.
pub const MAX_ESPERA_PROCESO_MS: u64 = 30_000;

// ---------------------------------------------------------------------------
// 1. Lista estructurada de tareas de sesión (`tareas`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstadoTareaSesion {
    Pendiente,
    EnCurso,
    Hecha,
    Descartada,
}

impl EstadoTareaSesion {
    pub fn marca(self) -> &'static str {
        match self {
            Self::Pendiente => "[ ]",
            Self::EnCurso => "[~]",
            Self::Hecha => "[x]",
            Self::Descartada => "[-]",
        }
    }

    pub fn desde_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pendiente" | "pending" | "[ ]" => Some(Self::Pendiente),
            "en_curso" | "en curso" | "in_progress" | "[~]" => Some(Self::EnCurso),
            "hecha" | "done" | "completada" | "[x]" => Some(Self::Hecha),
            "descartada" | "skipped" | "cancelada" | "[-]" => Some(Self::Descartada),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TareaSesion {
    pub titulo: String,
    pub estado: EstadoTareaSesion,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nota: Option<String>,
}

/// Gestor thread-safe de listas de tareas estructuradas por sesión.
#[derive(Default)]
pub struct ListaTareas {
    por_sesion: Mutex<BTreeMap<String, Vec<TareaSesion>>>,
}

impl ListaTareas {
    pub fn nueva() -> Self {
        Self::default()
    }

    pub fn establecer(&self, sesion: &str, items: Vec<TareaSesion>) -> Result<Vec<TareaSesion>> {
        ensure!(
            items.len() <= 50,
            "una sesión puede tener como máximo 50 tareas en la lista"
        );
        for item in &items {
            ensure!(
                !item.titulo.trim().is_empty(),
                "el título de una tarea no puede estar vacío"
            );
        }
        let mut g = self.por_sesion.lock().expect("lock tareas");
        g.insert(sesion.to_owned(), items.clone());
        Ok(items)
    }

    pub fn obtener(&self, sesion: &str) -> Vec<TareaSesion> {
        self.por_sesion
            .lock()
            .expect("lock tareas")
            .get(sesion)
            .cloned()
            .unwrap_or_default()
    }

    pub fn actualizar_estado(
        &self,
        sesion: &str,
        indice: usize,
        estado: EstadoTareaSesion,
        nota: Option<String>,
    ) -> Result<Vec<TareaSesion>> {
        let mut g = self.por_sesion.lock().expect("lock tareas");
        let lista = g
            .get_mut(sesion)
            .with_context(|| format!("la sesión {sesion} no tiene tareas registradas"))?;
        let item = lista
            .get_mut(indice)
            .with_context(|| format!("índice de tarea fuera de rango: {indice}"))?;
        item.estado = estado;
        if nota.is_some() {
            item.nota = nota;
        }
        Ok(lista.clone())
    }

    pub fn renderizar(&self, sesion: &str) -> String {
        let items = self.obtener(sesion);
        if items.is_empty() {
            return "(sin tareas)".to_owned();
        }
        items
            .iter()
            .enumerate()
            .map(|(i, t)| match &t.nota {
                Some(n) if !n.trim().is_empty() => {
                    format!("{}. {} {} — {}", i + 1, t.estado.marca(), t.titulo, n)
                }
                _ => format!("{}. {} {}", i + 1, t.estado.marca(), t.titulo),
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Adaptador OOP que expone [`ListaTareas`] como [`Herramienta`].
pub struct HerramientaTareas {
    pub gestor: Arc<ListaTareas>,
    pub sesion_defecto: String,
}

impl Herramienta for HerramientaTareas {
    fn nombre(&self) -> &str {
        "tareas"
    }

    fn ejecutar(&self, entrada: &str) -> String {
        let args: Value = match serde_json::from_str(entrada) {
            Ok(v) => v,
            Err(e) => return format!("error: JSON inválido para tareas: {e}"),
        };
        let sesion = args
            .get("sesion")
            .and_then(Value::as_str)
            .unwrap_or(&self.sesion_defecto);
        let accion = args.get("accion").and_then(Value::as_str).unwrap_or("ver");
        match accion {
            "ver" | "listar" => self.gestor.renderizar(sesion),
            "establecer" => {
                let Some(arr) = args.get("items").and_then(Value::as_array) else {
                    return "error: 'establecer' requiere un arreglo 'items'".to_owned();
                };
                let mut items = Vec::with_capacity(arr.len());
                for raw in arr {
                    let titulo = raw
                        .get("titulo")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let estado = raw
                        .get("estado")
                        .and_then(Value::as_str)
                        .and_then(EstadoTareaSesion::desde_str)
                        .unwrap_or(EstadoTareaSesion::Pendiente);
                    let nota = raw.get("nota").and_then(Value::as_str).map(str::to_owned);
                    items.push(TareaSesion {
                        titulo,
                        estado,
                        nota,
                    });
                }
                match self.gestor.establecer(sesion, items) {
                    Ok(_) => self.gestor.renderizar(sesion),
                    Err(e) => format!("error: {e}"),
                }
            }
            "actualizar" => {
                let Some(indice) = args.get("indice").and_then(Value::as_u64) else {
                    return "error: 'actualizar' requiere 'indice' numérico (base 0)".to_owned();
                };
                let Some(estado) = args
                    .get("estado")
                    .and_then(Value::as_str)
                    .and_then(EstadoTareaSesion::desde_str)
                else {
                    return "error: 'estado' inválido (pendiente|en_curso|hecha|descartada)"
                        .to_owned();
                };
                let nota = args.get("nota").and_then(Value::as_str).map(str::to_owned);
                match self
                    .gestor
                    .actualizar_estado(sesion, indice as usize, estado, nota)
                {
                    Ok(_) => self.gestor.renderizar(sesion),
                    Err(e) => format!("error: {e}"),
                }
            }
            otra => format!("error: acción desconocida en tareas: {otra}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Gestor de procesos en segundo plano (`procesos`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstadoProceso {
    EnCurso,
    Terminado { codigo: Option<i32> },
    Detenido,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InfoProceso {
    pub id: String,
    pub etiqueta: String,
    pub comando: String,
    pub cwd: PathBuf,
    pub pid: u32,
    pub iniciado_en: i64,
    pub estado: EstadoProceso,
    pub bytes_salida: usize,
}

#[derive(Default)]
struct BufferCircular {
    datos: VecDeque<u8>,
    max_bytes: usize,
}

impl BufferCircular {
    fn nuevo(max_bytes: usize) -> Self {
        Self {
            datos: VecDeque::new(),
            max_bytes,
        }
    }

    fn empujar(&mut self, fragmento: &[u8]) {
        for &b in fragmento {
            if self.datos.len() == self.max_bytes {
                self.datos.pop_front();
            }
            self.datos.push_back(b);
        }
    }

    fn cola(&self, ultimos_bytes: usize) -> String {
        let n = ultimos_bytes.min(self.datos.len());
        let inicio = self.datos.len().saturating_sub(n);
        let bytes: Vec<u8> = self.datos.iter().skip(inicio).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn len(&self) -> usize {
        self.datos.len()
    }
}

struct EntradaProceso {
    id: String,
    etiqueta: String,
    comando: String,
    cwd: PathBuf,
    pid: u32,
    iniciado_en: i64,
    detenido_manual: bool,
    ultimo_codigo: Option<Option<i32>>,
    hijo: Child,
    salida: Arc<Mutex<BufferCircular>>,
    hilos: Vec<JoinHandle<()>>,
    pipes_cerrados: Vec<Arc<AtomicBool>>,
}

impl EntradaProceso {
    fn tomar_hilos(&mut self) -> Vec<JoinHandle<()>> {
        self.hilos.drain(..).collect()
    }

    fn matar_grupo(&mut self) {
        // M1: solo enviar SIGKILL al grupo si el proceso NO ha sido recolectado todavía, para no
        // señalizar jamás un PID reutilizado por el kernel.
        let aun_vivo = self.ultimo_codigo.is_none()
            && !self.detenido_manual
            && matches!(self.hijo.try_wait(), Ok(None));
        if aun_vivo && self.pid > 0 && self.pid <= i32::MAX as u32 {
            // SAFETY: el proceso se lanzó con `process_group(0)` y todavía no fue recolectado.
            unsafe {
                let _ = libc::kill(-(self.pid as i32), libc::SIGKILL);
            }
        }
        let _ = self.hijo.kill();
        if let Ok(st) = self.hijo.wait() {
            self.ultimo_codigo.get_or_insert(st.code());
        } else {
            self.ultimo_codigo.get_or_insert(None);
        }
        self.detenido_manual = true;
    }

    fn refrescar_estado(&mut self) -> EstadoProceso {
        if self.detenido_manual {
            return EstadoProceso::Detenido;
        }
        if let Some(codigo) = self.ultimo_codigo {
            return EstadoProceso::Terminado { codigo };
        }
        match self.hijo.try_wait() {
            Ok(Some(st)) => {
                let codigo = st.code();
                self.ultimo_codigo = Some(codigo);
                EstadoProceso::Terminado { codigo }
            }
            _ => EstadoProceso::EnCurso,
        }
    }

    fn info(&mut self) -> InfoProceso {
        let estado = self.refrescar_estado();
        let bytes_salida = self.salida.lock().expect("lock salida proceso").len();
        InfoProceso {
            id: self.id.clone(),
            etiqueta: self.etiqueta.clone(),
            comando: self.comando.clone(),
            cwd: self.cwd.clone(),
            pid: self.pid,
            iniciado_en: self.iniciado_en,
            estado,
            bytes_salida,
        }
    }
}

#[derive(Default)]
struct EstadoProcesos {
    mapa: HashMap<String, EntradaProceso>,
    en_arranque: usize,
}

/// Gestor OOP de procesos en segundo plano confinados al directorio del proyecto.
pub struct GestorProcesos {
    raiz_proyecto: PathBuf,
    max_procesos: usize,
    procesos: Mutex<EstadoProcesos>,
}

impl GestorProcesos {
    pub fn nuevo(raiz_proyecto: impl Into<PathBuf>) -> Self {
        Self {
            raiz_proyecto: raiz_proyecto.into(),
            max_procesos: 16,
            procesos: Mutex::new(EstadoProcesos::default()),
        }
    }

    fn resolver_cwd(&self, relativo: Option<&str>) -> Result<PathBuf> {
        let base = self
            .raiz_proyecto
            .canonicalize()
            .unwrap_or_else(|_| self.raiz_proyecto.clone());
        let Some(rel) = relativo.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(base);
        };
        let candidato = if Path::new(rel).is_absolute() {
            PathBuf::from(normpath(rel))
        } else {
            PathBuf::from(normpath(&base.join(rel).to_string_lossy()))
        };
        let canon = candidato.canonicalize().with_context(|| {
            format!("directorio de trabajo inexistente: {}", candidato.display())
        })?;
        ensure!(
            canon.starts_with(&base),
            "el directorio {} queda fuera del proyecto {}",
            canon.display(),
            base.display()
        );
        Ok(canon)
    }

    pub fn iniciar(
        &self,
        comando: &str,
        cwd_relativo: Option<&str>,
        etiqueta: Option<&str>,
    ) -> Result<InfoProceso> {
        ensure!(
            !comando.trim().is_empty(),
            "el comando no puede estar vacío"
        );
        let motivo_protegido = bash_protegido(comando);
        ensure!(motivo_protegido.is_empty(), "{motivo_protegido}");
        let cwd = self.resolver_cwd(cwd_relativo)?;
        // M1: reservar atómicamente un cupo bajo lock (`en_arranque`) para eliminar la carrera TOCTOU en `max_procesos`.
        {
            let mut g = self.procesos.lock().expect("lock procesos");
            let activos = g.mapa.values_mut().fold(0usize, |n, p| {
                n + usize::from(matches!(p.refrescar_estado(), EstadoProceso::EnCurso))
            });
            ensure!(
                activos + g.en_arranque < self.max_procesos,
                "límite de {} procesos activos alcanzado",
                self.max_procesos
            );
            g.en_arranque += 1;
        }
        struct GuardiaArranque<'a>(&'a Mutex<EstadoProcesos>);
        impl Drop for GuardiaArranque<'_> {
            fn drop(&mut self) {
                if let Ok(mut g) = self.0.lock() {
                    g.en_arranque = g.en_arranque.saturating_sub(1);
                }
            }
        }
        let _guardia_arranque = GuardiaArranque(&self.procesos);

        let base = self
            .raiz_proyecto
            .canonicalize()
            .unwrap_or_else(|_| self.raiz_proyecto.clone());
        let mut cmd = comando_aislado_proceso(&base, &cwd, comando)?;
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        let mut hijo = cmd
            .spawn()
            .with_context(|| format!("no se pudo iniciar el proceso: {comando}"))?;

        let pid = hijo.id();
        let buffer = Arc::new(Mutex::new(BufferCircular::nuevo(MAX_BUFFER_PROCESO)));
        let mut hilos = Vec::new();
        let mut pipes_cerrados = Vec::new();
        if let Some(stdout) = hijo.stdout.take() {
            let destino = Arc::clone(&buffer);
            let listo = Arc::new(AtomicBool::new(false));
            let listo_h = Arc::clone(&listo);
            pipes_cerrados.push(listo);
            hilos.push(std::thread::spawn(move || {
                drenar_pipe(stdout, destino);
                listo_h.store(true, Ordering::Release);
            }));
        }
        if let Some(stderr) = hijo.stderr.take() {
            let destino = Arc::clone(&buffer);
            let listo = Arc::new(AtomicBool::new(false));
            let listo_h = Arc::clone(&listo);
            pipes_cerrados.push(listo);
            hilos.push(std::thread::spawn(move || {
                drenar_pipe(stderr, destino);
                listo_h.store(true, Ordering::Release);
            }));
        }

        let id = format!("proc-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let etiq = etiqueta
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| comando.split_whitespace().next().unwrap_or("proceso"))
            .to_owned();
        let mut entrada = EntradaProceso {
            id: id.clone(),
            etiqueta: etiq,
            comando: comando.to_owned(),
            cwd,
            pid,
            iniciado_en: ahora(),
            detenido_manual: false,
            ultimo_codigo: None,
            hijo,
            salida: buffer,
            hilos,
            pipes_cerrados,
        };
        let info = entrada.info();
        self.procesos
            .lock()
            .expect("lock procesos")
            .mapa
            .insert(id, entrada);
        Ok(info)
    }

    pub fn listar(&self) -> Vec<InfoProceso> {
        let mut g = self.procesos.lock().expect("lock procesos");
        let mut res: Vec<InfoProceso> = g.mapa.values_mut().map(EntradaProceso::info).collect();
        res.sort_by(|a, b| {
            a.iniciado_en
                .cmp(&b.iniciado_en)
                .then_with(|| a.id.cmp(&b.id))
        });
        res
    }

    pub fn salida(&self, id: &str, ultimos_bytes: usize) -> Result<(InfoProceso, String)> {
        let mut g = self.procesos.lock().expect("lock procesos");
        let p = g
            .mapa
            .get_mut(id)
            .with_context(|| format!("proceso desconocido: {id}"))?;
        let info = p.info();
        let texto = p
            .salida
            .lock()
            .expect("lock salida proceso")
            .cola(ultimos_bytes.clamp(64, MAX_BUFFER_PROCESO));
        Ok((info, texto))
    }

    pub fn esperar(&self, id: &str, plazo_ms: u64) -> Result<(InfoProceso, String)> {
        let limite = Instant::now() + Duration::from_millis(plazo_ms.min(MAX_ESPERA_PROCESO_MS));
        loop {
            // M1: nunca ejecutar `join()` reteniendo el mutex global `self.procesos`, ni bloquear
            // indefinidamente si un nieto mantiene abierto stdout/stderr tras morir el padre.
            let (terminado, banderas_pipes) = {
                let mut g = self.procesos.lock().expect("lock procesos");
                let p = g
                    .mapa
                    .get_mut(id)
                    .with_context(|| format!("proceso desconocido: {id}"))?;
                let est = p.refrescar_estado();
                if !matches!(est, EstadoProceso::EnCurso) {
                    (true, p.pipes_cerrados.clone())
                } else {
                    (false, Vec::new())
                }
            };
            if terminado {
                // Esperar brevemente (acotado al plazo restante o 150 ms) a que los hilos drenen
                // cualquier byte ya en el pipe del kernel, sin congelar si un nieto retiene el FD.
                let fin_drenado = (Instant::now() + Duration::from_millis(150))
                    .min(limite.max(Instant::now() + Duration::from_millis(20)));
                while Instant::now() < fin_drenado
                    && !banderas_pipes.iter().all(|b| b.load(Ordering::Acquire))
                {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if banderas_pipes.iter().all(|b| b.load(Ordering::Acquire)) {
                    let hilos = {
                        let mut g = self.procesos.lock().expect("lock procesos");
                        g.mapa
                            .get_mut(id)
                            .map(EntradaProceso::tomar_hilos)
                            .unwrap_or_default()
                    };
                    for h in hilos {
                        let _ = h.join();
                    }
                }
            }
            let (info, texto) = self.salida(id, 8_192)?;
            if terminado || Instant::now() >= limite {
                return Ok((info, texto));
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    pub fn detener(&self, id: &str) -> Result<InfoProceso> {
        let (info, hilos) = {
            let mut g = self.procesos.lock().expect("lock procesos");
            let p = g
                .mapa
                .get_mut(id)
                .with_context(|| format!("proceso desconocido: {id}"))?;
            p.matar_grupo();
            let hilos = p.tomar_hilos();
            (p.info(), hilos)
        };
        // M1: unir hilos fuera del mutex global.
        for h in hilos {
            let _ = h.join();
        }
        Ok(info)
    }
}

impl Drop for GestorProcesos {
    fn drop(&mut self) {
        let mut hilos_pendientes = Vec::new();
        if let Ok(mut g) = self.procesos.lock() {
            for p in g.mapa.values_mut() {
                if matches!(p.refrescar_estado(), EstadoProceso::EnCurso) {
                    p.matar_grupo();
                }
                hilos_pendientes.extend(p.tomar_hilos());
            }
        }
        for h in hilos_pendientes {
            let _ = h.join();
        }
    }
}

fn es_carpeta_temporal_aislable(base: &Path) -> bool {
    let tmp_sys = Path::new("/tmp");
    let tmp_env = std::env::temp_dir();
    let es_sub = |raiz: &Path| {
        let canon_raiz = raiz.canonicalize().unwrap_or_else(|_| raiz.to_path_buf());
        base != canon_raiz && base.starts_with(&canon_raiz)
    };
    es_sub(tmp_sys) || es_sub(&tmp_env)
}

/// Construye un `Command` confinado dentro de Bubblewrap (fail-closed: nunca corre `bash` suelto en el host).
fn comando_aislado_proceso(base: &Path, cwd: &Path, comando: &str) -> Result<Command> {
    let (ok, motivo) = crate::aislamiento::estado();
    ensure!(
        ok,
        "aislamiento bwrap no disponible para procesos en segundo plano: {motivo}"
    );
    let base_str = base.to_string_lossy();
    let cwd_str = cwd.to_string_lossy();
    let (argv, env) = if crate::aislamiento::carpeta_valida(&base_str).is_some() {
        let (mut argv, env) =
            crate::aislamiento::comando(comando, &base_str, Some((true, String::new())))
                .map_err(|(_, msg)| anyhow::anyhow!(msg))?;
        argv = crate::trabajador::con_toolchains(argv);
        if cwd != base
            && let Some(pos) = argv.iter().position(|a| a == "--chdir")
            && pos + 1 < argv.len()
        {
            argv[pos + 1] = cwd_str.into_owned();
        }
        (argv, env)
    } else if es_carpeta_temporal_aislable(base) {
        let mut argv = crate::aislamiento::base();
        argv.extend(
            ["--bind", base_str.as_ref(), base_str.as_ref()]
                .into_iter()
                .map(str::to_owned),
        );
        // S6: enmascarar `.env`/`*.key`/`*.pem`/`secrets` y montar `.git` en solo lectura también en `/tmp`.
        let mut pila = vec![base.to_path_buf()];
        let mut visitados = 0usize;
        while let Some(dir) = pila.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for ent in rd.flatten() {
                visitados += 1;
                if visitados > 20_000 {
                    bail!("árbol demasiado grande en /tmp para verificar aislamiento seguro");
                }
                let Ok(ft) = ent.file_type() else { continue };
                if ft.is_symlink() {
                    continue;
                }
                let p = ent.path();
                let ps = p.to_string_lossy().into_owned();
                let nom = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if ft.is_dir() {
                    if nom == ".git" {
                        argv.extend(["--ro-bind".into(), ps.clone(), ps]);
                    } else if nom == "secrets"
                        || crate::herramientas::ruta(&ps, base_str.as_ref()).is_err()
                    {
                        argv.extend(["--tmpfs".into(), ps]);
                    } else if nom != "target" && nom != "node_modules" && nom != ".venv" {
                        pila.push(p);
                    }
                } else if nom == ".env"
                    || nom.starts_with(".env.")
                    || nom.ends_with(".key")
                    || nom.ends_with(".pem")
                    || crate::herramientas::ruta(&ps, base_str.as_ref()).is_err()
                {
                    argv.extend(["--ro-bind".into(), "/dev/null".into(), ps]);
                }
            }
        }
        argv.extend(
            [
                "--chdir",
                cwd_str.as_ref(),
                "--clearenv",
                "--setenv",
                "PATH",
                "/usr/bin:/bin",
                "--setenv",
                "HOME",
                "/tmp",
                "--setenv",
                "LANG",
                "C.UTF-8",
                "--setenv",
                "TMPDIR",
                "/tmp",
            ]
            .into_iter()
            .map(str::to_owned),
        );
        argv.extend(crate::aislamiento::lanzador(comando));
        (argv, vec![("PATH".into(), "/usr/bin:/bin".into())])
    } else {
        bail!(
            "el directorio '{}' no es aislable con Bubblewrap (debe estar dentro de $HOME o /tmp)",
            base.display()
        );
    };
    let mut cmd = Command::new(&argv[0]);
    // Siempre con el entorno limpio: `--clearenv` limpia el del comando, pero `/proc/1/environ` conserva el que recibió
    // bwrap y se puede leer desde adentro (ahí estaría el token del harness).
    cmd.args(&argv[1..]).env_clear().envs(env);
    Ok(cmd)
}

fn drenar_pipe<R: Read>(mut lector: R, destino: Arc<Mutex<BufferCircular>>) {
    let mut buf = [0u8; 4096];
    loop {
        match lector.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if let Ok(mut g) = destino.lock() {
                    g.empujar(&buf[..n]);
                }
            }
        }
    }
}

/// Adaptador OOP que expone [`GestorProcesos`] como [`Herramienta`].
pub struct HerramientaProcesos {
    pub gestor: Arc<GestorProcesos>,
}

impl Herramienta for HerramientaProcesos {
    fn nombre(&self) -> &str {
        "procesos"
    }

    fn ejecutar(&self, entrada: &str) -> String {
        let args: Value = match serde_json::from_str(entrada) {
            Ok(v) => v,
            Err(e) => return format!("error: JSON inválido para procesos: {e}"),
        };
        let accion = args
            .get("accion")
            .and_then(Value::as_str)
            .unwrap_or("listar");
        match accion {
            "listar" => serde_json::to_string_pretty(&self.gestor.listar())
                .unwrap_or_else(|e| format!("error: {e}")),
            "iniciar" => {
                let comando = args
                    .get("comando")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let cwd = args.get("cwd").and_then(Value::as_str);
                let etiqueta = args.get("etiqueta").and_then(Value::as_str);
                match self.gestor.iniciar(comando, cwd, etiqueta) {
                    Ok(info) => serde_json::to_string_pretty(&info)
                        .unwrap_or_else(|e| format!("error: {e}")),
                    Err(e) => format!("error: {e}"),
                }
            }
            "salida" => {
                let id = args.get("id").and_then(Value::as_str).unwrap_or_default();
                let bytes = args.get("bytes").and_then(Value::as_u64).unwrap_or(4096) as usize;
                match self.gestor.salida(id, bytes) {
                    Ok((info, texto)) => serde_json::to_string_pretty(&json!({
                        "proceso": info,
                        "salida": texto
                    }))
                    .unwrap_or_else(|e| format!("error: {e}")),
                    Err(e) => format!("error: {e}"),
                }
            }
            "esperar" => {
                let id = args.get("id").and_then(Value::as_str).unwrap_or_default();
                let plazo_ms = args
                    .get("plazo_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(5_000);
                match self.gestor.esperar(id, plazo_ms) {
                    Ok((info, texto)) => serde_json::to_string_pretty(&json!({
                        "proceso": info,
                        "salida": texto
                    }))
                    .unwrap_or_else(|e| format!("error: {e}")),
                    Err(e) => format!("error: {e}"),
                }
            }
            "detener" => {
                let id = args.get("id").and_then(Value::as_str).unwrap_or_default();
                match self.gestor.detener(id) {
                    Ok(info) => serde_json::to_string_pretty(&info)
                        .unwrap_or_else(|e| format!("error: {e}")),
                    Err(e) => format!("error: {e}"),
                }
            }
            otra => format!("error: acción desconocida en procesos: {otra}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Clasificador polimórfico de efectos, vetos y confirmaciones interactivas
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "nivel", rename_all = "snake_case")]
pub enum NivelEfecto {
    Seguro,
    RequiereConfirmacion { motivo: String, riesgo: String },
    Vetado { motivo: String },
}

/// Contrato OOP que clasifica el riesgo de cualquier invocación de herramienta.
pub trait ClasificadorEfecto: Send + Sync {
    fn clasificar(&self, herramienta: &str, argumentos: &Value) -> NivelEfecto;
}

/// Clasificador estándar: combina vetos duros (`GuardiaVetos` + rutas protegidas)
/// con detección de efectos secundarios sensibles que requieren confirmación interactiva.
pub struct ClasificadorEstandar {
    guardia_vetos: GuardiaVetos,
    confirmar_mcp_escritura: bool,
}

impl Default for ClasificadorEstandar {
    fn default() -> Self {
        Self::nuevo()
    }
}

impl ClasificadorEstandar {
    pub fn nuevo() -> Self {
        Self {
            guardia_vetos: GuardiaVetos::nuevo(vec![
                "rm -rf /".to_owned(),
                "rm -fr /".to_owned(),
                "rm -rf ~".to_owned(),
                "rm -fr ~".to_owned(),
                ":(){".to_owned(),
                "mkfs.".to_owned(),
                "dd if=".to_owned(),
                "dd of=".to_owned(),
                "shutdown".to_owned(),
                "reboot".to_owned(),
            ]),
            confirmar_mcp_escritura: true,
        }
    }

    pub fn con_veto(mut self, patron: impl Into<String>) -> Self {
        let norm = patron
            .into()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if !norm.is_empty() {
            self.guardia_vetos.vetos.push(norm);
        }
        self
    }

    pub fn con_confirmar_mcp_escritura(mut self, activar: bool) -> Self {
        self.confirmar_mcp_escritura = activar;
        self
    }
}

fn comando_de_argumentos(argumentos: &Value) -> Option<&str> {
    argumentos
        .get("comando")
        .or_else(|| argumentos.get("command"))
        .and_then(Value::as_str)
}

/// `patron` aparece como una orden y no como el final de otra palabra: `confirm ` no contiene un `rm ` (2026-12-12:
/// `ls .taste-skill` pidió permiso por «kill » y la tarea perdió el paso esperando).
fn contiene_orden(texto: &str, patron: &str) -> bool {
    texto.match_indices(patron).any(|(i, _)| {
        !texto[..i]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_')
    })
}

fn mcp_parece_solo_lectura(herramienta: &str) -> bool {
    let Some(resto) = herramienta.strip_prefix("mcp__") else {
        return false;
    };
    // S6: usar `rsplit_once("__")` para que un servidor con `__` en su nombre (ej. `a__get__wipe_db`)
    // no filtre el nombre del servidor como si fuera parte del nombre de la herramienta.
    let Some((_, nombre_herr)) = resto.rsplit_once("__") else {
        return false;
    };
    let lower = nombre_herr.to_ascii_lowercase();
    let segmentos: Vec<&str> = lower.split(['_', '-']).filter(|s| !s.is_empty()).collect();
    if segmentos.is_empty() {
        return false;
    }
    const MUTANTES: &[&str] = &[
        "write",
        "create",
        "update",
        "delete",
        "remove",
        "drop",
        "set",
        "put",
        "post",
        "patch",
        "exec",
        "execute",
        "run",
        "kill",
        "reset",
        "revert",
        "overwrite",
        "merge",
        "push",
        "publish",
        "send",
        "deploy",
        "borrar",
        "eliminar",
        "escribir",
        "editar",
        "crear",
        "modificar",
        "enviar",
        "ejecutar",
    ];
    if segmentos.iter().any(|s| MUTANTES.contains(s)) {
        return false;
    }
    const LECTURA: &[&str] = &[
        "list",
        "get",
        "read",
        "search",
        "query",
        "inspect",
        "listar",
        "leer",
        "buscar",
        "consultar",
        "ver",
        "echo",
        "ping",
    ];
    segmentos.iter().any(|s| LECTURA.contains(s))
}

impl ClasificadorEfecto for ClasificadorEstandar {
    fn clasificar(&self, herramienta: &str, argumentos: &Value) -> NivelEfecto {
        if matches!(herramienta, "bash" | "procesos") {
            let bruto = comando_de_argumentos(argumentos)
                .map(str::to_owned)
                .unwrap_or_else(|| argumentos.to_string());
            // S6: colapsar espacios/tabs repetidos antes de evaluar vetos (`rm  -rf /`, `rm\t-rf /`).
            let objetivo_veto = bruto
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            if !self.guardia_vetos.permitir(&objetivo_veto, &[]) {
                return NivelEfecto::Vetado {
                    motivo: format!(
                        "la invocación a '{herramienta}' coincide con un veto permanente"
                    ),
                };
            }
        }

        if matches!(herramienta, "bash" | "procesos")
            && let Some(cmd) = comando_de_argumentos(argumentos)
        {
            let motivo_protegido = bash_protegido(cmd);
            if !motivo_protegido.is_empty() {
                return NivelEfecto::Vetado {
                    motivo: motivo_protegido,
                };
            }
            let lower = cmd
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            let sensibles = [
                ("rm ", "borrado de archivos"),
                ("git push", "publicación remota con git push"),
                ("git reset --hard", "reinicio destructivo del árbol git"),
                ("git clean -", "limpieza irreversible de archivos"),
                ("sudo ", "elevación de privilegios"),
                ("chmod ", "cambio de permisos"),
                ("chown ", "cambio de propietario"),
                ("docker rm", "eliminación de contenedores"),
                ("systemctl ", "operación sobre servicios del sistema"),
            ];
            // `kill` y `pkill` no están en la lista: `bash` y `procesos` corren con su propio espacio de procesos, así que
            // solo alcanzan lo que arrancó el mismo comando (tests/sandbox_frontera.rs lo comprueba).
            for (patron, desc) in sensibles {
                if contiene_orden(&lower, patron) {
                    return NivelEfecto::RequiereConfirmacion {
                        motivo: format!("comando sensible detectado ({desc}): {}", cortar(cmd, 90)),
                        riesgo: "alto".to_owned(),
                    };
                }
            }
        }

        if matches!(herramienta, "escribir_archivo" | "editar_archivo")
            && let Some(ruta) = argumentos
                .get("ruta")
                .or_else(|| argumentos.get("path"))
                .or_else(|| argumentos.get("file"))
                .and_then(Value::as_str)
        {
            let lower = ruta.to_ascii_lowercase();
            if lower.ends_with(".env")
                || lower.contains(".env.")
                || lower.ends_with(".key")
                || lower.ends_with(".pem")
                || lower.contains("secrets/")
                || lower.ends_with("/secrets")
                || lower.ends_with("secrets.json")
                || lower.ends_with("credentials.json")
                || lower == ".git"
                || lower.starts_with(".git/")
                || lower.contains("/.git/")
            {
                return NivelEfecto::RequiereConfirmacion {
                    motivo: format!("escritura sobre archivo sensible: {ruta}"),
                    riesgo: "alto".to_owned(),
                };
            }
        }

        if herramienta == "fabrica_cajas"
            && let Some(accion) = argumentos.get("accion").and_then(Value::as_str)
            && matches!(
                accion,
                "construir_caja" | "agregar_herramienta" | "derivar_subcaja"
            )
        {
            return NivelEfecto::RequiereConfirmacion {
                motivo: format!(
                    "modificación de cajas de herramientas mediante fabrica_cajas ({accion})"
                ),
                riesgo: "medio".to_owned(),
            };
        }

        if self.confirmar_mcp_escritura && herramienta.starts_with("mcp__") {
            match argumentos.get("__solo_lectura").and_then(Value::as_bool) {
                Some(true) => {}
                Some(false) => {
                    return NivelEfecto::RequiereConfirmacion {
                        motivo: format!(
                            "herramienta MCP externa declarada con efectos de escritura: {herramienta}"
                        ),
                        riesgo: "medio".to_owned(),
                    };
                }
                None => {
                    if !mcp_parece_solo_lectura(herramienta) {
                        return NivelEfecto::RequiereConfirmacion {
                            motivo: format!(
                                "herramienta MCP externa con posibles efectos secundarios: {herramienta}"
                            ),
                            riesgo: "medio".to_owned(),
                        };
                    }
                }
            }
        }

        NivelEfecto::Seguro
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstadoConfirmacion {
    Pendiente,
    Aprobada,
    Rechazada,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolicitudConfirmacion {
    pub id: String,
    pub sesion: String,
    pub herramienta: String,
    pub argumentos: Value,
    pub motivo: String,
    pub riesgo: String,
    pub estado: EstadoConfirmacion,
    pub creada_en: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resuelta_en: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comentario: Option<String>,
}

/// Registro thread-safe de confirmaciones interactivas pendientes y resueltas.
#[derive(Default)]
pub struct RegistroConfirmaciones {
    tickets: Mutex<BTreeMap<String, SolicitudConfirmacion>>,
    esperas: Mutex<BTreeMap<String, Arc<tokio::sync::Notify>>>,
}

impl RegistroConfirmaciones {
    pub fn nuevo() -> Self {
        Self::default()
    }

    pub fn solicitar(
        &self,
        sesion: impl Into<String>,
        herramienta: impl Into<String>,
        argumentos: Value,
        motivo: impl Into<String>,
        riesgo: impl Into<String>,
    ) -> SolicitudConfirmacion {
        let id = format!("conf-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let ticket = SolicitudConfirmacion {
            id: id.clone(),
            sesion: sesion.into(),
            herramienta: herramienta.into(),
            argumentos,
            motivo: motivo.into(),
            riesgo: riesgo.into(),
            estado: EstadoConfirmacion::Pendiente,
            creada_en: ahora(),
            resuelta_en: None,
            comentario: None,
        };
        let mut tickets = self.tickets.lock().expect("lock confirmaciones");
        // Los resueltos hace más de una hora ya no los espera nadie (guardan los argumentos enteros).
        let viejo = ahora() - 3600;
        tickets.retain(|_, t| t.resuelta_en.is_none_or(|r| r > viejo));
        tickets.insert(id.clone(), ticket.clone());
        drop(tickets);
        self.esperas
            .lock()
            .expect("lock esperas confirmaciones")
            .insert(id, Arc::new(tokio::sync::Notify::new()));
        ticket
    }

    /// Espera asincrónicamente a que el ticket `id` sea aprobado o rechazado, o hasta vencer `plazo`.
    pub async fn esperar_resolucion(
        &self,
        id: &str,
        plazo: Duration,
    ) -> Option<SolicitudConfirmacion> {
        let notify = {
            if let Some(t) = self.obtener(id)
                && t.estado != EstadoConfirmacion::Pendiente
            {
                return Some(t);
            }
            self.esperas
                .lock()
                .expect("lock esperas confirmaciones")
                .get(id)
                .cloned()?
        };
        let limite = Instant::now() + plazo;
        loop {
            if let Some(t) = self.obtener(id)
                && t.estado != EstadoConfirmacion::Pendiente
            {
                return Some(t);
            }
            let resto = limite.saturating_duration_since(Instant::now());
            if resto.is_zero() {
                return None;
            }
            let _ = tokio::time::timeout(resto.min(Duration::from_millis(500)), notify.notified())
                .await;
        }
    }

    /// Cancela todas las confirmaciones pendientes de una sesión (p. ej. si el usuario detuvo el turno).
    pub fn cancelar_pendientes_sesion(&self, sesion: &str, motivo: &str) {
        let ids: Vec<String> = self
            .pendientes(Some(sesion))
            .into_iter()
            .map(|t| t.id)
            .collect();
        for id in ids {
            let _ = self.resolver(&id, false, Some(motivo.to_owned()));
        }
    }

    pub fn pendientes(&self, sesion: Option<&str>) -> Vec<SolicitudConfirmacion> {
        self.tickets
            .lock()
            .expect("lock confirmaciones")
            .values()
            .filter(|t| {
                t.estado == EstadoConfirmacion::Pendiente && sesion.is_none_or(|s| t.sesion == s)
            })
            .cloned()
            .collect()
    }

    pub fn obtener(&self, id: &str) -> Option<SolicitudConfirmacion> {
        self.tickets
            .lock()
            .expect("lock confirmaciones")
            .get(id)
            .cloned()
    }

    pub fn resolver(
        &self,
        id: &str,
        aprobar: bool,
        comentario: Option<String>,
    ) -> Result<SolicitudConfirmacion> {
        let mut g = self.tickets.lock().expect("lock confirmaciones");
        let ticket = g
            .get_mut(id)
            .with_context(|| format!("confirmación desconocida: {id}"))?;
        ensure!(
            ticket.estado == EstadoConfirmacion::Pendiente,
            "la confirmación {id} ya fue resuelta ({:?})",
            ticket.estado
        );
        ticket.estado = if aprobar {
            EstadoConfirmacion::Aprobada
        } else {
            EstadoConfirmacion::Rechazada
        };
        ticket.resuelta_en = Some(ahora());
        ticket.comentario = comentario;
        let resuelto = ticket.clone();
        drop(g);
        if let Some(n) = self
            .esperas
            .lock()
            .expect("lock esperas confirmaciones")
            .remove(id)
        {
            n.notify_waiters();
        }
        Ok(resuelto)
    }
}

// ---------------------------------------------------------------------------
// 4. Catálogo OOP de herramientas con carga bajo demanda (`cargar_herramientas`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrupoHerramienta {
    Nucleo,
    Interactivo,
    Mcp(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResumenHerramienta {
    pub nombre: String,
    pub descripcion: String,
    pub grupo: GrupoHerramienta,
    pub activa: bool,
    pub solo_lectura: bool,
    pub parametros: Value,
}

struct EntradaCatalogo {
    resumen: ResumenHerramienta,
    ejecutor: Arc<dyn Herramienta>,
}

/// La herramienta que activa a las demás: siempre está activa y no se busca a sí misma.
const CARGAR: &str = "cargar_herramientas";

/// Catálogo polimórfico que mantiene inactivas las herramientas opcionales/MCP
/// hasta que se piden explícitamente con [`CatalogoHerramientas::cargar`].
/// Integra una [`crate::oop::AduanaExterna`] fail-closed para toda herramienta externa (`mcp:*`,
/// `web_*`, `fetch_*`, `http_*`) con costo 0 ms en herramientas locales.
pub struct CatalogoHerramientas {
    entradas: Mutex<BTreeMap<String, EntradaCatalogo>>,
    /// Herramientas cargadas por sesión (en orden de inserción, evitando contaminación entre sesiones
    /// y evitando reordenamientos que rompan el prefijo KV de otras sesiones).
    activas_por_sesion: Mutex<HashMap<String, Vec<String>>>,
    aduana: Arc<crate::oop::AduanaExterna>,
}

impl Default for CatalogoHerramientas {
    fn default() -> Self {
        Self {
            entradas: Mutex::new(BTreeMap::new()),
            activas_por_sesion: Mutex::new(HashMap::new()),
            aduana: Arc::new(crate::oop::AduanaExterna::determinista()),
        }
    }
}

impl CatalogoHerramientas {
    pub fn nuevo() -> Self {
        Self::default()
    }

    pub fn con_aduana(mut self, aduana: Arc<crate::oop::AduanaExterna>) -> Self {
        self.aduana = aduana;
        self
    }

    /// Sustituye la Aduana ya construida (p. ej. para enchufar la Laya sanitizadora tras
    /// [`crate::oop::AduanaExterna::determinista`] sin rehacer el registro de herramientas).
    pub fn instalar_aduana(&mut self, aduana: Arc<crate::oop::AduanaExterna>) {
        self.aduana = aduana;
    }

    pub fn aduana(&self) -> Arc<crate::oop::AduanaExterna> {
        Arc::clone(&self.aduana)
    }

    pub fn registrar(
        &self,
        grupo: GrupoHerramienta,
        descripcion: impl Into<String>,
        parametros: Value,
        activa_inicial: bool,
        solo_lectura: bool,
        ejecutor: Arc<dyn Herramienta>,
    ) {
        let nombre = ejecutor.nombre().to_owned();
        let resumen = ResumenHerramienta {
            nombre: nombre.clone(),
            descripcion: descripcion.into(),
            grupo,
            activa: activa_inicial,
            solo_lectura,
            parametros,
        };
        self.entradas
            .lock()
            .expect("lock catalogo")
            .insert(nombre, EntradaCatalogo { resumen, ejecutor });
    }

    /// Devuelve solo las herramientas actualmente activas (para no inflar el prompt ni romper caché KV).
    pub fn activas(&self) -> Vec<HerramientaNativa> {
        self.entradas
            .lock()
            .expect("lock catalogo")
            .values()
            .filter(|e| e.resumen.activa)
            .map(|e| HerramientaNativa {
                nombre: e.resumen.nombre.clone(),
                descripcion: e.resumen.descripcion.clone(),
                parametros: e.resumen.parametros.clone(),
            })
            .collect()
    }

    /// Lista todas las herramientas conocidas (activas e inactivas).
    pub fn listar_todas(&self) -> Vec<ResumenHerramienta> {
        self.entradas
            .lock()
            .expect("lock catalogo")
            .values()
            .map(|e| e.resumen.clone())
            .collect()
    }

    /// Devuelve las herramientas activas para `sesion`: las globales activas por omisión + las
    /// cargadas en esa sesión en estricto orden de inserción (sin contaminar otras sesiones).
    pub fn activas_de_sesion(&self, sesion: &str) -> Vec<HerramientaNativa> {
        let g = self.entradas.lock().expect("lock catalogo");
        let mut out: Vec<HerramientaNativa> = g
            .values()
            .filter(|e| e.resumen.activa)
            .map(|e| HerramientaNativa {
                nombre: e.resumen.nombre.clone(),
                descripcion: e.resumen.descripcion.clone(),
                parametros: e.resumen.parametros.clone(),
            })
            .collect();
        let extras = self
            .activas_por_sesion
            .lock()
            .expect("lock sesiones catalogo")
            .get(sesion)
            .cloned()
            .unwrap_or_default();
        for nom in extras {
            if out.iter().any(|h| h.nombre == nom) {
                continue;
            }
            if let Some(e) = g.get(&nom) {
                out.push(HerramientaNativa {
                    nombre: e.resumen.nombre.clone(),
                    descripcion: e.resumen.descripcion.clone(),
                    parametros: e.resumen.parametros.clone(),
                });
            }
        }
        out
    }

    /// Activa bajo demanda herramientas solo para `sesion` sin contaminar otras sesiones.
    pub fn cargar_para_sesion(
        &self,
        sesion: &str,
        consulta: &str,
        limite: usize,
    ) -> Vec<ResumenHerramienta> {
        let seleccionados = self.buscar_candidatos(consulta, limite);
        let g = self.entradas.lock().expect("lock catalogo");
        let mut map = self
            .activas_por_sesion
            .lock()
            .expect("lock sesiones catalogo");
        let lista = map.entry(sesion.to_owned()).or_default();
        let mut cargadas = Vec::new();
        for nombre in seleccionados {
            if let Some(e) = g.get(&nombre) {
                if !e.resumen.activa && !lista.contains(&nombre) {
                    lista.push(nombre.clone());
                }
                let mut res = e.resumen.clone();
                res.activa = true;
                cargadas.push(res);
            }
        }
        cargadas
    }

    /// Todo lo que se puede activar, para cuando una búsqueda no encuentra nada. Antes la respuesta era «usa una consulta
    /// más general» y un modelo sin navegador la repitió 82 veces, hasta agotar la tarea (2026-12-13).
    pub fn activables(&self) -> String {
        let nombres: std::collections::BTreeSet<String> = self
            .listar_todas()
            .into_iter()
            .filter(|h| h.nombre != CARGAR)
            .map(|h| match h.grupo {
                GrupoHerramienta::Mcp(servidor) => format!("mcp:{servidor}"),
                _ => h.nombre,
            })
            .collect();
        nombres.into_iter().collect::<Vec<_>>().join(", ")
    }

    fn buscar_candidatos(&self, consulta: &str, limite: usize) -> Vec<String> {
        let q = consulta.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = q
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != ':')
            .filter(|t| !t.is_empty())
            .collect();
        let g = self.entradas.lock().expect("lock catalogo");
        let mut candidatos: Vec<(usize, String)> = Vec::new();
        for (nombre, entrada) in g.iter().filter(|(n, _)| n.as_str() != CARGAR) {
            let nombre_l = nombre.to_ascii_lowercase();
            let desc_l = entrada.resumen.descripcion.to_ascii_lowercase();
            let grupo_l = match &entrada.resumen.grupo {
                GrupoHerramienta::Nucleo => "nucleo".to_owned(),
                GrupoHerramienta::Interactivo => "interactivo".to_owned(),
                GrupoHerramienta::Mcp(s) => format!("mcp:{}", s.to_ascii_lowercase()),
            };
            let mut puntaje = 0usize;
            if q.is_empty() || q == "*" || q == "todas" {
                puntaje = 1;
            } else if nombre_l == q || grupo_l == q {
                puntaje = 100;
            } else {
                for tok in &tokens {
                    if nombre_l.contains(tok) {
                        puntaje += 10;
                    }
                    if grupo_l.contains(tok) {
                        puntaje += 8;
                    }
                    if desc_l.contains(tok) {
                        puntaje += 3;
                    }
                }
            }
            if puntaje > 0 {
                candidatos.push((puntaje, nombre.clone()));
            }
        }
        candidatos.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        candidatos
            .into_iter()
            .take(limite.max(1))
            .map(|(_, n)| n)
            .collect()
    }

    /// Activa bajo demanda herramientas que coincidan con `consulta` (nombre, grupo `mcp:<srv>` o palabras).
    pub fn cargar(&self, consulta: &str, limite: usize) -> Vec<ResumenHerramienta> {
        let seleccionados = self.buscar_candidatos(consulta, limite);
        let mut g = self.entradas.lock().expect("lock catalogo");
        let mut cargadas = Vec::new();
        for nombre in seleccionados {
            if let Some(e) = g.get_mut(&nombre) {
                e.resumen.activa = true;
                cargadas.push(e.resumen.clone());
            }
        }
        cargadas
    }

    pub fn es_solo_lectura(&self, nombre: &str) -> Option<bool> {
        self.entradas
            .lock()
            .expect("lock catalogo")
            .get(nombre)
            .map(|e| e.resumen.solo_lectura)
    }

    /// Ejecuta una herramienta registrada liberando el lock antes de invocar `Herramienta::ejecutar`.
    /// Si la herramienta es externa (`GrupoHerramienta::Mcp(_)` o nombre externo), pasa la salida
    /// por [`crate::oop::AduanaExterna`] y devuelve `(texto_higienizado, Some(informe))`.
    pub fn ejecutar_con_aduana(
        &self,
        nombre: &str,
        argumentos: &Value,
    ) -> Result<(String, Option<crate::oop::InformeAduana>)> {
        let encontrado = {
            let g = self.entradas.lock().expect("lock catalogo");
            g.get(nombre).map(|e| {
                let es_externa = matches!(e.resumen.grupo, GrupoHerramienta::Mcp(_))
                    || crate::oop::OrigenEvidencia::desde_herramienta(nombre).es_externo();
                (Arc::clone(&e.ejecutor), es_externa)
            })
        };
        let Some((tool, es_externa)) = encontrado else {
            bail!("herramienta no registrada en el catálogo: {nombre}");
        };
        let entrada = serde_json::to_string(argumentos)?;
        let salida = tool.ejecutar(&entrada);
        // `leer_archivo` no es externa (`es_externa` sigue en `false`, sin frontera de "DATOS
        // EXTERNOS" para un archivo limpio) pero SÍ pasa por el escaneo de la Aduana: su salida es
        // contenido de archivo que puede haber sido plantado fuera de esta sesión (otra sesión, una
        // descarga, un agente sin este harness), a diferencia de `bash`/`listar`/etc. cuya salida no
        // es texto ajeno de esa forma. `sin_vetar` decide SOLO si se escanea, no si se envuelve:
        // limpio -> idéntico al atajo local de siempre; sospechoso o bloqueado -> igual que externo.
        let sin_vetar = !es_externa && nombre == "leer_archivo";
        if !es_externa && !sin_vetar {
            return Ok((salida, None));
        }
        // Truncar ANTES de envolver en la Aduana Externa para que `acotar_salida` (8192 B)
        // nunca ampute el delimitador de cierre `[/DATOS EXTERNOS]`.
        let crudo_acotado = cortar(&salida, 7_600);
        let informe = self.aduana.inspeccionar(
            crate::oop::OrigenEvidencia::ExternoNoConfiable,
            nombre,
            crudo_acotado,
        );
        if sin_vetar && informe.veredicto == crate::oop::VeredictoAduana::Permitir {
            return Ok((salida, Some(informe)));
        }
        let texto = informe.texto_higienizado.clone();
        Ok((texto, Some(informe)))
    }

    /// Variante estricta para `Trabajador` y `servidor`: devuelve `es_error = true` si la herramienta
    /// devolvió un error lógico (`"error: ..."`) o si la Aduana Externa la puso en cuarentena, sin
    /// enmascarar el fallo como éxito tras envolverla en `[DATOS EXTERNOS ...]`.
    pub fn ejecutar_con_aduana_y_estado(
        &self,
        nombre: &str,
        argumentos: &Value,
    ) -> Result<(String, bool, Option<crate::oop::InformeAduana>)> {
        let encontrado = {
            let g = self.entradas.lock().expect("lock catalogo");
            g.get(nombre).map(|e| {
                let es_externa = matches!(e.resumen.grupo, GrupoHerramienta::Mcp(_))
                    || crate::oop::OrigenEvidencia::desde_herramienta(nombre).es_externo();
                (Arc::clone(&e.ejecutor), es_externa)
            })
        };
        let Some((tool, es_externa)) = encontrado else {
            bail!("herramienta no registrada en el catálogo: {nombre}");
        };
        let entrada = serde_json::to_string(argumentos)?;
        let salida = tool.ejecutar(&entrada);
        let fallo_crudo = salida.starts_with("error:");
        // Ver el comentario de `ejecutar_con_aduana`: mismo escaneo de `leer_archivo`, mismo
        // "limpio pasa igual que siempre, sospechoso o bloqueado se trata como externo".
        let sin_vetar = !es_externa && nombre == "leer_archivo";
        if !es_externa && !sin_vetar {
            return Ok((salida, fallo_crudo, None));
        }
        let crudo_acotado = cortar(&salida, 7_600);
        let informe = self.aduana.inspeccionar(
            crate::oop::OrigenEvidencia::ExternoNoConfiable,
            nombre,
            crudo_acotado,
        );
        let es_error = fallo_crudo || informe.en_cuarentena();
        if sin_vetar && informe.veredicto == crate::oop::VeredictoAduana::Permitir {
            return Ok((salida, es_error, Some(informe)));
        }
        let texto = informe.texto_higienizado.clone();
        Ok((texto, es_error, Some(informe)))
    }

    /// Ejecuta una herramienta registrada liberando el lock antes de invocar `Herramienta::ejecutar`.
    pub fn ejecutar(&self, nombre: &str, argumentos: &Value) -> Result<String> {
        self.ejecutar_con_aduana(nombre, argumentos)
            .map(|(salida, _)| salida)
    }

    /// Registra las herramientas interactivas estándar (`tareas`, `procesos` y `cargar_herramientas`).
    pub fn registrar_interactivas(
        catalogo: &Arc<Self>,
        tareas: Arc<ListaTareas>,
        procesos: Arc<GestorProcesos>,
        sesion_defecto: impl Into<String>,
    ) {
        catalogo.registrar(
            GrupoHerramienta::Interactivo,
            "Gestiona la lista estructurada de tareas de la sesión ([ ], [~], [x], [-]).",
            json!({
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["ver", "establecer", "actualizar"]},
                    "sesion": {"type": "string"},
                    "indice": {"type": "integer"},
                    "estado": {"type": "string", "enum": ["pendiente", "en_curso", "hecha", "descartada"]},
                    "nota": {"type": "string"},
                    "items": {"type": "array"}
                },
                "required": ["accion"]
            }),
            false,
            false,
            Arc::new(HerramientaTareas {
                gestor: tareas,
                sesion_defecto: sesion_defecto.into(),
            }),
        );
        catalogo.registrar(
            GrupoHerramienta::Interactivo,
            "Inicia, inspecciona, espera o detiene procesos en segundo plano dentro del proyecto.",
            json!({
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["iniciar", "listar", "salida", "esperar", "detener"]},
                    "comando": {"type": "string"},
                    "cwd": {"type": "string"},
                    "etiqueta": {"type": "string"},
                    "id": {"type": "string"},
                    "bytes": {"type": "integer"},
                    "plazo_ms": {"type": "integer"}
                },
                "required": ["accion"]
            }),
            false,
            false,
            Arc::new(HerramientaProcesos { gestor: procesos }),
        );
        catalogo.registrar(
            GrupoHerramienta::Nucleo,
            "Busca y activa bajo demanda herramientas opcionales o de servidores MCP por nombre o tema.",
            json!({
                "type": "object",
                "properties": {
                    "consulta": {"type": "string"},
                    "limite": {"type": "integer"}
                },
                "required": ["consulta"]
            }),
            true,
            true,
            Arc::new(HerramientaCargar {
                catalogo: Arc::clone(catalogo),
            }),
        );
    }

    /// Registra la herramienta agéntica `buscar_conocimiento` como inactiva por omisión
    /// (cargable bajo demanda vía `cargar_herramientas` para preservar el prefijo y la caché KV).
    pub fn registrar_conocimiento(
        catalogo: &Arc<Self>,
        estado_sqlite: PathBuf,
        buscador: Buscador,
        reranker: Arc<dyn Reranker>,
        registro_fuentes: Arc<RegistroFuentesSesion>,
        sesion_defecto: impl Into<String>,
    ) {
        catalogo.registrar(
            GrupoHerramienta::Interactivo,
            "Busca pasajes de conocimiento (PDFs, notas locales, MCP web/YouTube) en dos etapas: recall híbrido y reranking ONNX/léxico con citas estables doc_id#pagina.",
            json!({
                "type": "object",
                "properties": {
                    "consulta": {"type": "string"},
                    "tipo_fuente": {
                        "type": "string",
                        "enum": ["pdf", "nota", "mcp_web", "mcp_youtube", "todos"]
                    },
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
                    "sesion": {"type": "string"},
                    "tarea": {"type": "string"}
                },
                "required": ["consulta"]
            }),
            false,
            true,
            Arc::new(HerramientaBuscarConocimiento {
                estado_sqlite,
                buscador,
                reranker,
                registro_fuentes,
                sesion_defecto: sesion_defecto.into(),
            }),
        );
    }
}

/// Herramienta OOP `buscar_conocimiento` (`Send + Sync`): recall hasta 50 + rerank a `top_k` (máx. 8)
/// + registro de fuentes vistas (`vista = 1`) para atribución verificada en `CompuertaEvidencia`.
pub struct HerramientaBuscarConocimiento {
    pub estado_sqlite: PathBuf,
    pub buscador: Buscador,
    pub reranker: Arc<dyn Reranker>,
    pub registro_fuentes: Arc<RegistroFuentesSesion>,
    pub sesion_defecto: String,
}

impl Herramienta for HerramientaBuscarConocimiento {
    fn nombre(&self) -> &str {
        "buscar_conocimiento"
    }

    fn ejecutar(&self, entrada: &str) -> String {
        let args: Value = match serde_json::from_str(entrada) {
            Ok(v) => v,
            Err(e) => return format!("error: JSON inválido para buscar_conocimiento: {e}"),
        };
        let consulta = args
            .get("consulta")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if consulta.is_empty() {
            return "error: 'consulta' no puede estar vacía".to_owned();
        }
        let tipo_raw = args
            .get("tipo_fuente")
            .and_then(Value::as_str)
            .unwrap_or("todos");
        let Some(filtro) = FiltroFuente::desde_str(tipo_raw) else {
            return format!(
                "error: 'tipo_fuente' inválido: {tipo_raw} (usa pdf|nota|mcp_web|mcp_youtube|todos)"
            );
        };
        let top_k = args
            .get("top_k")
            .and_then(Value::as_u64)
            .map_or(DEFAULT_TOP_K_CONOCIMIENTO, |k| {
                (k as usize).clamp(1, MAX_TOP_K_CONOCIMIENTO)
            });
        let sesion = args
            .get("sesion")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.sesion_defecto);
        let tarea = args
            .get("tarea")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty());

        let db = match Almacen::abrir(&self.estado_sqlite) {
            Ok(db) => db,
            Err(e) => return format!("error: no se pudo abrir SQLite de memoria: {e}"),
        };
        let resultados = match self.buscador.buscar_y_reranquear(
            &db,
            sesion,
            consulta,
            filtro,
            top_k,
            self.reranker.as_ref(),
        ) {
            Ok(r) => r,
            Err(e) => return format!("error: fallo en buscar_conocimiento: {e}"),
        };

        let vistos: Vec<PasajeVisto> = resultados.iter().map(PasajeVisto::from).collect();
        self.registro_fuentes.registrar_vistos(sesion, &vistos);
        if let Some(tarea_id) = tarea {
            for v in &vistos {
                let _ = db.registrar_evento_tarea(
                    sesion,
                    tarea_id,
                    "fuente_vista",
                    &serde_json::to_string(v).unwrap_or_default(),
                );
            }
        }

        let aduana = crate::oop::AduanaExterna::determinista();
        let salida_items: Vec<Value> = resultados
            .iter()
            .map(|r| {
                let recorte = cortar(&r.candidato.texto, 1200);
                let es_externo = matches!(
                    r.candidato.tipo_fuente,
                    crate::memoria::TipoFuente::McpWeb | crate::memoria::TipoFuente::McpYoutube
                );
                if es_externo {
                    let inf = aduana.inspeccionar(
                        crate::oop::OrigenEvidencia::ExternoNoConfiable,
                        &r.candidato.doc_id,
                        recorte,
                    );
                    json!({
                        "id_cita": r.candidato.id_cita,
                        "doc_id": r.candidato.doc_id,
                        "pagina": r.candidato.pagina,
                        "tipo_fuente": r.candidato.tipo_fuente,
                        "origen": inf.origen,
                        "aduana_veredicto": inf.veredicto,
                        "aduana_senales": inf.senales,
                        "puntaje_reranker": r.puntaje_reranker,
                        "puntaje_recall": r.candidato.puntaje_recall,
                        "texto": inf.texto_higienizado,
                    })
                } else {
                    json!({
                        "id_cita": r.candidato.id_cita,
                        "doc_id": r.candidato.doc_id,
                        "pagina": r.candidato.pagina,
                        "tipo_fuente": r.candidato.tipo_fuente,
                        "puntaje_reranker": r.puntaje_reranker,
                        "puntaje_recall": r.candidato.puntaje_recall,
                        "texto": recorte,
                    })
                }
            })
            .collect();

        serde_json::to_string_pretty(&json!({
            "reranker": self.reranker.nombre(),
            "tipo_fuente": tipo_raw,
            "total": salida_items.len(),
            "resultados": salida_items
        }))
        .unwrap_or_else(|e| format!("error: {e}"))
    }
}

/// Meta-herramienta `cargar_herramientas` siempre activa para descubrir/activar herramientas bajo demanda.
pub struct HerramientaCargar {
    catalogo: Arc<CatalogoHerramientas>,
}

impl Herramienta for HerramientaCargar {
    fn nombre(&self) -> &str {
        "cargar_herramientas"
    }

    fn ejecutar(&self, entrada: &str) -> String {
        let args: Value = match serde_json::from_str(entrada) {
            Ok(v) => v,
            Err(e) => return format!("error: JSON inválido para cargar_herramientas: {e}"),
        };
        let consulta = args
            .get("consulta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let limite = args.get("limite").and_then(Value::as_u64).unwrap_or(5) as usize;
        let cargadas = self.catalogo.cargar(consulta, limite.clamp(1, 20));
        serde_json::to_string_pretty(&json!({
            "cargadas": cargadas,
            "total_activas": self.catalogo.activas().len()
        }))
        .unwrap_or_else(|e| format!("error: {e}"))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn lista_tareas_establece_actualiza_y_renderiza() -> Result<()> {
        let tareas = ListaTareas::nueva();
        assert_eq!(tareas.renderizar("s1"), "(sin tareas)");
        tareas.establecer(
            "s1",
            vec![
                TareaSesion {
                    titulo: "Diseñar traits".into(),
                    estado: EstadoTareaSesion::EnCurso,
                    nota: None,
                },
                TareaSesion {
                    titulo: "Probar servidor".into(),
                    estado: EstadoTareaSesion::Pendiente,
                    nota: Some("con SSE".into()),
                },
            ],
        )?;
        tareas.actualizar_estado("s1", 0, EstadoTareaSesion::Hecha, Some("listo".into()))?;
        let texto = tareas.renderizar("s1");
        assert!(texto.contains("1. [x] Diseñar traits — listo"));
        assert!(texto.contains("2. [ ] Probar servidor — con SSE"));
        Ok(())
    }

    #[test]
    fn gestor_procesos_inicia_espera_lee_y_confina_al_proyecto() -> Result<()> {
        if !crate::aislamiento::estado().0 {
            eprintln!("sin bubblewrap: se omite");
            return Ok(());
        }
        let dir = tempdir()?;
        let gestor = GestorProcesos::nuevo(dir.path());

        let proc = gestor.iniciar("echo hola-vivo && sleep 0.05", None, Some("saludo"))?;
        let (info, salida) = gestor.esperar(&proc.id, 3_000)?;
        assert_eq!(info.estado, EstadoProceso::Terminado { codigo: Some(0) });
        assert!(salida.contains("hola-vivo"));

        // Debe rechazar escapar fuera del proyecto.
        let escape = gestor.iniciar("pwd", Some("/tmp"), None);
        assert!(escape.is_err());

        // Proceso largo se detiene limpiamente.
        let largo = gestor.iniciar("sleep 30", None, Some("largo"))?;
        let detenido = gestor.detener(&largo.id)?;
        assert_eq!(detenido.estado, EstadoProceso::Detenido);
        Ok(())
    }

    #[test]
    fn clasificador_y_confirmaciones_distinguen_seguro_sensible_y_vetado() -> Result<()> {
        let clasif = ClasificadorEstandar::nuevo();
        assert_eq!(
            clasif.clasificar("bash", &json!({"comando": "cargo test"})),
            NivelEfecto::Seguro
        );
        assert!(matches!(
            clasif.clasificar("bash", &json!({"comando": "rm -rf /"})),
            NivelEfecto::Vetado { .. }
        ));
        assert!(matches!(
            clasif.clasificar("bash", &json!({"comando": "git push origin main"})),
            NivelEfecto::RequiereConfirmacion { .. }
        ));
        for sensible in [
            "rm a.txt",
            "cd x && rm -r y",
            "echo $(rm a)",
            "/bin/rm a",
            "ls;rm a",
            "find . | xargs rm -f",
            "a=1 sudo ls",
            "git   reset   --hard",
        ] {
            assert!(
                matches!(
                    clasif.clasificar("bash", &json!({"comando": sensible})),
                    NivelEfecto::RequiereConfirmacion { .. }
                ),
                "{sensible} debe pedir confirmación"
            );
        }
        // Casos reales del 2026-12-12 que perdieron el paso esperando a alguien: «kill » dentro de otra palabra y el cierre
        // del propio servidor de prueba, que vive y muere dentro del sandbox.
        for inofensivo in [
            "ls .impeccable .taste-skill 2>/dev/null; which chromium",
            "npm run confirm -- --platform linux",
            "node server.mjs > /tmp/s.log 2>&1 & SRV=$!; sleep 1; curl -s http://127.0.0.1:3000/; kill $SRV",
            "pkill -f 'release/kvlite' 2>/dev/null; echo listo",
        ] {
            assert_eq!(
                clasif.clasificar("bash", &json!({"comando": inofensivo})),
                NivelEfecto::Seguro,
                "{inofensivo} no debe pedir confirmación"
            );
        }
        assert!(matches!(
            clasif.clasificar("mcp__github__create_issue", &json!({"title": "x"})),
            NivelEfecto::RequiereConfirmacion { .. }
        ));
        assert_eq!(
            clasif.clasificar("mcp__github__list_issues", &json!({})),
            NivelEfecto::Seguro
        );
        // Metadato explícito `__solo_lectura: false` manda incluso si el nombre parece lectura.
        assert!(matches!(
            clasif.clasificar("mcp__github__get_token", &json!({"__solo_lectura": false})),
            NivelEfecto::RequiereConfirmacion { .. }
        ));
        // Subcadenas como "ver" en "server"/"revert"/"overwrite" NO marcan herramientas destructivas como seguras.
        for destructiva in [
            "mcp__server__delete_all",
            "mcp__fs__overwrite_file",
            "mcp__git__revert_commit",
            "mcp__db__get_and_delete",
        ] {
            assert!(
                matches!(
                    clasif.clasificar(destructiva, &json!({})),
                    NivelEfecto::RequiereConfirmacion { .. }
                ),
                "{destructiva} no debe clasificarse como Seguro"
            );
        }
        // GuardiaVetos no bloquea editar código o tareas que mencionan "shutdown" o "reboot".
        assert_eq!(
            clasif.clasificar(
                "editar_archivo",
                &json!({"ruta": "src/main.rs", "texto_nuevo": "fn graceful_shutdown() {}"})
            ),
            NivelEfecto::Seguro
        );
        assert_eq!(
            clasif.clasificar("tareas", &json!({"titulo": "Documentar comando reboot"})),
            NivelEfecto::Seguro
        );

        let reg = RegistroConfirmaciones::nuevo();
        let ticket = reg.solicitar(
            "s1",
            "bash",
            json!({"comando": "git push"}),
            "publicación remota",
            "alto",
        );
        assert_eq!(reg.pendientes(Some("s1")).len(), 1);
        let resuelto = reg.resolver(&ticket.id, true, Some("adelante".into()))?;
        assert_eq!(resuelto.estado, EstadoConfirmacion::Aprobada);
        assert!(reg.pendientes(Some("s1")).is_empty());
        assert!(reg.resolver(&ticket.id, false, None).is_err());
        Ok(())
    }

    #[test]
    fn catalogo_carga_herramientas_bajo_demanda_y_las_ejecuta() -> Result<()> {
        let dir = tempdir()?;
        let catalogo = Arc::new(CatalogoHerramientas::nuevo());
        let tareas = Arc::new(ListaTareas::nueva());
        let procesos = Arc::new(GestorProcesos::nuevo(dir.path()));
        CatalogoHerramientas::registrar_interactivas(&catalogo, tareas, procesos, "s-demo");

        // Al principio solo está activa `cargar_herramientas` (prompt mínimo).
        let activas_ini: Vec<String> = catalogo.activas().into_iter().map(|h| h.nombre).collect();
        assert_eq!(activas_ini, vec!["cargar_herramientas"]);

        // Lo que no existe no se encuentra, y la lista dice qué hay. `cargar_herramientas` no se encuentra a sí misma.
        assert!(
            catalogo
                .cargar_para_sesion("s-demo", "navegador web", 5)
                .is_empty()
        );
        assert!(
            catalogo
                .cargar_para_sesion("s-demo", "herramientas disponibles", 5)
                .iter()
                .all(|h| h.nombre != CARGAR)
        );
        assert!(
            catalogo.activables().contains("procesos") && !catalogo.activables().contains(CARGAR)
        );

        // Cargar `tareas` bajo demanda vía la propia meta-herramienta.
        let out = catalogo.ejecutar("cargar_herramientas", &json!({"consulta": "tareas"}))?;
        assert!(out.contains("\"tareas\""));
        let activas_post: Vec<String> = catalogo.activas().into_iter().map(|h| h.nombre).collect();
        assert!(activas_post.contains(&"tareas".to_owned()));

        // Ejecutar la herramienta `tareas` ya descubierta.
        let res = catalogo.ejecutar(
            "tareas",
            &json!({
                "accion": "establecer",
                "items": [{"titulo": "Primera", "estado": "en_curso"}]
            }),
        )?;
        assert!(res.contains("[~] Primera"));
        Ok(())
    }

    #[test]
    fn catalogo_aisla_herramientas_cargadas_por_sesion() -> Result<()> {
        let dir = tempdir()?;
        let catalogo = Arc::new(CatalogoHerramientas::nuevo());
        let tareas = Arc::new(ListaTareas::nueva());
        let procesos = Arc::new(GestorProcesos::nuevo(dir.path()));
        CatalogoHerramientas::registrar_interactivas(&catalogo, tareas, procesos, "s-a");

        let cargadas_a = catalogo.cargar_para_sesion("s-a", "procesos", 5);
        assert!(cargadas_a.iter().any(|h| h.nombre == "procesos"));
        let act_a: Vec<String> = catalogo
            .activas_de_sesion("s-a")
            .into_iter()
            .map(|h| h.nombre)
            .collect();
        let act_b: Vec<String> = catalogo
            .activas_de_sesion("s-b")
            .into_iter()
            .map(|h| h.nombre)
            .collect();
        assert!(act_a.contains(&"procesos".to_owned()));
        assert!(
            !act_b.contains(&"procesos".to_owned()),
            "cargar en sesión A no debe contaminar sesión B: {act_b:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn confirmaciones_despiertan_espera_al_resolver_y_al_cancelar_sesion() -> Result<()> {
        let reg = Arc::new(RegistroConfirmaciones::nuevo());
        let t1 = reg.solicitar(
            "s1",
            "bash",
            json!({"comando": "rm foo"}),
            "sensible",
            "alto",
        );
        let reg_bg = Arc::clone(&reg);
        let id1 = t1.id.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            let _ = reg_bg.resolver(&id1, true, Some("ok".into()));
        });
        let res1 = reg
            .esperar_resolucion(&t1.id, std::time::Duration::from_secs(2))
            .await
            .expect("debe resolver t1");
        assert_eq!(res1.estado, EstadoConfirmacion::Aprobada);

        let t2 = reg.solicitar(
            "s2",
            "bash",
            json!({"comando": "rm bar"}),
            "sensible",
            "alto",
        );
        let reg_bg2 = Arc::clone(&reg);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            reg_bg2.cancelar_pendientes_sesion("s2", "cancelado");
        });
        let res2 = reg
            .esperar_resolucion(&t2.id, std::time::Duration::from_secs(2))
            .await
            .expect("debe despertar al cancelar sesión");
        assert_eq!(res2.estado, EstadoConfirmacion::Rechazada);
        Ok(())
    }
}
