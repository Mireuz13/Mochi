use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use harness_vivo::{
    aprendizaje, checkpoints,
    contexto::{self, Politica},
    cuaderno,
    memoria::Buscador,
    motor::{FabricaMotores, Motores, leer_motor},
    persistencia::{Almacen, consulta_fts},
    temporal::{self, Conocimiento, NuevoHecho},
    tipos::{Criterio, OpcionesPerfil, PresupuestoTarea, ahora},
    trabajador::Trabajador,
};
use serde::Serialize;
use std::{path::PathBuf, sync::Arc, time::Duration};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[arg(long, global = true, env = "HARNESS_VIVO_ESTADO")]
    estado: Option<PathBuf>,
    #[command(subcommand)]
    comando: Comando,
}

#[derive(Subcommand)]
enum Comando {
    /// Crea un harness raíz vinculado a un proyecto.
    Iniciar {
        perfil: String,
        #[arg(long, default_value = ".")]
        proyecto: PathBuf,
        #[arg(long, default_value = "demo")]
        motor: String,
        #[arg(long, default_value_t = 24_000)]
        contexto_bytes: usize,
        #[arg(long)]
        bash: bool,
        #[arg(long)]
        crear_hijos: bool,
        /// Habilita cuaderno acotado y creación de skills desde el agente.
        #[arg(long)]
        memoria_autonoma: bool,
        /// Instrucción fija de rol o especialidad del perfil.
        #[arg(long)]
        rol: Option<String>,
    },
    /// Destila la experiencia de una tarea (también si no terminó, con --forzar) en el almacén de
    /// `HARNESS_VIVO_EXPERIENCIA`.
    Destilar {
        tarea: String,
        #[arg(long)]
        forzar: bool,
        /// Imprime el pedido de revisión de la habilidad en vez de enviarlo al modelo.
        #[arg(long)]
        mostrar_pedido: bool,
    },
    /// Por lección de `HARNESS_VIVO_EXPERIENCIA`: cómo salieron las tareas que la vieron y las que quedaron de control
    /// (`memoria_con_control`).
    ExperienciaEfecto,
    /// Exporta (solo números, JSONL) las señales que ve `nucleo_jepa`, para entrenarlo con las mismas reglas que
    /// corren en producción. Abre las trazas en solo lectura.
    JepaExportar {
        /// Archivo de texto con una ruta SQLite por línea.
        #[arg(long)]
        lista: PathBuf,
        #[arg(long)]
        salida: PathBuf,
        /// Tareas reservadas: se omite la que tenga este texto en el archivo o el objetivo.
        #[arg(long)]
        excluir: Vec<String>,
    },
    /// Repasa las tareas de esas trazas en el orden en que corrieron y compara, antes de que aprendan de cada una,
    /// cómo predicen JEPA solo, el adaptador v1 y el v2 (`jepa_adaptador_v2`). No corre modelos. Solo lectura.
    JepaRepasar {
        /// Archivo de texto con una ruta SQLite por línea, o el `.jsonl` que escribió `jepa-exportar`.
        #[arg(long)]
        lista: PathBuf,
        #[arg(long)]
        excluir: Vec<String>,
        /// Solo los encargos de la parte `k/n`: para medir una red entrenada sin ellos.
        #[arg(long)]
        parte: Option<String>,
        /// Solo tareas que empezaron desde esta hora (segundos Unix).
        #[arg(long, default_value_t = 0)]
        desde: i64,
    },
    /// Muestra la nota que el harness le agrega al modelo después de editar ese archivo (`chequeo_tras_edicion`).
    NotaEdicion {
        proyecto: PathBuf,
        /// Archivo editado, relativo al proyecto. Decide qué chequeo corresponde.
        #[arg(default_value = "src/main.rs")]
        ruta: String,
    },
    /// Estima los priors de la memoria del mundo (`mundo_jepa`): por tipo de falla, con qué tasa un bloque de ediciones
    /// arregla al menos un caso. Lee trazas SQLite (bloque a bloque) y `progreso.json` (turno a turno). Solo lectura.
    MundoPriors {
        #[arg(long)]
        traza: Vec<PathBuf>,
        #[arg(long)]
        progreso: Vec<PathBuf>,
        /// Cuántas observaciones vale el prior.
        #[arg(long, default_value_t = 4.0)]
        kappa: f64,
        /// Escribe los intentos de las trazas (uno por línea, JSON) para medir otras cabezas fuera del binario.
        #[arg(long)]
        exportar: Option<PathBuf>,
    },
    /// `guardia_final` a mano sobre una tarea terminada (necesita el interruptor `guardia_final`).
    GuardiaFinal { tarea: String },
    /// Crea un harness hijo con memoria, herramientas y skills heredadas.
    Heredar {
        padre: String,
        hijo: String,
        #[arg(long)]
        solo_lectura: bool,
        #[arg(long)]
        crear_hijos: bool,
        /// Habilita cuaderno acotado y creación de skills desde el agente.
        #[arg(long)]
        memoria_autonoma: bool,
        /// Motor propio para este perfil especializado.
        #[arg(long)]
        motor: Option<String>,
        /// Instrucción fija de rol o especialidad del perfil.
        #[arg(long)]
        rol: Option<String>,
    },
    /// Registra un perfil hijo que especializa la verificación del cierre.
    EspecialistaCierre { perfil: String },
    /// Abre una sesión; --desde hereda una instantánea de su antecedente.
    Sesion {
        perfil: String,
        #[arg(long)]
        desde: Option<String>,
    },
    /// Guarda o revisa una nota aprobada dentro del perfil.
    Recordar {
        perfil: String,
        clave: String,
        nota: String,
    },
    /// Registra el contenido y metadatos de un SKILL.md.
    Skill { perfil: String, archivo: PathBuf },
    /// Registra un comando de proyecto heredable para un perfil que permite bash.
    Herramienta {
        perfil: String,
        nombre: String,
        comando: String,
        #[arg(long)]
        descripcion: String,
    },
    /// Retira una memoria o skill mediante una revisión que la oculta.
    Retirar {
        perfil: String,
        tipo: String,
        clave: String,
    },
    /// Encola trabajo autónomo.
    Encolar {
        sesion: String,
        objetivo: String,
        #[arg(long, default_value_t = 256)]
        pasos: u32,
        #[arg(long, default_value_t = 5)]
        reintentos: u32,
        #[arg(long, default_value_t = 72)]
        horas: u32,
        #[arg(long, default_value_t = 0)]
        dentro_de_segundos: u32,
        #[arg(long)]
        exacta: Option<String>,
        #[arg(long)]
        contiene: Vec<String>,
        #[arg(long = "requiere-herramienta")]
        requiere_herramienta: Vec<String>,
        #[arg(long = "requiere-observacion")]
        requiere_observacion: Vec<String>,
        #[arg(long)]
        aprender_de_errores: bool,
    },
    /// Consulta una tarea por su identificador.
    Estado { tarea: String },
    /// Enumera tareas de un perfil.
    Tareas { perfil: String },
    /// Lee o busca en el historial visible de una sesión.
    Historial {
        sesion: String,
        #[arg(long)]
        buscar: Option<String>,
        #[arg(long, default_value_t = 30)]
        limite: usize,
    },
    /// Indexa por lotes el historial visible de una sesión.
    IndexarMemoria {
        sesion: String,
        #[command(flatten)]
        memoria: MemoriaArgs,
        #[arg(long, default_value_t = 200)]
        eventos: usize,
    },
    /// Prepara el índice compacto de pasajes antiguos conservando sus vectores.
    CompactarMemoria {
        sesion: String,
        #[command(flatten)]
        memoria: MemoriaArgs,
        #[arg(long, default_value_t = 10_000)]
        pasajes: usize,
    },
    /// Busca evidencias por palabras y significado.
    BuscarMemoria {
        sesion: String,
        consulta: String,
        #[command(flatten)]
        memoria: MemoriaArgs,
        #[arg(long, default_value_t = 8)]
        limite: usize,
    },
    /// Registra o consulta un hecho con vigencia y evidencia.
    Hecho {
        #[command(subcommand)]
        accion: HechoCli,
    },
    /// Muestra presupuesto, decisión y referencias elegidas para un turno.
    Contexto {
        tarea: String,
        #[command(flatten)]
        selector: Selector,
        #[arg(long)]
        mostrar_prompt: bool,
        /// Imprime los avisos del final de la conversación (modo nativo).
        #[arg(long)]
        mostrar_avisos: bool,
        /// Mide la entrada y reserva tokens de salida con el motor configurado.
        #[arg(long)]
        medir_ventana: bool,
    },
    /// Procesa la cola hasta quedar vacía o permanece a la espera.
    Worker {
        #[command(flatten)]
        selector: Selector,
        #[arg(long)]
        vigilar: bool,
        #[arg(long, default_value_t = 120)]
        plazo_segundos: u64,
    },
    /// Pausa una tarea en la próxima frontera de ejecución.
    Pausar { tarea: String },
    /// Reactiva una tarea pausada.
    Reanudar {
        tarea: String,
        #[arg(long)]
        revisado: bool,
    },
    /// Cancela una tarea en la próxima frontera de ejecución.
    Cancelar { tarea: String },
    /// Guarda una corrección verificada de una tarea cerrada.
    Corregir { tarea: String, respuesta: String },
    /// Muestra errores comprobados y correcciones de un perfil.
    Aprendizaje { perfil: String },
    /// Muestra las lecciones verificadas publicadas por el perfil.
    Lecciones {
        perfil: String,
        #[arg(long, default_value_t = 40)]
        limite: usize,
    },
    /// Exporta las correcciones a un JSONL de entrenamiento y reserva.
    Exportar {
        perfil: String,
        salida: PathBuf,
        /// Prepara cada objetivo con el ensamblador del worker en una sesión aislada.
        #[arg(long)]
        para_worker: bool,
        /// Incluye el formato directo de los objetivos asignados a entrenamiento.
        #[arg(long, requires = "para_worker")]
        incluir_directos: bool,
        #[command(flatten)]
        selector: Selector,
    },
    /// Evalúa una candidata contra el modelo activo en casos separados.
    Evaluar {
        perfil: String,
        #[arg(long)]
        candidata: String,
        #[arg(long)]
        casos: PathBuf,
        /// Casos JSONL que se ejecutan en el worker real con estado aislado.
        #[arg(long)]
        banco_worker: Option<PathBuf>,
        #[command(flatten)]
        selector: Selector,
        /// GGUF servido por el modelo base, para guardar mediciones reanudables.
        #[arg(long, requires = "gguf_candidata")]
        gguf_base: Option<PathBuf>,
        /// GGUF servido por la candidata que se va a evaluar.
        #[arg(long, requires = "gguf_base")]
        gguf_candidata: Option<PathBuf>,
        /// Máximo de tokens por respuesta, común a ambos motores GGUF (predeterminado: 512).
        #[arg(long, requires = "gguf_base")]
        gguf_max_salida: Option<u32>,
        #[arg(long)]
        promover: bool,
        #[arg(long, default_value_t = 90)]
        plazo_segundos: u64,
    },
    /// Califica nuevas candidatas a partir de correcciones del perfil.
    Autoajuste {
        perfil: String,
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        vigilar: bool,
        #[arg(long, default_value_t = 300)]
        intervalo_segundos: u64,
        #[command(flatten)]
        selector: Selector,
    },
    /// Entrena un adaptador local o lo fusiona con su modelo base.
    Lora {
        #[arg(long, default_value = "python3")]
        python: PathBuf,
        /// Exporta correcciones verificadas directamente desde este perfil.
        #[arg(long)]
        perfil: Option<String>,
        /// Combina los dos formatos al exportar correcciones de un perfil en modo worker.
        #[arg(long, requires = "perfil")]
        incluir_directos: bool,
        #[command(flatten)]
        selector: Selector,
        #[arg(last = true, required = true)]
        argumentos: Vec<String>,
    },
    /// Revierte el modelo promovido más reciente.
    Revertir { perfil: String },
    /// Lista checkpoints automáticos capturados antes de editar archivos en una tarea.
    Checkpoints {
        tarea: String,
        #[arg(long, default_value_t = 50)]
        limite: usize,
    },
    /// Revierte los archivos modificados de una tarea hasta el último paso o hasta `--hasta ID`.
    Rollback {
        tarea: String,
        #[arg(long)]
        hasta: Option<i64>,
    },
    /// Gestiona el cuaderno persistente acotado (`usuario` / `proyecto`) del perfil.
    Cuaderno {
        #[command(subcommand)]
        accion: CuadernoCli,
    },
    /// Diagnóstico: corre las pruebas de contrato de la especificación sobre un proyecto, sin sandbox
    /// ni estado (las mismas que el worker hace antes de aceptar un cierre).
    ProbarContrato {
        proyecto: PathBuf,
        /// Invocación base del modelo (p. ej. "./target/release/x --n 5"); sin ella, solo servidor.
        #[arg(long)]
        base: Option<String>,
        /// Solo mostrar el guion de bash, sin correrlo.
        #[arg(long)]
        guion: bool,
    },
    /// Exporta trayectorias multi-turno con herramientas a JSONL.
    ExportarTrayectorias {
        perfil: String,
        salida: PathBuf,
        #[arg(long)]
        incluir_fallidas: bool,
        /// Incluye `controles` con el `documento_control` exacto por paso (entrada para LoRA HPD 3 vistas).
        #[arg(long)]
        con_control: bool,
    },
    /// Muestra salud de RAM/SQLite, anomalías silenciosas («pasadas como verde»), JEPA y memoria.
    Diagnostico {
        #[arg(long, default_value_t = 12)]
        ultimas: usize,
        #[arg(long)]
        json: bool,
    },
    /// Analiza experiencias recientes, actualiza la Meta-Caja de Conductas (skills) y puntúa trayectorias RL.
    Conductas {
        #[arg(long, default_value_t = 25)]
        ultimas: usize,
        #[arg(long)]
        json: bool,
        /// Contrasta Conductas a Erradicar entre `--estado` (base) y esta base SQLite candidata (ej. nuevo LoRA).
        #[arg(long)]
        contrastar: Option<PathBuf>,
        /// Contrasta Conductas a Erradicar entre los dos modelos/LoRAs más recientes dentro de la misma base SQLite.
        #[arg(long)]
        contrastar_modelos: bool,
    },
    /// Ejecuta el ciclo diario de mantenimiento, compactación int8 de memoria e informe de bugs silenciosos.
    CicloDiario {
        /// Carpeta donde guardar `diario-YYYY-MM-DD.{json,md}` (por defecto `<dir_estado>/informes`).
        #[arg(long)]
        informes: Option<PathBuf>,
        /// Solo genera el informe sin compactar ni podar la base.
        #[arg(long)]
        solo_informe: bool,
        /// Ejecutar incluso si hay tareas activas o en cola.
        #[arg(long)]
        forzar: bool,
    },
    /// Levanta el servidor interactivo HTTP + SSE (AG-UI) con MCP, confirmaciones, procesos y tareas.
    Servir {
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: String,
        #[arg(long, default_value = ".")]
        proyecto: PathBuf,
        #[arg(long, env = "HARNESS_VIVO_MCP_CONFIG")]
        mcp_config: Option<PathBuf>,
        /// Archivo `0600` donde se guarda el token aleatorio de este arranque (por defecto `<estado>/servidor.token`).
        #[arg(long, env = "HARNESS_VIVO_TOKEN_ARCHIVO")]
        token_archivo: Option<PathBuf>,
        #[command(flatten)]
        selector: Selector,
    },
    /// Valida un parche candidato del harness en sandbox aislado y calcula su dictamen multi-harness.
    Evolucionar {
        /// Directorio fuente del harness que se copiará al sandbox aislado.
        #[arg(long, default_value = ".")]
        origen: PathBuf,
        /// Archivo unified diff (`.patch`) a probar en el sandbox; si se omite, valida el árbol actual.
        #[arg(long)]
        parche: Option<PathBuf>,
        /// JSON con `{ "base": MetricaHarness, "candidato": MetricaHarness, "referencias": [...] }`.
        #[arg(long)]
        metricas: Option<PathBuf>,
        /// Caché opcional de `CARGO_TARGET_DIR` exclusiva del sandbox (nunca `target/release`).
        #[arg(long)]
        target_sandbox: Option<PathBuf>,
        /// Desactiva el bono por mejora de velocidad/costo (usa solo penalización proporcional).
        #[arg(long)]
        solo_penalizacion: bool,
        /// Exige que el candidato no quede por debajo de los harnesses de referencia.
        #[arg(long)]
        exigir_paridad_referencias: bool,
        /// Omite `cargo test --lib` dentro del sandbox (solo ejecuta `cargo check --tests`).
        #[arg(long)]
        sin_pruebas: bool,
        /// Archivo JSONL donde registrar el intento de evolución.
        #[arg(long)]
        registro: Option<PathBuf>,
        #[arg(long, default_value_t = 180)]
        plazo_segundos: u64,
    },
}

#[derive(Subcommand)]
enum CuadernoCli {
    Ver {
        perfil: String,
        #[arg(default_value = "proyecto")]
        ambito: String,
    },
    Agregar {
        perfil: String,
        #[arg(long, default_value = "proyecto")]
        ambito: String,
        texto: String,
    },
    Reemplazar {
        perfil: String,
        #[arg(long, default_value = "proyecto")]
        ambito: String,
        anterior: String,
        texto: String,
    },
    Quitar {
        perfil: String,
        #[arg(long, default_value = "proyecto")]
        ambito: String,
        texto: String,
    },
}

#[derive(Subcommand)]
enum HechoCli {
    Registrar {
        sesion: String,
        clave: String,
        #[arg(long)]
        asunto: String,
        #[arg(long, required_unless_present = "retirar", conflicts_with = "retirar")]
        valor: Option<String>,
        #[arg(long)]
        retirar: bool,
        #[arg(long)]
        desde: String,
        #[arg(long)]
        evidencia: i64,
    },
    /// Vincula un campo JSON de un comando a un hecho heredable.
    Vincular {
        perfil: String,
        clave: String,
        comando: String,
        #[arg(long)]
        asunto: String,
        #[arg(long)]
        valor_json: String,
        #[arg(long)]
        desde_json: Option<String>,
    },
    Consultar {
        sesion: String,
        clave: String,
        #[arg(long)]
        vigente_en: Option<String>,
        #[command(flatten)]
        corte: Corte,
    },
    Cronologia {
        sesion: String,
        clave: String,
        #[command(flatten)]
        corte: Corte,
        #[arg(long, default_value_t = 30)]
        limite: usize,
    },
}

#[derive(Args)]
struct Corte {
    #[arg(long)]
    conocido_en: Option<String>,
    #[arg(long)]
    hasta_evento: Option<i64>,
}

impl Corte {
    fn conocimiento(self) -> Result<Conocimiento> {
        Ok(Conocimiento {
            conocido_en: self
                .conocido_en
                .as_deref()
                .map(temporal::parsear_fecha)
                .transpose()?,
            hasta_evento: self.hasta_evento,
        })
    }
}

#[derive(Args)]
struct Selector {
    #[arg(long, env = "HARNESS_VIVO_LAYA_ONNX")]
    laya_onnx: Option<PathBuf>,
    #[arg(long, env = "HARNESS_VIVO_LAYA_PLAZO_MS", default_value_t = 1800)]
    laya_plazo_ms: u64,
    #[command(flatten)]
    memoria: MemoriaArgs,
}

#[derive(Args)]
struct MemoriaArgs {
    #[arg(long, env = "HARNESS_VIVO_MEMORIA_ONNX")]
    memoria_onnx: Option<PathBuf>,
    #[arg(long, env = "HARNESS_VIVO_MEMORIA_UMBRAL", default_value_t = 0.79)]
    memoria_umbral: f32,
}
impl MemoriaArgs {
    fn buscador(&self) -> Result<Buscador> {
        Buscador::abrir(self.memoria_onnx.as_deref(), self.memoria_umbral)
    }
}

impl Selector {
    /// Comprueba las rutas de los modelos sin cargarlos, para fallar al arrancar.
    fn validar(&self) -> Result<()> {
        if let Some(ruta) = &self.laya_onnx {
            ensure!(
                ruta.join("model.onnx").is_file(),
                "Laya: falta model.onnx en {}",
                ruta.display()
            );
        }
        if let Some(ruta) = &self.memoria.memoria_onnx {
            for archivo in ["model.onnx", "tokenizer.json"] {
                ensure!(
                    ruta.join(archivo).is_file(),
                    "memoria E5: falta {archivo} en {}",
                    ruta.display()
                );
            }
        }
        Ok(())
    }

    /// Abre Laya y E5 en paralelo: cada uno tarda alrededor de un segundo en cargar.
    fn politica(&self) -> Result<Politica> {
        std::thread::scope(|s| {
            let memoria = s.spawn(|| self.memoria.buscador());
            let politica = Politica::nueva(self.laya_onnx.as_deref(), self.laya_plazo_ms);
            let memoria = memoria
                .join()
                .map_err(|_| anyhow::anyhow!("falló la carga de la memoria semántica"))??;
            Ok(politica?.con_memoria(memoria))
        })
    }
}

/// Avisa cuando cambia algún archivo de la carpeta de la base (SQLite escribe en el WAL al
/// encolar). Devuelve None si inotify no está disponible; entonces queda solo el sondeo.
fn avisar_cambios(base: &std::path::Path) -> Option<Arc<tokio::sync::Notify>> {
    use std::os::unix::ffi::OsStrExt;
    let carpeta = match base.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let carpeta = std::ffi::CString::new(carpeta.as_os_str().as_bytes()).ok()?;
    // SAFETY: llamadas directas a inotify con un descriptor propio y una ruta terminada en NUL.
    let fd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    let mascara = libc::IN_MODIFY | libc::IN_CREATE | libc::IN_MOVED_TO | libc::IN_CLOSE_WRITE;
    if unsafe { libc::inotify_add_watch(fd, carpeta.as_ptr(), mascara) } < 0 {
        unsafe { libc::close(fd) };
        return None;
    }
    // M12: guardia RAII para cerrar siempre el descriptor `inotify` tanto si falla `spawn` como al salir del bucle.
    struct FdInotify(libc::c_int);
    impl Drop for FdInotify {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.0);
            }
        }
    }
    let fd_guard = FdInotify(fd);
    let cambio = Arc::new(tokio::sync::Notify::new());
    let avisar = cambio.clone();
    std::thread::Builder::new()
        .name("inotify-estado".into())
        .spawn(move || {
            let _guard = fd_guard;
            let mut buf = [0u8; 4096];
            loop {
                let leidos = unsafe { libc::read(_guard.0, buf.as_mut_ptr().cast(), buf.len()) };
                if leidos <= 0 {
                    break;
                }
                avisar.notify_one();
            }
        })
        .ok()?;
    Some(cambio)
}

fn ruta_default() -> Result<PathBuf> {
    let base = std::env::var_os("XDG_STATE_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))
        .context("define HOME, XDG_STATE_HOME o --estado")?;
    Ok(base.join("harness-vivo/estado.sqlite"))
}

async fn probar_contrato(
    proyecto: &std::path::Path,
    base: Option<&str>,
    solo_guion: bool,
) -> Result<()> {
    use harness_vivo::contrato;
    let (ruta_spec, spec) = harness_vivo::contexto::especificacion_publica(proyecto)
        .context("no hay especificación (SPEC.md o parecido) en la raíz del proyecto")?;
    let cargo = std::fs::read_to_string(proyecto.join("Cargo.toml")).ok();
    let bin = contrato::binario(&spec, cargo.as_deref()).context("no sé qué binario probar")?;
    let fl = contrato::flags(&spec);
    let b = base.and_then(|x| contrato::invocacion_base(&[x], &bin));
    let sondeos = contrato::sondeos(&spec, &fl, b.as_deref());
    let g = contrato::guion(&bin, &sondeos);
    if solo_guion {
        println!("{g}");
        return Ok(());
    }
    let out = tokio::process::Command::new("bash")
        .arg("-c")
        .arg(&g)
        .current_dir(proyecto)
        .output()
        .await?;
    let salida = String::from_utf8_lossy(&out.stdout);
    let fallas = contrato::informe(&salida, &bin, &sondeos, &spec);
    mostrar(serde_json::json!({
        "especificacion": ruta_spec,
        "binario": bin,
        "flags": fl.iter().map(|f| format!("{} {}", f.nombre, f.plantilla)).collect::<Vec<_>>(),
        "sondeos": sondeos.len(),
        "fallas": fallas,
        "aviso": (!fallas.is_empty()).then(|| contrato::aviso(&fallas)),
    }))
}

#[allow(clippy::too_many_arguments)]
async fn ejecutar_evolucion(
    origen: &std::path::Path,
    parche: Option<&std::path::Path>,
    metricas: Option<&std::path::Path>,
    target_sandbox: Option<&std::path::Path>,
    solo_penalizacion: bool,
    exigir_paridad_referencias: bool,
    correr_pruebas: bool,
    registro: Option<&std::path::Path>,
    plazo_segundos: u64,
) -> Result<()> {
    use harness_vivo::evolucion::{
        self, ConfigPuntuacion, MetricaHarness, PropuestaParche, SandboxEvolucion,
    };

    #[derive(serde::Deserialize)]
    struct EntradaMetricas {
        base: MetricaHarness,
        candidato: MetricaHarness,
        #[serde(default)]
        referencias: Vec<MetricaHarness>,
    }

    let propuesta = match parche {
        Some(p) => PropuestaParche::DiffUnificado(
            std::fs::read_to_string(p)
                .with_context(|| format!("no se pudo leer parche {}", p.display()))?,
        ),
        None => PropuestaParche::Archivos(std::collections::BTreeMap::new()),
    };
    let sandbox = SandboxEvolucion::preparar(origen, target_sandbox)?;
    let res_sandbox = sandbox
        .aplicar_y_validar(
            &propuesta,
            correr_pruebas,
            Duration::from_secs(plazo_segundos.clamp(5, 3600)),
        )
        .await?;

    if let Some(ruta_metricas) = metricas {
        let entrada: EntradaMetricas = serde_json::from_str(
            &std::fs::read_to_string(ruta_metricas)
                .with_context(|| format!("no se pudo leer {}", ruta_metricas.display()))?,
        )
        .context("JSON de métricas multi-harness inválido")?;
        let mut cfg = if solo_penalizacion {
            ConfigPuntuacion::solo_penalizacion()
        } else {
            ConfigPuntuacion::default()
        };
        cfg.exigir_paridad_referencias = exigir_paridad_referencias;
        let dictamen = evolucion::evaluar_candidato(
            &entrada.base,
            &entrada.candidato,
            &entrada.referencias,
            res_sandbox,
            &cfg,
        );
        if let Some(log) = registro {
            evolucion::registrar_intento(log, &dictamen, &entrada.candidato.modelo)?;
        }
        return mostrar(dictamen);
    }

    mostrar(res_sandbox)
}

fn mostrar(x: impl Serialize) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(&x)?);
    Ok(())
}

fn main() -> Result<()> {
    // Antes que nada: el harness llamándose a sí mismo en lugar de `bwrap` (HARNESS_VIVO_SIN_AISLAMIENTO).
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(harness_vivo::aislamiento::MARCA_SIN_AISLAMIENTO) {
        let e = harness_vivo::aislamiento::ejecutar_sin_aislamiento(&args[2..]);
        eprintln!("harness-vivo: {e}");
        std::process::exit(127);
    }
    principal()
}

#[tokio::main]
async fn principal() -> Result<()> {
    let c = Cli::parse();
    if let Comando::JepaExportar {
        lista,
        salida,
        excluir,
    } = &c.comando
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(salida)?);
        let (mut tareas, mut ilegibles) = (0usize, 0usize);
        for ruta in std::fs::read_to_string(lista)?
            .lines()
            .filter(|l| !l.trim().is_empty())
        {
            match harness_vivo::oop::jepa_trazas::exportar(std::path::Path::new(ruta), excluir) {
                Ok(trazas) => {
                    for t in trazas {
                        writeln!(f, "{}", serde_json::to_string(&t)?)?;
                        tareas += 1;
                    }
                }
                Err(_) => ilegibles += 1,
            }
        }
        return mostrar(serde_json::json!({"tareas": tareas, "bases_ilegibles": ilegibles}));
    }
    if let Comando::ExperienciaEfecto = &c.comando {
        let ruta = std::env::var_os("HARNESS_VIVO_EXPERIENCIA")
            .filter(|r| !r.is_empty())
            .context("falta HARNESS_VIVO_EXPERIENCIA con la ruta del almacén")?;
        let exps = harness_vivo::experiencia::Experiencias::abrir_en(std::path::Path::new(&ruta))?;
        return mostrar(exps.efecto()?);
    }
    if let Comando::NotaEdicion { proyecto, ruta } = &c.comando {
        let nota = harness_vivo::trabajador::CadenaDiagnosticos::estandar()
            .diagnosticar(&proyecto.canonicalize()?, ruta, Duration::from_secs(120))
            .await;
        println!("{}", nota.trim());
        return Ok(());
    }
    if let Comando::JepaRepasar {
        lista,
        excluir,
        parte,
        desde,
    } = &c.comando
    {
        let mut trazas = Vec::new();
        if lista.extension().is_some_and(|e| e == "jsonl") {
            trazas = harness_vivo::oop::jepa_trazas::leer_exportadas(lista, excluir)?;
        } else {
            for ruta in std::fs::read_to_string(lista)?
                .lines()
                .filter(|l| !l.trim().is_empty())
            {
                trazas.extend(harness_vivo::oop::jepa_trazas::exportar(
                    std::path::Path::new(ruta.trim()),
                    excluir,
                )?);
            }
        }
        trazas.retain(|t| t.inicio >= *desde);
        if let Some(p) = parte {
            harness_vivo::oop::jepa_trazas::quedarse_con_parte(&mut trazas, p)?;
        }
        return mostrar(harness_vivo::oop::jepa_trazas::repasar(&trazas));
    }
    if let Comando::MundoPriors {
        traza,
        progreso,
        kappa,
        exportar,
    } = &c.comando
    {
        use harness_vivo::oop::mundo::{CuentasPriors, Priors};
        let mut cuentas = CuentasPriors::default();
        let mut fuente = Vec::new();
        for r in traza {
            cuentas.de_traza(r)?;
            fuente.push(format!("traza {}", r.display()));
        }
        for r in progreso {
            cuentas.de_progreso(r)?;
            fuente.push(format!("progreso {}", r.display()));
        }
        if let Some(ruta) = exportar {
            let lineas: Vec<String> = cuentas
                .intentos
                .iter()
                .map(|(tarea, i)| serde_json::json!({"tarea": tarea, "intento": i}).to_string())
                .collect();
            std::fs::write(ruta, lineas.join("\n") + "\n")?;
        }
        return mostrar(Priors::de_cuentas(&cuentas.por_firma, *kappa, fuente));
    }
    if let Comando::ProbarContrato {
        proyecto,
        base,
        guion,
    } = &c.comando
    {
        return probar_contrato(proyecto, base.as_deref(), *guion).await;
    }
    if let Comando::Evolucionar {
        origen,
        parche,
        metricas,
        target_sandbox,
        solo_penalizacion,
        exigir_paridad_referencias,
        sin_pruebas,
        registro,
        plazo_segundos,
    } = &c.comando
    {
        return ejecutar_evolucion(
            origen,
            parche.as_deref(),
            metricas.as_deref(),
            target_sandbox.as_deref(),
            *solo_penalizacion,
            *exigir_paridad_referencias,
            !*sin_pruebas,
            registro.as_deref(),
            *plazo_segundos,
        )
        .await;
    }
    let ruta = match c.estado {
        Some(p) => p,
        None => ruta_default()?,
    };
    if let Comando::Servir {
        bind,
        proyecto,
        mcp_config,
        token_archivo,
        selector,
    } = &c.comando
    {
        selector.validar()?;
        let mcp = match mcp_config {
            Some(cfg_path) => {
                let reg = Arc::new(harness_vivo::mcp::RegistroMcp::desde_archivo(cfg_path)?);
                let (descubiertas, errores) = reg.descubrir_todas();
                for (srv, err) in &errores {
                    eprintln!("harness-vivo MCP '{srv}': {err}");
                }
                eprintln!(
                    "harness-vivo MCP: {} herramienta(s) descubierta(s)",
                    descubiertas.len()
                );
                reg
            }
            None => Arc::new(harness_vivo::mcp::RegistroMcp::vacio()),
        };
        harness_vivo::servidor::detectar_modelo_de_arranque().await;
        let estado = harness_vivo::servidor::EstadoServidor::nuevo(ruta, proyecto.clone(), mcp)
            .con_laya(selector.laya_onnx.clone(), selector.laya_plazo_ms)
            .con_memoria(
                selector.memoria.memoria_onnx.clone(),
                selector.memoria.memoria_umbral,
            );
        return harness_vivo::servidor::servir(bind, token_archivo.clone(), estado).await;
    }
    let mut db = Almacen::abrir(&ruta)?;
    match c.comando {
        Comando::Iniciar {
            perfil,
            proyecto,
            motor,
            contexto_bytes,
            bash,
            crear_hijos,
            memoria_autonoma,
            rol,
        } => mostrar(db.crear_raiz_con_opciones(
            &perfil,
            &proyecto,
            leer_motor(&motor)?,
            contexto_bytes,
            bash,
            crear_hijos,
            OpcionesPerfil {
                motor: None,
                memoria_autonoma,
                instrucciones_rol: rol,
            },
        )?),
        Comando::Heredar {
            padre,
            hijo,
            solo_lectura,
            crear_hijos,
            memoria_autonoma,
            motor,
            rol,
        } => mostrar(db.derivar_con_opciones(
            &padre,
            &hijo,
            solo_lectura,
            crear_hijos,
            OpcionesPerfil {
                motor: motor.as_deref().map(leer_motor).transpose()?,
                memoria_autonoma,
                instrucciones_rol: rol,
            },
        )?),
        Comando::EspecialistaCierre { perfil } => mostrar(db.crear_especialista_cierre(&perfil)?),
        Comando::Sesion { perfil, desde } => mostrar(db.crear_sesion(&perfil, desde.as_deref())?),
        Comando::Recordar {
            perfil,
            clave,
            nota,
        } => mostrar(db.recurso(&perfil, "memoria", &clave, Some(&nota), "")?),
        Comando::Skill { perfil, archivo } => {
            let (id, desc, cuerpo) = contexto::cargar_skill(&archivo)?;
            mostrar(
                serde_json::json!({"skill":id,"revision":db.recurso(&perfil,"skill",&id,Some(&cuerpo),&desc)?}),
            )
        }
        Comando::Herramienta {
            perfil,
            nombre,
            comando,
            descripcion,
        } => {
            ensure!(
                db.perfil(&perfil)?.bash,
                "el perfil requiere --bash para registrar comandos"
            );
            mostrar(db.recurso(
                &perfil,
                "herramienta",
                &nombre,
                Some(&comando),
                &descripcion,
            )?)
        }
        Comando::Retirar {
            perfil,
            tipo,
            clave,
        } => mostrar(db.recurso(&perfil, &tipo, &clave, None, "")?),
        Comando::Encolar {
            sesion,
            objetivo,
            pasos,
            reintentos,
            horas,
            dentro_de_segundos,
            exacta,
            contiene,
            requiere_herramienta,
            requiere_observacion,
            aprender_de_errores,
        } => {
            let now = ahora();
            let criterio = (exacta.is_some()
                || !contiene.is_empty()
                || !requiere_herramienta.is_empty()
                || !requiere_observacion.is_empty()
                || aprender_de_errores)
                .then_some(Criterio {
                    exacta,
                    contiene,
                    herramientas: requiere_herramienta,
                    observaciones: requiere_observacion,
                    aprender: aprender_de_errores,
                });
            mostrar(db.encolar_con_criterio(
                &sesion,
                &objetivo,
                PresupuestoTarea {
                    max_pasos: pasos,
                    reintentos,
                    disponible: now + i64::from(dentro_de_segundos),
                    limite: now + i64::from(horas) * 3600,
                },
                criterio.as_ref(),
            )?)
        }
        Comando::Estado { tarea } => mostrar(db.tarea(&tarea)?),
        Comando::GuardiaFinal { tarea } => mostrar(serde_json::json!({
            "guardia_final": harness_vivo::checkpoints::guardia_final(&db, &tarea)?
        })),
        Comando::Destilar {
            tarea,
            forzar,
            mostrar_pedido,
        } => {
            use harness_vivo::motor::FabricaMotores;
            let cierre = harness_vivo::experiencia::destilar_cierre(&db, &tarea, forzar)?;
            if mostrar_pedido {
                let c = cierre.context("la tarea no dejó experiencia nueva (¿ya destilada?)")?;
                println!("{}", harness_vivo::experiencia::pedido_revision(&c, None));
                return Ok(());
            }
            let mut habilidad = false;
            if let Some(c) = &cierre
                && let Some(config) = &c.motor
            {
                let motor = harness_vivo::motor::Motores.crear(config)?;
                habilidad =
                    harness_vivo::experiencia::revisar_habilidad(c, &tarea, &*motor).await?;
            }
            let nucleo = harness_vivo::nucleo::cerrar_tarea(&db, &tarea)?;
            mostrar(serde_json::json!({
                "experiencias": cierre.as_ref().map(|c| c.destilado.nuevas.len()),
                "habilidad": habilidad,
                "nucleo": nucleo,
            }))
        }
        Comando::Tareas { perfil } => {
            db.perfil(&perfil)?;
            mostrar(db.tareas(&perfil)?)
        }
        Comando::Historial {
            sesion,
            buscar,
            limite,
        } => {
            ensure!(
                (1..=500).contains(&limite),
                "límite de historial de 1 a 500"
            );
            let buscar = buscar
                .as_deref()
                .map(|s| consulta_fts(s).context("consulta sin términos significativos"))
                .transpose()?;
            mostrar(db.historial(&sesion, buscar.as_deref(), limite)?)
        }
        Comando::IndexarMemoria {
            sesion,
            memoria,
            eventos,
        } => {
            ensure!(
                (1..=50_000).contains(&eventos),
                "límite de eventos de 1 a 50000"
            );
            let b = memoria.buscador()?;
            let mut indexados = 0;
            while indexados < eventos {
                let n = b.indexar(&db, &sesion, (eventos - indexados).min(8))?;
                if n == 0 {
                    break;
                }
                indexados += n;
            }
            mostrar(serde_json::json!({"sesion":sesion,"indexados":indexados}))
        }
        Comando::CompactarMemoria {
            sesion,
            memoria,
            pasajes,
        } => {
            ensure!(
                (1..=1_000_000).contains(&pasajes),
                "límite de pasajes de 1 a 1000000"
            );
            let buscador = memoria.buscador()?;
            let mut procesados = 0;
            while procesados < pasajes {
                let n =
                    buscador.compactar_pendientes(&db, &sesion, (pasajes - procesados).min(256))?;
                if n == 0 {
                    break;
                }
                procesados += n;
            }
            mostrar(serde_json::json!({"sesion":sesion,"procesados":procesados}))
        }
        Comando::BuscarMemoria {
            sesion,
            consulta,
            memoria,
            limite,
        } => mostrar(
            memoria
                .buscador()?
                .buscar(&db, &sesion, &consulta, None, limite)?,
        ),
        Comando::Hecho { accion } => match accion {
            HechoCli::Registrar {
                sesion,
                clave,
                asunto,
                valor,
                retirar: _,
                desde,
                evidencia,
            } => mostrar(temporal::publicar(
                &db,
                &sesion,
                &NuevoHecho {
                    clave: &clave,
                    asunto: &asunto,
                    valor: valor.as_deref(),
                    desde: temporal::parsear_fecha(&desde)?,
                    evidencia,
                },
            )?),
            HechoCli::Vincular {
                perfil,
                clave,
                comando,
                asunto,
                valor_json,
                desde_json,
            } => mostrar(temporal::vincular(
                &db,
                &perfil,
                temporal::NuevaObservacion {
                    clave: &clave,
                    asunto: &asunto,
                    comando: &comando,
                    valor_json: &valor_json,
                    desde_json: desde_json.as_deref(),
                },
            )?),
            HechoCli::Consultar {
                sesion,
                clave,
                vigente_en,
                corte,
            } => {
                let vigente = vigente_en
                    .as_deref()
                    .map(temporal::parsear_fecha)
                    .transpose()?
                    .unwrap_or_else(ahora);
                mostrar(temporal::consultar(
                    &db,
                    &sesion,
                    &clave,
                    vigente,
                    corte.conocimiento()?,
                )?)
            }
            HechoCli::Cronologia {
                sesion,
                clave,
                corte,
                limite,
            } => mostrar(temporal::cronologia(
                &db,
                &sesion,
                &clave,
                corte.conocimiento()?,
                limite,
            )?),
        },
        Comando::Contexto {
            tarea,
            selector,
            mostrar_prompt,
            mostrar_avisos,
            medir_ventana,
        } => {
            let mut ctx = contexto::preparar(&db, &selector.politica()?, &db.tarea(&tarea)?)?;
            if medir_ventana {
                let motor = Motores.crear(&ctx.motor)?;
                ctx.ajustar_al_motor(motor.as_ref(), Duration::from_secs(12))
                    .await?;
            }
            if mostrar_avisos {
                println!("{}", ctx.aviso_final().unwrap_or("(sin avisos)"));
                Ok(())
            } else if mostrar_prompt {
                println!("{}", ctx.texto_completo());
                Ok(())
            } else {
                mostrar(ctx)
            }
        }
        Comando::Worker {
            selector,
            vigilar,
            plazo_segundos,
        } => {
            let apagadas = harness_vivo::mejoras::validar()?;
            if !apagadas.is_empty() {
                eprintln!("harness-vivo: mejoras apagadas: {}", apagadas.join(", "));
            }
            let plazo = Duration::from_secs(plazo_segundos);
            ensure!(
                (1..=3600).contains(&plazo_segundos),
                "el plazo por turno debe ser de 1 a 3600 s"
            );
            // Laya y E5 tardan segundos en abrir: se cargan solo cuando hay una tarea reservada.
            selector.validar()?;
            let mut trabajador: Option<Trabajador> = None;
            // Sin trabajo, la espera crece de 50 ms a 1 s: una tarea nueva arranca casi al
            // instante después de actividad reciente sin sondear la base todo el tiempo.
            let mut espera = Duration::from_millis(50);
            // Con inotify, encolar una tarea despierta al worker al instante; el sondeo queda de respaldo.
            let aviso = if vigilar { avisar_cambios(&ruta) } else { None };
            loop {
                let Some(reserva) = db.reclamar(ahora(), plazo_segundos as i64 + 20)? else {
                    if vigilar {
                        match &aviso {
                            Some(cambio) => {
                                tokio::select! {
                                    _ = tokio::time::sleep(espera) => {}
                                    _ = cambio.notified() => {}
                                }
                            }
                            None => tokio::time::sleep(espera).await,
                        }
                        espera = (espera * 2).min(Duration::from_secs(1));
                        continue;
                    }
                    break;
                };
                espera = Duration::from_millis(50);
                let w = match &trabajador {
                    Some(w) => w,
                    None => trabajador.insert(Trabajador::nuevo(
                        Arc::new(Motores),
                        selector.politica()?,
                        plazo,
                    )?),
                };
                let t = w.procesar_reserva(&mut db, &reserva).await?;
                println!(
                    "{}",
                    serde_json::json!({"tarea":t.id,"estado":t.estado,"paso":t.paso})
                );
            }
            Ok(())
        }
        Comando::Pausar { tarea } => db.control(&tarea, "pausar", false),
        Comando::Reanudar { tarea, revisado } => db.control(&tarea, "reanudar", revisado),
        Comando::Cancelar { tarea } => db.control(&tarea, "cancelar", false),
        Comando::Corregir { tarea, respuesta } => {
            mostrar(aprendizaje::corregir(&db, &tarea, &respuesta)?)
        }
        Comando::Aprendizaje { perfil } => mostrar(aprendizaje::resumen(&db, &perfil)?),
        Comando::Lecciones { perfil, limite } => {
            mostrar(aprendizaje::lecciones::listar(&db, &perfil, limite)?)
        }
        Comando::Exportar {
            perfil,
            salida,
            para_worker,
            incluir_directos,
            selector,
        } => mostrar(if para_worker {
            aprendizaje::exportar_worker_con_formatos(
                &db,
                &perfil,
                &salida,
                selector.politica()?,
                incluir_directos,
            )?
        } else {
            aprendizaje::exportar(&db, &perfil, &salida)?
        }),
        Comando::Evaluar {
            perfil,
            candidata,
            casos,
            banco_worker,
            selector,
            gguf_base,
            gguf_candidata,
            gguf_max_salida,
            promover,
            plazo_segundos,
        } => {
            ensure!(
                (1..=3600).contains(&plazo_segundos),
                "plazo de evaluación inválido"
            );
            let banco_worker = banco_worker
                .as_deref()
                .map(|casos| {
                    Ok::<_, anyhow::Error>(aprendizaje::OpcionesBancoWorker {
                        casos,
                        politica: selector.politica()?,
                    })
                })
                .transpose()?;
            mostrar(
                aprendizaje::evaluar_con_opciones(
                    &db,
                    &Motores,
                    aprendizaje::Evaluacion {
                        perfil: &perfil,
                        candidata: leer_motor(&candidata)?,
                        casos: &casos,
                        plazo: Duration::from_secs(plazo_segundos),
                        promover,
                        banco_worker,
                        gguf: gguf_base.as_deref().zip(gguf_candidata.as_deref()).map(
                            |(base, candidata)| aprendizaje::ArchivosGguf {
                                base,
                                candidata,
                                max_salida: gguf_max_salida.unwrap_or(512),
                            },
                        ),
                    },
                )
                .await?,
            )
        }
        Comando::Lora {
            python,
            perfil,
            incluir_directos,
            selector,
            mut argumentos,
        } => {
            let temporal = if let Some(perfil) = perfil {
                ensure!(
                    matches!(
                        argumentos.first().map(String::as_str),
                        Some("entrenar" | "ciclo")
                    ),
                    "--perfil exporta ejemplos para entrenar o ejecutar un ciclo"
                );
                ensure!(
                    !argumentos
                        .iter()
                        .any(|arg| arg == "--datos" || arg.starts_with("--datos=")),
                    "--perfil y --datos eligen orígenes incompatibles"
                );
                let temp = tempfile::tempdir()?;
                let datos = temp.path().join("datos.jsonl");
                let formato = argumentos.iter().enumerate().rev().find_map(|(i, a)| {
                    if a == "--formato" {
                        argumentos.get(i + 1).map(String::as_str)
                    } else {
                        a.strip_prefix("--formato=")
                    }
                });
                let formato_worker = formato == Some("worker");
                ensure!(
                    !incluir_directos || formato_worker,
                    "--incluir-directos requiere --formato worker"
                );
                if formato_worker {
                    aprendizaje::exportar_worker_con_formatos(
                        &db,
                        &perfil,
                        &datos,
                        selector.politica()?,
                        incluir_directos,
                    )?;
                } else if argumentos.iter().any(|a| a == "--evaluar-reserva") {
                    aprendizaje::exportar_sin_contextuales(&db, &perfil, &datos)?;
                } else {
                    aprendizaje::exportar(&db, &perfil, &datos)?;
                }
                argumentos.push("--datos".into());
                argumentos.push(datos.to_str().context("ruta temporal no UTF-8")?.into());
                Some(temp)
            } else {
                None
            };
            let scripts = tempfile::tempdir()?;
            let entrenador = scripts.path().join("lora.py");
            std::fs::write(&entrenador, include_str!("../scripts/lora.py"))?;
            std::fs::write(
                scripts.path().join("lora_ciclo.py"),
                include_str!("../scripts/lora_ciclo.py"),
            )?;
            let status = tokio::process::Command::new(python)
                .arg(entrenador)
                .args(argumentos)
                .kill_on_drop(true)
                .status()
                .await?;
            drop(temporal);
            ensure!(status.success(), "el proceso LoRA terminó con {status}");
            Ok(())
        }
        Comando::Autoajuste {
            perfil,
            plan,
            vigilar,
            intervalo_segundos,
            selector,
        } => {
            ensure!(
                (1..=86_400).contains(&intervalo_segundos),
                "intervalo de autoajuste fuera de rango"
            );
            let plan = aprendizaje::automatico::Plan::leer(&plan)?;
            let ciclo = aprendizaje::automatico::Coordinador::abrir(
                &db,
                &perfil,
                plan,
                selector.politica()?,
            )?;
            loop {
                match ciclo.avanzar(&db).await {
                    Ok(informe) => mostrar(informe)?,
                    Err(e) if vigilar => eprintln!("autoajuste de {perfil}: {e:#}"),
                    Err(e) => return Err(e),
                }
                if !vigilar {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(intervalo_segundos)).await;
            }
            Ok(())
        }
        Comando::Revertir { perfil } => aprendizaje::revertir(&db, &perfil),
        Comando::ProbarContrato { .. }
        | Comando::JepaExportar { .. }
        | Comando::ExperienciaEfecto
        | Comando::JepaRepasar { .. }
        | Comando::NotaEdicion { .. }
        | Comando::MundoPriors { .. }
        | Comando::Servir { .. }
        | Comando::Evolucionar { .. } => {
            unreachable!("se atiende antes de abrir el estado")
        }
        Comando::Checkpoints { tarea, limite } => {
            mostrar(checkpoints::listar(&db, &tarea, limite)?)
        }
        Comando::Rollback { tarea, hasta } => mostrar(checkpoints::rollback(&db, &tarea, hasta)?),
        Comando::Cuaderno { accion } => match accion {
            CuadernoCli::Ver { perfil, ambito } => mostrar(cuaderno::leer(&db, &perfil, &ambito)?),
            CuadernoCli::Agregar {
                perfil,
                ambito,
                texto,
            } => mostrar(cuaderno::aplicar(
                &db, &perfil, &ambito, "agregar", &texto, None,
            )?),
            CuadernoCli::Reemplazar {
                perfil,
                ambito,
                anterior,
                texto,
            } => mostrar(cuaderno::aplicar(
                &db,
                &perfil,
                &ambito,
                "reemplazar",
                &texto,
                Some(&anterior),
            )?),
            CuadernoCli::Quitar {
                perfil,
                ambito,
                texto,
            } => mostrar(cuaderno::aplicar(
                &db, &perfil, &ambito, "quitar", &texto, None,
            )?),
        },
        Comando::ExportarTrayectorias {
            perfil,
            salida,
            incluir_fallidas,
            con_control,
        } => mostrar(aprendizaje::exportar_trayectorias_con_control(
            &db,
            &perfil,
            &salida,
            !incluir_fallidas,
            con_control,
        )?),
        Comando::Diagnostico { ultimas, json } => {
            let inf = harness_vivo::diagnostico::recopilar_diagnostico(&db, ultimas)?;
            if json {
                mostrar(inf)?;
            } else {
                print!(
                    "{}",
                    harness_vivo::diagnostico::formatear_diagnostico_texto(&inf)
                );
            }
            Ok(())
        }
        Comando::Conductas {
            ultimas,
            json,
            contrastar,
            contrastar_modelos,
        } => {
            if let Some(ruta_cand) = contrastar {
                let db_cand = Almacen::abrir(&ruta_cand)?;
                let contr = harness_vivo::oop::conductas::contrastar_almacenes_por_lora(
                    &db, &db_cand, ultimas,
                )?;
                if json {
                    mostrar(contr)?;
                } else {
                    print!(
                        "{}",
                        harness_vivo::oop::conductas::formatear_contraste_texto(&contr)
                    );
                }
                return Ok(());
            }
            if contrastar_modelos {
                let contr =
                    harness_vivo::oop::conductas::contrastar_modelos_en_almacen(&db, ultimas)?;
                if json {
                    mostrar(contr)?;
                } else {
                    print!(
                        "{}",
                        harness_vivo::oop::conductas::formatear_contraste_texto(&contr)
                    );
                }
                return Ok(());
            }
            let inf =
                harness_vivo::oop::conductas::analizar_almacen_y_actualizar_caja(&db, ultimas)?;
            if json {
                mostrar(inf)?;
            } else {
                print!(
                    "{}",
                    harness_vivo::oop::conductas::formatear_informe_texto(&inf)
                );
            }
            Ok(())
        }
        Comando::CicloDiario {
            informes,
            solo_informe,
            forzar,
        } => ejecutar_ciclo_diario(&db, informes, solo_informe, forzar),
    }
}

fn ejecutar_ciclo_diario(
    db: &Almacen,
    informes: Option<PathBuf>,
    solo_informe: bool,
    forzar: bool,
) -> Result<()> {
    let ocupadas = db.tareas_ocupadas()?;
    ensure!(
        ocupadas == 0 || forzar || solo_informe,
        "hay {ocupadas} tareas activas o en cola; usa --forzar o --solo-informe"
    );
    let mut podados = 0usize;
    let mut compactados = 0usize;
    let mut bitacora_rotada = false;
    let mut mantenimiento = None;
    if !solo_informe {
        let sesiones = db.listar_sesiones()?;
        let ruta_e5 = std::env::var_os("HARNESS_VIVO_MEMORIA_ONNX")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let buscador = Buscador::abrir(ruta_e5.as_deref(), 0.79).ok();
        for s in &sesiones {
            podados += harness_vivo::memoria::podar_vectores_no_verificados(db, s).unwrap_or(0);
            if let Some(ref b) = buscador {
                for _ in 0..8 {
                    let n = b.compactar_pendientes(db, s, 256).unwrap_or(0);
                    compactados += n;
                    if n == 0 {
                        break;
                    }
                }
            }
        }
        bitacora_rotada = harness_vivo::diagnostico::rotar_bitacora_si_grande(
            &harness_vivo::diagnostico::ruta_bitacora(db),
        )
        .unwrap_or(false);
        mantenimiento = Some(db.mantener()?);
    }
    let inf = harness_vivo::diagnostico::recopilar_diagnostico(db, 25)?;
    let conductas_rl = if !solo_informe {
        harness_vivo::oop::conductas::analizar_almacen_y_actualizar_caja(db, 25).ok()
    } else {
        None
    };
    let carpeta = informes.unwrap_or_else(|| {
        db.ruta()
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join("informes")
    });
    std::fs::create_dir_all(&carpeta)?;
    let fecha_tag = {
        let out = std::process::Command::new("date")
            .arg("+%Y-%m-%d")
            .output()
            .ok()
            .and_then(|o| {
                o.status
                    .success()
                    .then(|| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            })
            .filter(|s| !s.is_empty());
        out.unwrap_or_else(|| format!("{}", ahora()))
    };
    let ruta_json = carpeta.join(format!("diario-{fecha_tag}.json"));
    let ruta_md = carpeta.join(format!("diario-{fecha_tag}.md"));
    let resumen = serde_json::json!({
        "fecha": ahora(),
        "dia": fecha_tag,
        "solo_informe": solo_informe,
        "vectores_podados": podados,
        "vectores_compactados_i8": compactados,
        "bitacora_rotada": bitacora_rotada,
        "mantenimiento": mantenimiento,
        "diagnostico": inf,
        "conductas_rl": conductas_rl.as_ref().map(|c| serde_json::json!({
            "ruta_caja": c.ruta_caja,
            "tareas_analizadas": c.tareas_analizadas,
            "evidencias_totales": c.evidencias_totales,
            "puntaje_medio": c.puntaje_medio,
            "pares_dpo": c.pares_dpo.len(),
        })),
    });
    std::fs::write(&ruta_json, serde_json::to_string_pretty(&resumen)?)?;
    let mut md = format!("# Informe diario harness-vivo ({fecha_tag})\n\n");
    md.push_str(&format!(
        "- Vectores no verificados podados: **{podados}**\n\
         - Vectores compactados a int8: **{compactados}**\n\
         - Bitácora rotada: **{bitacora_rotada}**\n\n```\n{}\n```\n",
        harness_vivo::diagnostico::formatear_diagnostico_texto(&inf)
    ));
    std::fs::write(&ruta_md, md)?;
    mostrar(serde_json::json!({
        "ok": true,
        "informe_json": ruta_json,
        "informe_md": ruta_md,
        "vectores_podados": podados,
        "vectores_compactados_i8": compactados,
        "bitacora_rotada": bitacora_rotada,
        "anomalias_total": inf.anomalias_por_clase.values().sum::<i64>(),
    }))
}
