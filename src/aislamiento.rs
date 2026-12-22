//! Ejecución aislada con Bubblewrap (D107): port de consola-local/aislamiento.py (`_base`, `estado`, `comando`) y
//! `permisos.carpeta_valida`. El proyecto queda escribible; sin red ni home del usuario; lo protegido dentro del
//! proyecto se monta vacío y `.git` en solo lectura. El recorrido sigue el orden de `os.walk` (readdir, en
//! profundidad, sin seguir enlaces).

use crate::herramientas::{Fallo, patron_protegido, realpath, ruta};
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};

/// Con más entradas no corre ningún comando. A ~2 µs cada una, revisar 500.000 toma cerca de un segundo.
pub const MAX_VISITADOS: usize = 500_000;

/// Opción solo para entornos donde Bubblewrap no puede crear espacios de nombres, como Colab (el kernel no deja a un
/// usuario sin privilegios crearlos y el contenedor tampoco lo deja a root). Con `HARNESS_VIVO_SIN_AISLAMIENTO=1` los
/// comandos corren en el equipo, con el mismo entorno limpio, carpeta, topes y `/tmp` que adentro, pero **sin** jaula:
/// hay red, se ve todo el disco y los demás procesos, y los archivos protegidos del proyecto no se ocultan. Nunca se
/// activa sola: sin la variable, sin Bubblewrap sigue sin haber bash. La evolución del harness se niega igual.
pub const VAR_SIN_AISLAMIENTO: &str = "HARNESS_VIVO_SIN_AISLAMIENTO";
/// Primer argumento con el que el harness se llama a sí mismo en lugar de `bwrap` (ver [`ejecutar_sin_aislamiento`]).
pub const MARCA_SIN_AISLAMIENTO: &str = "__sin-aislamiento";

pub fn sin_aislamiento() -> bool {
    std::env::var(VAR_SIN_AISLAMIENTO).is_ok_and(|v| v.trim() == "1")
}

/// Programa (y su primer argumento) que recibe las opciones de Bubblewrap: `bwrap`, o el propio harness sin aislamiento.
fn lanzador_bwrap() -> Vec<String> {
    if sin_aislamiento()
        && let Ok(exe) = std::env::current_exe()
    {
        return vec![
            exe.to_string_lossy().into_owned(),
            MARCA_SIN_AISLAMIENTO.into(),
        ];
    }
    vec![bwrap()]
}

/// Corre lo que habría corrido Bubblewrap con estas opciones, pero sin jaula: aplica `--clearenv`, `--setenv`,
/// `--unsetenv`, `--chdir`, `--die-with-parent` y `--new-session`, ignora los montajes y los espacios de nombres, y
/// reemplaza este proceso por el comando que va después de `--`. Una opción desconocida termina con error en vez de
/// adivinar cuántos argumentos lleva.
pub fn ejecutar_sin_aislamiento(args: &[String]) -> std::io::Error {
    use std::os::unix::process::CommandExt;
    let error = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, m);
    let mut entorno: Vec<(String, Option<String>)> = Vec::new();
    let mut limpiar = false;
    let (mut carpeta, mut morir_con_padre, mut sesion_nueva) = (None, false, false);
    let mut i = 0;
    let programa = loop {
        let Some(op) = args.get(i) else {
            return error("sin aislamiento: falta `--` y el comando".into());
        };
        let tomar = |n: usize| -> Option<&[String]> { args.get(i + 1..i + 1 + n) };
        let n = match op.as_str() {
            "--" => break &args[i + 1..],
            "--clearenv" => {
                limpiar = true;
                entorno.clear();
                0
            }
            "--die-with-parent" => {
                morir_con_padre = true;
                0
            }
            "--new-session" => {
                sesion_nueva = true;
                0
            }
            "--unshare-all"
            | "--unshare-user"
            | "--unshare-user-try"
            | "--unshare-ipc"
            | "--unshare-pid"
            | "--unshare-net"
            | "--unshare-uts"
            | "--unshare-cgroup"
            | "--unshare-cgroup-try"
            | "--share-net"
            | "--as-pid-1" => 0,
            "--chdir" => {
                carpeta = tomar(1).map(|v| v[0].clone());
                1
            }
            "--unsetenv" => {
                if let Some(v) = tomar(1) {
                    entorno.push((v[0].clone(), None));
                }
                1
            }
            "--setenv" => {
                if let Some(v) = tomar(2) {
                    entorno.push((v[0].clone(), Some(v[1].clone())));
                }
                2
            }
            "--proc" | "--dev" | "--tmpfs" | "--dir" | "--remount-ro" | "--perms" | "--size"
            | "--hostname" | "--uid" | "--gid" => 1,
            "--bind" | "--bind-try" | "--ro-bind" | "--ro-bind-try" | "--dev-bind"
            | "--dev-bind-try" | "--symlink" => 2,
            otra => {
                return error(format!(
                    "sin aislamiento: opción de bwrap desconocida {otra}"
                ));
            }
        };
        if tomar(n).is_none() {
            return error(format!("sin aislamiento: a {op} le faltan argumentos"));
        }
        i += 1 + n;
    };
    let Some((exe, resto)) = programa.split_first() else {
        return error("sin aislamiento: falta el comando después de `--`".into());
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(resto);
    if limpiar {
        cmd.env_clear();
    }
    for (k, v) in entorno {
        match v {
            Some(v) => cmd.env(k, v),
            None => cmd.env_remove(k),
        };
    }
    if let Some(c) = carpeta {
        cmd.current_dir(c);
    }
    // SAFETY: solo llamadas async-signal-safe entre fork y exec.
    unsafe {
        cmd.pre_exec(move || {
            // Falla solo si ya lidera su grupo (lo lanzaron con `process_group(0)`): la terminal ya está aparte.
            if sesion_nueva {
                libc::setsid();
            }
            if morir_con_padre {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            }
            Ok(())
        });
    }
    cmd.exec()
}

fn bwrap() -> String {
    let path = std::env::var("PATH").unwrap_or_default();
    for d in path.split(':') {
        let p = Path::new(if d.is_empty() { "." } else { d }).join("bwrap");
        if p.is_file() {
            return p.to_string_lossy().into_owned();
        }
    }
    "bwrap".into()
}

/// Archivos públicos del sistema que los programas dan por hechos. Sin ellos fallaban pruebas correctas y el modelo
/// gastaba pasos buscando la causa (2026-12-13: 40 de 256 pasos en un repo de 7.862 archivos por los certificados):
/// certificados raíz (TLS), `localhost`, el nombre del usuario y los datos del hardware (`/sys`, como Flatpak). Y la zona horaria:
/// adentro era UTC, así que una prueba con fechas podía pasar ahí y fallar en el equipo (2026-12-14).
/// `/etc/alternatives`: en Debian/Ubuntu `cc`, `python3` o `gcc` son enlaces que pasan por ahí; sin él no arrancaban.
const PUBLICOS: [&str; 15] = [
    "/etc/localtime",
    "/etc/alternatives",
    "/etc/ssl/certs",
    "/etc/ssl/cert.pem",
    "/etc/ssl/openssl.cnf",
    "/etc/ca-certificates",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/passwd",
    "/etc/group",
    "/sys/block",
    "/sys/bus",
    "/sys/class",
    "/sys/dev",
    "/sys/devices",
];

pub fn base() -> Vec<String> {
    let mut args = lanzador_bwrap();
    args.extend(
        [
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/etc",
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            // Varios paquetes empaquetan sus librerías fuera de /usr (p. ej. Blender depende de
            // `hiprt`/`intel-oneapi-*-runtime-libs`, instaladas en /opt/rocm y /opt/intel): sin estos
            // binds, `blender --version` fallaba dentro de la sandbox con "libhiprt....so: cannot
            // open shared object file" aunque el binario funcionara perfecto fuera de ella (visto
            // 2026-12-11, tarea qwen-hero). Carpetas puntuales, no todo /opt: `evolucion.rs` monta
            // ahí mismo `/opt/cargo-bin` y `/opt/rustup` (de $HOME) y necesita crearlos él mismo; un
            // `--ro-bind-try /opt /opt` aquí se lo impedía ("Read-only file system").
            "--ro-bind-try",
            "/opt/rocm",
            "/opt/rocm",
            "--ro-bind-try",
            "/opt/intel",
            "/opt/intel",
        ]
        .map(str::to_owned),
    );
    args.extend(enlaces_raiz());
    for p in PUBLICOS {
        args.extend(["--ro-bind-try", p, p].map(str::to_owned));
    }
    args
}

/// Enlaces de `/bin`, `/sbin`, `/lib` y `/lib64` copiados del sistema. Antes eran fijos al estilo Arch
/// (`/lib64 -> usr/lib`); en Debian/Ubuntu `/lib64 -> usr/lib64`, el cargador dinámico no aparecía y
/// toda la sandbox fallaba con `execvp /usr/bin/true: No such file or directory`.
fn enlaces_raiz() -> Vec<String> {
    let mut args = Vec::new();
    for (enlace, defecto) in [
        ("/bin", Some("usr/bin")),
        ("/sbin", None),
        ("/lib", Some("usr/lib")),
        ("/lib64", Some("usr/lib")),
    ] {
        let destino = std::fs::read_link(enlace)
            .ok()
            .map(|d| d.to_string_lossy().into_owned())
            // Solo enlaces que apunten dentro de /usr (lo único montado); otro destino quedaría colgando.
            .filter(|d| {
                let rel = d.trim_start_matches('/');
                rel == "usr" || rel.starts_with("usr/")
            })
            .or_else(|| {
                // Sistemas sin /usr fusionado: /lib64 real con el cargador adentro.
                (Path::new(enlace).is_dir() && defecto.is_some()).then(|| String::new())
            })
            .or_else(|| defecto.map(str::to_owned));
        match destino {
            Some(d) if d.is_empty() => {
                args.extend(["--ro-bind".to_owned(), enlace.to_owned(), enlace.to_owned()])
            }
            Some(d) => args.extend(["--symlink".to_owned(), d, enlace.to_owned()]),
            None => {}
        }
    }
    args
}

/// `/tmp` de una tarea: lo que un comando deja ahí lo encuentra el siguiente, y se borra al terminar la tarea. Con uno
/// vacío por comando, de 823 veces que el modelo volvió a un archivo suyo de `/tmp`, 185 fallaron (2026-12-13).
///
/// Los temporales de los programas (`TMPDIR`) sí parten de cero en cada comando: adentro los PID se repiten, y una prueba
/// que crea `algo_<pid>` chocaría con las sobras de la corrida anterior.
pub struct TmpTarea(PathBuf);

impl TmpTarea {
    /// Vive en el `/tmp` del sistema, en una carpeta que solo lee este usuario. `None` si el ID no sirve de nombre.
    pub fn de(tarea: &str) -> Option<Self> {
        let simple = !tarea.is_empty()
            && tarea
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        let raiz =
            std::env::temp_dir().join(format!("harness-vivo-{}", unsafe { libc::geteuid() }));
        simple.then(|| Self(raiz.join(tarea)))
    }

    /// Cambia el `/tmp` vacío de `argv` por este. Si no se puede crear, o la carpeta es de otro usuario, queda el vacío.
    pub fn montar(&self, mut argv: Vec<String>) -> Vec<String> {
        let crear = |p: &Path| {
            std::fs::DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(p)
                .is_ok()
        };
        let propia = |p: &Path| {
            p.symlink_metadata()
                .is_ok_and(|m| m.is_dir() && m.uid() == unsafe { libc::geteuid() })
        };
        if let Some(i) = argv.windows(2).position(|w| w == ["--tmpfs", "/tmp"])
            && crear(&self.0)
            && self.0.parent().is_some_and(propia)
            && propia(&self.0)
        {
            let propio = self.0.to_string_lossy().into_owned();
            argv.splice(
                i..i + 2,
                ["--bind", &propio, "/tmp", "--tmpfs", "/var/tmp"].map(str::to_owned),
            );
            if let Some(j) = argv.windows(2).position(|w| w == ["--setenv", "TMPDIR"]) {
                argv[j + 2] = "/var/tmp".into();
            }
        }
        argv
    }

    pub fn borrar(&self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }

    /// La carpeta en el equipo (dentro de la jaula se ve como `/tmp`).
    pub fn ruta(&self) -> &Path {
        &self.0
    }
}

/// `aislamiento.estado()`: ¿se puede crear el aislamiento? (disponible, motivo)
pub fn estado() -> (bool, String) {
    if sin_aislamiento() {
        return match std::env::current_exe() {
            Ok(_) => (
                true,
                "Sin aislamiento (HARNESS_VIVO_SIN_AISLAMIENTO=1): el proyecto no está aislado y hay red".into(),
            ),
            Err(e) => (false, e.to_string()),
        };
    }
    let b = bwrap();
    if b == "bwrap" {
        return (false, "Bubblewrap no está instalado".into());
    }
    let mut args = base();
    args.extend(["--".into(), "/usr/bin/true".into()]);
    match std::process::Command::new(&args[0])
        .args(&args[1..])
        .output()
    {
        Ok(o) if o.status.success() => (true, "Proyecto aislado, sin red".into()),
        Ok(o) => {
            let e = String::from_utf8_lossy(&o.stderr);
            let e = e.trim();
            let cola: String = e
                .chars()
                .rev()
                .take(300)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            (
                false,
                if cola.is_empty() {
                    "No se pudo crear el aislamiento".into()
                } else {
                    cola
                },
            )
        }
        Err(e) => (false, e.to_string().chars().take(300).collect()),
    }
}

fn home() -> Option<String> {
    let raw = std::env::var("HOME").ok()?;
    if raw.trim().is_empty() {
        return None;
    }
    let norm = crate::herramientas::normpath(&raw);
    (norm != "/" && norm.starts_with('/')).then_some(norm)
}

fn dentro(p: &str, base: &str) -> bool {
    p == base || p.starts_with(&format!("{}/", base.trim_end_matches('/')))
}

/// `permisos.carpeta_valida`: la carpeta de trabajo, si no es ~ ni la raíz y está dentro de home.
pub fn carpeta_valida(cwd: &str) -> Option<String> {
    let h = home()?;
    let expandida = if cwd == "~" {
        h.clone()
    } else if let Some(r) = cwd.strip_prefix("~/") {
        format!("{h}/{r}")
    } else {
        cwd.to_string()
    };
    let base = realpath(&expandida);
    let h_res = realpath(&h);
    if base == h_res || base == "/" || h_res == "/" || !dentro(&base, &h_res) {
        return None;
    }
    Some(base)
}

/// Error del aislamiento: (es_proyecto_aislado, mensaje). `ErrorProyectoAislado` no se resuelve cambiando el comando.
pub type ErrorAislado = (bool, String);
pub type ComandoAislado = (Vec<String>, Vec<(String, String)>);

/// Así empieza el fallo que se repetirá con cualquier comando. Por él las compuertas del cierre saben que no hay cómo comprobar.
pub(crate) const SIN_BASH: &str = "Ningún comando de bash puede correr en esta tarea";

/// Hay que decírselo al modelo: con «El aislamiento requiere una carpeta de proyecto dentro de home» probó 19 comandos más hasta
/// agotar la tarea (2026-12-13, proyecto en `/tmp`).
fn sin_bash(motivo: &str) -> ErrorAislado {
    let consejo = "Otro comando dará lo mismo: sigue con las demás herramientas y, al cerrar, di qué quedó sin comprobar.";
    (false, format!("{SIN_BASH}: {motivo}. {consejo}"))
}

/// `aislamiento.comando`: argv de bwrap y su entorno.
pub fn comando(
    comando: &str,
    cwd: &str,
    disponible: Option<(bool, String)>,
) -> Result<ComandoAislado, ErrorAislado> {
    let (ok, motivo) = disponible.unwrap_or_else(estado);
    if !ok {
        return Err(sin_bash(&format!(
            "el aislamiento no está disponible ({motivo})"
        )));
    }
    let Some(base) = carpeta_valida(cwd) else {
        return Err(sin_bash(
            "su carpeta está fuera de la carpeta personal y no se puede aislar",
        ));
    };
    if let Err(Fallo::Herramienta(m)) = ruta(&base, &base) {
        return Err((false, m));
    }
    let Some(h) = home() else {
        return Err(sin_bash("HOME no está definido o es la raíz"));
    };
    let mut args = base_mas(&h, &base);
    // HARNESS_VIVO_PYTHON_VENV (2026-12-06): un venv (p. ej. con torch) montado en solo lectura y primero en el PATH,
    // para tareas de Python / deep learning. Sin la variable, el aislamiento queda igual que antes.
    let mut venv = venv_python(std::env::var("HARNESS_VIVO_PYTHON_VENV").ok().as_deref());
    if let Some(v) = &venv {
        args.extend(["--ro-bind".into(), v.clone(), v.clone()]);
    } else {
        // El `.venv` del propio proyecto, ya visible adentro. Si su Python lo instaló `uv`, se monta también la carpeta donde vive.
        let uv = format!("{h}/.local/share/uv/python");
        venv = venv_python(Some(&format!("{base}/.venv"))).filter(|v| {
            let python = realpath(&format!("{v}/bin/python3"));
            let de_uv = dentro(&python, &uv);
            if de_uv {
                args.extend(["--ro-bind".to_owned(), uv.clone(), uv.clone()]);
            }
            de_uv || python.starts_with("/usr/")
        });
    }
    let path = venv.as_ref().map_or_else(
        || "/usr/bin:/bin".to_owned(),
        |v| format!("{v}/bin:/usr/bin:/bin"),
    );
    // Con el venv (torch/numpy) se limitan los hilos de cómputo: PolyStrata usa la CPU para los expertos que no caben
    // en VRAM y una prueba de deep learning del modelo con todos los núcleos frenaría al servidor (y metería ruido en
    // las A/B). La GPU no se ve desde el aislamiento (/dev mínimo, torch solo CPU).
    // (van después de --clearenv: bwrap aplica las opciones en orden)
    let hilos: Vec<String> = if venv.is_some() {
        ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]
            .iter()
            .flat_map(|v| ["--setenv".to_owned(), (*v).to_owned(), "2".to_owned()])
            .collect()
    } else {
        Vec::new()
    };
    let mut visitados = 0usize;
    let mut pila = vec![base.clone()];
    while let Some(raiz) = pila.pop() {
        let Ok(rd) = std::fs::read_dir(&raiz) else {
            continue;
        };
        let mut dirs: Vec<String> = vec![];
        let mut files: Vec<String> = vec![];
        for e in rd.flatten() {
            visitados += 1;
            // El tipo viene con la lectura de la carpeta, sin otra consulta al disco. Los enlaces se saltan: uno roto o
            // externo hacia un nombre protegido (*.key, .env) haría fallar `--ro-bind /dev/null` con ENOENT.
            let tipo = e.file_type();
            if tipo.as_ref().is_ok_and(|t| t.is_symlink()) {
                continue;
            }
            let nombre = e.file_name().to_string_lossy().into_owned();
            if tipo.is_ok_and(|t| t.is_dir()) {
                dirs.push(nombre);
            } else {
                files.push(nombre);
            }
        }
        if visitados > MAX_VISITADOS {
            return Err((
                true,
                format!(
                    "{SIN_BASH}: la carpeta es demasiado grande para verificar el aislamiento ({base}). Al cerrar, dile a la persona que elija en la consola una subcarpeta como carpeta de proyecto; usar cd dentro del comando no cambia el proyecto aislado. Puedes inspeccionar archivos con listar, buscar o leer_archivo. El entorno aislado no tiene red ni claves SSH."
                ),
            ));
        }
        let unir = |n: &str| {
            if raiz.ends_with('/') {
                format!("{raiz}{n}")
            } else {
                format!("{raiz}/{n}")
            }
        };
        let mut quedan: Vec<String> = vec![];
        // `base` ya está resuelta y no se sigue ningún enlace: cada ruta de aquí abajo es la real.
        for nombre in &dirs {
            let p = unir(nombre);
            if patron_protegido(&p).is_some() {
                args.extend(["--tmpfs".into(), p]);
                continue;
            }
            quedan.push(nombre.clone());
        }
        for nombre in &files {
            let p = unir(nombre);
            if patron_protegido(&p).is_some() {
                args.extend(["--ro-bind".into(), "/dev/null".into(), p]);
            }
        }
        let git = unir(".git");
        if dirs.iter().chain(&files).any(|n| n == ".git") {
            args.extend(["--ro-bind".into(), git.clone(), git.clone()]);
            quedan.retain(|d| d != ".git");
            // Enmascarar archivos protegidos dentro de `.git/` (p. ej. `.git/credentials`, `.git/*.key`).
            // Omite `.git/objects/` (objetos comprimidos de Git) para no agotar el presupuesto en repos grandes,
            // y falla cerrado (Err) si las entradas restantes superan 10.000 (S5).
            let mut pila_git = vec![git.clone()];
            let mut visitados_git = 0usize;
            while let Some(dg) = pila_git.pop() {
                let Ok(rdg) = std::fs::read_dir(&dg) else {
                    continue;
                };
                for eg in rdg.flatten() {
                    let Ok(ft) = eg.file_type() else { continue };
                    if ft.is_dir() && dg == git && eg.file_name() == "objects" {
                        continue;
                    }
                    visitados_git += 1;
                    if visitados_git > 10_000 {
                        return Err((
                            false,
                            "El directorio .git tiene demasiadas entradas para enmascarar secretos con seguridad".into(),
                        ));
                    }
                    if ft.is_symlink() {
                        continue;
                    }
                    let pg = eg.path();
                    let ps = pg.to_string_lossy().into_owned();
                    if ft.is_dir() {
                        if patron_protegido(&ps).is_some() {
                            args.extend(["--tmpfs".into(), ps]);
                        } else {
                            pila_git.push(ps);
                        }
                    } else if patron_protegido(&ps).is_some() {
                        args.extend(["--ro-bind".into(), "/dev/null".into(), ps]);
                    }
                }
            }
        }
        pila.extend(quedan.iter().rev().map(|d| unir(d)));
    }
    args.extend(
        [
            "--chdir",
            &base,
            // La raíz queda de solo lectura, como en el equipo real. Una prueba que por error creaba su carpeta ahí pasaba adentro
            // y fallaba siempre afuera (2026-12-14). Va después de todos los montajes: `con_toolchains` agrega los suyos antes de
            // `--chdir`. HOME, /tmp y /dev son montajes aparte y se siguen pudiendo escribir.
            "--remount-ro",
            "/",
            "--clearenv",
            "--setenv",
            "PATH",
            &path,
            "--setenv",
            "HOME",
            &h,
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "TMPDIR",
            "/tmp",
        ]
        .iter()
        .map(|s| s.to_string()),
    );
    args.extend(hilos);
    if crate::mejoras::determinista() {
        args.extend(
            [
                "--setenv",
                "RUST_TEST_THREADS",
                "1",
                "--setenv",
                "PYTHONHASHSEED",
                "0",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
    }
    args.extend(lanzador(comando));
    Ok((
        args,
        vec![
            ("PATH".into(), path.clone()),
            ("LANG".into(), "C.UTF-8".into()),
        ],
    ))
}

/// Variable con la que el comando entra al sandbox; la terminal la borra antes de correrlo.
const VAR_COMANDO: &str = "HARNESS_COMANDO";
/// Mismo resultado que `bash -c "<comando>"` (líneas de error, heredocs, código de salida), sin el texto en su `argv`.
///
/// Con topes por si el programa se descontrola: 8 GB de memoria por proceso, 4 GB por archivo, 2.048 procesos y sin volcados. Un
/// ciclo infinito choca con un error que el modelo entiende («Cannot allocate memory», «File too large») en vez de llenar el equipo.
/// Y si aun así falta memoria, `oom_score_adj` hace que el sistema mate esto y no al motor, que es el proceso más grande.
const GUION_LANZADOR: &str = "{ echo 1000 >/proc/self/oom_score_adj; ulimit -S -d 8388608 -f 4194304 -u 2048 -c 0; } 2>/dev/null; \
    __hv=$HARNESS_COMANDO; unset HARNESS_COMANDO; eval \"$__hv\"";

/// Final del `argv` de bwrap que corre `comando` en una terminal limpia.
///
/// El texto viaja por el entorno y no en el `argv` de la terminal porque `pkill -f PATRÓN` busca en el `argv` de todos
/// los procesos: con `bash -c "<comando>"` encontraba su propia terminal y la mataba (código 143) sin correr lo que
/// seguía (2026-12-12: 77 fallos en 54 trazas). El proceso 1 (bwrap) sí lo muestra, pero ignora las señales de adentro.
pub fn lanzador(comando: &str) -> Vec<String> {
    let guion = if crate::mejoras::activa("python_es_python3") {
        format!("{PYTHON_ES_PYTHON3}{GUION_LANZADOR}")
    } else {
        GUION_LANZADOR.to_owned()
    };
    [
        "--setenv",
        VAR_COMANDO,
        comando,
        "--",
        "/bin/bash",
        "--noprofile",
        "--norc",
        "-c",
        &guion,
    ]
    .map(str::to_owned)
    .to_vec()
}

/// `python_es_python3`: donde no hay `python` pero sí `python3`, `python` (y `pip`) llaman a `python3` en los comandos del
/// modelo y en las terminales que abran. En las tareas largas del 18-12 cada una de las 320 tareas empezó con `python …`,
/// y en 240 la primera llamada falló con «python: command not found»: un paso perdido por tarea, ~8 % del total.
const PYTHON_ES_PYTHON3: &str = "if ! command -v python >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then \
    python() { python3 \"$@\"; }; export -f python; \
    if ! command -v pip >/dev/null 2>&1; then pip() { python3 -m pip \"$@\"; }; export -f pip; fi; fi; ";

/// Ruta absoluta de un venv válido (tiene `pyvenv.cfg` y `bin/python3`), o `None`.
pub fn venv_python(valor: Option<&str>) -> Option<String> {
    let v = valor?.trim().trim_end_matches('/');
    let p = Path::new(v);
    (p.is_absolute() && p.join("pyvenv.cfg").is_file() && p.join("bin/python3").exists())
        .then(|| v.to_owned())
}

fn base_mas(h: &str, base: &str) -> Vec<String> {
    let mut a = self::base();
    a.extend([
        "--tmpfs".into(),
        h.into(),
        "--bind".into(),
        base.into(),
        base.into(),
    ]);
    a
}

/// `capacidades.log_nuevo`: id de 6 hex y su log en <estado>/procesos.
pub fn log_nuevo(estado: &Path) -> (String, String) {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mezcla =
        (n ^ (std::process::id() as u128).rotate_left(40)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let id = format!("{:06x}", (mezcla >> 64) as u64 & 0xff_ffff);
    let carpeta = estado.join("procesos");
    let _ = std::fs::create_dir_all(&carpeta);
    let log = carpeta
        .join(format!("{id}.log"))
        .to_string_lossy()
        .into_owned();
    (id, log)
}

#[cfg(test)]
mod pruebas_python_es_python3 {
    #[test]
    fn sin_python_en_el_path_python_llama_a_python3() {
        let Some(py3) = ["/usr/bin/python3", "/usr/local/bin/python3"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
        else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(py3, dir.path().join("python3")).unwrap();
        for b in ["bash", "env"] {
            if let Some(p) = ["/bin", "/usr/bin"]
                .iter()
                .map(|d| std::path::Path::new(d).join(b))
                .find(|p| p.exists())
            {
                std::os::unix::fs::symlink(p, dir.path().join(b)).unwrap();
            }
        }
        let guion = format!(
            "{}python -c 'print(6*7)'; bash -c \"python -c 'print(1)'\"",
            super::PYTHON_ES_PYTHON3
        );
        let salida = std::process::Command::new("/bin/bash")
            .args(["--noprofile", "--norc", "-c", &guion])
            .env_clear()
            .env("PATH", dir.path())
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&salida.stdout),
            "42\n1\n",
            "{}",
            String::from_utf8_lossy(&salida.stderr)
        );
        // Con `python` en el PATH no se toca.
        let con = std::process::Command::new("/bin/bash")
            .args([
                "--noprofile",
                "--norc",
                "-c",
                &format!("{}type -t python", super::PYTHON_ES_PYTHON3),
            ])
            .env("PATH", "/usr/bin:/bin")
            .output()
            .unwrap();
        if std::path::Path::new("/usr/bin/python").exists() {
            assert_eq!(String::from_utf8_lossy(&con.stdout), "file\n");
        }
    }
}
