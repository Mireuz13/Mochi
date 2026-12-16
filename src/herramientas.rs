//! Herramientas del núcleo en Rust (etapa 3.2, D100): leer_archivo, listar, buscar, escribir_archivo,
//! editar_archivo y las protecciones de rutas (`_ruta`, `bash_protegido`, `find_amplio`). Port exacto de
//! consola-local/herramientas.py; la puerta es repetir las llamadas grabadas (lecturas sobre el disco real,
//! escrituras en carpetas temporales) y comparar la salida con Python.
//!
//! Las rutas protegidas (vault clínico, audios, secretos, claves, puntos del harness) no se leen ni se escriben.

use regex::{Regex, RegexSet};
use serde::Serialize;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

pub const MAX_SALIDA: usize = 20_000;
pub const MAX_LECTURA: i64 = 2_000;
pub const MAX_LINEAS_BUSCAR: usize = 100;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "clase", content = "mensaje", rename_all = "snake_case")]
pub enum Fallo {
    /// `ErrorHerramienta` de Python: vuelve al modelo como "error: …".
    Herramienta(String),
    /// Otra excepción de Python (ValueError, TypeError, OSError…), con su tipo y mensaje.
    Python { tipo: String, mensaje: String },
}

type R<T> = Result<T, Fallo>;

fn err<T>(m: impl Into<String>) -> R<T> {
    Err(Fallo::Herramienta(m.into()))
}

fn py<T>(tipo: &str, m: impl Into<String>) -> R<T> {
    Err(Fallo::Python {
        tipo: tipo.into(),
        mensaje: m.into(),
    })
}

pub(crate) fn normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".into();
    }
    let iniciales = if path.starts_with("//") && !path.starts_with("///") {
        2
    } else if path.starts_with('/') {
        1
    } else {
        0
    };
    let mut comps: Vec<&str> = vec![];
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp != ".." || (iniciales == 0 && comps.is_empty()) || comps.last() == Some(&"..") {
            comps.push(comp);
        } else if !comps.is_empty() {
            comps.pop();
        }
    }
    let cuerpo = comps.join("/");
    let r = "/".repeat(iniciales) + &cuerpo;
    if r.is_empty() { ".".into() } else { r }
}

fn home() -> String {
    normpath(&std::env::var("HOME").unwrap_or_else(|_| "/".into()))
}

fn largo(s: &str) -> usize {
    s.chars().count()
}

fn prefijo(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ── fnmatch ────────────────────────────────────────────────────────────────────────────────────────────────────────
/// `fnmatch.translate`: `*` cruza `/` (como fnmatch); con `segmento`, `*` no cruza `/` (como pathlib.glob).
fn traducir(patron: &str, segmento: bool) -> String {
    let p: Vec<char> = patron.chars().collect();
    let estrella = if segmento { "[^/]*" } else { "(?s:.)*" };
    let uno = if segmento { "[^/]" } else { "(?s:.)" };
    let mut out = String::from("^(?s:");
    let mut i = 0;
    while i < p.len() {
        let c = p[i];
        i += 1;
        match c {
            '*' => {
                while i < p.len() && p[i] == '*' {
                    i += 1;
                }
                out.push_str(estrella);
            }
            '?' => out.push_str(uno),
            '[' => {
                let mut j = i;
                if j < p.len() && p[j] == '!' {
                    j += 1;
                }
                if j < p.len() && p[j] == ']' {
                    j += 1;
                }
                while j < p.len() && p[j] != ']' {
                    j += 1;
                }
                if j >= p.len() {
                    out.push_str("\\[");
                } else {
                    let mut stuff: String = p[i..j].iter().collect();
                    i = j + 1;
                    if stuff.is_empty() {
                        out.push_str("(?!)");
                        continue;
                    }
                    if stuff == "!" {
                        out.push_str(if segmento { "[^/]" } else { "(?s:.)" });
                        continue;
                    }
                    let negado = stuff.starts_with('!');
                    if negado {
                        stuff.remove(0);
                    }
                    let mut clase = String::new();
                    for ch in stuff.chars() {
                        match ch {
                            '\\' | '[' | ']' | '&' | '~' | '|' | '^' => {
                                clase.push('\\');
                                clase.push(ch);
                            }
                            _ => clase.push(ch),
                        }
                    }
                    out.push('[');
                    if negado {
                        out.push('^');
                        if segmento {
                            out.push('/');
                        }
                    }
                    out.push_str(&clase);
                    out.push(']');
                }
            }
            _ => out.push_str(&regex::escape(&c.to_string())),
        }
    }
    out.push_str(")$");
    out
}

pub fn fnmatch(nombre: &str, patron: &str) -> bool {
    Regex::new(&traducir(patron, false)).is_ok_and(|r| r.is_match(nombre))
}

// ── rutas ──────────────────────────────────────────────────────────────────────────────────────────────────────────
static PROTEGIDAS: LazyLock<Vec<String>> = LazyLock::new(|| {
    let h = home();
    let mut lista: Vec<String> = [
        "*/.ssh/*",
        "*/.gnupg/*",
        "*/secrets/*",
        "*/secrets",
        "*/.env",
        "*/.env.*",
        "*/credentials*",
        "*.pem",
        "*.key",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .chain([
        format!("{h}/.config/vastai/*"),
        format!("{h}/.cache/huggingface/token"),
        format!("{h}/.config/rclone/*"),
        format!("{h}/.local/share/harness-vivo"),
        format!("{h}/.local/share/harness-vivo/*"),
    ])
    .collect();
    if let Ok(extra) = std::env::var("HARNESS_VIVO_RUTAS_PROTEGIDAS") {
        for p in extra
            .split([',', ':'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            lista.push(p.to_owned());
        }
    }
    lista
});

static PROTEGIDAS_RE: LazyLock<Vec<(String, Regex)>> = LazyLock::new(|| {
    PROTEGIDAS
        .iter()
        .filter_map(|p| {
            // K11: un patrón inválido en `HARNESS_VIVO_RUTAS_PROTEGIDAS` (ej. `*[z-a]*`) nunca debe
            // tumbar el proceso con panic; si el glob falla al compilar, respaldar con literal escapado.
            let re = Regex::new(&traducir(p, false))
                .or_else(|_| Regex::new(&format!("^{}$", regex::escape(p))))
                .ok()?;
            Some((p.clone(), re))
        })
        .collect()
});

pub fn protegidas() -> Vec<String> {
    PROTEGIDAS.clone()
}

fn expanduser(p: &str) -> String {
    let h = home();
    if p == "~" {
        h
    } else if let Some(r) = p.strip_prefix("~/") {
        format!("{}/{}", h.trim_end_matches('/'), r)
    } else {
        p.to_string()
    }
}

/// `os.path.realpath(p, strict=False)` de POSIX.
pub fn realpath(p: &str) -> String {
    fn unir(base: &str, resto: &str, vistos: &mut Vec<(String, Option<String>)>) -> String {
        let mut camino = if resto.starts_with('/') {
            "/".to_string()
        } else {
            base.to_string()
        };
        for nombre in resto.split('/') {
            if nombre.is_empty() || nombre == "." {
                continue;
            }
            if nombre == ".." {
                if camino.is_empty() {
                    camino = "..".into();
                } else if camino == ".." || camino.ends_with("/..") {
                    camino = format!("{camino}/..");
                } else {
                    camino = match camino.rfind('/') {
                        Some(0) => "/".into(),
                        Some(i) => camino[..i].to_string(),
                        None => String::new(),
                    };
                }
                continue;
            }
            let nuevo = if camino.is_empty() {
                nombre.to_string()
            } else if camino.ends_with('/') {
                format!("{camino}{nombre}")
            } else {
                format!("{camino}/{nombre}")
            };
            let es_enlace = std::fs::symlink_metadata(&nuevo)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if !es_enlace {
                camino = nuevo;
                continue;
            }
            if let Some((_, r)) = vistos.iter().find(|(k, _)| *k == nuevo) {
                match r {
                    Some(r) => {
                        camino = r.clone();
                        continue;
                    }
                    None => {
                        // bucle de enlaces: Python deja la ruta sin resolver (modo no estricto)
                        camino = nuevo;
                        continue;
                    }
                }
            }
            vistos.push((nuevo.clone(), None));
            let destino = std::fs::read_link(&nuevo)
                .map(|d| d.to_string_lossy().into_owned())
                .unwrap_or_default();
            camino = unir(&camino, &destino, vistos);
            if let Some(e) = vistos.iter_mut().find(|(k, _)| *k == nuevo) {
                e.1 = Some(camino.clone());
            }
        }
        camino
    }
    let abs = if p.starts_with('/') {
        p.to_string()
    } else {
        let actual = std::env::current_dir()
            .map(|d| d.to_string_lossy().into_owned())
            .unwrap_or_default();
        format!("{actual}/{p}")
    };
    let r = unir("", &abs, &mut vec![]);
    if r.is_empty() { "/".into() } else { r }
}

/// Plantillas `.env.example` y parecidas: se publican con el repo, sin secretos. Taparlas rompía `git diff`
/// («unsupported file type»). Tiene que ser el nombre completo: `.env.example.real` sigue protegido.
static PLANTILLA_ENV: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\.env(?:\.[\w-]+)*\.(?:example|sample|template|dist)($|[^\w.-])")
        .expect("plantilla_env")
});

/// `_ruta`: ruta absoluta resuelta, o error si está protegida.
pub fn ruta(r: &str, cwd: &str) -> R<PathBuf> {
    if r.is_empty() {
        return err("falta la ruta");
    }
    let mut p = expanduser(r);
    if !p.starts_with('/') {
        p = format!("{}/{}", cwd.trim_end_matches('/'), p);
        if cwd.is_empty() {
            p = p.trim_start_matches('/').to_string();
        }
    }
    let s = realpath(&p);
    if let Some(patron) = patron_protegido(&s) {
        return err(format!(
            "ruta protegida ({patron}): esta consola no lee ni escribe ahí"
        ));
    }
    Ok(PathBuf::from(s))
}

/// Patrón que protege `s`, una ruta absoluta y ya sin enlaces. El aislamiento la consulta por cada archivo del proyecto
/// antes de cada comando: primero una sola pasada con todos los patrones, y solo si alguno coincide se busca cuál.
pub(crate) fn patron_protegido(s: &str) -> Option<&'static str> {
    static TODOS: LazyLock<RegexSet> = LazyLock::new(|| {
        RegexSet::new(PROTEGIDAS_RE.iter().map(|(_, re)| re.as_str()))
            .expect("patrones ya compilados uno a uno")
    });
    let con_barra = format!("{s}/");
    if !TODOS.is_match(s) && !TODOS.is_match(&con_barra) {
        return None;
    }
    let plantilla = s
        .rsplit('/')
        .next()
        .is_some_and(|n| n.starts_with(".env") && PLANTILLA_ENV.is_match(n));
    PROTEGIDAS_RE
        .iter()
        .filter(|(patron, _)| !(plantilla && patron == "*/.env.*"))
        .find(|(_, re)| re.is_match(s) || re.is_match(&con_barra))
        .map(|(patron, _)| patron.as_str())
}

fn texto_arg(args: &Value, k: &str) -> Option<String> {
    match args.get(k) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(v) => Some(v.to_string()),
    }
}

/// `str(args.get(k) or por_defecto)` para rutas y patrones.
fn texto_o(args: &Value, k: &str, defecto: &str) -> String {
    match args.get(k) {
        None | Some(Value::Null) | Some(Value::Bool(false)) => defecto.into(),
        Some(Value::String(s)) if s.is_empty() => defecto.into(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    }
}

fn verdadero(args: &Value, k: &str) -> bool {
    match args.get(k) {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Bool(true)) => true,
    }
}

/// `int(args.get(k) or defecto)`.
fn entero(args: &Value, k: &str, defecto: i64) -> R<i64> {
    match args.get(k) {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(defecto),
        Some(Value::Bool(true)) => Ok(1),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                Ok(if i == 0 { defecto } else { i })
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                Ok(if f == 0.0 { defecto } else { f.trunc() as i64 })
            }
        }
        Some(Value::String(s)) if s.is_empty() => Ok(defecto),
        Some(Value::String(s)) => {
            let t = s.trim_matches(|c: char| c.is_whitespace());
            let t2 = t.replace('_', "");
            let ok_guiones = !t.starts_with('_') && !t.ends_with('_') && !t.contains("__");
            match t2.parse::<i64>() {
                Ok(v) if ok_guiones => Ok(v),
                _ => py(
                    "ValueError",
                    format!("invalid literal for int() with base 10: {}", py_repr(s)),
                ),
            }
        }
        Some(v) => py(
            "TypeError",
            format!(
                "int() argument must be a string, a bytes-like object or a real number, not '{}'",
                tipo_py(v)
            ),
        ),
    }
}

fn tipo_py(v: &Value) -> &'static str {
    match v {
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
        Value::String(_) => "str",
        Value::Bool(_) => "bool",
        Value::Number(_) => "int",
        Value::Null => "NoneType",
    }
}

/// `repr()` de una cadena de Python.
pub fn py_repr(s: &str) -> String {
    let comilla = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(comilla);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == comilla => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(comilla);
    out
}

fn recortar(texto: &str, maximo: usize) -> String {
    let n = largo(texto);
    if n <= maximo {
        return texto.to_string();
    }
    format!(
        "{}\n… [recortado: {} caracteres más]",
        prefijo(texto, maximo),
        n - maximo
    )
}

const NO_ES_UTF8: &str = "El archivo no está en UTF-8: cada � es una letra que aquí no se ve (casi siempre un acento, de un archivo \
    guardado como Latin-1). Para cambiarlo sin dañarlo usa python en bash, leyendo y escribiendo con encoding='latin-1'.";

/// Saltos de línea como los da Python en modo texto: \r\n y \r pasan a \n.
fn saltos_universales(texto: &str) -> String {
    texto.replace("\r\n", "\n").replace('\r', "\n")
}

fn oserror(e: &std::io::Error, p: &Path) -> Fallo {
    let (tipo, errno) = match e.kind() {
        std::io::ErrorKind::NotFound => ("FileNotFoundError", 2),
        std::io::ErrorKind::PermissionDenied => ("PermissionError", 13),
        std::io::ErrorKind::IsADirectory => ("IsADirectoryError", 21),
        std::io::ErrorKind::NotADirectory => ("NotADirectoryError", 20),
        std::io::ErrorKind::AlreadyExists => ("FileExistsError", 17),
        _ => ("OSError", e.raw_os_error().unwrap_or(0)),
    };
    let msg = e.to_string();
    let msg = msg.split(" (os error").next().unwrap_or(&msg).to_string();
    Fallo::Python {
        tipo: tipo.into(),
        mensaje: format!("[Errno {errno}] {msg}: {}", py_repr(&p.to_string_lossy())),
    }
}

/// `readlines()` sobre texto ya con saltos universales.
fn lineas_con_salto(t: &str) -> Vec<&str> {
    t.split_inclusive('\n').collect()
}

const EXTENSIONES_BINARIAS: &[&str] = &[
    "jpg",
    "jpeg",
    "png",
    "webp",
    "gif",
    "bmp",
    "ico",
    "tiff",
    "tif",
    "pdf",
    "zip",
    "gz",
    "tgz",
    "tar",
    "xz",
    "bz2",
    "zst",
    "7z",
    "rar",
    "gguf",
    "bin",
    "wasm",
    "so",
    "dll",
    "dylib",
    "exe",
    "o",
    "a",
    "pyc",
    "mp3",
    "wav",
    "ogg",
    "flac",
    "m4a",
    "mp4",
    "mkv",
    "webm",
    "mov",
    "ttf",
    "otf",
    "woff",
    "woff2",
    "sqlite",
    "db",
    "parquet",
    "safetensors",
];

fn es_binario_o_imagen(p: &Path) -> Option<&'static str> {
    if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
        let low = ext.to_ascii_lowercase();
        if EXTENSIONES_BINARIAS.contains(&low.as_str()) {
            return Some("extensión binaria o de imagen");
        }
    }
    if let Ok(mut f) = std::fs::File::open(p) {
        use std::io::Read;
        let mut buf = [0u8; 8192];
        if let Ok(n) = f.read(&mut buf)
            && buf[..n].contains(&0u8)
        {
            return Some("contiene bytes nulos");
        }
    }
    None
}

pub fn leer_archivo(args: &Value, cwd: &str) -> R<String> {
    let p = ruta(&texto_arg(args, "ruta").unwrap_or_default(), cwd)?;
    if !p.is_file() {
        return err(format!("no existe el archivo {}", p.display()));
    }
    if let Some(motivo) = es_binario_o_imagen(&p) {
        return err(format!(
            "archivo binario/imagen ({motivo}): {} no es texto legible con leer_archivo. No repitas leer_archivo sobre binarios ni imágenes.",
            p.display()
        ));
    }
    let desde = entero(args, "desde", 1)?.max(1);
    let cuantas = entero(args, "lineas", MAX_LECTURA)?.clamp(1, MAX_LECTURA);
    let bytes = std::fs::read(&p).map_err(|e| oserror(&e, &p))?;
    let leido = String::from_utf8_lossy(&bytes);
    let es_utf8 = matches!(leido, std::borrow::Cow::Borrowed(_));
    let texto = saltos_universales(&leido);
    let lineas = lineas_con_salto(&texto);
    let ini = (desde - 1) as usize;
    if lineas.is_empty() {
        if desde > 1 {
            return err(format!(
                "fuera de rango: {} está vacío (0 líneas; pediste desde={desde})",
                p.display()
            ));
        }
        return Ok(String::new());
    }
    if ini >= lineas.len() {
        return err(format!(
            "fuera de rango: {} solo tiene {} líneas (pediste desde={desde}). No sigas paginando más allá del final.",
            p.display(),
            lineas.len()
        ));
    }
    let fin_i = (desde - 1).saturating_add(cuantas);
    let fin = if fin_i < 0 {
        lineas.len().saturating_sub(fin_i.unsigned_abs() as usize)
    } else {
        (fin_i as usize).min(lineas.len())
    };
    let trozo: &[&str] = if fin <= ini { &[] } else { &lineas[ini..fin] };
    if verdadero(args, "sin_numeracion") {
        let literal: String = trozo.concat();
        if largo(&literal) > MAX_SALIDA {
            return err("El tramo literal excede el límite de salida. Pide menos líneas.");
        }
        return Ok(literal);
    }
    let mut partes: Vec<String> = vec![];
    let mut total = 0usize;
    for (i, l) in trozo.iter().enumerate() {
        let fila = format!("{:6}\t{l}", desde + i as i64);
        if !partes.is_empty() && total + largo(&fila) > MAX_SALIDA - 200 {
            break;
        }
        let f = prefijo(&fila, MAX_SALIDA - 200);
        total += largo(&f);
        partes.push(f);
    }
    let resto = lineas.len() as i64 - (desde - 1 + partes.len() as i64);
    let mut out = partes.concat();
    if resto > 0 {
        out.push_str(&format!(
            "\n… {resto} líneas más: para seguir, leer_archivo con desde={}",
            desde + partes.len() as i64
        ));
    }
    // Sin el aviso, al reescribirlo entero se guardarían los � en vez de los acentos.
    if !es_utf8 {
        out.push_str(&format!("\n[{NO_ES_UTF8}]"));
    }
    Ok(out)
}

// ── pathlib.glob ───────────────────────────────────────────────────────────────────────────────────────────────────
fn hijos(dir: &Path) -> Vec<(String, bool)> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return vec![];
    };
    rd.flatten()
        .map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            let es_dir = e.path().is_dir();
            (n, es_dir)
        })
        .collect()
}

fn hijos_sin_enlace(dir: &Path) -> Vec<(String, bool, bool)> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return vec![];
    };
    rd.flatten()
        .map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            let ft = e.file_type().ok();
            let enlace = ft.is_some_and(|f| f.is_symlink());
            let es_dir = ft.is_some_and(|f| f.is_dir());
            (n, es_dir, enlace)
        })
        .collect()
}

/// `**` las nombra pero no entra en ellas: son miles de archivos generados. Nombrándolas en `ruta` o al inicio del
/// patrón se listan igual.
const CARPETAS_PESADAS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__"];
/// Tope de entradas que recorre un `**`.
const MAX_RECORRIDO: usize = 20_000;

/// Resultado de [`glob`], con lo que `**` dejó afuera para poder decirlo.
#[derive(Debug, Default)]
pub struct Encontradas {
    pub rutas: Vec<PathBuf>,
    pub sin_entrar: Vec<PathBuf>,
    pub incompleto: bool,
}

/// `Path(base).glob(patron)` (Python 3.14): rutas resultantes (sin orden), salvo que `**` no entra en carpetas pesadas.
pub fn glob(base: &Path, patron: &str) -> R<Encontradas> {
    if patron.is_empty() {
        return py(
            "ValueError",
            format!("Unacceptable pattern: {}", py_repr(patron)),
        );
    }
    if patron.starts_with('/') {
        return py(
            "NotImplementedError",
            "Non-relative patterns are unsupported",
        );
    }
    let solo_dirs = patron.ends_with('/');
    let partes: Vec<&str> = patron
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    let mut actuales: Vec<PathBuf> = vec![base.to_path_buf()];
    let mut sin_entrar: Vec<PathBuf> = vec![];
    let mut recorridas = 0usize;
    let n = partes.len();
    for (k, parte) in partes.iter().enumerate() {
        let ultima = k + 1 == n;
        let mut siguientes: Vec<PathBuf> = vec![];
        if *parte == "**" {
            for d in &actuales {
                // ** : la carpeta misma y todas sus subcarpetas (sin seguir enlaces); si es lo último, también archivos
                let mut pila = vec![d.clone()];
                let mut todos = vec![];
                while let Some(x) = pila.pop() {
                    todos.push((x.clone(), true));
                    for (nombre, es_dir, enlace) in hijos_sin_enlace(&x) {
                        recorridas += 1;
                        let h = x.join(&nombre);
                        let pesada = es_dir && CARPETAS_PESADAS.contains(&nombre.as_str());
                        if pesada {
                            sin_entrar.push(h.clone());
                        }
                        if es_dir && !enlace && !pesada {
                            pila.push(h);
                        } else if ultima {
                            todos.push((h, false));
                        }
                    }
                    if recorridas > MAX_RECORRIDO {
                        break;
                    }
                }
                for (x, _es_dir) in todos {
                    siguientes.push(x);
                }
            }
        } else if *parte == ".." {
            for d in &actuales {
                if d.is_dir() {
                    siguientes.push(d.join(".."));
                }
            }
        } else if !parte.contains(['*', '?', '[']) {
            for d in &actuales {
                let h = d.join(parte);
                if ultima {
                    if std::fs::symlink_metadata(&h).is_ok() {
                        siguientes.push(h);
                    }
                } else if h.is_dir() {
                    siguientes.push(h);
                }
            }
        } else {
            let re = Regex::new(&traducir(parte, true)).map_err(|e| Fallo::Python {
                tipo: "re.error".into(),
                mensaje: e.to_string(),
            })?;
            for d in &actuales {
                if !d.is_dir() {
                    continue;
                }
                for (nombre, es_dir) in hijos(d) {
                    if !re.is_match(&nombre) {
                        continue;
                    }
                    if ultima || es_dir {
                        siguientes.push(d.join(&nombre));
                    }
                }
            }
        }
        actuales = siguientes;
    }
    if partes.is_empty() {
        actuales = vec![base.to_path_buf()];
    } else if solo_dirs {
        actuales.retain(|p| p.is_dir());
    }
    Ok(Encontradas {
        rutas: actuales,
        sin_entrar,
        incompleto: recorridas > MAX_RECORRIDO,
    })
}

/// Orden de `sorted()` sobre objetos Path: por partes.
fn clave_path(p: &Path) -> Vec<String> {
    p.to_string_lossy().split('/').map(String::from).collect()
}

fn relativa(p: &Path, base: &Path) -> String {
    let s = p.to_string_lossy();
    let b = base.to_string_lossy();
    let r = if s == b {
        ".".to_string()
    } else if let Some(r) = s.strip_prefix(&format!("{}/", b.trim_end_matches('/'))) {
        r.to_string()
    } else {
        s.to_string()
    };
    let r = r.trim_end_matches('/').to_string();
    if r.is_empty() { ".".into() } else { r }
}

fn sin_coincidencias(base: &Path, patron: &str) -> String {
    if patron == "*" {
        format!("(la carpeta {} no tiene elementos)", base.display())
    } else {
        format!(
            "(ningún elemento de {} coincide con el patrón {patron})",
            base.display()
        )
    }
}

pub fn listar(args: &Value, cwd: &str) -> R<String> {
    let base = ruta(&texto_o(args, "ruta", "."), cwd)?;
    // `.` es la carpeta misma: quien lo pide quiere ver qué tiene.
    let patron = match texto_o(args, "patron", "*") {
        p if matches!(p.as_str(), "." | "./") => "*".to_owned(),
        p => p,
    };
    if !base.is_dir() {
        return err(format!("no es una carpeta: {}", base.display()));
    }
    let Encontradas {
        rutas: mut todos,
        sin_entrar,
        incompleto,
    } = glob(&base, &patron)?;
    if patron.contains('/') || patron.contains("**") {
        // Un patrón con carpetas puede cruzar un enlace simbólico: solo se muestra lo que vive dentro de `base`.
        let raiz = base.canonicalize().unwrap_or_else(|_| base.clone());
        todos.retain(|p| {
            p.parent()
                .and_then(|d| d.canonicalize().ok())
                .is_some_and(|d| d.starts_with(&raiz))
        });
    }
    todos.sort_by_key(|p| clave_path(p));
    todos.dedup();
    let mut salida = vec![];
    for p in todos.iter().take(500) {
        if ruta(&p.to_string_lossy(), cwd).is_err() {
            continue;
        }
        salida.push(relativa(p, &base) + if p.is_dir() { "/" } else { "" });
    }
    if !verdadero(args, "_conteos") {
        let mut texto = if salida.is_empty() {
            sin_coincidencias(&base, &patron)
        } else {
            salida.join("\n")
        };
        if todos.len() > 500 {
            texto.push_str(&format!(
                "\n[se muestran 500 de {} elementos; acota con ruta o patron]",
                todos.len()
            ));
        }
        if !sin_entrar.is_empty() {
            let nombres: Vec<String> = sin_entrar
                .iter()
                .take(8)
                .map(|p| relativa(p, &base))
                .collect();
            texto.push_str(&format!(
                "\n[sin entrar en {}; para verlas, pídelas en ruta]",
                nombres.join(", ")
            ));
        }
        if incompleto {
            texto.push_str(&format!(
                "\n[recorrido detenido tras {MAX_RECORRIDO} entradas; acota con ruta]"
            ));
        }
        return Ok(texto);
    }
    let carpetas = salida.iter().filter(|x| x.ends_with('/')).count();
    let mut pie = format!(
        "[{} elementos: {} archivos, {carpetas} carpetas]",
        salida.len(),
        salida.len() - carpetas
    );
    if todos.len() > 500 {
        pie = format!(
            "[se muestran 500 de {} elementos; para contar usa bash]",
            todos.len()
        );
    }
    Ok(if salida.is_empty() {
        sin_coincidencias(&base, &patron)
    } else {
        format!("{}\n{pie}", salida.join("\n"))
    })
}

pub const RG_EXCLUIR: &[&str] = &[
    "!**/*.bak",
    "!**/*.bak-*",
    "!**/.ssh/**",
    "!**/.gnupg/**",
    "!**/secrets/**",
    "!**/.env",
    "!**/.env.*",
    "!**/credentials*",
    "!**/vastai/**",
    "!**/rclone/**",
    "!*.pem",
    "!*.key",
    "!**/.local/share/harness-vivo/**",
    "!**/.cache/huggingface/token",
];

/// `str.splitlines()` de Python.
pub fn splitlines(t: &str) -> Vec<&str> {
    let mut out = vec![];
    let mut ini = 0;
    let mut it = t.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let corte = matches!(
            c,
            '\n' | '\r'
                | '\x0b'
                | '\x0c'
                | '\x1c'
                | '\x1d'
                | '\x1e'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if corte {
            out.push(&t[ini..i]);
            let mut fin = i + c.len_utf8();
            if c == '\r'
                && let Some((j, '\n')) = it.peek().copied()
            {
                it.next();
                fin = j + 1;
            }
            ini = fin;
        }
    }
    if ini < t.len() {
        out.push(&t[ini..]);
    }
    out
}

pub fn buscar(args: &Value, cwd: &str) -> R<String> {
    let patron = match args.get("patron") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => return err("falta el patrón"),
        Some(Value::String(s)) if s.is_empty() => return err("falta el patrón"),
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    };
    let base = ruta(&texto_o(args, "ruta", "."), cwd)?;
    let mut cmd = std::process::Command::new("rg");
    cmd.args([
        "-n",
        "--no-heading",
        "--sort",
        "path",
        "--max-count",
        "50",
        "--max-columns",
        "300",
    ]);
    // K11: al buscar en una carpeta, usar separador NUL (`-0`) entre ruta y número de línea para no
    // confundirse si la carpeta o un archivo contiene `:` en su nombre.
    let usar_nul = !base.is_file();
    if usar_nul {
        cmd.arg("--null");
    }
    // En ripgrep los --glob posteriores prevalecen: el glob del usuario va ANTES que RG_EXCLUIR para
    // que nunca pueda anular las exclusiones de archivos protegidos (.env, *.pem, secrets, etc.).
    if verdadero(args, "glob") {
        cmd.args(["--glob", &texto_o(args, "glob", "")]);
    }
    for g in RG_EXCLUIR {
        cmd.args(["--glob", g]);
    }
    cmd.args(["-e", &patron, &base.to_string_lossy()]);
    let dir = if base.is_dir() {
        base.clone()
    } else {
        base.parent().map(Path::to_path_buf).unwrap_or(base.clone())
    };
    cmd.current_dir(&dir).stdin(std::process::Stdio::null());
    let salida = match ejecutar_con_tope(cmd, 60) {
        Ok(Some(o)) => o,
        Ok(None) => {
            return err(format!(
                "la búsqueda en {} superó 60 s: acota la ruta (una subcarpeta) o el patrón",
                base.display()
            ));
        }
        Err(e) => {
            return Err(oserror(
                &e,
                if dir.exists() {
                    Path::new("rg")
                } else {
                    dir.as_path()
                },
            ));
        }
    };
    let codigo = salida.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&salida.stdout).into_owned();
    if codigo != 0 && codigo != 1 {
        let e = String::from_utf8_lossy(&salida.stderr);
        return err(prefijo(e.trim(), 500));
    }
    let limpio = stdout.trim();
    if limpio.is_empty() {
        return Ok("(sin resultados)".into());
    }
    let dir_str = dir.to_string_lossy().into_owned();
    let lineas: Vec<(String, String)> = splitlines(limpio)
        .into_iter()
        .filter_map(|l| {
            if !usar_nul {
                return Some((base.to_string_lossy().into_owned(), l.to_owned()));
            }
            let (archivo, resto) = l.split_once('\0')?;
            if !archivo.is_empty() && ruta(archivo, &dir_str).is_ok() {
                Some((archivo.to_owned(), format!("{archivo}:{resto}")))
            } else {
                None
            }
        })
        .collect();
    if lineas.is_empty() {
        return Ok("(sin resultados)".into());
    }
    let mut mostradas = lineas
        .iter()
        .take(MAX_LINEAS_BUSCAR)
        .map(|(_, linea)| linea.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if lineas.len() > MAX_LINEAS_BUSCAR {
        mostradas.push_str(&format!(
            "\n… {} líneas más no mostradas: afina el patrón, usa glob o una subcarpeta; para contar usa bash (grep -c, wc -l)",
            lineas.len() - MAX_LINEAS_BUSCAR
        ));
    }
    if !verdadero(args, "_conteos") {
        return Ok(recortar(&mostradas, MAX_SALIDA));
    }
    let mut por_archivo: Vec<(String, usize)> = vec![];
    for (archivo, _) in &lineas {
        match por_archivo.iter_mut().find(|(a, _)| a == archivo) {
            Some(e) => e.1 += 1,
            None => por_archivo.push((archivo.clone(), 1)),
        }
    }
    let mut pie = format!(
        "[{} coincidencias en {} archivos",
        lineas.len(),
        por_archivo.len()
    );
    if por_archivo.iter().any(|(_, v)| *v >= 50) {
        pie.push_str("; ALGÚN archivo llegó al tope de 50 coincidencias, así que el total real puede ser mayor: cuenta con bash");
    }
    pie.push(']');
    Ok(format!("{pie}\n{}", recortar(&mostradas, MAX_SALIDA)))
}

/// Corre un proceso con tope de segundos; Ok(None) si lo superó (se mata).
/// Para otros módulos (forja_skills): corre con un tope de segundos.
pub fn ejecutar_con_tope_pub(
    cmd: std::process::Command,
    segundos: u64,
) -> std::io::Result<Option<std::process::Output>> {
    ejecutar_con_tope(cmd, segundos)
}

fn ejecutar_con_tope(
    mut cmd: std::process::Command,
    segundos: u64,
) -> std::io::Result<Option<std::process::Output>> {
    use std::io::Read;
    use std::os::unix::process::CommandExt;
    cmd.stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .process_group(0);
    let mut hijo = cmd.spawn()?;
    let mut out = hijo.stdout.take().expect("stdout");
    let mut errp = hijo.stderr.take().expect("stderr");
    let h1 = std::thread::spawn(move || {
        let mut v = vec![];
        let _ = out.read_to_end(&mut v);
        v
    });
    let h2 = std::thread::spawn(move || {
        let mut v = vec![];
        let _ = errp.read_to_end(&mut v);
        v
    });
    let inicio = std::time::Instant::now();
    let mut espera_us: u64 = 150;
    let estado = loop {
        if let Some(s) = hijo.try_wait()? {
            break Some(s);
        }
        if inicio.elapsed().as_secs() >= segundos {
            // Matar el grupo de procesos completo (`-pgid`) para que nietos no mantengan stdout/stderr abiertos.
            let pid = hijo.id();
            if pid > 0 && pid <= i32::MAX as u32 {
                // SAFETY: hijo fue lanzado con `process_group(0)` y todavía está vivo sin recolectar.
                unsafe {
                    let _ = libc::kill(-(pid as i32), libc::SIGKILL);
                }
            }
            let _ = hijo.kill();
            let _ = hijo.wait();
            break None;
        }
        std::thread::sleep(std::time::Duration::from_micros(espera_us));
        espera_us = (espera_us * 2).min(5_000);
    };
    let stdout = h1.join().unwrap_or_default();
    let stderr = h2.join().unwrap_or_default();
    Ok(estado.map(|status| std::process::Output {
        status,
        stdout,
        stderr,
    }))
}

pub fn escribir_archivo(args: &Value, cwd: &str) -> R<String> {
    let p = ruta(&texto_arg(args, "ruta").unwrap_or_default(), cwd)?;
    let contenido = match args.get("contenido") {
        None | Some(Value::Null) => return err("falta el contenido"),
        Some(v) => v.clone(),
    };
    let padre = p
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("/"));
    let carpeta_nueva = !padre.exists();
    if let Err(e) = std::fs::create_dir_all(&padre) {
        return Err(oserror(&e, &padre));
    }
    let existia = p.exists();
    let Value::String(contenido) = contenido else {
        return py(
            "TypeError",
            format!("data must be str, not {}", tipo_py(&contenido)),
        );
    };
    if let Err(e) = std::fs::write(&p, contenido.as_bytes()) {
        return Err(oserror(&e, &p));
    }
    let aviso = if carpeta_nueva {
        format!(
            "\n[consola] La carpeta {} no existía y la creé. La carpeta de trabajo es {}: si querías escribir ahí, usa una ruta relativa.",
            padre.display(),
            realpath(cwd)
        )
    } else {
        String::new()
    };
    Ok(format!(
        "{}: {} ({} líneas){aviso}",
        if existia { "sobrescrito" } else { "creado" },
        p.display(),
        splitlines(&contenido).len()
    ))
}

pub fn editar_archivo(args: &Value, cwd: &str) -> R<String> {
    let p = ruta(&texto_arg(args, "ruta").unwrap_or_default(), cwd)?;
    let (va, vn) = match (args.get("texto_viejo"), args.get("texto_nuevo")) {
        (None | Some(Value::Null), _) | (_, None | Some(Value::Null)) => {
            return err("faltan texto_viejo o texto_nuevo");
        }
        (Some(a), Some(b)) => (a.clone(), b.clone()),
    };
    if !p.is_file() {
        return err(format!("no existe el archivo {}", p.display()));
    }
    let Value::String(viejo) = va else {
        return py("TypeError", format!("must be str, not {}", tipo_py(&va)));
    };
    let Ok(crudo) = String::from_utf8(std::fs::read(&p).map_err(|e| oserror(&e, &p))?) else {
        return err(NO_ES_UTF8);
    };
    // El modelo ve los saltos como \n. Un archivo de Windows (\r\n en todas sus líneas) se guarda como venía: antes quedaba
    // cambiado entero por editar una palabra (2026-12-14).
    let de_windows =
        crudo.contains("\r\n") && crudo.matches('\n').count() == crudo.matches("\r\n").count();
    let texto = saltos_universales(&crudo);
    // Un `texto_viejo` vacío "aparece" entre cada par de caracteres: con todas=true metía `texto_nuevo`
    // entre todas las letras del archivo (2026-12-15). Solo tiene sentido en un archivo vacío.
    if viejo.is_empty() && !texto.is_empty() {
        return err(
            "texto_viejo está vacío: indica el texto exacto a reemplazar, o usa escribir_archivo para reescribir el archivo entero",
        );
    }
    let n = texto.matches(viejo.as_str()).count();
    let Value::String(nuevo) = vn else {
        if n == 0 {
            return err(
                "texto_viejo no aparece en el archivo (debe ser exacto, con espacios e indentación)",
            );
        }
        return py(
            "TypeError",
            format!("replace() argument 2 must be str, not {}", tipo_py(&vn)),
        );
    };
    let todas = verdadero(args, "todas");
    if nuevo == viejo {
        return err("texto_nuevo es igual a texto_viejo: no hay nada que cambiar");
    }
    // Un agregado (texto_nuevo empieza o termina con texto_viejo) aplicado dos veces duplica el código, y el modelo lo
    // repetía sin notarlo: en la corrida del 16-12, 11 agregados repetidos, uno cinco veces seguidas.
    if n == 1 && !todas && ya_aplicado(&texto, &viejo, &nuevo) {
        return err(
            "el cambio ya está en el archivo: texto_nuevo ya aparece donde está texto_viejo, así que no lo apliqué otra vez. \
             Si de verdad quieres agregarlo de nuevo, incluye en texto_viejo las líneas que lo rodean",
        );
    }
    let (resultado, nota_flexible) = if n == 0 {
        if let Some(flex) = (!viejo.is_empty())
            .then(|| reemplazo_unico_flexible(&texto, &viejo, &nuevo))
            .flatten()
        {
            (flex, "; coincidencia única ajustando espacios/indentación")
        } else {
            let mut msg =
                "texto_viejo no aparece en el archivo (debe ser exacto, con espacios e indentación)"
                    .to_owned();
            if let Some(frag) = fragmento_mas_cercano(&texto, &viejo) {
                msg.push_str("\nCoincidencia más cercana en el archivo:\n");
                msg.push_str(&frag);
            }
            return err(msg);
        }
    } else if n > 1 && !todas {
        return err(format!(
            "texto_viejo aparece {n} veces: agrega contexto para que sea único o usa todas=true"
        ));
    } else if todas {
        (texto.replace(&viejo, &nuevo), "")
    } else {
        (texto.replacen(&viejo, &nuevo, 1), "")
    };
    let resultado = if de_windows {
        saltos_universales(&resultado).replace('\n', "\r\n")
    } else {
        resultado
    };
    if let Err(e) = std::fs::write(&p, resultado.as_bytes()) {
        return Err(oserror(&e, &p));
    }
    Ok(format!(
        "editado: {} ({} reemplazo/s{nota_flexible})",
        p.display(),
        if todas && n > 0 { n } else { 1 }
    ))
}

/// Si `nuevo` contiene a `viejo` y en el archivo la única aparición de `viejo` ya está dentro de `nuevo`, alineada como
/// quedaría tras el reemplazo, el cambio ya se aplicó.
fn ya_aplicado(texto: &str, viejo: &str, nuevo: &str) -> bool {
    let (Some(desfase), Some(pos)) = (nuevo.find(viejo), texto.find(viejo)) else {
        return false;
    };
    pos.checked_sub(desfase)
        .and_then(|inicio| texto.get(inicio..))
        .is_some_and(|resto| resto.starts_with(nuevo))
}

/// Cuando `texto_viejo` falla solo por espacios al final de línea o corrimiento uniforme de
/// indentación, aplica el reemplazo SOLO si hay exactamente UNA coincidencia inequívoca en todo
/// el archivo, reindentando `texto_nuevo` con la indentación real del archivo.
fn reemplazo_unico_flexible(texto: &str, viejo: &str, nuevo: &str) -> Option<String> {
    let arch_lineas = lineas_con_salto(texto);
    let viejo_lineas: Vec<&str> = splitlines(viejo);
    let k = viejo_lineas.len();
    if k == 0 || k > arch_lineas.len() {
        return None;
    }
    let sangria = |l: &str| l.len() - l.trim_start_matches([' ', '\t']).len();
    let min_sangria = |ls: &[&str]| {
        ls.iter()
            .filter(|l| !l.trim().is_empty())
            .map(|l| sangria(l))
            .min()
            .unwrap_or(0)
    };
    fn quitar_salto(l: &str) -> &str {
        l.strip_suffix('\n').unwrap_or(l)
    }

    // Estrategia 1: igualdad línea a línea ignorando solo espacios finales.
    let mut hits_trim = Vec::new();
    for i in 0..=arch_lineas.len() - k {
        let ok = (0..k)
            .all(|j| quitar_salto(arch_lineas[i + j]).trim_end() == viejo_lineas[j].trim_end());
        if ok {
            hits_trim.push(i);
            if hits_trim.len() > 1 {
                break;
            }
        }
    }
    if hits_trim.len() == 1 {
        return Some(reconstruir_bloque(
            &arch_lineas,
            hits_trim[0],
            k,
            viejo,
            nuevo,
            None,
        ));
    }
    if hits_trim.len() > 1 {
        return None;
    }

    // Estrategia 2: bloque completo sin sangría externa (`ind_v == 0` y `ind_n == 0`) cuando en el
    // archivo aparece con una única sangría uniforme (evita corromper sangrías parciales como 2 vs 4 en Python).
    let viejo_no_vacias = viejo_lineas.iter().filter(|l| !l.trim().is_empty()).count();
    if viejo_no_vacias == 0 {
        return None;
    }
    let ind_v = min_sangria(&viejo_lineas);
    let nuevo_lineas: Vec<&str> = splitlines(nuevo);
    let ind_n = min_sangria(&nuevo_lineas);
    if ind_v != 0 || (!nuevo.trim().is_empty() && ind_n != 0) {
        return None;
    }
    let viejo_rel: Vec<&str> = viejo_lineas
        .iter()
        .map(|l| {
            if l.trim().is_empty() {
                ""
            } else {
                l[ind_v.min(l.len())..].trim_end()
            }
        })
        .collect();
    let mut hits_ind: Vec<(usize, String)> = Vec::new();
    for i in 0..=arch_lineas.len() - k {
        let ventana: Vec<&str> = (0..k).map(|j| quitar_salto(arch_lineas[i + j])).collect();
        let ind_a = min_sangria(&ventana);
        let ok = (0..k).all(|j| {
            let rel_a = if ventana[j].trim().is_empty() {
                ""
            } else {
                ventana[j][ind_a.min(ventana[j].len())..].trim_end()
            };
            rel_a == viejo_rel[j]
        });
        if ok {
            let prefijo = ventana
                .iter()
                .find(|l| !l.trim().is_empty())
                .map(|l| l[..ind_a.min(l.len())].to_owned())
                .unwrap_or_default();
            hits_ind.push((i, prefijo));
            if hits_ind.len() > 1 {
                break;
            }
        }
    }
    if hits_ind.len() == 1 {
        let (idx, prefijo_arch) = hits_ind.remove(0);
        return Some(reconstruir_bloque(
            &arch_lineas,
            idx,
            k,
            viejo,
            nuevo,
            Some((ind_v, &prefijo_arch)),
        ));
    }
    None
}

fn reconstruir_bloque(
    arch_lineas: &[&str],
    inicio: usize,
    k: usize,
    viejo: &str,
    nuevo: &str,
    reindent: Option<(usize, &str)>,
) -> String {
    let mut out = String::new();
    for l in &arch_lineas[..inicio] {
        out.push_str(l);
    }
    let ultimo_tenia_salto = arch_lineas[inicio + k - 1].ends_with('\n');
    let bloque_nuevo = match reindent {
        None => nuevo.to_owned(),
        Some((ind_v, prefijo_arch)) => {
            let mut res = String::new();
            for parte in nuevo.split_inclusive('\n') {
                let (cuerpo, nl) = match parte.strip_suffix('\n') {
                    Some(c) => (c, "\n"),
                    None => (parte, ""),
                };
                if cuerpo.trim().is_empty() {
                    res.push_str(nl);
                } else {
                    let quitar =
                        ind_v.min(cuerpo.len() - cuerpo.trim_start_matches([' ', '\t']).len());
                    res.push_str(prefijo_arch);
                    res.push_str(&cuerpo[quitar..]);
                    res.push_str(nl);
                }
            }
            res
        }
    };
    out.push_str(&bloque_nuevo);
    if ultimo_tenia_salto
        && !bloque_nuevo.is_empty()
        && !bloque_nuevo.ends_with('\n')
        && !viejo.ends_with('\n')
    {
        out.push('\n');
    }
    for l in &arch_lineas[inicio + k..] {
        out.push_str(l);
    }
    out
}

/// Busca el fragmento real más cercano a `texto_viejo` cuando `editar_archivo` no encuentra
/// coincidencia exacta, puntuando ventanas multi-línea y tokens deduplicados para evitar falsos
/// positivos sobre líneas genéricas como `return None` o `#[test]`.
fn fragmento_mas_cercano(texto_archivo: &str, texto_viejo: &str) -> Option<String> {
    let lineas_arch: Vec<&str> = splitlines(texto_archivo);
    if lineas_arch.is_empty() {
        return None;
    }
    let lineas_busq: Vec<&str> = texto_viejo
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lineas_busq.is_empty() {
        return None;
    }
    let ancla = lineas_busq
        .iter()
        .copied()
        .find(|l| l.len() >= 6)
        .or_else(|| lineas_busq.iter().copied().max_by_key(|l| l.len()))?;
    // Si la línea ancla aparece varias veces, desempatar por cuántas líneas vecinas de `texto_viejo` coinciden.
    let mut mejor_idx: Option<usize> = None;
    let mut mejor_exact = 0usize;
    for (idx, l) in lineas_arch.iter().enumerate() {
        if l.trim() == ancla {
            let fin_v = (idx + lineas_busq.len() + 2).min(lineas_arch.len());
            let coincidencias = lineas_busq
                .iter()
                .filter(|b| lineas_arch[idx..fin_v].iter().any(|la| la.trim() == **b))
                .count();
            if coincidencias > mejor_exact {
                mejor_exact = coincidencias;
                mejor_idx = Some(idx);
            }
        }
    }
    if mejor_idx.is_none() {
        let tokens = |s: &str| -> std::collections::BTreeSet<String> {
            s.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|t| t.len() >= 2)
                .map(str::to_lowercase)
                .collect()
        };
        let t_ancla = tokens(ancla);
        if t_ancla.len() >= 2 {
            let mut mejor_score = 0usize;
            for (idx, l) in lineas_arch.iter().enumerate() {
                let t_l = tokens(l);
                if t_l.is_empty() {
                    continue;
                }
                let comunes = t_ancla.intersection(&t_l).count();
                if comunes >= 2 && comunes * 2 >= t_ancla.len() && comunes > mejor_score {
                    mejor_score = comunes;
                    mejor_idx = Some(idx);
                }
            }
        }
    }
    let centro = mejor_idx?;
    let inicio = centro.saturating_sub(2);
    let fin = (centro + 5).min(lineas_arch.len());
    let mut out = String::new();
    for (i, linea) in lineas_arch[inicio..fin].iter().enumerate() {
        let num = inicio + i + 1;
        let rec = if linea.len() > 160 {
            let mut c = 160;
            while !linea.is_char_boundary(c) {
                c -= 1;
            }
            &linea[..c]
        } else {
            linea
        };
        out.push_str(&format!("{num:>6}\t{rec}\n"));
    }
    Some(out.trim_end_matches('\n').to_owned())
}

// ── bash: protecciones previas ─────────────────────────────────────────────────────────────────────────────────────
const TEXTO_PROTEGIDO: &[&str] = &[
    "/secrets",
    "secrets/",
    "/.gnupg",
    "/.ssh",
    ".ssh/",
    "/.env",
    "credentials",
    ".local/share/harness-vivo",
    ".config/vastai",
    ".config/rclone",
    ".cache/huggingface/token",
];
const LECTORES: &[&str] = &[
    "cat", "head", "tail", "less", "more", "grep", "rg", "egrep", "fgrep", "sed", "awk", "strings",
    "cp", "mv", "ls", "find", "tree", "nl", "sort", "cut", "jq", "python", "python3", "xxd", "od",
    "diff", "wc", "tar", "zip", "base64", "tac", "rev", "tee", "perl", "ruby", "node", "hexdump",
    "read", "source", ".", "dd", "paste", "pr", "sqlite3", "bash", "sh", "curl", "scp", "rsync",
];

fn es_lector_bash(tok: &str) -> bool {
    let bin = tok.rsplit('/').next().unwrap_or(tok);
    LECTORES.contains(&bin)
        || bin.starts_with("python3.")
        || bin.starts_with("python2.")
        || bin.starts_with("perl5")
}

/// D146: "credentials" solo cuenta como ruta o nombre de archivo (~/.aws/credentials, credentials.json), no dentro de un
/// patrón de búsqueda: bloqueaba `grep "pub fn credentials\|…"` sobre el código de lettre (fase 4 de la clínica).
/// D148: el código fuente de las librerías (~/.cargo/registry/src) no son secretos (lettre tiene smtp/credentials.rs);
/// la palabra suelta solo se exime si todas las rutas del comando están ahí.
fn credenciales_como_ruta(comando: &str) -> bool {
    static TOK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"[\s;|&()'"=<>]+"#).expect("tok"));
    static RUTA: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(^|/)\.?credentials([._-][A-Za-z0-9._-]*)?/?$").expect("ruta")
    });
    const REGISTRO: &str = "/.cargo/registry/src/";
    let toks: Vec<&str> = TOK.split(comando).filter(|t| !t.is_empty()).collect();
    // una ruta con ".." nunca cuenta como dentro del registro (~/.cargo/registry/src/../../.aws/credentials)
    let en_registro = |t: &str| t.contains(REGISTRO) && !t.split('/').any(|x| x == "..");
    let rutas: Vec<&&str> = toks.iter().filter(|t| t.contains('/')).collect();
    let solo_registro = !rutas.is_empty() && rutas.iter().all(|t| en_registro(t));
    toks.iter()
        .any(|t| RUTA.is_match(t) && !en_registro(t) && !(solo_registro && !t.contains('/')))
}

/// Motivo si el comando lee, lista o copia rutas protegidas o secretos; "" si no.
pub fn bash_protegido(comando: &str) -> String {
    let comando = &*PLANTILLA_ENV.replace_all(comando, "plantilla$1");
    // S6: inspeccionar tanto los tokens originales (separando comillas y comas como en JS/Python)
    // como la versión sin comillas (concatenación bash `.e''nv`, `~/.s""sh/id_rsa`) y separar por `=`.
    let sin_comillas: String = comando.chars().filter(|&c| c != '\'' && c != '"').collect();
    static SEP_ORIG: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"[\s;|&()'"=<>,]+"#).expect("sep_orig"));
    static SEP_SIN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"[\s;|&()=<>,]+"#).expect("sep_sin"));
    let mut toks: Vec<&str> = SEP_ORIG.split(comando).filter(|t| !t.is_empty()).collect();
    for t in SEP_SIN.split(&sin_comillas).filter(|t| !t.is_empty()) {
        if !toks.contains(&t) {
            toks.push(t);
        }
    }
    let tocado: Option<String> = TEXTO_PROTEGIDO
        .iter()
        .find(|x| {
            (comando.contains(*x) || sin_comillas.contains(*x))
                && (**x != "credentials"
                    || credenciales_como_ruta(comando)
                    || credenciales_como_ruta(&sin_comillas))
        })
        .map(|s| (*s).to_owned())
        .or_else(|| {
            let h = home();
            toks.iter().find_map(|t| {
                let limpia = t.trim_start_matches("$(");
                if limpia == ".env"
                    || limpia.starts_with(".env.")
                    || limpia.ends_with(".pem")
                    || limpia.ends_with(".key")
                    || limpia == "secrets"
                    || limpia == ".ssh"
                    || limpia == ".gnupg"
                    || limpia.ends_with("/.ssh")
                    || limpia.ends_with("/.gnupg")
                {
                    return Some(limpia.to_owned());
                }
                let expandida = if let Some(r) = limpia.strip_prefix("~/") {
                    format!("{h}/{r}")
                } else if limpia.starts_with('/') {
                    limpia.to_owned()
                } else {
                    format!("/{limpia}")
                };
                let norm = normpath(&expandida);
                if norm.contains("/.cargo/registry/src/") && !limpia.split('/').any(|s| s == "..") {
                    return None;
                }
                let con_barra = format!("{norm}/");
                PROTEGIDAS_RE
                    .iter()
                    .find(|(_, re)| re.is_match(&norm) || re.is_match(&con_barra))
                    .map(|(pat, _)| pat.clone())
            })
        });
    let Some(tocado) = tocado else {
        return String::new();
    };
    let hay =
        toks.iter().any(|t| es_lector_bash(t)) || comando.contains('<') || comando.contains("$(<");
    if hay {
        return format!(
            "ruta protegida ({tocado}): el harness no lee, lista ni copia rutas protegidas o secretos, tampoco con bash."
        );
    }
    String::new()
}

pub const FIND_AMPLIO: &str =
    "búsqueda demasiado amplia; acota a tu carpeta de trabajo o usa -maxdepth";

/// `shlex.split(seg, comments=True)` (posix, sin puntuación especial); Err si comillas sin cerrar.
fn shlex_split(s: &str) -> Result<Vec<String>, ()> {
    let c: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut i = 0;
    let mut token = String::new();
    let mut en_token = false;
    while i < c.len() {
        let ch = c[i];
        if " \t\r\n".contains(ch) {
            if en_token {
                out.push(std::mem::take(&mut token));
                en_token = false;
            }
            i += 1;
        } else if ch == '#' && !en_token {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if ch == '#' && en_token {
            out.push(std::mem::take(&mut token));
            en_token = false;
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if ch == '\\' {
            if i + 1 >= c.len() {
                return Err(());
            }
            token.push(c[i + 1]);
            en_token = true;
            i += 2;
        } else if ch == '\'' {
            en_token = true;
            i += 1;
            loop {
                if i >= c.len() {
                    return Err(());
                }
                if c[i] == '\'' {
                    i += 1;
                    break;
                }
                token.push(c[i]);
                i += 1;
            }
        } else if ch == '"' {
            en_token = true;
            i += 1;
            loop {
                if i >= c.len() {
                    return Err(());
                }
                if c[i] == '"' {
                    i += 1;
                    break;
                }
                if c[i] == '\\' {
                    if i + 1 >= c.len() {
                        return Err(());
                    }
                    let n = c[i + 1];
                    if n != '\\' && n != '"' {
                        token.push('\\');
                    }
                    token.push(n);
                    i += 2;
                    continue;
                }
                token.push(c[i]);
                i += 1;
            }
        } else {
            token.push(ch);
            en_token = true;
            i += 1;
        }
    }
    if en_token {
        out.push(token);
    }
    Ok(out)
}

/// `find` sin -maxdepth sobre la carpeta personal o ~/ai completas.
pub fn find_amplio(comando: &str, cwd: &str) -> bool {
    static SEG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"&&|\|\||[;|\n]").expect("seg"));
    static ASIG: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[A-Za-z_]\w*=.*$").expect("asig"));
    static HOMEV: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\$\{?HOME\}?").expect("home"));
    let h = home();
    let amplias = [h.clone(), format!("{h}/ai")];
    let mut cwd = cwd.to_string();
    for seg in SEG.split(comando) {
        let mut toks: Vec<String> =
            shlex_split(seg).unwrap_or_else(|_| seg.split_whitespace().map(String::from).collect());
        while let Some(t0) = toks.first() {
            if ASIG.is_match(t0)
                || ["sudo", "nice", "timeout", "nohup", "time"].contains(&t0.as_str())
            {
                let quitar = if t0 == "timeout" && toks.len() > 1 {
                    2
                } else {
                    1
                };
                toks.drain(..quitar.min(toks.len()));
            } else {
                break;
            }
        }
        if toks.first().is_some_and(|t| t == "cd") {
            let destino = toks.get(1).cloned().unwrap_or_else(|| "~".into());
            let d = HOMEV.replace(&destino, h.as_str()).into_owned();
            cwd = normpath(&join_py(&cwd, &expanduser(&d)));
            continue;
        }
        if toks
            .first()
            .map(|t| t.rsplit('/').next().unwrap_or(t) != "find")
            .unwrap_or(true)
        {
            continue;
        }
        if toks
            .iter()
            .any(|t| t == "-maxdepth" || t.starts_with("-maxdepth="))
        {
            continue;
        }
        let mut rutas = vec![];
        for t in &toks[1..] {
            if t.starts_with('-') || t == "(" || t == "!" {
                break;
            }
            rutas.push(t.clone());
        }
        if rutas.is_empty() {
            rutas.push(".".into());
        }
        for r in rutas {
            let r = HOMEV.replace(&r, h.as_str()).into_owned();
            let r = normpath(&join_py(&cwd, &expanduser(&r)));
            if amplias.contains(&r) {
                return true;
            }
        }
    }
    false
}

fn join_py(a: &str, b: &str) -> String {
    if b.starts_with('/') {
        b.to_string()
    } else if a.is_empty() || a.ends_with('/') {
        format!("{a}{b}")
    } else {
        format!("{a}/{b}")
    }
}

/// Corre una herramienta del núcleo de este módulo; None si el nombre no es de aquí.
pub fn ejecutar(nombre: &str, args: &Value, cwd: &str) -> Option<R<String>> {
    let vacio = Value::Object(Default::default());
    let args = if args.is_object() { args } else { &vacio };
    Some(match nombre {
        "leer_archivo" => leer_archivo(args, cwd),
        "listar" => listar(args, cwd),
        "buscar" => buscar(args, cwd),
        "escribir_archivo" => escribir_archivo(args, cwd),
        "editar_archivo" => editar_archivo(args, cwd),
        _ => return None,
    })
}

pub fn a_json(r: &R<String>) -> Value {
    match r {
        Ok(s) => serde_json::json!({"salida": s}),
        Err(f) => serde_json::json!({"fallo": f}),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn splitlines_como_python() {
        assert_eq!(splitlines("a\r\nb\rc\n"), vec!["a", "b", "c"]);
        assert_eq!(splitlines("a\n\nb"), vec!["a", "", "b"]);
        assert!(splitlines("").is_empty());
    }

    #[test]
    fn fnmatch_cruza_barras() {
        assert!(fnmatch("/home/u/x/.ssh/id", "*/.ssh/*"));
        assert!(fnmatch("/a/b.pem", "*.pem"));
        assert!(!fnmatch("/a/b.pemx", "*.pem"));
    }

    #[test]
    fn editar_no_repite_un_agregado_ni_acepta_un_cambio_vacio() {
        let d = tempfile::tempdir().unwrap();
        let cwd = d.path().to_string_lossy().into_owned();
        let a =
            serde_json::json!({"ruta": "x.py", "contenido": "def f():\n    a = 1\n    return a\n"});
        escribir_archivo(&a, &cwd).unwrap();
        let leer = || std::fs::read_to_string(d.path().join("x.py")).unwrap();
        // Agregar una línea después: la primera vez se aplica, la segunda no la duplica.
        let e = serde_json::json!({"ruta": "x.py", "texto_viejo": "    a = 1\n", "texto_nuevo": "    a = 1\n    b = 2\n"});
        assert!(editar_archivo(&e, &cwd).is_ok());
        let err = format!("{:?}", editar_archivo(&e, &cwd).unwrap_err());
        assert!(err.contains("ya está en el archivo"), "{err}");
        assert_eq!(leer(), "def f():\n    a = 1\n    b = 2\n    return a\n");
        // Agregar antes también.
        let e = serde_json::json!({"ruta": "x.py", "texto_viejo": "def f():", "texto_nuevo": "import os\ndef f():"});
        assert!(editar_archivo(&e, &cwd).is_ok());
        assert!(editar_archivo(&e, &cwd).is_err());
        assert_eq!(leer().matches("import os").count(), 1);
        // Si el texto viejo está en otro lugar sin el agregado, se aplica.
        let e = serde_json::json!({"ruta": "x.py", "texto_viejo": "return a", "texto_nuevo": "return a  # fin"});
        assert!(editar_archivo(&e, &cwd).is_ok());
        // Un cambio que no cambia nada se rechaza.
        let e = serde_json::json!({"ruta": "x.py", "texto_viejo": "b = 2", "texto_nuevo": "b = 2"});
        assert!(format!("{:?}", editar_archivo(&e, &cwd).unwrap_err()).contains("igual"));
    }

    #[test]
    fn editar_y_leer() {
        let d = tempfile::tempdir().unwrap();
        let cwd = d.path().to_string_lossy().into_owned();
        let a = serde_json::json!({"ruta": "x.txt", "contenido": "uno\r\ndos\n"});
        assert!(escribir_archivo(&a, &cwd).unwrap().starts_with("creado: "));
        let e = serde_json::json!({"ruta": "x.txt", "texto_viejo": "dos", "texto_nuevo": "tres"});
        assert!(editar_archivo(&e, &cwd).unwrap().contains("1 reemplazo"));
        let l = leer_archivo(&serde_json::json!({"ruta": "x.txt"}), &cwd).unwrap();
        assert_eq!(l, "     1\tuno\n     2\ttres\n");
        assert!(matches!(
            leer_archivo(&serde_json::json!({"ruta": "/x/.ssh/id"}), &cwd),
            Err(Fallo::Herramienta(_))
        ));
    }

    #[test]
    fn texto_viejo_vacio_no_toca_un_archivo_con_contenido() {
        let d = tempfile::tempdir().unwrap();
        let cwd = d.path().to_string_lossy().into_owned();
        let ruta = d.path().join("v.txt");
        for todas in [false, true] {
            std::fs::write(&ruta, "abc\n").unwrap();
            let e = serde_json::json!({"ruta": "v.txt", "texto_viejo": "", "texto_nuevo": "X", "todas": todas});
            assert!(editar_archivo(&e, &cwd).is_err());
            assert_eq!(std::fs::read_to_string(&ruta).unwrap(), "abc\n");
        }
        // En un archivo vacío sí se puede: deja el texto nuevo.
        std::fs::write(&ruta, "").unwrap();
        let e = serde_json::json!({"ruta": "v.txt", "texto_viejo": "", "texto_nuevo": "X"});
        assert!(editar_archivo(&e, &cwd).is_ok());
        assert_eq!(std::fs::read_to_string(&ruta).unwrap(), "X");
    }

    #[test]
    fn un_archivo_de_windows_conserva_sus_saltos_al_editarlo() {
        let d = tempfile::tempdir().unwrap();
        let cwd = d.path().to_string_lossy().into_owned();
        let edita = |crudo: &str, viejo: &str, nuevo: &str| {
            std::fs::write(d.path().join("w.txt"), crudo).unwrap();
            editar_archivo(
                &serde_json::json!({"ruta": "w.txt", "texto_viejo": viejo, "texto_nuevo": nuevo}),
                &cwd,
            )
            .unwrap();
            std::fs::read_to_string(d.path().join("w.txt")).unwrap()
        };
        assert_eq!(
            edita("uno\r\ndos\r\ntres\r\n", "uno\ndos", "UNO\nDOS\nmedio"),
            "UNO\r\nDOS\r\nmedio\r\ntres\r\n"
        );
        assert_eq!(edita("uno\ndos\n", "dos", "DOS"), "uno\nDOS\n");
        // Con saltos mezclados no hay un estilo que conservar: queda todo en \n, como siempre.
        assert_eq!(edita("uno\r\ndos\n", "dos", "DOS"), "uno\nDOS\n");
    }

    #[test]
    fn un_archivo_que_no_es_utf8_se_avisa_y_no_se_toca() {
        let d = tempfile::tempdir().unwrap();
        let cwd = d.path().to_string_lossy().into_owned();
        let latin1 = b"a\xf1o nuevo\n";
        std::fs::write(d.path().join("l.txt"), latin1).unwrap();
        let leido = leer_archivo(&serde_json::json!({"ruta": "l.txt"}), &cwd).unwrap();
        assert!(
            leido.starts_with("     1\ta\u{fffd}o nuevo\n") && leido.contains("no está en UTF-8"),
            "{leido}"
        );
        let e = editar_archivo(
            &serde_json::json!({"ruta": "l.txt", "texto_viejo": "nuevo", "texto_nuevo": "viejo"}),
            &cwd,
        )
        .unwrap_err();
        assert!(format!("{e:?}").contains("encoding='latin-1'"), "{e:?}");
        assert_eq!(std::fs::read(d.path().join("l.txt")).unwrap(), latin1);
    }

    #[test]
    fn leer_rechaza_binarios_imagenes_y_fuera_de_rango() {
        let d = tempfile::tempdir().unwrap();
        let cwd = d.path().to_string_lossy().into_owned();
        std::fs::write(d.path().join("foto.jpg"), b"\xff\xd8\xff\xe0\x00\x10JFIF").unwrap();
        let e_jpg = leer_archivo(&serde_json::json!({"ruta": "foto.jpg"}), &cwd).unwrap_err();
        assert!(format!("{e_jpg:?}").contains("binario/imagen"));

        std::fs::write(d.path().join("datos.raw"), b"abc\x00def").unwrap();
        let e_bin = leer_archivo(&serde_json::json!({"ruta": "datos.raw"}), &cwd).unwrap_err();
        assert!(format!("{e_bin:?}").contains("bytes nulos"));

        std::fs::write(d.path().join("corto.txt"), "linea 1\nlinea 2\n").unwrap();
        let e_eof =
            leer_archivo(&serde_json::json!({"ruta": "corto.txt", "desde": 10}), &cwd).unwrap_err();
        assert!(format!("{e_eof:?}").contains("fuera de rango"));

        std::fs::write(d.path().join("vacio.txt"), "").unwrap();
        assert_eq!(
            leer_archivo(&serde_json::json!({"ruta": "vacio.txt"}), &cwd).unwrap(),
            ""
        );
        assert!(leer_archivo(&serde_json::json!({"ruta": "vacio.txt", "desde": 2}), &cwd).is_err());
    }

    #[test]
    fn editar_fallido_devuelve_coincidencia_cercana() {
        let d = tempfile::tempdir().unwrap();
        let cwd = d.path().to_string_lossy().into_owned();
        std::fs::write(
            d.path().join("mod.py"),
            "def f(x):\n    y = x + 1\n    return y * 2\n",
        )
        .unwrap();
        // Indentación errónea (2 espacios en vez de 4): falla pero muestra las líneas reales.
        let e = editar_archivo(
            &serde_json::json!({
                "ruta": "mod.py",
                "texto_viejo": "  y = x + 1\n  return y * 2",
                "texto_nuevo": "    return x * 3"
            }),
            &cwd,
        )
        .unwrap_err();
        let msg = format!("{e:?}");
        assert!(msg.contains("Coincidencia más cercana"), "{msg}");
        assert!(msg.contains("    y = x + 1"), "{msg}");
        // Texto inexistente: falla sin inventar coincidencias.
        let e2 = editar_archivo(
            &serde_json::json!({
                "ruta": "mod.py",
                "texto_viejo": "zzz_inexistente_totalmente",
                "texto_nuevo": "nada"
            }),
            &cwd,
        )
        .unwrap_err();
        assert!(!format!("{e2:?}").contains("Coincidencia más cercana"));
    }
}
