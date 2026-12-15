//! Pruebas de contrato: antes de aceptar un cierre, el harness corre el programa construido con lo que
//! la especificación dice literalmente (formatos de flags, opciones, valores por omisión, `--bind`,
//! claves del JSON de salida) y le devuelve al modelo lo que no cumple.
//!
//! Motivo (2026-11-29): las pruebas del modelo prueban su propia lectura de la especificación. SocioNet
//! falló `--shock scarcity@8` en 5 de 6 corridas porque el programa esperaba `scarcity:8` (y sus tests
//! también); LedgerPulse ignoraba `--bind` y el servidor ni arrancaba. Ambas cosas se ven corriendo el
//! binario con el texto de la especificación, sin conocer la tarea.
//!
//! Este módulo solo analiza texto y arma el guion de bash; `trabajador` lo ejecuta en el mismo sandbox
//! que las herramientas del modelo y llama a `informe` con la salida.

use crate::tipos::cortar;
use std::path::Path;

/// Un flag que la especificación define, con su plantilla (`<tipo>@<tick>`) y su valor por omisión.
#[derive(Debug, Clone, PartialEq)]
pub struct Flag {
    pub nombre: String,
    pub plantilla: String,
    pub defecto: Option<String>,
    /// La línea de la especificación, para citarla al modelo.
    pub linea: String,
}

/// Lo que se le pide al programa en una prueba.
#[derive(Debug, Clone, PartialEq)]
pub enum Sondeo {
    /// Correr el programa con estos argumentos y esperar salida 0. `json`: comparar las claves de la
    /// salida con el ejemplo de la especificación.
    Cli {
        motivo: String,
        args: Vec<String>,
        json: bool,
    },
    /// Levantar el servidor con estos argumentos (el puerto va como `{PUERTO}`, un directorio temporal
    /// como `{DIR}`) y esperar que escuche en ese puerto.
    Servidor {
        motivo: String,
        args: Vec<String>,
        /// `POST` que la especificación define sin cuerpo (con `contrato_http`): con el servidor arriba se
        /// les manda un POST vacío y no deben responder 400 por JSON (LedgerPulse 2026-12-02: `ack` y
        /// `admin/snapshot` respondían `invalid_json` y fallaron 2 de 12 checks).
        posts_sin_cuerpo: Vec<String>,
        /// `GET` sin parámetros que la especificación responde con 200 (`/healthz`, `/metrics`…), con
        /// `contrato_http` (2026-12-04: Qwen4 dejó LedgerPulse con `/healthz` en 404 y el juez no pudo ni arrancar).
        gets_200: Vec<String>,
        /// `contrato_ejemplos` (2026-12-05): requests de ejemplo de la especificación (`POST /ruta` + `Request:` +
        /// `Éxito: <código>`), en orden, y si la especificación pide un flag de directorio de datos.
        ejemplos: Vec<EjemploHttp>,
        flag_datos: Option<String>,
    },
}

/// Un request de ejemplo de la especificación y el código que promete.
#[derive(Debug, Clone, PartialEq)]
pub struct EjemploHttp {
    pub ruta: String,
    pub cuerpo: String,
    pub codigo: String,
}

const SONDEOS_MAX: usize = 8;
/// Segundos que puede tardar un programa que debe terminar solo. La prueba completa nunca pasó de 6 s en 480 cierres.
const PLAZO_CLI: u32 = 20;
const ENUM_MAX: usize = 4;

/// Flags definidos en la especificación: tramos de código que empiezan con `--`, con lo que sigue en
/// la línea como plantilla y "por defecto `X`" / "default `X`" como valor por omisión.
pub fn flags(spec: &str) -> Vec<Flag> {
    let mut out: Vec<Flag> = Vec::new();
    let mut en_bloque = false;
    for linea in spec.lines() {
        if linea.trim_start().starts_with("```") {
            en_bloque = !en_bloque;
            continue;
        }
        if en_bloque {
            continue;
        }
        let tramos = tramos_codigo(linea);
        for (i, (ini, fin)) in tramos.iter().enumerate() {
            let t = &linea[*ini..*fin];
            // Candidatos `(nombre, plantilla)`: tramos que empiezan con `--` (definición directa) y,
            // cuando el tramo empieza con el nombre del binario (`srv --bind <host:puerto>`), los pares
            // `--<nombre> <plantilla>` cuya plantilla sea un marcador `<...>` (no un ejemplo concreto
            // como `--seed 42`).
            let mut candidatos: Vec<(&str, &str)> = Vec::new();
            if let Some(resto) = t.strip_prefix("--") {
                let (nombre, plantilla) = resto.split_once(' ').unwrap_or((resto, ""));
                candidatos.push((nombre, plantilla));
            } else if t.contains(" --") || t.contains(" [--") {
                let toks: Vec<&str> = t.split_whitespace().collect();
                let primero = toks.first().copied().unwrap_or("");
                if !primero.is_empty() && !primero.contains(['"', '\'']) {
                    for par in toks[1..].windows(2) {
                        // Lo opcional va entre corchetes: `kvlite [--bind <host:puerto>]` (2026-12-13: sin leerlo, un
                        // servidor se probaba como si terminara solo y cada prueba esperaba 90 s).
                        let (flag, pl) = match par[0].strip_prefix('[') {
                            Some(f) => (f, par[1].rsplit_once(']').map_or(par[1], |(v, _)| v)),
                            None => (par[0], par[1]),
                        };
                        if let Some(nombre) = flag.strip_prefix("--")
                            && pl.contains('<')
                            && pl.contains('>')
                        {
                            candidatos.push((nombre, pl));
                        }
                    }
                }
            }
            for (nombre, plantilla) in candidatos {
                if nombre.is_empty()
                    || !nombre
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                {
                    continue;
                }
                // El valor por omisión: el primer tramo de código precedido por "defecto"/"default", antes
                // del próximo flag de la línea (`--grid <usize>` (dimensión `G×G`, default `64`)).
                let mut defecto = None;
                let mut desde = *fin;
                for (sig_ini, sig_fin) in &tramos[i + 1..] {
                    if linea[*sig_ini..*sig_fin].starts_with("--") {
                        break;
                    }
                    let entre = linea[desde..*sig_ini].to_lowercase();
                    if entre.contains("defecto") || entre.contains("default") {
                        defecto = Some(linea[*sig_ini..*sig_fin].to_owned());
                        break;
                    }
                    desde = *sig_fin;
                }
                let f = Flag {
                    nombre: format!("--{nombre}"),
                    plantilla: plantilla.trim().to_owned(),
                    defecto,
                    linea: cortar(linea.trim(), 200).to_owned(),
                };
                match out.iter_mut().find(|x| x.nombre == f.nombre) {
                    // La definición con más datos gana (un título puede nombrar el flag sin su default).
                    Some(x) if x.defecto.is_none() && f.defecto.is_some() => *x = f,
                    Some(x) if x.plantilla.is_empty() && !f.plantilla.is_empty() => *x = f,
                    Some(_) => {}
                    None => out.push(f),
                }
            }
        }
    }
    out
}

/// Posiciones (sin las comillas invertidas) de los tramos de código en línea de una línea.
fn tramos_codigo(linea: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut abierto = None;
    for (i, c) in linea.char_indices() {
        if c == '`' {
            match abierto.take() {
                Some(ini) => out.push((ini, i)),
                None => abierto = Some(i + 1),
            }
        }
    }
    out
}

/// Partes de una plantilla: marcadores (`<tick>`) y separadores literales (`@`).
fn partes(plantilla: &str) -> Vec<(bool, String)> {
    let mut out = Vec::new();
    let mut resto = plantilla;
    while !resto.is_empty() {
        if let Some(r) = resto.strip_prefix('<') {
            let Some((dentro, tras)) = r.split_once('>') else {
                break;
            };
            out.push((true, dentro.to_owned()));
            resto = tras;
        } else {
            let fin = resto.find('<').unwrap_or(resto.len());
            out.push((false, resto[..fin].to_owned()));
            resto = &resto[fin..];
        }
    }
    out
}

/// Una plantilla de varios marcadores unidos por separadores sin espacios (`<tipo>@<tick>`).
fn es_compuesta(plantilla: &str) -> bool {
    let p = partes(plantilla);
    p.iter().filter(|(m, _)| *m).count() >= 2
        && p.iter()
            .all(|(m, s)| *m || (!s.is_empty() && !s.contains(char::is_whitespace)))
}

/// Las opciones de una plantilla `<a|b|c>`.
fn opciones(plantilla: &str) -> Option<Vec<String>> {
    let p = partes(plantilla);
    match p.as_slice() {
        [(true, dentro)] if dentro.contains('|') => Some(
            dentro
                .split('|')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty() && !s.contains(' '))
                .collect(),
        ),
        _ => None,
    }
}

fn es_bind(f: &Flag) -> bool {
    let p = f.plantilla.to_lowercase();
    let ip_puerto = |s: &str| {
        s.rsplit_once(':').is_some_and(|(h, port)| {
            !h.is_empty()
                && h.split('.').count() == 4
                && h.split('.').all(|x| x.parse::<u8>().is_ok())
                && port.parse::<u16>().is_ok()
        })
    };
    (p.contains("host") || p.contains("ip")) && (p.contains("port") || p.contains("puerto"))
        || p.contains("<addr")
        || ip_puerto(&f.plantilla)
        || f.defecto.as_deref().is_some_and(ip_puerto)
}

fn es_ruta(f: &Flag) -> bool {
    let p = f.plantilla.to_lowercase();
    ["ruta", "path", "dir", "file", "archivo", "carpeta"]
        .iter()
        .any(|m| p.contains(m))
        || f.defecto
            .as_deref()
            .is_some_and(|d| d.starts_with("./") || d.starts_with('/') || d.contains(".json"))
}

/// Un ejemplo del formato compuesto en el texto de la especificación (`scarcity@10` para
/// `<tipo>@<tick>`); se prefiere el que tiene una parte numérica.
pub fn ejemplo_compuesto(spec: &str, plantilla: &str) -> Option<String> {
    let seps: Vec<String> = partes(plantilla)
        .into_iter()
        .filter(|(m, _)| !*m)
        .map(|(_, s)| s)
        .collect();
    if seps.is_empty() {
        return None;
    }
    let palabra = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    let es_sep = |c: char| seps.iter().any(|s| s.contains(c));
    let mut candidatos = Vec::new();
    for tok in spec.split(|c: char| !(palabra(c) || es_sep(c))) {
        let mut resto = tok;
        let mut trozos = Vec::new();
        let mut ok = true;
        for s in &seps {
            match resto.split_once(s.as_str()) {
                Some((a, b)) => {
                    trozos.push(a);
                    resto = b;
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        trozos.push(resto);
        if ok
            && trozos
                .iter()
                .all(|t| !t.is_empty() && t.chars().all(palabra))
        {
            candidatos.push(tok.to_owned());
        }
    }
    candidatos
        .iter()
        .find(|c| c.chars().last().is_some_and(|x| x.is_ascii_digit()))
        .or(candidatos.first())
        .cloned()
}

/// El programa sobre el que corre el contrato.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Programa {
    /// `target/release/NOMBRE` de un proyecto Cargo.
    RustBin(String),
    /// Un script Python relativo al proyecto (validado: sin `..`, sin rutas absolutas, solo `[A-Za-z0-9_./-]`).
    PythonScript(String),
    /// Un módulo Python (`python3 -m paquete.mod`).
    PythonModulo(String),
}

impl Programa {
    /// El nombre con que se lo menciona en el aviso al modelo.
    pub fn nombre(&self) -> &str {
        match self {
            Programa::RustBin(b) | Programa::PythonScript(b) | Programa::PythonModulo(b) => b,
        }
    }

    /// Invocación legible que se muestra al modelo para repetir la prueba.
    pub fn comando_legible(&self, args: &[String]) -> String {
        let mut s = match self {
            Programa::RustBin(b) => format!("./target/release/{b}"),
            Programa::PythonScript(f) => format!("python3 {}", comillas(f)),
            Programa::PythonModulo(m) => format!("python3 -m {}", comillas(m)),
        };
        for a in args {
            s.push(' ');
            s.push_str(&comillas(a));
        }
        s
    }
}

fn ruta_segura(r: &str) -> bool {
    let r = r.trim_start_matches("./");
    !r.is_empty()
        && !r.starts_with('/')
        && !r.split('/').any(|p| p == ".." || p.is_empty())
        && r.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '/' | '-'))
}

fn modulo_seguro(m: &str) -> bool {
    !m.is_empty()
        && !m.starts_with('.')
        && !m.ends_with('.')
        && !m.contains("..")
        && m.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.'))
}

fn es_asignacion_env(tok: &str) -> bool {
    tok.split_once('=').is_some_and(|(k, _)| {
        !k.is_empty()
            && !k.contains('/')
            && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    })
}

fn es_duracion_timeout(tok: &str) -> bool {
    let base = tok.strip_suffix(['s', 'm', 'h', 'd']).unwrap_or(tok);
    !base.is_empty() && base.parse::<f64>().is_ok()
}

fn consumir_envoltorios(w: &mut Vec<String>) {
    loop {
        match w.first().map(String::as_str) {
            Some(t) if es_asignacion_env(t) => {
                w.remove(0);
            }
            Some("time" | "env") => {
                w.remove(0);
                while w
                    .first()
                    .is_some_and(|t| t.starts_with('-') || es_asignacion_env(t))
                {
                    w.remove(0);
                }
            }
            Some("timeout") => {
                w.remove(0);
                while let Some(arg) = w.first().cloned() {
                    if matches!(arg.as_str(), "-s" | "-k" | "--signal" | "--kill-after") {
                        w.drain(..2.min(w.len()));
                    } else if arg.starts_with('-') {
                        w.remove(0);
                    } else {
                        break;
                    }
                }
                if w.first().is_some_and(|t| es_duracion_timeout(t)) {
                    w.remove(0);
                } else if !w.is_empty() {
                    w.remove(0);
                }
            }
            Some("nice") => {
                w.remove(0);
                if w.first().is_some_and(|t| t == "-n") {
                    w.drain(..2.min(w.len()));
                } else if w.first().is_some_and(|t| t.starts_with('-')) {
                    w.remove(0);
                }
            }
            _ => break,
        }
    }
}

/// Lo que viene después de `python`/`python3` en un tramo, sin envoltorios (`VAR=x`, `timeout 30s`, `nice`).
fn invocacion_python(tramo: &str) -> Option<Vec<String>> {
    let mut w = palabras(tramo);
    consumir_envoltorios(&mut w);
    let primero = w.first()?.as_str();
    let bin = primero.rsplit('/').next().unwrap_or(primero);
    let es_py = matches!(bin, "python" | "python3") || bin.starts_with("python3.");
    if !es_py {
        return None;
    }
    let mut resto = w[1..].to_vec();
    // M5: saltar flags simples del intérprete (`-u`, `-B`, `-O`, `-s`, `-E`, `-I`) antes de `-m` o script.py.
    while let Some(f) = resto.first().map(String::as_str) {
        if matches!(f, "-u" | "-B" | "-O" | "-OO" | "-s" | "-E" | "-I" | "-S") {
            resto.remove(0);
        } else if f == "-W" || f == "-X" {
            resto.drain(..2.min(resto.len()));
        } else {
            break;
        }
    }
    Some(resto)
}

fn es_archivo_prueba_python(f: &str) -> bool {
    let nombre = Path::new(f)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    nombre.starts_with("test_") || nombre.ends_with("_test.py") || nombre == "conftest.py"
}

/// El programa de un proyecto: Rust si hay Cargo.toml (igual que antes); si no, el script o módulo Python que
/// el modelo ya corrió (o que nombra la SPEC, o el único punto de entrada típico en la raíz).
pub fn detectar_programa(proyecto: &Path, spec: &str, comandos: &[&str]) -> Option<Programa> {
    if let Ok(cargo) = std::fs::read_to_string(proyecto.join("Cargo.toml")) {
        return binario(spec, Some(&cargo)).map(Programa::RustBin);
    }
    let excluidos = [
        "pytest",
        "unittest",
        "py_compile",
        "pip",
        "venv",
        "compileall",
        "http.server",
    ];
    let desde = |w: &[String]| -> Option<Programa> {
        match w.first().map(String::as_str)? {
            "-m" => {
                let m = w.get(1)?;
                (modulo_seguro(m) && !excluidos.contains(&m.as_str()))
                    .then(|| Programa::PythonModulo(m.clone()))
            }
            f if f.ends_with(".py")
                && !es_archivo_prueba_python(f)
                && ruta_segura(f)
                && proyecto.join(f).is_file() =>
            {
                Some(Programa::PythonScript(
                    f.trim_start_matches("./").to_owned(),
                ))
            }
            _ => None,
        }
    };
    for cmd in comandos {
        for tramo in tramos_comando(cmd).iter().rev() {
            if let Some(p) = invocacion_python(tramo).and_then(|w| desde(&w)) {
                return Some(p);
            }
        }
    }
    for (i, _) in spec.match_indices("python3 ") {
        let resto = &spec[i..];
        let fin = resto.find(['`', '\n']).unwrap_or(resto.len());
        if let Some(p) = invocacion_python(&resto[..fin]).and_then(|w| desde(&w)) {
            return Some(p);
        }
    }
    let entradas: Vec<&str> = ["main.py", "cli.py", "app.py", "server.py"]
        .into_iter()
        .filter(|f| proyecto.join(f).is_file())
        .collect();
    (entradas.len() == 1).then(|| Programa::PythonScript(entradas[0].to_owned()))
}

/// Como `invocacion_base`, para cualquier programa: los argumentos de la última corrida con éxito.
pub fn invocacion_base_programa(comandos: &[&str], prog: &Programa) -> Option<Vec<String>> {
    let (a, b) = match prog {
        Programa::RustBin(bin) => return invocacion_base(comandos, bin),
        Programa::PythonScript(f) => (f.as_str(), None),
        Programa::PythonModulo(m) => ("-m", Some(m.as_str())),
    };
    for cmd in comandos {
        for tramo in tramos_comando(cmd).iter().rev() {
            let Some(w) = invocacion_python(tramo) else {
                continue;
            };
            let coincide = match b {
                None => w.first().is_some_and(|x| x.trim_start_matches("./") == a),
                Some(m) => w.first().is_some_and(|x| x == a) && w.get(1).is_some_and(|x| x == m),
            };
            if !coincide {
                continue;
            }
            let desde = if b.is_some() { 2 } else { 1 };
            let mut args = Vec::new();
            let mut saltar = false;
            for tok in &w[desde..] {
                if saltar {
                    saltar = false;
                    continue;
                }
                if matches!(tok.as_str(), ">" | ">>" | "2>" | "2>>" | "<" | "&>" | "1>") {
                    saltar = true;
                    continue;
                }
                if tok == "&"
                    || tok == "|"
                    || tok == "2>&1"
                    || tok.starts_with('>')
                    || tok.starts_with("2>")
                    || tok.starts_with("&>")
                    || tok.starts_with("1>")
                    || tok.starts_with('<')
                {
                    continue;
                }
                args.push(tok.clone());
            }
            if args
                .iter()
                .any(|x| matches!(x.as_str(), "--help" | "-h" | "--version" | "-V"))
            {
                continue;
            }
            return Some(args);
        }
    }
    None
}

/// El binario que pide la especificación (`target/release/NOMBRE`) o el del Cargo.toml.
pub fn binario(spec: &str, cargo_toml: Option<&str>) -> Option<String> {
    for marca in ["target/release/", "target/debug/"] {
        for (i, _) in spec.match_indices(marca) {
            let resto = &spec[i + marca.len()..];
            // M5: saltar placeholders como `target/release/<bin>`.
            if resto.starts_with('<') || resto.starts_with('{') {
                continue;
            }
            let nombre: String = resto
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .collect();
            if !nombre.is_empty() {
                return Some(nombre);
            }
        }
    }
    let toml = cargo_toml?;
    let mut seccion = "";
    let mut paquete = None;
    for l in toml.lines() {
        let l = l.trim();
        if l.starts_with('[') {
            seccion = l.split('#').next().unwrap_or(l).trim();
            continue;
        }
        if let Some(v) = l.strip_prefix("name").map(str::trim_start)
            && let Some(v) = v.strip_prefix('=')
        {
            // M5: quitar comentarios inline `# ...` y comillas simples o dobles.
            let sin_com = v.split('#').next().unwrap_or(v).trim();
            let v = sin_com
                .trim_matches('"')
                .trim_matches('\'')
                .trim()
                .to_owned();
            if v.is_empty()
                || !v
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                continue;
            }
            if seccion == "[[bin]]" {
                return Some(v);
            }
            if seccion == "[package]" {
                paquete = Some(v);
            }
        }
    }
    paquete
}

/// Palabras de un comando de shell, con comillas simples, dobles y `\`.
pub fn palabras(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut hay = false;
    let mut it = s.chars().peekable();
    let mut comilla: Option<char> = None;
    while let Some(c) = it.next() {
        match (comilla, c) {
            (Some(q), c) if c == q => comilla = None,
            (Some('"'), '\\') => {
                if let Some(n) = it.next() {
                    cur.push(n);
                }
            }
            (Some(_), c) => cur.push(c),
            (None, '\'' | '"') => {
                comilla = Some(c);
                hay = true;
            }
            (None, '\\') => {
                if let Some(n) = it.next() {
                    cur.push(n);
                    hay = true;
                }
            }
            (None, c) if c.is_whitespace() => {
                if hay || !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                    hay = false;
                }
            }
            (None, c) => {
                cur.push(c);
                hay = true;
            }
        }
    }
    if hay || !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Tramos de un comando separados por `&&`, `||`, `;`, `|` o saltos de línea, fuera de comillas.
fn tramos_comando(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut comilla: Option<char> = None;
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match (comilla, c) {
            (Some(q), c) if c == q => {
                comilla = None;
                cur.push(c);
            }
            (Some(_), c) => cur.push(c),
            (None, '\'' | '"') => {
                comilla = Some(c);
                cur.push(c);
            }
            (None, ';' | '\n' | '|') | (None, '&') if c != '&' || it.peek() == Some(&'&') => {
                if c == '&' || (c == '|' && it.peek() == Some(&'|')) {
                    it.next();
                }
                out.push(std::mem::take(&mut cur));
            }
            (None, c) => cur.push(c),
        }
    }
    out.push(cur);
    out.into_iter()
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
        .collect()
}

/// Los argumentos de la última vez que el modelo corrió el binario con éxito (`comandos` del más nuevo
/// al más viejo), sin redirecciones ni `&`.
pub fn invocacion_base(comandos: &[&str], bin: &str) -> Option<Vec<String>> {
    for cmd in comandos {
        for tramo in tramos_comando(cmd).iter().rev() {
            let mut w = palabras(tramo);
            // envoltorios: VAR=x (incluyendo rutas `./src`), timeout 30s, timeout -s TERM 30, time, nice -n N, env
            consumir_envoltorios(&mut w);
            let Some(primero) = w.first().cloned() else {
                continue;
            };
            let args: Vec<String> = if [
                format!("./target/release/{bin}"),
                format!("target/release/{bin}"),
                format!("./target/debug/{bin}"),
                format!("target/debug/{bin}"),
            ]
            .contains(&primero)
            {
                w[1..].to_vec()
            } else if primero == "cargo" && w.get(1).is_some_and(|x| x == "run") {
                match w.iter().position(|x| x == "--") {
                    Some(i) => w[i + 1..].to_vec(),
                    None => Vec::new(),
                }
            } else {
                continue;
            };
            let mut limpio = Vec::new();
            let mut saltar = false;
            for a in args {
                if saltar {
                    saltar = false;
                    continue;
                }
                if matches!(a.as_str(), ">" | ">>" | "2>" | "2>>" | "<" | "&>" | "1>") {
                    saltar = true;
                    continue;
                }
                if a == "&"
                    || a.starts_with('>')
                    || a.starts_with("2>")
                    || a.starts_with("&>")
                    || a.starts_with("1>")
                    || a.starts_with('<')
                {
                    continue;
                }
                limpio.push(a);
            }
            if limpio
                .iter()
                .any(|a| matches!(a.as_str(), "--help" | "-h" | "--version" | "-V"))
            {
                continue;
            }
            return Some(limpio);
        }
    }
    None
}

/// `args` sin las apariciones de `flag` (y su valor).
fn sin_flag(args: &[String], flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            i += 2;
            continue;
        }
        if args[i].starts_with(&format!("{flag}=")) {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

fn tiene(args: &[String], flag: &str) -> bool {
    args.iter()
        .any(|a| a == flag || a.starts_with(&format!("{flag}=")))
}

/// Las pruebas que salen de la especificación para este programa. `base`: la última invocación con
/// éxito del modelo (sin ella no hay pruebas de línea de comando, solo la del servidor).
/// Los `POST` de la especificación que no definen cuerpo (ninguna línea `Request`/`Body`/`Cuerpo` en su
/// viñeta), con los parámetros `{x}` reemplazados por `x` y sin query. Máximo 6.
pub fn posts_sin_cuerpo(spec: &str) -> Vec<String> {
    let lineas: Vec<&str> = spec.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut en_bloque_ext = false;
    for (i, l) in lineas.iter().enumerate() {
        let t = l.trim_start();
        if t.starts_with("```") {
            en_bloque_ext = !en_bloque_ext;
            continue;
        }
        if en_bloque_ext {
            continue;
        }
        let sangria = l.len() - t.len();
        let es_tabla = t.starts_with("| `POST /");
        let Some(resto) = t
            .strip_prefix("- `POST /")
            .or_else(|| t.strip_prefix("| `POST /"))
        else {
            continue;
        };
        let lleva = |x: &str| {
            let x = x.to_lowercase();
            if x.contains("sin cuerpo") || x.contains("no body") || x.contains("empty body") {
                return false;
            }
            x.contains("request")
                || x.contains("body")
                || x.contains("cuerpo")
                || x.contains("payload")
                || (es_tabla && x.contains(" con `{"))
        };
        let mut con_cuerpo = lleva(t);
        if !es_tabla {
            let mut en_bloque = false;
            for sig in &lineas[i + 1..] {
                let st = sig.trim_start();
                if st.starts_with("```") {
                    en_bloque = !en_bloque;
                    continue;
                }
                if st.is_empty() {
                    continue;
                }
                // M5: dentro de un bloque cercado (ej. JSON de ejemplo sin sangría), seguir dentro de la viñeta.
                if !en_bloque && sig.len() - st.len() <= sangria {
                    break;
                }
                con_cuerpo |= lleva(st);
            }
        }
        if con_cuerpo {
            continue;
        }
        let ruta = format!("/{}", resto.split(['`', ' ']).next().unwrap_or(""));
        let ruta = ruta
            .split('?')
            .next()
            .unwrap_or("")
            .split('/')
            .map(|s| if s.starts_with('{') { "x" } else { s })
            .collect::<Vec<_>>()
            .join("/");
        if ruta.len() > 1
            && ruta
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "/_-.".contains(c))
            && !out.contains(&ruta)
        {
            out.push(ruta);
        }
        if out.len() >= 6 {
            break;
        }
    }
    out
}

/// `POST /ruta` (sin parámetros) seguidos de `Request: \`{json}\`` y `Éxito: \`<código> …\``, en el orden de la
/// especificación (a lo sumo 4).
pub fn ejemplos_http(spec: &str) -> Vec<EjemploHttp> {
    let lineas: Vec<&str> = spec.lines().collect();
    let mut out = Vec::new();
    for (i, l) in lineas.iter().enumerate() {
        let Some(resto) = l.trim_start().strip_prefix("- `POST /") else {
            continue;
        };
        let ruta = format!("/{}", resto.split(['`', ' ']).next().unwrap_or(""));
        if ruta.len() <= 1
            || ruta.contains('{')
            || ruta.contains('?')
            || !ruta
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "/_-.".contains(c))
        {
            continue;
        }
        let (mut cuerpo, mut codigo) = (None, None);
        for sig in lineas.iter().skip(i + 1).take(6) {
            let t = sig.trim_start();
            if t.starts_with("- `") {
                break;
            }
            let entre = |x: &str| x.split('`').nth(1).map(str::to_owned);
            if cuerpo.is_none() && t.to_lowercase().starts_with("- request:") {
                cuerpo = entre(t);
            }
            if codigo.is_none()
                && (t.starts_with("- Éxito:") || t.to_lowercase().starts_with("- success:"))
            {
                codigo = entre(t).and_then(|c| c.split_whitespace().next().map(str::to_owned));
            }
        }
        if let (Some(cuerpo), Some(codigo)) = (cuerpo, codigo)
            && cuerpo.starts_with('{')
            && codigo.chars().all(|c| c.is_ascii_digit())
        {
            out.push(EjemploHttp {
                ruta,
                cuerpo,
                codigo,
            });
        }
        if out.len() >= 4 {
            break;
        }
    }
    out
}

/// `GET /ruta` sin parámetros ni query cuya línea de la especificación promete `200`.
pub fn gets_200(spec: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut en_bloque = false;
    for l in spec.lines() {
        let t = l.trim_start();
        if t.starts_with("```") {
            en_bloque = !en_bloque;
            continue;
        }
        if en_bloque {
            continue;
        }
        let Some(resto) = t
            .strip_prefix("- `GET /")
            .or_else(|| t.strip_prefix("| `GET /"))
        else {
            continue;
        };
        let ruta = format!("/{}", resto.split(['`', ' ']).next().unwrap_or(""));
        // M5: buscar `200` como código HTTP independiente (después de la ruta, no en `limit=200` ni `2000`).
        let tras_ruta = resto.split_once('`').map(|(_, r)| r).unwrap_or("");
        let promete_200 = tras_ruta
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == "200");
        if ruta.len() > 1
            && promete_200
            && ruta
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "/_-.".contains(c))
            && !out.contains(&ruta)
        {
            out.push(ruta);
        }
        if out.len() >= 4 {
            break;
        }
    }
    out
}

fn es_directorio(f: &Flag) -> bool {
    let p = f.plantilla.to_lowercase();
    let n = f.nombre.to_lowercase();
    let es_archivo_explicito = ["file", "archivo", "log", "config", "cfg", "out"]
        .iter()
        .any(|m| p.contains(m))
        || f.defecto.as_deref().is_some_and(|d| {
            [
                ".json", ".log", ".toml", ".yaml", ".yml", ".txt", ".conf", ".db", ".sqlite",
            ]
            .iter()
            .any(|ext| d.ends_with(ext))
        });
    if es_archivo_explicito {
        return false;
    }
    p.contains("dir")
        || p.contains("carpeta")
        || n.contains("dir")
        || n == "--data"
        || (es_ruta(f) && f.defecto.is_some())
}

pub fn sondeos(spec: &str, fl: &[Flag], base: Option<&[String]>) -> Vec<Sondeo> {
    let mut out = Vec::new();
    if let Some(bind) = fl.iter().find(|f| es_bind(f)) {
        // Un servidor: levantarlo con todos los flags de la especificación y ver si escucha donde se pide.
        let mut args = vec![bind.nombre.clone(), "127.0.0.1:{PUERTO}".to_owned()];
        let mut flag_dir_pasado: Option<String> = None;
        for f in fl.iter().filter(|f| f.nombre != bind.nombre) {
            if es_directorio(f) {
                if flag_dir_pasado.is_none() {
                    flag_dir_pasado = Some(f.nombre.clone());
                }
                args.extend([f.nombre.clone(), "{DIR}".to_owned()]);
            } else if !es_ruta(f)
                && !f.plantilla.is_empty()
                && let Some(d) = &f.defecto
            {
                // M5: no pasar valor posicional a flags booleanos sin plantilla (`--verbose`, default `false`).
                args.extend([f.nombre.clone(), d.clone()]);
            }
        }
        out.push(Sondeo::Servidor {
            motivo: format!(
                "la especificación define `{} {}` y estos flags: {}",
                bind.nombre,
                bind.plantilla,
                fl.iter()
                    .map(|f| f.nombre.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            args,
            posts_sin_cuerpo: if crate::mejoras::activa("contrato_http") {
                posts_sin_cuerpo(spec)
            } else {
                Vec::new()
            },
            gets_200: if crate::mejoras::activa("contrato_get") {
                gets_200(spec)
            } else {
                Vec::new()
            },
            ejemplos: if crate::mejoras::activa("contrato_ejemplos") {
                ejemplos_http(spec)
            } else {
                Vec::new()
            },
            flag_datos: if crate::mejoras::activa("contrato_ejemplos") {
                flag_dir_pasado
            } else {
                None
            },
        });
        return out;
    }
    // Sin invocación del modelo (verificó solo con `cargo test`, como la v5.2 en SocioNet 2026-11-30), el
    // programa con sus valores por omisión: si eso no termina a tiempo, no se atribuye nada.
    let vacia = Vec::new();
    let sin_base = base.is_none();
    let base = base.unwrap_or(&vacia);
    let salida_json = spec.contains("```json");
    out.push(Sondeo::Cli {
        motivo: if sin_base {
            "el programa con sus valores por omisión".into()
        } else {
            "tu última invocación con éxito, para comparar su JSON con el ejemplo de la especificación".into()
        },
        args: base.to_vec(),
        json: salida_json,
    });
    for f in fl {
        if out.len() >= SONDEOS_MAX {
            break;
        }
        if es_compuesta(&f.plantilla) {
            if let Some(ej) = ejemplo_compuesto(spec, &f.plantilla) {
                let mut args = sin_flag(base, &f.nombre);
                args.extend([f.nombre.clone(), ej.clone()]);
                out.push(Sondeo::Cli {
                    motivo: format!(
                        "`{} {}`, con el ejemplo `{ej}` de la especificación",
                        f.nombre, f.plantilla
                    ),
                    args,
                    json: false,
                });
            }
        } else if let Some(ops) = opciones(&f.plantilla)
            && !es_ruta(f)
        {
            for o in ops.iter().take(ENUM_MAX) {
                if out.len() >= SONDEOS_MAX {
                    break;
                }
                let mut args = sin_flag(base, &f.nombre);
                args.extend([f.nombre.clone(), o.clone()]);
                out.push(Sondeo::Cli {
                    motivo: format!("`{} {}`, opción `{o}`", f.nombre, f.plantilla),
                    args,
                    json: false,
                });
            }
        }
    }
    // Los flags con valor por omisión que el modelo nunca pasó: que el programa los acepte.
    let faltan: Vec<&Flag> = fl
        .iter()
        .filter(|f| {
            f.defecto.is_some()
                && !f.plantilla.is_empty()
                && !tiene(base, &f.nombre)
                && !es_ruta(f)
                && !es_compuesta(&f.plantilla)
                && opciones(&f.plantilla).is_none()
        })
        .collect();
    if !faltan.is_empty() && out.len() < SONDEOS_MAX {
        let mut args = base.to_vec();
        for f in &faltan {
            args.extend([f.nombre.clone(), f.defecto.clone().unwrap_or_default()]);
        }
        out.push(Sondeo::Cli {
            motivo: format!(
                "flags de la especificación que no habías probado, con su valor por omisión: {}",
                faltan
                    .iter()
                    .map(|f| f.nombre.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            args,
            json: false,
        });
    }
    out
}

fn comillas(a: &str) -> String {
    if !a.is_empty()
        && a.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./=:@,+".contains(&b))
    {
        a.to_owned()
    } else {
        format!("'{}'", a.replace('\'', r"'\''"))
    }
}

/// El comando que se le muestra al modelo para que lo repita.
pub fn legible(bin: &str, args: &[String]) -> String {
    let mut s = format!("./target/release/{bin}");
    for a in args {
        s.push(' ');
        s.push_str(&comillas(a));
    }
    s
}

/// Guion de bash que compila en release y corre cada sondeo; imprime marcas `@@` que lee `informe`.
/// Sale siempre con 0: el resultado va en las marcas.
pub fn guion(bin: &str, sondeos: &[Sondeo]) -> String {
    guion_programa(&Programa::RustBin(bin.to_owned()), sondeos)
}

/// El guion del contrato para cualquier programa. Python se envuelve en un ejecutable temporal (`$T/prog`), así
/// las pruebas corren igual que con un binario de Rust.
pub fn guion_programa(prog: &Programa, sondeos: &[Sondeo]) -> String {
    let mut s = String::from("set +e\nT=$(mktemp -d)\n");
    match prog {
        Programa::RustBin(bin) => {
            s.push_str(
                "if [ -f Cargo.toml ]; then cargo build --release --quiet >\"$T/build\" 2>&1 || { echo '@@BUILD'; tail -c 1200 \"$T/build\"; exit 0; }; fi\n",
            );
            s.push_str(&format!(
                "B=./target/release/{bin}\n[ -x \"$B\" ] || {{ echo '@@SINBIN'; exit 0; }}\n"
            ));
        }
        Programa::PythonScript(f) => {
            s.push_str(&format!(
                "python3 -m py_compile '{f}' >\"$T/build\" 2>&1 || {{ echo '@@BUILD'; tail -c 1200 \"$T/build\"; exit 0; }}\n\
                 printf '#!/bin/sh\\nexec python3 \"%s\" \"$@\"\\n' \"$PWD/{f}\" >\"$T/prog\"; chmod +x \"$T/prog\"; B=\"$T/prog\"\n"
            ));
        }
        Programa::PythonModulo(m) => {
            let raiz = m.split('.').next().unwrap_or(m);
            s.push_str(&format!(
                "if [ -d src ] && [ ! -e '{raiz}' ] && [ ! -e '{raiz}.py' ]; then export PYTHONPATH=\"$PWD/src:$PWD\"; else export PYTHONPATH=\"$PWD\"; fi\n\
                 python3 -c 'import importlib,sys; importlib.import_module(sys.argv[1])' '{m}' >\"$T/build\" 2>&1 || {{ echo '@@BUILD'; tail -c 1200 \"$T/build\"; exit 0; }}\n\
                 printf '#!/bin/sh\\nexec python3 -m %s \"$@\"\\n' '{m}' >\"$T/prog\"; chmod +x \"$T/prog\"; B=\"$T/prog\"\n"
            ));
        }
    }
    for (i, so) in sondeos.iter().enumerate() {
        s.push_str(&format!("echo '@@INI {i}'\n"));
        match so {
            Sondeo::Cli { args, json, .. } => {
                // --out ARCHIVO: a un temporal, para leer la salida sin tocar los del modelo.
                let mut a = Vec::new();
                let mut out_file = false;
                let mut k = 0;
                while k < args.len() {
                    if args[k] == "--out" && k + 1 < args.len() {
                        a.push("--out".to_owned());
                        a.push(format!("\"$T/out{i}.json\""));
                        out_file = true;
                        k += 2;
                        continue;
                    }
                    if args[k].starts_with("--out=") {
                        a.push(format!("--out=\"$T/out{i}.json\""));
                        out_file = true;
                        k += 1;
                        continue;
                    }
                    a.push(comillas(&args[k]));
                    k += 1;
                }
                s.push_str(&format!(
                    "timeout {PLAZO_CLI} \"$B\" {} >\"$T/o{i}\" 2>\"$T/e{i}\"; rc=$?; echo \"@@RC $rc\"\n",
                    a.join(" ")
                ));
                s.push_str(&format!(
                    "echo '@@ERR'; head -c 400 \"$T/e{i}\"; echo; echo '@@OUT'; head -c 300 \"$T/o{i}\"; echo\n"
                ));
                if *json {
                    let f = if out_file {
                        format!("$T/out{i}.json")
                    } else {
                        format!("$T/o{i}")
                    };
                    s.push_str(&format!(
                        "echo '@@CLAVES'; command -v python3 >/dev/null && python3 -c 'import json,sys\ntry:\n d=json.load(open(sys.argv[1]))\n print(\" \".join(d.keys()) if isinstance(d,dict) else \"\")\nexcept Exception: print(\"\")' \"{f}\"\n"
                    ));
                }
            }
            Sondeo::Servidor {
                args,
                posts_sin_cuerpo,
                gets_200,
                ejemplos,
                flag_datos,
                ..
            } => {
                let mut ej: String = ejemplos
                    .iter()
                    .enumerate()
                    .map(|(j, e)| {
                        format!(
                            "if [ $ok = 1 ] && command -v curl >/dev/null; then c=$(curl -s -m 5 -o \"$T/x{i}_{j}\" -w '%{{http_code}}' -X POST -H 'Content-Type: application/json' --data-binary {} \"http://127.0.0.1:$P{}\"); echo \"@@EJ {j} $c\"; head -c 200 \"$T/x{i}_{j}\" | tr '\\n' ' '; echo; fi\n",
                            comillas(&e.cuerpo),
                            e.ruta
                        )
                    })
                    .collect();
                // Variante con escritura partida (cabeceras, pausa, cuerpo) por `/dev/tcp`: delata
                // servidores que leen la petición con un solo `read()` en vez de esperar el
                // Content-Length. `informe_programa` compara el código con el de `@@EJ {j}`.
                for (j, e) in ejemplos.iter().enumerate() {
                    // El cuerpo y la ruta van citados con `comillas` (como en `@@EJ`): dentro de
                    // `printf '...'` un `%` se interpretaría como formato (`%20` → 20 espacios,
                    // descalzando Content-Length) y una `'` rompería el shell.
                    let cuerpo_sh = comillas(&e.cuerpo);
                    let ruta_sh = comillas(&e.ruta);
                    ej.push_str(&format!(
                        "if [ $ok = 1 ]; then if exec 3<>/dev/tcp/127.0.0.1/$P 2>/dev/null; then \
                         (printf 'POST %s HTTP/1.1\\r\\nHost: 127.0.0.1\\r\\nContent-Type: application/json\\r\\nContent-Length: {len}\\r\\n\\r\\n' {ruta_sh} >&3) 2>/dev/null || true; \
                         sleep 0.2; \
                         (printf '%s' {cuerpo_sh} >&3) 2>/dev/null || true; \
                         pc=$(timeout 5 head -1 <&3 2>/dev/null | tr -d '\\r' | awk '{{print $2}}'); \
                         exec 3<&-; exec 3>&-; \
                         echo \"@@PARTIDO {j} ${{pc:-000}}\"; else echo \"@@PARTIDO {j} 000\"; fi; fi\n",
                        len = e.cuerpo.len(),
                        ruta_sh = ruta_sh,
                        cuerpo_sh = cuerpo_sh,
                        j = j
                    ));
                    // La misma, otra vez en una sola escritura: si crea algo, desde la segunda responde otra cosa («ya existe»).
                    ej.push_str(&format!(
                        "if [ $ok = 1 ] && command -v curl >/dev/null; then echo \"@@DENUEVO {j} $(curl -s -m 5 -o /dev/null -w '%{{http_code}}' -X POST -H 'Content-Type: application/json' --data-binary {cuerpo_sh} \"http://127.0.0.1:$P{}\")\"; fi\n",
                        e.ruta
                    ));
                }
                if flag_datos.is_some() && !ejemplos.is_empty() {
                    ej.push_str(
                        "sleep 0.3; echo \"@@DIR $(find \"$D\" -type f 2>/dev/null | wc -l)\"\n",
                    );
                }
                let gets: String = gets_200
                    .iter()
                    .enumerate()
                    .map(|(j, ruta)| {
                        format!(
                            "if [ $ok = 1 ] && command -v curl >/dev/null; then c=$(curl -s -m 5 -o \"$T/g{i}_{j}\" -w '%{{http_code}}' \"http://127.0.0.1:$P{ruta}\"); echo \"@@GET {j} $c\"; head -c 200 \"$T/g{i}_{j}\" | tr '\\n' ' '; echo; fi\n"
                        )
                    })
                    .collect();
                let http: String = posts_sin_cuerpo
                    .iter()
                    .enumerate()
                    .map(|(j, ruta)| {
                        format!(
                            "if [ $ok = 1 ] && command -v curl >/dev/null; then c=$(curl -s -m 5 -o \"$T/h{i}_{j}\" -w '%{{http_code}}' -X POST \"http://127.0.0.1:$P{ruta}\"); echo \"@@HTTP {j} $c\"; head -c 200 \"$T/h{i}_{j}\" | tr '\\n' ' '; echo; fi\n"
                        )
                    })
                    .collect();
                let a: Vec<String> = args
                    .iter()
                    .map(|x| match x.as_str() {
                        "127.0.0.1:{PUERTO}" => "127.0.0.1:$P".to_owned(),
                        "{DIR}" => "\"$D\"".to_owned(),
                        _ => comillas(x),
                    })
                    .collect();
                let init_srv = if crate::mejoras::determinista() {
                    format!("P={}; D=\"$T/data{i}\"; mkdir -p \"$D\"", 38421 + i)
                } else {
                    format!("P=$(( (RANDOM % 20000) + 30000 )); D=\"$T/data{i}\"; mkdir -p \"$D\"")
                };
                s.push_str(&format!(
                    "{init_srv}\n\
                     \"$B\" {} >\"$T/o{i}\" 2>\"$T/e{i}\" & S=$!\n\
                     ok=0; for k in $(seq 1 40); do if (exec 3<>/dev/tcp/127.0.0.1/$P) 2>/dev/null; then ok=1; break; fi; kill -0 $S 2>/dev/null || break; sleep 0.25; done\n\
                     {http}{gets}{ej}\
                     vivo=0; kill -0 $S 2>/dev/null && vivo=1\n\
                     kill $S 2>/dev/null; sleep 0.3; kill -9 $S 2>/dev/null; wait $S 2>/dev/null; rc=$?\n\
                     echo \"@@SERVIDOR $ok $vivo $rc $P\"\n\
                     echo '@@ERR'; head -c 400 \"$T/e{i}\"; echo; echo '@@OUT'; head -c 300 \"$T/o{i}\"; echo\n",
                    a.join(" ")
                ));
            }
        }
        s.push_str(&format!("echo '@@FIN {i}'\n"));
        if i == 0 && matches!(so, Sondeo::Cli { .. }) {
            // Si la invocación base no funciona, nada de lo que sigue se puede atribuir a la especificación.
            s.push_str("[ $rc = 0 ] || { rm -rf \"$T\"; exit 0; }\n");
        }
    }
    s.push_str("rm -rf \"$T\"\n");
    s
}

/// El guion alcanzó a probar algo: compiló y la invocación base funcionó o el servidor se levantó. Sin esto, «sin fallas»
/// no significa que el programa cumpla.
pub fn concluyente(salida: &str) -> bool {
    salida.contains("@@RC 0\n") || salida.contains("@@SERVIDOR ")
}

/// Claves de nivel superior de cada ejemplo JSON (bloques ```json) de la especificación.
pub fn claves_ejemplos(spec: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    let mut dentro = false;
    let mut bloque = String::new();
    for l in spec.lines() {
        let t = l.trim_start();
        if t.starts_with("```") {
            if dentro {
                out.push(claves_nivel_superior(&bloque));
                bloque.clear();
                dentro = false;
            } else if t
                .trim_start_matches('`')
                .trim()
                .eq_ignore_ascii_case("json")
            {
                dentro = true;
            }
            continue;
        }
        if dentro {
            bloque.push_str(l);
            bloque.push('\n');
        }
    }
    out.into_iter().filter(|k| k.len() >= 3).collect()
}

/// Claves al primer nivel de un objeto JSON, tolerando comentarios o `...` en el ejemplo.
fn claves_nivel_superior(texto: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut nivel = 0i32;
    let mut en_cadena = false;
    let mut escape = false;
    let mut actual = String::new();
    let mut ultima: Option<String> = None;
    for c in texto.chars() {
        if en_cadena {
            if escape {
                escape = false;
                actual.push(c);
            } else if c == '\\' {
                escape = true;
            } else if c == '"' {
                en_cadena = false;
                ultima = Some(std::mem::take(&mut actual));
            } else {
                actual.push(c);
            }
            continue;
        }
        match c {
            '"' => {
                en_cadena = true;
                actual.clear();
            }
            '{' | '[' => {
                nivel += 1;
                ultima = None;
            }
            '}' | ']' => {
                nivel -= 1;
                ultima = None;
            }
            ':' => {
                if nivel == 1
                    && let Some(k) = ultima.take()
                    && !out.contains(&k)
                {
                    out.push(k);
                }
            }
            c if c.is_whitespace() => {}
            _ => ultima = None,
        }
    }
    out
}

/// Lo que no cumplió, leído de la salida del guion. Vacío si todo pasó o si no se pudo probar (no
/// compila, sin binario, la invocación base ya falla): de eso se encargan las otras compuertas.
pub fn informe(salida: &str, bin: &str, sondeos: &[Sondeo], spec: &str) -> Vec<String> {
    informe_programa(salida, &Programa::RustBin(bin.to_owned()), sondeos, spec)
}

/// Como [`informe`], conservando la invocación real para Rust o Python (`python3 app.py` / `python3 -m pkg`).
pub fn informe_programa(
    salida: &str,
    prog: &Programa,
    sondeos: &[Sondeo],
    spec: &str,
) -> Vec<String> {
    if salida.contains("@@BUILD") || salida.contains("@@SINBIN") {
        return Vec::new();
    }
    let ejemplos = claves_ejemplos(spec);
    let mut fallas = Vec::new();
    let mut base_ok = true;
    for (i, so) in sondeos.iter().enumerate() {
        let Some(tramo) = salida
            .split(&format!("@@INI {i}\n"))
            .nth(1)
            .and_then(|r| r.split(&format!("@@FIN {i}")).next())
        else {
            continue;
        };
        let campo = |marca: &str, hasta: &str| -> String {
            tramo
                .split(marca)
                .nth(1)
                .map(|r| r.split(hasta).next().unwrap_or(r))
                .unwrap_or("")
                .trim()
                .to_owned()
        };
        let err = campo("@@ERR\n", "@@OUT");
        let out = campo("@@OUT\n", "@@");
        let mostrar = |s: &str| cortar(s.trim(), 300).replace('\n', " ⏎ ");
        match so {
            Sondeo::Cli { motivo, args, json } => {
                let rc: i32 = campo("@@RC ", "\n").parse().unwrap_or(-1);
                if i == 0 {
                    base_ok = rc == 0;
                    if !base_ok {
                        // La invocación base ya no funciona: no se puede atribuir nada a la especificación.
                        return Vec::new();
                    }
                    if *json {
                        let claves: Vec<String> = campo("@@CLAVES\n", "@@")
                            .split_whitespace()
                            .map(str::to_owned)
                            .collect();
                        if !claves.is_empty()
                            && let Some(ej) = ejemplos
                                .iter()
                                .max_by_key(|ej| ej.iter().filter(|k| claves.contains(k)).count())
                            && ej.iter().filter(|k| claves.contains(k)).count() * 2 >= ej.len()
                        {
                            let faltan: Vec<&String> =
                                ej.iter().filter(|k| !claves.contains(k)).collect();
                            if !faltan.is_empty() {
                                fallas.push(format!(
                                    "- La salida JSON de `{}` no tiene estas claves del ejemplo de la especificación: {}.",
                                    prog.comando_legible(args),
                                    faltan
                                        .iter()
                                        .map(|k| format!("`{k}`"))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ));
                            }
                        }
                    }
                    continue;
                }
                if rc == 124 || !base_ok {
                    continue; // tardó demasiado: no concluyente
                }
                if rc != 0 {
                    fallas.push(format!(
                        "- {motivo}: `{}` salió con código {rc}{}{}",
                        prog.comando_legible(args),
                        if err.is_empty() {
                            String::new()
                        } else {
                            format!("; stderr: {}", mostrar(&err))
                        },
                        if err.is_empty() && !out.is_empty() {
                            format!("; stdout: {}", mostrar(&out))
                        } else {
                            String::new()
                        }
                    ));
                }
            }
            Sondeo::Servidor {
                motivo,
                args,
                posts_sin_cuerpo,
                gets_200,
                ejemplos,
                flag_datos,
            } => {
                let mut algun_ok = false;
                for (j, e) in ejemplos.iter().enumerate() {
                    let Some(r) = tramo.split(&format!("@@EJ {j} ")).nth(1) else {
                        continue;
                    };
                    let mut l = r.lines();
                    let codigo = l.next().unwrap_or("").trim().to_owned();
                    let cuerpo = l.next().unwrap_or("").trim().to_owned();
                    algun_ok |= codigo.starts_with('2');
                    // solo el primer ejemplo no depende de estado previo; en los demás, solo lo grave
                    let grave = codigo == "000" || codigo.is_empty() || codigo.starts_with('5');
                    if (j == 0 && codigo != e.codigo) || grave {
                        // un "ya existe" en el primer ejemplo, con el directorio de datos recién creado y vacío,
                        // delata que el programa lee/escribe en otro lugar (flag con otro nombre o ruta fija)
                        let pista = if j == 0
                            && codigo == "409"
                            && let Some(flag) = flag_datos
                        {
                            format!(
                                " El directorio que le pasé con `{flag}` estaba vacío, así que ese dato viene de otro \
                                 lugar: ¿el programa lee el flag con otro nombre (p. ej. `--data`) o usa una ruta fija?"
                            )
                        } else {
                            String::new()
                        };
                        fallas.push(format!(
                            "- La especificación da este ejemplo: `POST {}` con `{}` → `{}`, pero el servidor {}.{pista}",
                            e.ruta,
                            cortar(&e.cuerpo, 160),
                            e.codigo,
                            if codigo == "000" || codigo.is_empty() {
                                "cortó la conexión o no respondió en 5 s".to_owned()
                            } else {
                                format!("respondió `{codigo} {}`", cortar(&cuerpo, 120))
                            }
                        ));
                    }
                }
                if let Some(flag) = flag_datos
                    && algun_ok
                    && campo("@@DIR ", "\n").trim() == "0"
                {
                    fallas.push(format!(
                        "- Levanté el servidor con `{flag} <dir>` y respondió bien a los ejemplos, pero no escribió \
                         ningún archivo en ese directorio: ¿el programa lee el flag con otro nombre (p. ej. `--data` en \
                         vez de `{flag}`) o escribe en una ruta fija?"
                    ));
                }
                for (j, ruta) in gets_200.iter().enumerate() {
                    let Some(r) = tramo.split(&format!("@@GET {j} ")).nth(1) else {
                        continue;
                    };
                    let mut l = r.lines();
                    let codigo = l.next().unwrap_or("").trim();
                    let cuerpo = l.next().unwrap_or("").trim();
                    if !codigo.starts_with('2') {
                        fallas.push(if codigo == "000" || codigo.is_empty() {
                            format!(
                                "- La especificación define `GET {ruta}` → 200, pero el servidor no respondió en 5 s \
                                 (¿la ruta bloquea o el bucle de conexiones no atiende?)."
                            )
                        } else {
                            format!(
                                "- La especificación define `GET {ruta}` → 200, pero el servidor respondió `{codigo} {}`: \
                                 revisa el enrutador (¿la ruta se compara con la barra inicial?).",
                                cortar(cuerpo, 120)
                            )
                        });
                    }
                }
                // Escritura partida: si el servidor lee la petición con un solo `read()`, responde
                // antes de recibir el cuerpo y el código difiere del de la misma petición en una
                // sola escritura, sea la primera (`@@EJ {j}`) o la repetida después (`@@DENUEVO {j}`).
                // Sin repetirla, un `409` correcto pasaba por esta falla, y el modelo gastó 60 pasos
                // buscando un error que no existía (2026-12-14).
                for (j, e) in ejemplos.iter().enumerate() {
                    let codigo_de = |marca: &str| {
                        let r = tramo.split(&format!("@@{marca} {j} ")).nth(1)?;
                        Some(r.lines().next().unwrap_or("").trim())
                    };
                    let Some(codigo) = codigo_de("PARTIDO") else {
                        continue;
                    };
                    let esperado = codigo_de("EJ").unwrap_or_default();
                    // Solo compara si hubo `@@EJ` con éxito (2xx): sin `@@EJ` o con `@@EJ` no-2xx
                    // (p. ej. `500`/`000`) la comparación daría falso positivo.
                    if !esperado.is_empty()
                        && esperado.starts_with('2')
                        && !codigo.is_empty()
                        && codigo != esperado
                        && codigo_de("DENUEVO") != Some(codigo)
                    {
                        fallas.push(format!(
                            "- El servidor lee la petición con un solo `read()`: cuando mandé las cabeceras y el \
                             cuerpo en dos escrituras separadas (escritura partida), `POST {}` respondió `{}` en \
                             vez de `{}` como con una sola escritura. Debe leer hasta completar el \
                             `Content-Length` antes de responder (los clientes reales dividen la escritura).",
                            e.ruta, codigo, esperado
                        ));
                    }
                }
                for (j, ruta) in posts_sin_cuerpo.iter().enumerate() {
                    let marca = format!("@@HTTP {j} ");
                    let Some(r) = tramo.split(&marca).nth(1) else {
                        continue;
                    };
                    let mut l = r.lines();
                    let codigo = l.next().unwrap_or("").trim();
                    let cuerpo = l.next().unwrap_or("").trim();
                    if codigo == "400" && cuerpo.to_lowercase().contains("json") {
                        fallas.push(format!(
                            "- La especificación define `POST {ruta}` sin cuerpo, pero a un POST vacío el servidor \
                             respondió `400 {}`: no exijas JSON en los endpoints que no llevan cuerpo (acepta el \
                             cuerpo vacío).",
                            cortar(cuerpo, 160)
                        ));
                    }
                }
                let linea_srv = campo("@@SERVIDOR ", "\n");
                let datos: Vec<&str> = linea_srv.split_whitespace().collect();
                let ok = datos.first() == Some(&"1");
                let vivo = datos.get(1) == Some(&"1");
                let puerto = datos.get(3).copied().unwrap_or("PUERTO");
                let rc = datos.get(2).copied().unwrap_or("?");
                if !ok {
                    let cmd = prog
                        .comando_legible(args)
                        .replace("{PUERTO}", puerto)
                        .replace("{DIR}", "/tmp/datos");
                    let que = if vivo {
                        format!("siguió corriendo pero no aceptó conexiones en 127.0.0.1:{puerto}")
                    } else {
                        // Un servidor que anuncia que escucha y sale con 0: `main` termina sin atender
                        // (LedgerPulse 2026-11-30); se dice tal cual para que no lo confunda con el puerto.
                        format!(
                            "el proceso terminó solo (código {rc}) antes de aceptar una conexión en \
                             127.0.0.1:{puerto}: un servidor debe seguir atendiendo hasta recibir SIGINT/SIGTERM"
                        )
                    };
                    fallas.push(format!(
                        "- {motivo}. Levanté `{cmd}` y {que}{}{}",
                        if err.is_empty() {
                            String::new()
                        } else {
                            format!("; stderr: {}", mostrar(&err))
                        },
                        if out.is_empty() {
                            String::new()
                        } else {
                            format!("; stdout: {}", mostrar(&out))
                        }
                    ));
                }
            }
        }
    }
    fallas
}

/// El aviso para el modelo con las fallas de contrato.
pub fn aviso(fallas: &[String]) -> String {
    format!(
        "Probé el programa con lo que la especificación dice literalmente y esto no cumple:\n{}\n\
         Corrige el programa para que acepte exactamente lo que define la especificación (no adaptes \
         la especificación ni tus pruebas a tu programa), agrega una prueba con ese caso, compila y \
         repite esos comandos antes de finalizar.",
        fallas.join("\n")
    )
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Ejemplo con `%` y `'` en el cuerpo JSON: prueba que el fragmento `@@PARTIDO` generado por
    /// `guion_programa` los cita bien (sin `comillas`, `%20` se expandiría a 20 espacios y la `'`
    /// rompería el shell).
    fn ejemplo_escapes() -> EjemploHttp {
        EjemploHttp {
            ruta: "/x".into(),
            cuerpo: "{\"url\":\"https://ej.test/a%20b\",\"n\":\"o'k\"}".into(),
            codigo: "200".into(),
        }
    }

    /// Extrae del guion real la línea `@@PARTIDO` (la variante con escritura partida).
    fn fragmento_partido_real() -> String {
        let s = vec![Sondeo::Servidor {
            motivo: "x".into(),
            args: vec![],
            posts_sin_cuerpo: vec![],
            gets_200: vec![],
            ejemplos: vec![ejemplo_escapes()],
            flag_datos: None,
        }];
        let g = guion_programa(&Programa::RustBin("srv".into()), &s);
        let linea = g
            .lines()
            .find(|l| l.contains("@@PARTIDO"))
            .expect("el guion debe incluir la variante @@PARTIDO");
        linea.to_owned()
    }

    /// Corre el fragmento `@@PARTIDO` real en `bash` contra un servidor ya levantado y devuelve la
    /// salida (`@@PARTIDO <j> <codigo>`).
    fn correr_fragmento_partido(puerto: u16) -> String {
        let frag = fragmento_partido_real();
        let out = std::process::Command::new("bash")
            .arg("-c")
            .arg(format!("ok=1; P={puerto}; {frag}"))
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).to_string()
    }

    /// Levanta un servidor Python de prueba y devuelve `(child, puerto)` (el puerto es la primera
    /// línea que imprime).
    fn servidor_python(dir: &std::path::Path, codigo: &str) -> (std::process::Child, u16) {
        let srv = dir.join("srv.py");
        std::fs::write(&srv, codigo).unwrap();
        let mut proc = std::process::Command::new("python3")
            .arg(&srv)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut puerto = String::new();
        std::io::BufRead::read_line(
            &mut std::io::BufReader::new(proc.stdout.as_mut().unwrap()),
            &mut puerto,
        )
        .unwrap();
        let puerto: u16 = puerto.trim().parse().unwrap();
        (proc, puerto)
    }

    /// End-to-end real: el fragmento `@@PARTIDO` generado por `guion_programa` (con `%20` y `'` en
    /// el cuerpo) contra un servidor que lee con un solo `read()`: responde antes de recibir el
    /// cuerpo, así que `informe_programa` debe marcar la falla de escritura partida.
    #[test]
    fn partido_real_en_bash_falla_servidor_de_un_solo_read() {
        let dir = tempfile::tempdir().unwrap();
        let (mut proc, puerto) = servidor_python(
            dir.path(),
            "import socket\n\
             s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n\
             s.bind(('127.0.0.1', 0)); s.listen(8)\n\
             print(s.getsockname()[1], flush=True)\n\
             def at(c):\n\
             \x20 d = c.recv(65536)\n\
             \x20 c.sendall(b'HTTP/1.1 400 Bad\\r\\nContent-Length: 3\\r\\n\\r\\nbad')\n\
             \x20 c.close()\n\
             while True:\n\
             \x20 c, _ = s.accept(); at(c)\n",
        );
        let out = correr_fragmento_partido(puerto);
        proc.kill().unwrap();
        proc.wait().unwrap();
        assert!(
            out.contains("@@PARTIDO 0 "),
            "el fragmento debe emitir @@PARTIDO: {out:?}"
        );
        // Servidor de un solo read(): responde 200 tras leer solo las cabeceras; el informe debe
        // marcar la falla (código distinto del ejemplo 2xx).
        let spec = "- `--bind <host:port>` (por defecto `127.0.0.1:8080`)\n\
                    - `POST /x`\n  - Request: `{\"url\":\"https://ej.test/a%20b\",\"n\":\"o'k\"}`\n  - Éxito: `200`\n";
        let s = sondeos(spec, &flags(spec), None);
        assert_eq!(s.len(), 1, "la spec debe generar un Sondeo::Servidor");
        let tramo = format!(
            "@@INI 0\n@@SERVIDOR 1 1 0 34567\n@@EJ 0 200\nok\n{out}@@ERR\n\n@@OUT\n\n@@FIN 0\n"
        );
        let r = informe_programa(&tramo, &Programa::RustBin("srv".into()), &s, spec);
        assert!(
            r.iter().any(|f| f.contains("read()")),
            "debe detectar la escritura partida: {r:?}"
        );
    }

    /// End-to-end real: el mismo fragmento contra un servidor que lee hasta `Content-Length` y
    /// verifica que recibe el JSON exacto (con `%20` y `'` intactos): 0 fallas.
    #[test]
    fn partido_real_en_bash_pasa_servidor_que_lee_hasta_content_length() {
        let dir = tempfile::tempdir().unwrap();
        let (mut proc, puerto) = servidor_python(
            dir.path(),
            "import socket\n\
             s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n\
             s.bind(('127.0.0.1', 0)); s.listen(8)\n\
             print(s.getsockname()[1], flush=True)\n\
             esperado = b'{\"url\":\"https://ej.test/a%20b\",\"n\":\"o\\'k\"}'\n\
             def at(c):\n\
             \x20 buf = b''\n\
             \x20 while b'\\r\\n\\r\\n' not in buf:\n\
             \x20 \x20 d = c.recv(65536)\n\
             \x20 \x20 if not d: break\n\
             \x20 \x20 buf += d\n\
             \x20 cab, _, resto = buf.partition(b'\\r\\n\\r\\n')\n\
             \x20 cl = 0\n\
             \x20 for l in cab.split(b'\\r\\n'):\n\
             \x20 \x20 if l.lower().startswith(b'content-length:'): cl = int(l.split(b':')[1])\n\
             \x20 while len(resto) < cl:\n\
             \x20 \x20 d = c.recv(65536)\n\
             \x20 \x20 if not d: break\n\
             \x20 \x20 resto += d\n\
             \x20 if resto != esperado:\n\
             \x20 \x20 c.sendall(b'HTTP/1.1 400 OK\\r\\nContent-Length: 3\\r\\n\\r\\nbad')\n\
             \x20 else:\n\
             \x20 \x20 c.sendall(b'HTTP/1.1 200 OK\\r\\nContent-Length: 2\\r\\n\\r\\nok')\n\
             \x20 c.close()\n\
             while True:\n\
             \x20 c, _ = s.accept(); at(c)\n",
        );
        let out = correr_fragmento_partido(puerto);
        proc.kill().unwrap();
        proc.wait().unwrap();
        assert!(
            out.contains("@@PARTIDO 0 200"),
            "el servidor correcto debe recibir el JSON exacto y responder 200: {out:?}"
        );
        let spec = "- `--bind <host:port>` (por defecto `127.0.0.1:8080`)\n\
                    - `POST /x`\n  - Request: `{\"url\":\"https://ej.test/a%20b\",\"n\":\"o'k\"}`\n  - Éxito: `200`\n";
        let s = sondeos(spec, &flags(spec), None);
        assert_eq!(s.len(), 1, "la spec debe generar un Sondeo::Servidor");
        let tramo = format!(
            "@@INI 0\n@@SERVIDOR 1 1 0 34567\n@@EJ 0 200\nok\n{out}@@ERR\n\n@@OUT\n\n@@FIN 0\n"
        );
        let r = informe_programa(&tramo, &Programa::RustBin("srv".into()), &s, spec);
        assert!(r.is_empty(), "0 fallas esperadas: {r:?}");
    }

    const SPEC_CLI: &str = "## CLI (`target/release/sim`)\n\
- `--agents <usize>` (default `1000`)\n\
- `--seed <u64>` (semilla `s`, por defecto `42`)\n\
- `--event <kind>@<step>` (repetible)\n\
- `--mode <fast|exact>` (default `fast`)\n\
- `--out <ruta.json>` (opcional)\n\
Eventos: `drought@T` desde el paso T.\n\
```json\n{\n  \"agents\": 10,\n  \"hash\": \"ab\",\n  \"events\": [\"drought@12\"],\n  \"final\": {\"x\": 1}\n}\n```\n";

    #[test]
    fn lee_flags_plantillas_y_defaults() {
        let f = flags(SPEC_CLI);
        let n: Vec<&str> = f.iter().map(|x| x.nombre.as_str()).collect();
        assert_eq!(n, ["--agents", "--seed", "--event", "--mode", "--out"]);
        assert_eq!(f[0].defecto.as_deref(), Some("1000"));
        assert_eq!(f[1].defecto.as_deref(), Some("42"));
        assert_eq!(f[2].plantilla, "<kind>@<step>");
        assert!(es_compuesta(&f[2].plantilla));
        assert_eq!(opciones(&f[3].plantilla).unwrap(), ["fast", "exact"]);
        assert!(es_ruta(&f[4]));
    }

    #[test]
    fn ejemplo_compuesto_prefiere_el_numerico() {
        assert_eq!(
            ejemplo_compuesto(SPEC_CLI, "<kind>@<step>").as_deref(),
            Some("drought@12")
        );
    }

    #[test]
    fn invocacion_base_quita_envoltorios_y_redirecciones() {
        let cmds = [
            "cat x.json",
            "cargo build --release && timeout 30 ./target/release/sim --agents 50 --event 'drought:3' > out.txt 2>&1 && echo ok",
        ];
        assert_eq!(
            invocacion_base(&cmds, "sim").unwrap(),
            ["--agents", "50", "--event", "drought:3"]
        );
        assert_eq!(
            invocacion_base(&["cargo run --release -- --agents 5 | head"], "sim").unwrap(),
            ["--agents", "5"]
        );
        assert!(invocacion_base(&["./target/release/sim --help"], "sim").is_none());
    }

    #[test]
    fn sondeos_de_cli() {
        let f = flags(SPEC_CLI);
        let base = vec![
            "--agents".to_owned(),
            "50".into(),
            "--event".into(),
            "drought:3".into(),
        ];
        let s = sondeos(SPEC_CLI, &f, Some(&base));
        let args: Vec<Vec<String>> = s
            .iter()
            .map(|x| match x {
                Sondeo::Cli { args, .. } => args.clone(),
                Sondeo::Servidor { args, .. } => args.clone(),
            })
            .collect();
        assert_eq!(args[0], base);
        assert_eq!(args[1], ["--agents", "50", "--event", "drought@12"]);
        assert_eq!(args[2][4..], ["--mode".to_owned(), "fast".into()]);
        assert_eq!(args[3][4..], ["--mode".to_owned(), "exact".into()]);
        assert_eq!(args[4][4..], ["--seed".to_owned(), "42".into()]);
        assert_eq!(s.len(), 5);
    }

    #[test]
    fn sondeo_de_servidor() {
        let spec = "- `--bind <host:port>` (por defecto `127.0.0.1:8080`)\n\
                    - `--data-dir <ruta>` (por defecto `./data`)\n\
                    - `--workers <usize>` (por defecto `8`)\n\
                    - `--sync <always|none>` (por defecto `always`)\n";
        let s = sondeos(spec, &flags(spec), None);
        assert_eq!(s.len(), 1);
        let Sondeo::Servidor { args, .. } = &s[0] else {
            panic!("esperaba servidor")
        };
        assert_eq!(
            args,
            &[
                "--bind",
                "127.0.0.1:{PUERTO}",
                "--data-dir",
                "{DIR}",
                "--workers",
                "8",
                "--sync",
                "always"
            ]
        );
    }

    #[test]
    fn claves_del_ejemplo() {
        assert_eq!(
            claves_ejemplos(SPEC_CLI),
            vec![vec!["agents", "hash", "events", "final"]]
        );
    }

    #[test]
    fn informe_detecta_formato_y_claves() {
        let f = flags(SPEC_CLI);
        let base = vec!["--agents".to_owned(), "50".into()];
        let s = sondeos(SPEC_CLI, &f, Some(&base));
        let mut salida = String::new();
        for i in 0..s.len() {
            let (rc, err) = if i == 1 {
                (2, "formato esperado kind:step")
            } else {
                (0, "")
            };
            salida.push_str(&format!("@@INI {i}\n@@RC {rc}\n@@ERR\n{err}\n@@OUT\n\n"));
            if i == 0 {
                salida.push_str("@@CLAVES\nagents hash final\n");
            }
            salida.push_str(&format!("@@FIN {i}\n"));
        }
        let r = informe(&salida, "sim", &s, SPEC_CLI);
        assert_eq!(r.len(), 2, "{r:?}");
        assert!(r[0].contains("`events`"), "{}", r[0]);
        assert!(
            r[1].contains("drought@12") && r[1].contains("código 2"),
            "{}",
            r[1]
        );
        // Si la base falla, nada es atribuible a la especificación.
        let rota = salida.replacen("@@RC 0", "@@RC 1", 1);
        assert!(informe(&rota, "sim", &s, SPEC_CLI).is_empty());
        assert!(informe("@@BUILD\nerror", "sim", &s, SPEC_CLI).is_empty());
    }

    #[test]
    fn informe_de_servidor_que_no_escucha() {
        let spec = "- `--bind <host:port>` (por defecto `127.0.0.1:8080`)\n";
        let s = sondeos(spec, &flags(spec), None);
        let salida = "@@INI 0\n@@SERVIDOR 0 0 101 34567\n@@ERR\npanicked: Address already in use\n@@OUT\n\n@@FIN 0\n";
        let r = informe(salida, "srv", &s, spec);
        assert_eq!(r.len(), 1);
        assert!(
            r[0].contains("127.0.0.1:34567") && r[0].contains("Address already in use"),
            "{}",
            r[0]
        );
        let bien = salida.replace("@@SERVIDOR 0 0", "@@SERVIDOR 1 1");
        assert!(informe(&bien, "srv", &s, spec).is_empty());
    }

    /// Salida sintética del guion: un ejemplo POST con escritura partida que responde distinto
    /// (`@@PARTIDO 0 400` vs `@@EJ 0 201`) debe producir una falla; con códigos iguales, ninguna.
    #[test]
    fn informe_detecta_escritura_partida_distinta_del_ejemplo() {
        let spec = "- `--bind <host:port>` (por defecto `127.0.0.1:8080`)\n\
                    - `--data-dir <ruta>` (por defecto `./data`)\n\
                    - `POST /items`\n\
                      - Request: `{\"a\":1}`\n\
                      - Éxito: `201`\n";
        let s = sondeos(spec, &flags(spec), None);
        let tramo = |partido: &str| {
            format!(
                "@@INI 0\n@@SERVIDOR 1 1 0 34567\n@@EJ 0 201\n{{\"ok\":true}}\n{partido}\n@@ERR\n\n@@OUT\n\n@@FIN 0\n"
            )
        };
        let r = informe_programa(
            &tramo("@@PARTIDO 0 400"),
            &Programa::RustBin("srv".into()),
            &s,
            spec,
        );
        assert_eq!(r.len(), 1, "{r:?}");
        assert!(
            r[0].contains("read()") && r[0].contains("Content-Length"),
            "{}",
            r[0]
        );
        // Crear lo mismo por segunda vez da `409` también en una sola escritura: no es una falla. Si repetida da otra cosa, sí.
        let dos_veces = |partido, denuevo| {
            let salida = tramo(&format!("@@PARTIDO 0 {partido}\n@@DENUEVO 0 {denuevo}"));
            informe_programa(&salida, &Programa::RustBin("srv".into()), &s, spec).len()
        };
        assert_eq!(
            (dos_veces(409, 409), dos_veces(400, 409), dos_veces(0, 409)),
            (0, 1, 1)
        );
        // Códigos iguales: sin falla por escritura partida.
        let bien = informe_programa(
            &tramo("@@PARTIDO 0 201"),
            &Programa::RustBin("srv".into()),
            &s,
            spec,
        );
        assert!(bien.is_empty(), "{bien:?}");
        // Sin `@@EJ` (ejemplo no 2xx o ausente): `@@PARTIDO` no debe producir falso positivo.
        let sin_ej = informe_programa(
            "@@INI 0\n@@SERVIDOR 1 1 0 34567\n@@PARTIDO 0 400\n@@ERR\n\n@@OUT\n\n@@FIN 0\n",
            &Programa::RustBin("srv".into()),
            &s,
            spec,
        );
        assert!(
            !sin_ej.iter().any(|f| f.contains("read()")),
            "sin @@EJ no debe haber falla de escritura partida: {sin_ej:?}"
        );
        // `@@EJ` no-2xx (p. ej. 500): tampoco falso positivo aunque `@@PARTIDO` difiera.
        let ej_500 = informe_programa(
            "@@INI 0\n@@SERVIDOR 1 1 0 34567\n@@EJ 0 500\n@@PARTIDO 0 400\n@@ERR\n\n@@OUT\n\n@@FIN 0\n",
            &Programa::RustBin("srv".into()),
            &s,
            spec,
        );
        assert!(
            !ej_500.iter().any(|f| f.contains("read()")),
            "con @@EJ 500 no debe haber falla de escritura partida: {ej_500:?}"
        );
        // El guion generado debe incluir la variante con escritura partida.
        let g = guion_programa(&Programa::RustBin("srv".into()), &s);
        assert!(g.contains("@@PARTIDO"), "{g}");
        assert!(g.contains("/dev/tcp/127.0.0.1/$P"), "{g}");
    }

    #[test]
    fn guion_redirige_out_y_cita_argumentos() {
        let s = vec![Sondeo::Cli {
            motivo: "x".into(),
            args: vec!["--out".into(), "r.json".into(), "--q".into(), "a b".into()],
            json: true,
        }];
        let g = guion("sim", &s);
        assert!(g.contains("--out \"$T/out0.json\" --q 'a b'"), "{g}");
        assert!(g.contains("python3"));
    }
}

#[cfg(test)]
mod pruebas_sin_base {
    use super::*;

    #[test]
    fn sin_invocacion_del_modelo_prueba_con_los_valores_por_omision() {
        let spec = "- `--n <usize>` (default `10`)\n- `--ev <k>@<t>`\nEjemplo `lluvia@4`.\n";
        let s = sondeos(spec, &flags(spec), None);
        let args: Vec<Vec<String>> = s
            .iter()
            .map(|x| match x {
                Sondeo::Cli { args, .. } | Sondeo::Servidor { args, .. } => args.clone(),
            })
            .collect();
        assert_eq!(args[0], Vec::<String>::new());
        assert_eq!(args[1], ["--ev", "lluvia@4"]);
        assert_eq!(args[2], ["--n", "10"]);
    }

    #[test]
    fn detecta_programas_python_y_rechaza_rutas_inseguras() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("app.py"), "print(1)").unwrap();
        std::fs::create_dir(dir.path().join("pkg")).unwrap();
        // El script que el modelo ya corrió, con sus argumentos para el contrato.
        let cmds = ["cd x && timeout 30 python3 app.py --port 8080 --json > out.txt 2>&1"];
        let p = detectar_programa(dir.path(), "", &cmds).unwrap();
        assert_eq!(p, Programa::PythonScript("app.py".into()));
        assert_eq!(
            invocacion_base_programa(&cmds, &p).unwrap(),
            ["--port", "8080", "--json"]
        );
        // Un módulo.
        let cmds = ["python3 -m pkg.cli --n 3"];
        let m = detectar_programa(dir.path(), "", &cmds).unwrap();
        assert_eq!(m, Programa::PythonModulo("pkg.cli".into()));
        assert_eq!(invocacion_base_programa(&cmds, &m).unwrap(), ["--n", "3"]);
        // pytest no es el programa; rutas fuera del proyecto o con caracteres raros, tampoco.
        assert_eq!(
            detectar_programa(
                dir.path(),
                "",
                &["python3 -m pytest -q", "python3 ../evil.py"]
            ),
            Some(Programa::PythonScript("app.py".into())),
            "cae al único punto de entrada de la raíz"
        );
        assert!(!ruta_segura("../evil.py") && !ruta_segura("/etc/x.py") && !ruta_segura("a;rm.py"));
        assert!(!modulo_seguro("..x") && !modulo_seguro("a;b") && modulo_seguro("pkg.cli"));
        // Con Cargo.toml manda Rust, igual que antes.
        std::fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nname = \"demo\"\n",
        )
        .unwrap();
        assert_eq!(
            detectar_programa(dir.path(), "", &[]),
            Some(Programa::RustBin("demo".into()))
        );
    }

    #[test]
    fn el_guion_python_no_usa_cargo_y_envuelve_el_programa() {
        let g = guion_programa(&Programa::PythonScript("app.py".into()), &[]);
        assert!(g.contains("py_compile 'app.py'") && g.contains("$T/prog") && !g.contains("cargo"));
        let m = guion_programa(&Programa::PythonModulo("pkg.cli".into()), &[]);
        assert!(m.contains("import_module") && m.contains("PYTHONPATH") && m.contains("-m %s"));
        assert_eq!(
            guion("demo", &[]),
            guion_programa(&Programa::RustBin("demo".into()), &[])
        );
    }

    #[test]
    fn el_envoltorio_python_corre_de_verdad_en_bash() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("app.py"),
            "import sys, json\nprint(json.dumps({'args': sys.argv[1:]}))\n",
        )
        .unwrap();
        let sondeos = vec![Sondeo::Cli {
            motivo: "prueba python".into(),
            args: vec!["--hola".into(), "dos palabras".into()],
            json: false,
        }];
        let guion = guion_programa(&Programa::PythonScript("app.py".into()), &sondeos);
        let salida = std::process::Command::new("bash")
            .arg("-c")
            .arg(&guion)
            .current_dir(dir.path())
            .output()
            .unwrap();
        let texto = String::from_utf8_lossy(&salida.stdout);
        assert!(
            texto.contains("@@RC 0") && texto.contains(r#"{"args": ["--hola", "dos palabras"]}"#),
            "{texto} {}",
            String::from_utf8_lossy(&salida.stderr)
        );
        // Un script con error de sintaxis se informa como fallo de compilación.
        std::fs::write(dir.path().join("app.py"), "def f(:\n").unwrap();
        let salida = std::process::Command::new("bash")
            .arg("-c")
            .arg(&guion)
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(String::from_utf8_lossy(&salida.stdout).contains("@@BUILD"));
    }

    #[test]
    fn detecta_los_ejemplos_post_de_la_especificacion() {
        let spec = "- `POST /v1/accounts`\n  - Request: `{\"tenant_id\":\"t1\"}` (opcional)\n  - Éxito: `201 {\"balance\":1}`\n\
            - `POST /v1/outbox/{event_id}/ack` → `200`\n\
            - `POST /v1/admin/snapshot`\n  - Éxito: `200 {}`\n";
        assert_eq!(
            ejemplos_http(spec),
            [EjemploHttp {
                ruta: "/v1/accounts".into(),
                cuerpo: "{\"tenant_id\":\"t1\"}".into(),
                codigo: "201".into()
            }]
        );
    }

    #[test]
    fn detecta_los_get_que_prometen_200() {
        let spec = "- `GET /healthz` → `200 {\"status\":\"ok\"}`\n\
            - `GET /v1/accounts/{tenant_id}/{account_id}`\n\
            - `GET /v1/outbox/poll?limit=10` → `200`\n\
            - `GET /metrics` → `200` (texto)\n";
        assert_eq!(gets_200(spec), ["/healthz", "/metrics"]);
    }

    #[test]
    fn detecta_los_post_sin_cuerpo_de_la_especificacion() {
        let spec = "- `GET /healthz` → `200`\n\
            - `POST /v1/accounts`\n  - Request: `{\"tenant_id\":\"t1\"}`\n  - Éxito: `201`\n\
            - `POST /v1/admin/snapshot`\n  - Éxito: `200 {\"snapshot_seq\":1}`\n\
            - `POST /v1/outbox/{event_id}/ack` → `200 {\"acked\":true}` (o `404`)\n\
            - `POST /v1/transfers`\n  - Request: `{\"amount\":250}`\n";
        assert_eq!(
            posts_sin_cuerpo(spec),
            ["/v1/admin/snapshot", "/v1/outbox/x/ack"]
        );
    }

    #[test]
    fn flags_y_sondeos_con_bind_en_espanol_dentro_de_tramo() {
        // Bug 1+2: definiciones en español (`<host:puerto>`) y dentro de un tramo que empieza con el
        // nombre del binario (`srv --bind <host:puerto>`).
        let spec = "Uso: `srv --bind <host:puerto>`\n\
            | Método | Ruta | Código |\n| --- | --- | --- |\n\
            | `GET /items` | `200` |\n\
            | `POST /items/{id}/ping` (sin cuerpo) | `200` |\n";
        let fl = flags(spec);
        let bind = fl
            .iter()
            .find(|f| f.nombre == "--bind")
            .expect("debe detectar --bind dentro del tramo `srv --bind <host:puerto>`");
        assert_eq!(bind.plantilla, "<host:puerto>");
        let s = sondeos(spec, &fl, None);
        assert_eq!(s.len(), 1, "la spec debe generar un Sondeo::Servidor");
        let Sondeo::Servidor {
            gets_200,
            posts_sin_cuerpo,
            ..
        } = &s[0]
        else {
            panic!("esperaba servidor")
        };
        assert_eq!(gets_200, &vec!["/items".to_string()]);
        assert_eq!(posts_sin_cuerpo, &vec!["/items/x/ping".to_string()]);
    }

    #[test]
    fn un_uso_con_corchetes_define_flags_y_prueba_el_servidor() {
        // Sin leer `[--bind <host:port>]`, KvLite se probaba como un programa que termina solo: 90 s de espera por prueba,
        // dos por tarea (61 de 97 corridas, 2026-12-13).
        let spec = "`kv [--bind <host:port>] [--data <carpeta>]`. Por omisión `--bind 127.0.0.1:7878` y `--data ./data`.\n\
                    - `GET /stats`: `200 {\"keys\":<cantidad>}`.\n";
        let fl = flags(spec);
        let plantillas: Vec<_> = fl
            .iter()
            .map(|f| (f.nombre.as_str(), f.plantilla.as_str()))
            .collect();
        assert_eq!(
            plantillas,
            [("--bind", "<host:port>"), ("--data", "<carpeta>")]
        );
        let s = sondeos(spec, &fl, None);
        let [Sondeo::Servidor { args, .. }] = &s[..] else {
            panic!("esperaba solo un servidor: {s:?}")
        };
        assert_eq!(args, &["--bind", "127.0.0.1:{PUERTO}", "--data", "{DIR}"]);
        // Una plantilla compuesta dentro de los corchetes queda entera, y un `--bind` concreto también es un servidor.
        let f = flags(
            "`sim [--shock <tipo>@<tick>]... [--verbose]`\n`srv --x` usa `--bind 127.0.0.1:80`\n",
        );
        assert_eq!(
            (f[0].nombre.as_str(), f[0].plantilla.as_str()),
            ("--shock", "<tipo>@<tick>")
        );
        assert!(f.iter().any(es_bind), "{f:?}");
    }

    #[test]
    fn si_la_invocacion_base_falla_no_se_prueba_el_resto_ni_se_da_por_cumplido() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("target/release/sim");
        std::fs::create_dir_all(bin.parent().unwrap()).unwrap();
        let cli = |args: &[&str]| Sondeo::Cli {
            motivo: "m".into(),
            args: args.iter().map(|a| (*a).to_owned()).collect(),
            json: false,
        };
        let sondeos = [cli(&["a"]), cli(&["b"])];
        for (codigo, probadas) in [(3, 1), (0, 2)] {
            std::fs::write(&bin, format!("#!/bin/sh\nexit {codigo}\n")).unwrap();
            std::fs::set_permissions(&bin, std::os::unix::fs::PermissionsExt::from_mode(0o755))
                .unwrap();
            let o = std::process::Command::new("bash")
                .args(["-c", &guion("sim", &sondeos)])
                .current_dir(dir.path())
                .output()
                .unwrap();
            let salida = String::from_utf8_lossy(&o.stdout);
            assert_eq!(salida.matches("@@INI").count(), probadas, "{salida}");
            assert_eq!(concluyente(&salida), codigo == 0, "{salida}");
            assert!(informe(&salida, "sim", &sondeos, "").is_empty());
        }
    }

    #[test]
    fn flags_ignora_ejemplos_concretos_sin_marcadores() {
        // Bug 2 sin falsos positivos: `cli --seed 42 --mode fast` es un ejemplo concreto, no definición.
        let spec = "Ejemplo: `cli --seed 42 --mode fast`\n";
        let fl = flags(spec);
        assert!(
            fl.iter()
                .all(|f| f.nombre != "--seed" && f.nombre != "--mode"),
            "no debe añadir flags falsos desde un ejemplo concreto: {:?}",
            fl.iter().map(|f| &f.nombre).collect::<Vec<_>>()
        );
    }

    #[test]
    fn s7_ejemplos_http_rechaza_rutas_con_expansion_shell() {
        let spec = "- `POST /v1/x\"$(id)\"`\n  - Request: `{\"a\":1}`\n  - Éxito: `200`\n\
            - `POST /v1/$HOME/pwn`\n  - Request: `{\"a\":1}`\n  - Éxito: `200`\n\
            - `POST /v1/ok_items-1.0`\n  - Request: `{\"a\":1}`\n  - Éxito: `201`\n";
        let ejs = ejemplos_http(spec);
        assert_eq!(ejs.len(), 1, "solo debe aceptar la ruta segura: {ejs:?}");
        assert_eq!(ejs[0].ruta, "/v1/ok_items-1.0");
    }
}
