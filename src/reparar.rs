//! Reparación de llamadas de herramienta (D103): port exacto de `reparar_llamada`, `corregir_nombre` y
//! `_reparar_varios` de consola-local/herramientas.py, con `difflib.SequenceMatcher.ratio` de Python. Corre en cada
//! llamada que hace el modelo: delimitadores del protocolo sobrantes, comillas sin escapar, nombres con erratas.
//! El catálogo (nombre → argumentos con su tipo, en orden) lo manda la consola mientras siga en Python.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::LazyLock;

static FICHA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<\|[^|>]{0,12}\|>").expect("ficha"));
static NOMBRE_VALIDO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z_]{3,40}$").expect("nombre"));

/// Nombres con que otros agentes llaman a las mismas herramientas (Claude Code, Gemini CLI, OpenHands, Cline, Codex,
/// SWE-agent…), ya pasados por `forma_nombre`. Solo se usan si el destino está en el catálogo y el nombre original no.
const ALIAS: &[(&str, &str)] = &[
    ("crear_archivo", "escribir_archivo"),
    ("write", "escribir_archivo"),
    ("write_file", "escribir_archivo"),
    ("write_to_file", "escribir_archivo"),
    ("create_file", "escribir_archivo"),
    ("save_file", "escribir_archivo"),
    ("read", "leer_archivo"),
    ("read_file", "leer_archivo"),
    ("view", "leer_archivo"),
    ("view_file", "leer_archivo"),
    ("open_file", "leer_archivo"),
    ("cat", "leer_archivo"),
    ("edit", "editar_archivo"),
    ("edit_file", "editar_archivo"),
    ("replace", "editar_archivo"),
    ("str_replace", "editar_archivo"),
    ("replace_in_file", "editar_archivo"),
    ("search_replace", "editar_archivo"),
    ("list_files", "listar"),
    ("list_dir", "listar"),
    ("list_directory", "listar"),
    ("ls", "listar"),
    ("shell", "bash"),
    ("terminal", "bash"),
    ("run_command", "bash"),
    ("run_shell_command", "bash"),
    ("run_terminal_cmd", "bash"),
    ("execute_bash", "bash"),
    ("execute_command", "bash"),
    ("exec_command", "bash"),
    ("grep", "buscar"),
    ("search", "buscar"),
    ("search_files", "buscar"),
    ("search_file_content", "buscar"),
    ("grep_search", "buscar"),
    ("finish", "finalizar"),
    ("final_answer", "finalizar"),
    ("attempt_completion", "finalizar"),
    ("submit", "finalizar"),
    ("task_complete", "finalizar"),
];

/// Herramientas de edición «todo en uno» que deciden qué hacer por su argumento `command`.
const EDITORES_MULTIUSO: &[&str] = &[
    "str_replace_editor",
    "str_replace_based_edit_tool",
    "text_editor",
    "file_editor",
];

/// Forma común de un nombre de herramienta: sin prefijo de espacio de nombres (`functions.`, `default_api.`…), en
/// minúsculas y con `_` en vez de mayúsculas internas, guiones, espacios o puntos (`Bash` → `bash`,
/// `ReadFile` → `read_file`, `leer-archivo` → `leer_archivo`).
pub fn forma_nombre(nombre: &str) -> String {
    let mut n = nombre.trim();
    for prefijo in ["functions.", "function.", "tools.", "tool.", "default_api."] {
        if let Some(r) = n.strip_prefix(prefijo) {
            n = r;
        }
    }
    let mut out = String::with_capacity(n.len() + 4);
    let mut previa_minuscula = false;
    for c in n.chars() {
        if c.is_uppercase() {
            if previa_minuscula {
                out.push('_');
            }
            out.extend(c.to_lowercase());
            previa_minuscula = false;
        } else if matches!(c, '-' | ' ' | '.') {
            out.push('_');
            previa_minuscula = false;
        } else {
            out.push(c);
            previa_minuscula = c.is_lowercase() || c.is_ascii_digit();
        }
    }
    out
}

/// Una herramienta del catálogo: nombre y sus argumentos (clave, tipo) en el orden del catálogo.
#[derive(Debug, Clone, Deserialize)]
pub struct Herramienta {
    pub nombre: String,
    #[serde(default)]
    pub props: Vec<(String, Value)>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Reparada {
    pub nombre: String,
    /// None: no hubo arreglo (los argumentos siguen sin ser JSON válido).
    pub args: Option<Value>,
    pub nota: String,
}

// ── difflib.SequenceMatcher(None, a, b).ratio() ────────────────────────────────────────────────────────────────────
fn mas_larga(
    a: &[char],
    b: &[char],
    b2j: &HashMap<char, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let (mut besti, mut bestj, mut best) = (alo, blo, 0usize);
    let mut j2len: HashMap<usize, usize> = HashMap::new();
    for (i, ch) in a.iter().enumerate().take(ahi).skip(alo) {
        let mut nuevo: HashMap<usize, usize> = HashMap::new();
        if let Some(js) = b2j.get(ch) {
            for &j in js {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = j
                    .checked_sub(1)
                    .and_then(|p| j2len.get(&p).copied())
                    .unwrap_or(0)
                    + 1;
                nuevo.insert(j, k);
                if k > best {
                    besti = i + 1 - k;
                    bestj = j + 1 - k;
                    best = k;
                }
            }
        }
        j2len = nuevo;
    }
    // Sin basura ni elementos populares (b corto): las extensiones de CPython no cambian nada, salvo esta.
    while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
        besti -= 1;
        bestj -= 1;
        best += 1;
    }
    while besti + best < ahi && bestj + best < bhi && a[besti + best] == b[bestj + best] {
        best += 1;
    }
    (besti, bestj, best)
}

pub fn ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, c) in b.iter().enumerate() {
        b2j.entry(*c).or_default().push(j);
    }
    if b.len() >= 200 {
        // autojunk de CPython: con b de 200 o más, los elementos que aparecen en más del 1 % + 1 se descartan
        let tope = b.len() / 100 + 1;
        b2j.retain(|_, v| v.len() <= tope);
    }
    let mut cola = vec![(0, a.len(), 0, b.len())];
    let mut total = 0usize;
    while let Some((alo, ahi, blo, bhi)) = cola.pop() {
        let (i, j, k) = mas_larga(&a, &b, &b2j, alo, ahi, blo, bhi);
        if k > 0 {
            total += k;
            if alo < i && blo < j {
                cola.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                cola.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    let n = a.len() + b.len();
    if n == 0 {
        1.0
    } else {
        2.0 * total as f64 / n as f64
    }
}

/// `corregir_nombre`: el nombre del catálogo si hay una sola errata clara; "" si no.
pub fn corregir_nombre(nombre: &str, alias: bool, catalogo: &[Herramienta]) -> String {
    if catalogo.iter().any(|h| h.nombre == nombre) || nombre.starts_with("mcp__") {
        return String::new();
    }
    // `Bash`, `functions.bash` o `leer-archivo`: la misma herramienta escrita de otra forma.
    let forma = forma_nombre(nombre);
    if forma != nombre && catalogo.iter().any(|h| h.nombre == forma) {
        return forma;
    }
    // Revisar alias ANTES de `NOMBRE_VALIDO` (permite `"ls"` de 2 caracteres) y solo devolverlos
    // si la herramienta destino existe efectivamente en `catalogo`.
    if alias
        && let Some((_, r)) = ALIAS.iter().find(|(a, _)| *a == forma)
        && catalogo.iter().any(|h| h.nombre == *r)
    {
        return (*r).to_owned();
    }
    let nombre = forma.as_str();
    if !NOMBRE_VALIDO.is_match(nombre) {
        return String::new();
    }
    let mut puntaje: Vec<(f64, &str)> = catalogo
        .iter()
        .map(|h| (ratio(nombre, &h.nombre), h.nombre.as_str()))
        .collect();
    puntaje.sort_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(y.1.cmp(x.1))
    });
    if let Some(p0) = puntaje.first()
        && p0.0 >= 0.85
        && (puntaje.len() < 2 || puntaje[1].0 < 0.8)
    {
        return p0.1.to_string();
    }
    String::new()
}

fn py_strip_espacios(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// JSON estricto. No acepta `NaN` ni `Infinity`, que `json.loads` de Python sí: ninguna herramienta recibe decimales.
fn json_py(s: &str) -> Option<Value> {
    serde_json::from_str::<Value>(s).ok()
}

/// Escapa las comillas que no vienen ya escapadas (M9: cuenta paridad de `\` consecutivos para `\\"`).
fn escapar_comillas(x: &str) -> String {
    let mut out = String::with_capacity(x.len() + 8);
    let mut barras = 0usize;
    for c in x.chars() {
        if c == '"' && barras % 2 == 0 {
            out.push_str("\\\"");
            barras = 0;
        } else {
            out.push(c);
            if c == '\\' {
                barras += 1;
            } else {
                barras = 0;
            }
        }
    }
    out
}

/// Detecta `", "clave":` tras comilla no escapada (M9: paridad de `\` consecutivos para `\\"`).
fn hay_otra_clave(x: &str) -> bool {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"^"\s*,\s*"\w+"\s*:"#).expect("otra"));
    let mut barras = 0usize;
    for (i, c) in x.char_indices() {
        if c == '"' && barras % 2 == 0 && RE.is_match(&x[i..]) {
            return true;
        }
        if c == '\\' {
            barras += 1;
        } else {
            barras = 0;
        }
    }
    false
}

fn json_dumps_ascii(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `_reparar_varios`: varias claves conocidas con valores de texto que traen comillas sin escapar.
fn reparar_varios(texto: &str, claves: &[String]) -> String {
    let t = py_strip_espacios(texto);
    if !(t.starts_with('{') && t.ends_with('}')) {
        return String::new();
    }
    let mut marcas: Vec<(usize, usize, &str)> = vec![];
    for k in claves {
        let re =
            Regex::new(&format!(r#"(^\{{|,)\s*"{}"\s*:\s*""#, regex::escape(k))).expect("marca");
        for m in re.find_iter(t) {
            marcas.push((m.start(), m.end(), k.as_str()));
        }
    }
    marcas.sort();
    let distintas: std::collections::HashSet<&str> = marcas.iter().map(|(_, _, k)| *k).collect();
    if marcas.is_empty() || marcas[0].0 != 0 || distintas.len() != marcas.len() {
        return String::new();
    }
    static OTRAS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"(^\{|"\s*,)\s*"(\w+)"\s*:\s*""#).expect("otras"));
    if OTRAS
        .captures_iter(t)
        .any(|c| !claves.iter().any(|k| k == &c[2]))
    {
        return String::new();
    }
    let mut partes = vec![];
    for (i, (_, fin, k)) in marcas.iter().enumerate() {
        let corte = if i + 1 < marcas.len() {
            marcas[i + 1].0
        } else {
            t.len() - 1
        };
        if corte < *fin {
            return String::new();
        }
        let valor = t[*fin..corte]
            .trim_end_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c));
        let Some(valor) = valor.strip_suffix('"') else {
            return String::new();
        };
        let valor = escapar_comillas(valor)
            .replace('\n', "\\n")
            .replace('\t', "\\t");
        partes.push(format!("{}: \"{valor}\"", json_dumps_ascii(k)));
    }
    format!("{{{}}}", partes.join(", "))
}

/// `str_replace_editor {command: view|create|str_replace, …}` a la herramienta del catálogo que hace eso, con los
/// argumentos de esa herramienta (`view_range` → `desde`/`lineas`, `file_text` → `contenido`). Los demás nombres en
/// inglés (`path`, `old_str`…) los repara `footguns::reparar_alias` al ejecutar.
fn despachar_editor(
    nombre: &str,
    args: &Value,
    alias: bool,
    catalogo: &[Herramienta],
) -> Option<(String, Value)> {
    if !alias
        || catalogo.iter().any(|h| h.nombre == nombre)
        || !EDITORES_MULTIUSO.contains(&forma_nombre(nombre).as_str())
    {
        return None;
    }
    let mut o = args.as_object()?.clone();
    let comando = o.remove("command")?;
    let destino = match comando.as_str()? {
        "view" | "read" => "leer_archivo",
        "create" | "write" => "escribir_archivo",
        "str_replace" | "replace" => "editar_archivo",
        _ => return None,
    };
    if !catalogo.iter().any(|h| h.nombre == destino) {
        return None;
    }
    if let Some(rango) = o.remove("view_range")
        && let Some([a, b]) = rango.as_array().map(Vec::as_slice)
        && let Some(a) = a.as_i64().filter(|a| *a >= 1)
    {
        // Un rango al revés se ordena; `-1` (hasta el final) deja solo `desde`.
        let b = b.as_i64().filter(|b| *b >= 1);
        let desde = b.map_or(a, |b| a.min(b));
        o.insert("desde".into(), Value::from(desde));
        if let Some(b) = b {
            o.insert("lineas".into(), Value::from(a.max(b) - desde + 1));
        }
    }
    if let Some(texto) = o.remove("file_text") {
        o.entry("contenido").or_insert(texto);
    }
    Some((destino.to_owned(), Value::Object(o)))
}

/// JSON como lo escriben a veces los modelos: coma antes de `}` o `]`, comillas simples, `True`/`False`/`None` de
/// Python o saltos de línea sin escapar dentro de un texto. Solo cambia lo que está fuera de los textos (y escapa los
/// saltos dentro); devuelve el objeto si así queda JSON válido.
fn json_laxo(crudo: &str) -> Option<Value> {
    let t = crudo.trim();
    if !t.starts_with('{') {
        return None;
    }
    let c: Vec<char> = t.chars().collect();
    let mut out = String::with_capacity(t.len() + 8);
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch == '"' || ch == '\'' {
            // Un texto entre comillas: se copia con comillas dobles, escapando lo que haga falta.
            out.push('"');
            i += 1;
            let mut cerrado = false;
            while i < c.len() {
                let x = c[i];
                if x == '\\' && i + 1 < c.len() {
                    if ch == '\'' && c[i + 1] == '\'' {
                        out.push('\'');
                    } else {
                        out.push(x);
                        out.push(c[i + 1]);
                    }
                    i += 2;
                    continue;
                }
                if x == ch {
                    cerrado = true;
                    i += 1;
                    break;
                }
                match x {
                    '"' => out.push_str("\\\""),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    x => out.push(x),
                }
                i += 1;
            }
            if !cerrado {
                return None;
            }
            out.push('"');
            continue;
        }
        if ch == ',' {
            let mut j = i + 1;
            while j < c.len() && c[j].is_whitespace() {
                j += 1;
            }
            if j < c.len() && (c[j] == '}' || c[j] == ']') {
                i += 1;
                continue;
            }
        }
        if ch.is_ascii_alphabetic() && (i == 0 || !c[i - 1].is_ascii_alphanumeric()) {
            let mut j = i;
            while j < c.len() && (c[j].is_ascii_alphanumeric() || c[j] == '_') {
                j += 1;
            }
            let palabra: String = c[i..j].iter().collect();
            out.push_str(match palabra.as_str() {
                "True" => "true",
                "False" => "false",
                "None" => "null",
                otra => otra,
            });
            i = j;
            continue;
        }
        out.push(ch);
        i += 1;
    }
    serde_json::from_str::<Value>(&out)
        .ok()
        .filter(Value::is_object)
}

/// `reparar_llamada(nombre, crudo, varios, alias)`.
pub fn reparar(
    nombre: &str,
    crudo: &str,
    varios: bool,
    alias: bool,
    catalogo: &[Herramienta],
) -> Reparada {
    let mut notas: Vec<String> = vec![];
    let mut nombre = nombre.to_string();
    let limpio = FICHA.replace_all(&nombre, "").into_owned();
    let limpio = py_strip_espacios(&limpio)
        .trim_matches(['{', '}', '"', '\'', '`', ' '])
        .to_string();
    if limpio != nombre && catalogo.iter().any(|h| h.nombre == limpio) {
        nombre = limpio;
        notas.push("nombre con delimitadores sobrantes".into());
    }
    let corregido = corregir_nombre(&nombre, alias, catalogo);
    if !corregido.is_empty() {
        notas.push(format!(
            "herramienta {} no existe; se usó {corregido}",
            nombre.chars().take(60).collect::<String>()
        ));
        nombre = corregido;
    }
    let crudo = if crudo.is_empty() { "{}" } else { crudo };
    let mut args = json_py(crudo);
    if args.is_none()
        && let Some(v) = json_laxo(crudo)
    {
        notas.push("argumentos con JSON mal formado".into());
        args = Some(v);
    }
    if let Some(args) = args {
        let (nombre, args) = match despachar_editor(&nombre, &args, alias, catalogo) {
            Some((destino, nuevos)) => {
                notas.push(format!(
                    "{} {} se hizo con {destino}",
                    nombre.chars().take(60).collect::<String>(),
                    args["command"].as_str().unwrap_or_default()
                ));
                (destino, nuevos)
            }
            None => (nombre, args),
        };
        return Reparada {
            nombre,
            args: Some(args),
            nota: notas.join("; "),
        };
    }
    // M9: intentar primero conservando `<|...|>` literales dentro del contenido (solo reemplazar
    // `<|"|>` y fichas fuera/al final como respaldo), para no mutilar `echo '<|im_end|>'`.
    let base_con_fichas = py_strip_espacios(&crudo.replace("<|\"|>", "\"")).to_string();
    let texto_sin_fichas = py_strip_espacios(&FICHA.replace_all(&base_con_fichas, "")).to_string();
    let mut candidatos: Vec<String> = vec![base_con_fichas.clone()];
    if let Some(i) = base_con_fichas.rfind('}') {
        candidatos.push(base_con_fichas[..=i].to_string());
    }
    if texto_sin_fichas != base_con_fichas {
        candidatos.push(texto_sin_fichas.clone());
        if let Some(i) = texto_sin_fichas.rfind('}') {
            candidatos.push(texto_sin_fichas[..=i].to_string());
        }
    }
    let props: Vec<(String, Value)> = catalogo
        .iter()
        .find(|h| h.nombre == nombre)
        .map(|h| h.props.clone())
        .unwrap_or_default();
    let unica_prop = props.len() == 1;
    for texto_cand in [&base_con_fichas, &texto_sin_fichas] {
        for (clave, tipo) in &props {
            if tipo.as_str() != Some("string") {
                continue;
            }
            let re = Regex::new(&format!(
                r#"(?s)^\s*\{{\s*"{}"\s*:\s*"(.*)"\s*\}}\s*$"#,
                regex::escape(clave)
            ))
            .expect("una");
            if let Some(c) = re.captures(texto_cand) {
                let interior = &c[1];
                // M9: en herramientas de un único parámetro (p. ej. `bash` -> `comando`), JSON interno
                // como `curl -d '{"a":1,"b":2}'` nunca es otra clave del esquema.
                if unica_prop || !hay_otra_clave(interior) {
                    let interior = escapar_comillas(interior)
                        .replace('\n', "\\n")
                        .replace('\t', "\\t");
                    candidatos.push(format!("{{\"{clave}\": \"{interior}\"}}"));
                }
            }
        }
        if varios {
            let claves: Vec<String> = props.iter().map(|(k, _)| k.clone()).collect();
            let r = reparar_varios(texto_cand, &claves);
            if !r.is_empty() {
                candidatos.push(r);
            }
        }
    }
    for c in candidatos {
        if c.is_empty() {
            continue;
        }
        if let Some(v) = json_py(&c)
            && v.is_object()
        {
            notas.push("argumentos con JSON mal formado".into());
            return Reparada {
                nombre,
                args: Some(v),
                nota: notas.join("; "),
            };
        }
    }
    Reparada {
        nombre,
        args: None,
        nota: notas.join("; "),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn ratio_como_difflib() {
        assert!((ratio("leer_archido", "leer_archivo") - 0.9166666666666666).abs() < 1e-12);
        assert!((ratio("abcd", "bcde") - 0.75).abs() < 1e-12);
        assert_eq!(ratio("", ""), 1.0);
    }

    #[test]
    fn repara_comillas_y_nombres() {
        let cat = vec![
            Herramienta {
                nombre: "bash".into(),
                props: vec![("comando".into(), "string".into())],
            },
            Herramienta {
                nombre: "leer_archivo".into(),
                props: vec![("ruta".into(), "string".into())],
            },
        ];
        let r = reparar("bash", r#"{"comando": "echo "hola""}"#, true, true, &cat);
        assert_eq!(r.args.unwrap()["comando"], "echo \"hola\"");
        let r = reparar("leer_archido", r#"{"ruta": "a"}"#, true, true, &cat);
        assert_eq!(r.nombre, "leer_archivo");
        let r = reparar("<|tool|>bash", "{}", true, true, &cat);
        assert_eq!(
            (r.nombre.as_str(), r.nota.as_str()),
            ("bash", "nombre con delimitadores sobrantes")
        );
    }

    #[test]
    fn rango_invertido_del_editor_se_ordena() {
        let cat = vec![Herramienta {
            nombre: "leer_archivo".into(),
            props: vec![("ruta".into(), "string".into())],
        }];
        let rango = |r: Value| {
            let a = serde_json::json!({"command": "view", "path": "a", "view_range": r});
            let (_, o) = despachar_editor("str_replace_editor", &a, true, &cat).unwrap();
            (o["desde"].as_i64(), o["lineas"].as_i64())
        };
        assert_eq!(rango(serde_json::json!([3, 5])), (Some(3), Some(3)));
        assert_eq!(rango(serde_json::json!([5, 3])), (Some(3), Some(3)));
        // `-1` es «hasta el final» en el editor de origen.
        assert_eq!(rango(serde_json::json!([5, -1])), (Some(5), None));
    }

    #[test]
    fn corregir_nombre_resuelve_ls_y_respeta_catalogo() {
        let cat = vec![
            Herramienta {
                nombre: "listar".into(),
                props: vec![],
            },
            Herramienta {
                nombre: "leer_archivo".into(),
                props: vec![],
            },
        ];
        assert_eq!(corregir_nombre("ls", true, &cat), "listar");
        assert_eq!(corregir_nombre("bash", true, &cat), "");
        let sin_listar = vec![Herramienta {
            nombre: "leer_archivo".into(),
            props: vec![],
        }];
        assert_eq!(corregir_nombre("ls", true, &sin_listar), "");
    }
}
