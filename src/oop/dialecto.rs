//! Dialectos de los modelos: cómo escribe cada familia su razonamiento y sus llamadas cuando el servidor no las separa.
//!
//! El resto del harness trabaja con una sola forma de respuesta (la de Chat Completions: razonamiento en
//! `reasoning_content`, llamadas en `tool_calls`). Cada `Dialecto` lleva la respuesta de su familia a esa forma antes de
//! que el motor extraiga la decisión. Sumar un modelo nuevo es sumar su `Familia` a `FAMILIAS` (o un `Dialecto` propio)
//! con sus pruebas; un modelo que ninguna familia reconoce usa el dialecto genérico, que acepta todas las marcas.

use serde_json::{Value, json};

use crate::motor::{HerramientaNativa, nombre_herramienta_nativa, normalizar_nombre_nativo};

/// Cómo escribe una familia de modelos. La normalización por defecto sirve a casi todas: solo cambian las marcas.
pub trait Dialecto: Send + Sync {
    /// Nombre corto de la familia (`qwen`, `llama`…), para diagnóstico.
    fn familia(&self) -> &'static str;

    /// Si el identificador del modelo es de esta familia.
    fn reconoce(&self, modelo: &str) -> bool;

    /// Marcas con que la familia deja llamadas en el texto. Solo estas se aceptan: un Mistral que cita
    /// `<function=…>` en prosa no está llamando nada.
    fn marcas_llamada(&self) -> &[&'static str];

    /// Lleva la respuesta a la forma canónica: razonamiento aparte y, con herramientas nativas, llamadas en
    /// `tool_calls`.
    fn normalizar(&self, v: &mut Value, nativas_activas: bool, herramientas: &[HerramientaNativa]) {
        normalizar_pensamiento(v);
        if !nativas_activas {
            return;
        }
        let Some(m) = v.pointer_mut("/choices/0/message") else {
            return;
        };
        normalizar_harmony(m, herramientas);
        // Un fin de turno pegado al final (`</s>`, `<end_of_turn>`…) no es parte de la respuesta y tapaba la llamada.
        if let Some(contenido) = m["content"].as_str() {
            let limpio = quitar_fines(contenido);
            if limpio.len() != contenido.trim().len() {
                m["content"] = Value::String(limpio.to_owned());
            }
        }
        if m["tool_calls"].as_array().is_some_and(|a| !a.is_empty()) {
            return;
        }
        let Some(contenido) = m["content"].as_str() else {
            return;
        };
        let marcas = self.marcas_llamada();
        let hallado = (!marcas.is_empty())
            .then(|| llamadas_en_texto(contenido, marcas, herramientas))
            .flatten()
            .or_else(|| llamadas_universales(contenido, herramientas));
        if let Some((prosa, llamadas)) = hallado {
            m["content"] = if prosa.is_empty() {
                Value::Null
            } else {
                Value::String(prosa)
            };
            m["tool_calls"] = Value::Array(llamadas);
        }
    }
}

/// Una familia descrita por datos: qué fragmentos del identificador la delatan y qué marcas usa.
pub struct Familia {
    pub nombre: &'static str,
    pub claves: &'static [&'static str],
    pub marcas: &'static [&'static str],
}

impl Dialecto for Familia {
    fn familia(&self) -> &'static str {
        self.nombre
    }

    fn reconoce(&self, modelo: &str) -> bool {
        let m = modelo.to_ascii_lowercase();
        self.claves.iter().any(|c| m.contains(c))
    }

    fn marcas_llamada(&self) -> &[&'static str] {
        self.marcas
    }
}

/// Las familias conocidas, en orden: la primera que reconoce al modelo gana, así que las destilaciones
/// (`deepseek-r1-distill-llama`) van antes que su base.
pub static FAMILIAS: &[Familia] = &[
    // Las destilaciones de DeepSeek heredan la plantilla de su base: se aceptan todas las marcas.
    Familia {
        nombre: "deepseek",
        claves: &["deepseek"],
        marcas: TODAS_LAS_MARCAS,
    },
    // Qwen deja sus llamadas en `<tool_call>`, que el motor ya lee; ninguna otra marca es suya.
    Familia {
        nombre: "qwen",
        claves: &["qwen", "qwq"],
        marcas: &[],
    },
    Familia {
        nombre: "mistral",
        claves: &[
            "mistral",
            "mixtral",
            "devstral",
            "magistral",
            "ministral",
            "codestral",
        ],
        marcas: &["[TOOL_CALLS]"],
    },
    Familia {
        nombre: "llama",
        claves: &["llama"],
        marcas: &["<|python_tag|>", "<function="],
    },
    Familia {
        nombre: "granite",
        claves: &["granite"],
        marcas: &["<|tool_call|>"],
    },
];

/// Para un modelo que ninguna familia reconoce: acepta todas las marcas.
pub static GENERICO: Familia = Familia {
    nombre: "generico",
    claves: &[],
    marcas: TODAS_LAS_MARCAS,
};

/// El dialecto del modelo: el de su familia o el genérico.
pub fn dialecto_para(modelo: &str) -> &'static dyn Dialecto {
    FAMILIAS
        .iter()
        .find(|f| f.reconoce(modelo))
        .map_or(&GENERICO as &dyn Dialecto, |f| f as &dyn Dialecto)
}

/// Modelos sin analizador de razonamiento en el servidor (Qwen3 con plantilla que abre `<think>` en el prompt,
/// DeepSeek-R1, QwQ) dejan el razonamiento dentro de `content`. Se pasa a `reasoning_content` para que no termine como
/// respuesta de `finalizar` ni tape una llamada, y para que JEPA y las conductas lo vean igual que con Qwen4.
pub(crate) fn normalizar_pensamiento(v: &mut Value) {
    let cortada = v
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        == Some("length");
    let Some(m) = v.pointer_mut("/choices/0/message") else {
        return;
    };
    let Some(contenido) = m.get("content").and_then(Value::as_str) else {
        return;
    };
    let t = contenido.trim_start();
    let (pensado, resto) = if let Some(sin) = t.strip_prefix("<think>") {
        match sin.find("</think>") {
            Some(i) => (&sin[..i], &sin[i + "</think>".len()..]),
            // Sin cierre: solo si el tope de salida lo cortó; si no, se deja como vino.
            None if cortada => (sin, ""),
            None => return,
        }
    } else if let Some(i) = t.find("</think>")
        && !t[..i].contains("<think>")
    {
        // La plantilla abrió `<think>` en el prompt: llega solo el cierre.
        (&t[..i], &t[i + "</think>".len()..])
    } else {
        return;
    };
    let (pensado, resto) = (pensado.trim().to_owned(), resto.trim().to_owned());
    let ya_hay = ["reasoning_content", "reasoning"]
        .iter()
        .any(|k| m[*k].as_str().is_some_and(|s| !s.trim().is_empty()));
    if !ya_hay && !pensado.is_empty() {
        m["reasoning_content"] = Value::String(pensado);
    }
    m["content"] = Value::String(resto);
}

/// Marcas especiales con que otros modelos dejan sus llamadas en `content` cuando el servidor no las convierte en
/// `tool_calls`: Mistral (`[TOOL_CALLS]`), Llama 3.x (`<|python_tag|>` y `<function=NOMBRE>{json}</function>`) y
/// Granite (`<|tool_call|>`).
pub const TODAS_LAS_MARCAS: &[&str] = &[
    "[TOOL_CALLS]",
    "<|python_tag|>",
    "<|tool_call|>",
    "<function=",
];

/// Fines de turno que algunos servidores dejan pegados al final de `content`.
const FINES_DE_TURNO: &[&str] = &[
    "<|eom_id|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<end_of_turn>",
    "</s>",
];

/// El texto sin los fines de turno que haya al final.
fn quitar_fines(contenido: &str) -> &str {
    let mut t = contenido.trim();
    while let Some(sin) = FINES_DE_TURNO.iter().find_map(|f| t.strip_suffix(f)) {
        t = sin.trim_end();
    }
    t
}

/// Si el nombre es una herramienta del catálogo, también escrito como la llaman otros agentes (`Bash`, `read_file`,
/// `functions.bash`): el motor lo corrige al interpretar la llamada (`reparar::corregir_nombre`).
fn nombre_conocido(nombre: &str, herramientas: &[HerramientaNativa]) -> bool {
    if matches!(nombre, "finalizar" | "continuar" | "esperar_hijo") || herramientas.is_empty() {
        return !nombre.trim().is_empty();
    }
    let norm = normalizar_nombre_nativo(nombre);
    if herramientas.iter().any(|h| {
        h.nombre == nombre
            || nombre_herramienta_nativa(&h.nombre) == nombre
            || normalizar_nombre_nativo(&h.nombre) == norm
    }) {
        return true;
    }
    let catalogo: Vec<crate::reparar::Herramienta> = herramientas
        .iter()
        .map(|h| crate::reparar::Herramienta {
            nombre: nombre_herramienta_nativa(&h.nombre),
            props: Vec::new(),
        })
        .chain(
            ["finalizar", "continuar", "esperar_hijo"].map(|n| crate::reparar::Herramienta {
                nombre: n.into(),
                props: Vec::new(),
            }),
        )
        .collect();
    !crate::reparar::corregir_nombre(nombre, true, &catalogo).is_empty()
}

/// `{"name", "arguments" | "parameters" | "args"}` (o envuelto en `{"function": {...}}`) a una llamada nativa.
fn objeto_a_llamada(o: &Value, herramientas: &[HerramientaNativa]) -> Option<Value> {
    let o = o.get("function").filter(|f| f.is_object()).unwrap_or(o);
    let nombre = o.get("name").and_then(Value::as_str)?.trim();
    if !nombre_conocido(nombre, herramientas) {
        return None;
    }
    let args = ["arguments", "parameters", "args"]
        .iter()
        .find_map(|k| o.get(*k))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let args = match args {
        Value::String(s) => s,
        Value::Object(_) => args.to_string(),
        Value::Null => "{}".into(),
        _ => return None,
    };
    Some(json!({"type": "function", "function": {"name": nombre, "arguments": args}}))
}

/// Uno o varios JSON seguidos (separados por espacios, `,` o `;`) que ocupan todo el texto.
fn jsons_seguidos(texto: &str) -> Option<Vec<Value>> {
    let mut valores = Vec::new();
    let mut resto = texto.trim();
    while !resto.is_empty() {
        let mut flujo = serde_json::Deserializer::from_str(resto).into_iter::<Value>();
        let v = flujo.next()?.ok()?;
        resto = resto[flujo.byte_offset()..]
            .trim_start_matches(|c: char| c.is_whitespace() || c == ',' || c == ';');
        match v {
            Value::Array(a) => valores.extend(a),
            otro => valores.push(otro),
        }
    }
    (!valores.is_empty()).then_some(valores)
}

/// Las llamadas que un modelo dejó en `content` con alguna de `MARCAS_LLAMADA`, y la prosa que las precede. Solo si la
/// marca abre el resto del mensaje hasta el final y cada llamada es a una herramienta del catálogo: nunca secuestra
/// prosa que solo menciona el formato.
fn llamadas_en_texto(
    contenido: &str,
    marcas: &[&str],
    herramientas: &[HerramientaNativa],
) -> Option<(String, Vec<Value>)> {
    let t = quitar_fines(contenido);
    let (i, marca) = marcas
        .iter()
        .filter_map(|m| t.find(m).map(|i| (i, *m)))
        .min()?;
    let prosa = t[..i].trim().to_owned();
    let cuerpo = &t[i..];
    let mut llamadas = Vec::new();
    if marca == "<function=" {
        // Llama 3.1: `<function=NOMBRE>{json}</function>`, una o varias seguidas.
        let mut resto = cuerpo;
        while !resto.is_empty() {
            let r = resto.strip_prefix("<function=")?;
            let (nombre, r) = r.split_once('>')?;
            let (args, r) = r.split_once("</function>")?;
            let args: Value = serde_json::from_str(args.trim())
                .ok()
                .filter(Value::is_object)?;
            llamadas.push(objeto_a_llamada(
                &json!({"name": nombre, "arguments": args}),
                herramientas,
            )?);
            resto = r.trim_start();
        }
    } else {
        for parte in cuerpo.split(marca).map(str::trim).filter(|p| !p.is_empty()) {
            if parte.starts_with('{') || parte.starts_with('[') {
                for o in jsons_seguidos(parte)? {
                    llamadas.push(objeto_a_llamada(&o, herramientas)?);
                }
            } else if marca == "[TOOL_CALLS]" {
                // Mistral reciente: `[TOOL_CALLS]nombre[ARGS]{json}`.
                let (nombre, args) = parte.split_once("[ARGS]")?;
                let args: Value = serde_json::from_str(args.trim())
                    .ok()
                    .filter(Value::is_object)?;
                llamadas.push(objeto_a_llamada(
                    &json!({"name": nombre, "arguments": args}),
                    herramientas,
                )?);
            } else {
                return None;
            }
        }
    }
    (!llamadas.is_empty()).then_some((prosa, llamadas))
}

/// Formas de llamar que no dependen de la familia, cuando ocupan el final del mensaje y cada llamada es a una
/// herramienta del catálogo:
/// - dos o más bloques `<tool_call>…</tool_call>` seguidos (con uno solo ya lo lee el motor, que antes con varios
///   ejecutaba solo el último y perdía los demás);
/// - un bloque ```` ```json ```` (o sin lenguaje) con `{"name", "arguments"}`, como los escriben Gemma, Phi o un
///   modelo sin plantilla de herramientas, que antes cerraba la tarea con la llamada como respuesta;
/// - un bloque ```` ```tool_code ```` con `nombre(clave="valor")`, el formato de Gemma.
fn llamadas_universales(
    contenido: &str,
    herramientas: &[HerramientaNativa],
) -> Option<(String, Vec<Value>)> {
    let t = quitar_fines(contenido);
    if let Some(r) = bloques_tool_call(t, herramientas) {
        return Some(r);
    }
    // El mensaje entero es una o varias llamadas en JSON, sin marca.
    if t.starts_with(['{', '['])
        && let Some(objetos) = jsons_seguidos(t)
        && objetos
            .iter()
            .all(|o| o.get("name").is_some() || o.get("function").is_some())
    {
        let llamadas = objetos
            .iter()
            .map(|o| objeto_a_llamada(o, herramientas))
            .collect::<Option<Vec<_>>>()?;
        return Some((String::new(), llamadas));
    }
    let sin_cierre = t.strip_suffix("```")?;
    // Desde la primera cerca que deje todo el resto como llamadas: con la última se perdía la llamada cuyo texto trae
    // cercas adentro (escribir un README), y con la primera a secas, la que viene después de un ejemplo en la prosa.
    sin_cierre.match_indices("```").find_map(|(apertura, _)| {
        let llamadas = llamadas_en_bloque(&sin_cierre[apertura + 3..], herramientas)?;
        Some((t[..apertura].trim().to_owned(), llamadas))
    })
}

/// Las llamadas de un bloque cercado (`lengua\ncuerpo`), solo si todo el cuerpo son llamadas legibles.
fn llamadas_en_bloque(bloque: &str, herramientas: &[HerramientaNativa]) -> Option<Vec<Value>> {
    let (lengua, cuerpo) = bloque.split_once('\n').unwrap_or(("", bloque));
    let lengua = lengua.trim().to_ascii_lowercase();
    let cuerpo = cuerpo.trim();
    let mut llamadas = Vec::new();
    match lengua.as_str() {
        "" | "json" | "tool_call" | "tool_calls" if cuerpo.starts_with(['{', '[']) => {
            for o in jsons_seguidos(cuerpo)? {
                llamadas.push(objeto_a_llamada(&o, herramientas)?);
            }
        }
        "tool_code" | "tool_call_python" => {
            for linea in cuerpo.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let (nombre, args) = llamada_python(linea)?;
                llamadas.push(objeto_a_llamada(
                    &json!({"name": nombre, "arguments": args}),
                    herramientas,
                )?);
            }
        }
        _ => return None,
    }
    (!llamadas.is_empty()).then_some(llamadas)
}

/// Dos o más bloques `<tool_call>…</tool_call>` que llegan hasta el final del texto, todos legibles.
fn bloques_tool_call(t: &str, herramientas: &[HerramientaNativa]) -> Option<(String, Vec<Value>)> {
    const ABRE: &str = "<tool_call>";
    const CIERRA: &str = "</tool_call>";
    if !t.ends_with(CIERRA) {
        return None;
    }
    // Desde la primera apertura que deje todo el resto como bloques seguidos.
    'inicio: for (ini, _) in t.match_indices(ABRE) {
        let mut resto = &t[ini..];
        let mut llamadas = Vec::new();
        while !resto.is_empty() {
            let Some(r) = resto.strip_prefix(ABRE) else {
                continue 'inicio;
            };
            // El cierre que va seguido de otro bloque o del final (un `</tool_call>` citado dentro de un argumento
            // no cuenta).
            let mut desde = 0;
            let fin = loop {
                let Some(rel) = r[desde..].find(CIERRA) else {
                    continue 'inicio;
                };
                let idx = desde + rel;
                let tras = r[idx + CIERRA.len()..].trim_start();
                if tras.is_empty() || tras.starts_with(ABRE) {
                    break idx;
                }
                desde = idx + CIERRA.len();
            };
            let Some((nombre, args)) =
                crate::motor::llamada_de_bloque(r[..fin].trim(), herramientas)
            else {
                continue 'inicio;
            };
            llamadas.push(json!({"type": "function", "function": {
                "name": nombre_herramienta_nativa(&nombre), "arguments": args.to_string()}}));
            resto = r[fin + CIERRA.len()..].trim_start();
        }
        if llamadas.len() >= 2 {
            return Some((t[..ini].trim().to_owned(), llamadas));
        }
        return None;
    }
    None
}

/// `nombre(clave="valor", n=3, b=True)`, también dentro de `print(…)` y con prefijo `default_api.`: el nombre y los
/// argumentos como objeto. Solo valores simples (textos, números, `True`/`False`/`None`) y argumentos con nombre.
fn llamada_python(linea: &str) -> Option<(String, Value)> {
    let mut t = linea.trim();
    if let Some(r) = t.strip_prefix("print(").and_then(|r| r.strip_suffix(')')) {
        t = r.trim();
    }
    let abre = t.find('(')?;
    let nombre = t[..abre].trim();
    let nombre = nombre.strip_prefix("default_api.").unwrap_or(nombre);
    if nombre.is_empty()
        || !nombre
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        return None;
    }
    let c: Vec<char> = t[abre + 1..].strip_suffix(')')?.chars().collect();
    let mut args = serde_json::Map::new();
    let mut i = 0;
    let saltar = |i: &mut usize| {
        while *i < c.len() && c[*i].is_whitespace() {
            *i += 1;
        }
    };
    loop {
        saltar(&mut i);
        if i >= c.len() {
            break;
        }
        let ini = i;
        while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '_') {
            i += 1;
        }
        let clave: String = c[ini..i].iter().collect();
        saltar(&mut i);
        if clave.is_empty() || c.get(i) != Some(&'=') {
            return None;
        }
        i += 1;
        saltar(&mut i);
        let valor = match *c.get(i)? {
            q @ ('"' | '\'') => {
                let triple = c.get(i + 1) == Some(&q) && c.get(i + 2) == Some(&q);
                i += if triple { 3 } else { 1 };
                let mut texto = String::new();
                loop {
                    let x = *c.get(i)?;
                    if x == '\\' {
                        i += escape_python(&c[i + 1..], &mut texto)? + 1;
                        continue;
                    }
                    if x == q && (!triple || (c.get(i + 1) == Some(&q) && c.get(i + 2) == Some(&q)))
                    {
                        i += if triple { 3 } else { 1 };
                        break;
                    }
                    texto.push(x);
                    i += 1;
                }
                Value::String(texto)
            }
            _ => {
                let ini = i;
                while i < c.len() && c[i] != ',' {
                    i += 1;
                }
                let crudo: String = c[ini..i].iter().collect();
                match crudo.trim() {
                    "True" | "true" => Value::Bool(true),
                    "False" | "false" => Value::Bool(false),
                    "None" | "null" => Value::Null,
                    n => serde_json::from_str::<serde_json::Number>(n)
                        .ok()
                        .map(Value::Number)?,
                }
            }
        };
        args.insert(clave, valor);
        saltar(&mut i);
        match c.get(i) {
            Some(',') => i += 1,
            None => break,
            _ => return None,
        }
    }
    Some((nombre.to_owned(), Value::Object(args)))
}

/// Un escape de texto de Python (`resto` empieza después de la barra): lo agrega a `texto` y devuelve cuántos caracteres
/// ocupa. Uno que Python no conoce queda tal cual, con su barra (`\\d+` en un patrón); `None` si el texto se acaba ahí.
fn escape_python(resto: &[char], texto: &mut String) -> Option<usize> {
    let hex = |desde: usize, n: usize| -> Option<u32> {
        let s: String = resto.get(desde..desde + n)?.iter().collect();
        s.chars()
            .all(|x| x.is_ascii_hexdigit())
            .then(|| u32::from_str_radix(&s, 16).ok())?
    };
    let e = *resto.first()?;
    let simple = match e {
        'n' => Some('\n'),
        't' => Some('\t'),
        'r' => Some('\r'),
        '\\' | '\'' | '"' => Some(e),
        _ => None,
    };
    if let Some(x) = simple {
        texto.push(x);
        return Some(1);
    }
    let digitos = match e {
        'x' => 2,
        'u' => 4,
        'U' => 8,
        _ => 0,
    };
    if digitos > 0
        && let Some(n) = hex(1, digitos)
    {
        if let Some(x) = char::from_u32(n) {
            texto.push(x);
            return Some(1 + digitos);
        }
        // Par sustituto, como lo escribe JSON: `\\ud83d\\ude00`.
        if (0xd800..0xdc00).contains(&n)
            && resto.get(5) == Some(&'\\')
            && resto.get(6) == Some(&'u')
            && let Some(b) = hex(7, 4).filter(|b| (0xdc00..0xe000).contains(b))
            && let Some(x) = char::from_u32(0x10000 + ((n - 0xd800) << 10) + (b - 0xdc00))
        {
            texto.push(x);
            return Some(11);
        }
    }
    texto.push('\\');
    texto.push(e);
    Some(1)
}

/// Formato harmony de gpt-oss cuando el servidor no lo separa: `<|channel|>analysis<|message|>…` es razonamiento,
/// `<|channel|>final<|message|>…` la respuesta y `<|channel|>commentary to=functions.NOMBRE …<|message|>{json}<|call|>`
/// una llamada.
fn normalizar_harmony(m: &mut Value, herramientas: &[HerramientaNativa]) {
    let Some(contenido) = m["content"].as_str() else {
        return;
    };
    if !contenido.contains("<|channel|>") || !contenido.contains("<|message|>") {
        return;
    }
    let (mut analisis, mut finales, mut llamadas) = (Vec::new(), Vec::new(), Vec::new());
    for tramo in contenido.split("<|channel|>").skip(1) {
        let Some((cabecera, cuerpo)) = tramo.split_once("<|message|>") else {
            return;
        };
        let mut cuerpo = cuerpo;
        for fin in ["<|end|>", "<|call|>", "<|return|>", "<|start|>"] {
            if let Some(i) = cuerpo.find(fin) {
                cuerpo = &cuerpo[..i];
            }
        }
        let cuerpo = cuerpo.trim();
        let canal = cabecera.split_whitespace().next().unwrap_or("");
        if let Some(destino) = cabecera
            .split_whitespace()
            .find_map(|p| p.strip_prefix("to="))
        {
            let nombre = destino.strip_prefix("functions.").unwrap_or(destino);
            let args: Value = match serde_json::from_str(cuerpo) {
                Ok(v @ Value::Object(_)) => v,
                _ => return,
            };
            let Some(l) =
                objeto_a_llamada(&json!({"name": nombre, "arguments": args}), herramientas)
            else {
                return;
            };
            llamadas.push(l);
        } else if canal == "analysis" {
            analisis.push(cuerpo.to_owned());
        } else if canal == "final" {
            finales.push(cuerpo.to_owned());
        } else {
            return;
        }
    }
    let ya_hay = ["reasoning_content", "reasoning"]
        .iter()
        .any(|k| m[*k].as_str().is_some_and(|s| !s.trim().is_empty()));
    if !ya_hay && !analisis.is_empty() {
        m["reasoning_content"] = Value::String(analisis.join("\n"));
    }
    m["content"] = if finales.is_empty() {
        Value::Null
    } else {
        Value::String(finales.join("\n"))
    };
    if !llamadas.is_empty() && !m["tool_calls"].as_array().is_some_and(|a| !a.is_empty()) {
        m["tool_calls"] = Value::Array(llamadas);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn catalogo() -> Vec<HerramientaNativa> {
        ["leer_archivo", "bash"]
            .iter()
            .map(|n| HerramientaNativa {
                nombre: (*n).into(),
                descripcion: String::new(),
                parametros: json!({"type": "object"}),
            })
            .collect()
    }

    fn con(contenido: &str) -> Value {
        json!({"choices": [{"finish_reason": "stop", "message": {"content": contenido}}]})
    }

    fn llama(contenido: &str, modelo: &str) -> bool {
        let mut v = con(contenido);
        dialecto_para(modelo).normalizar(&mut v, true, &catalogo());
        v["choices"][0]["message"]["tool_calls"].is_array()
    }

    #[test]
    fn cada_modelo_cae_en_su_familia() {
        for (modelo, familia) in [
            ("qwen4-35b-a3b-gsq-iq3xxs-abl-hpd8-auto", "qwen"),
            ("QwQ-32B", "qwen"),
            ("Meta-Llama-3.1-8B-Instruct-Q4_K_M", "llama"),
            ("deepseek-r1-distill-llama-8b", "deepseek"),
            ("Devstral-Small-2507", "mistral"),
            ("granite-3.3-8b-instruct", "granite"),
            ("phi-4", "generico"),
            ("", "generico"),
        ] {
            assert_eq!(dialecto_para(modelo).familia(), familia, "{modelo}");
        }
    }

    #[test]
    fn cada_familia_acepta_solo_sus_marcas() {
        let mistral = r#"[TOOL_CALLS][{"name": "leer_archivo", "arguments": {"ruta": "a"}}]"#;
        let llama31 = r#"<function=leer_archivo>{"ruta": "a"}</function>"#;
        assert!(llama(mistral, "devstral-small"));
        assert!(!llama(llama31, "devstral-small"));
        assert!(llama(llama31, "llama-3.1-8b"));
        assert!(!llama(mistral, "llama-3.1-8b"));
        // Qwen no usa ninguna de estas: su `<tool_call>` lo lee el motor.
        assert!(!llama(mistral, "qwen4-hpd8"));
        // Un modelo desconocido acepta todas.
        assert!(llama(mistral, "phi-4") && llama(llama31, "phi-4"));
    }

    #[test]
    fn todas_separan_el_razonamiento() {
        for f in FAMILIAS.iter().chain([&GENERICO]) {
            let mut v = con("<think>plan</think>Hecho.");
            f.normalizar(&mut v, true, &catalogo());
            assert_eq!(
                v["choices"][0]["message"]["reasoning_content"], "plan",
                "{}",
                f.nombre
            );
            assert_eq!(
                v["choices"][0]["message"]["content"], "Hecho.",
                "{}",
                f.nombre
            );
        }
    }

    // Hallazgos de la auditoría hecha con Glimmer (2026-12-21), arreglados el 2026-12-22.

    #[test]
    fn harmony_conserva_todos_los_canales_final() {
        let mut g = con(
            "<|channel|>final<|message|>Primera parte.<|end|><|channel|>final<|message|>Segunda parte.<|return|>",
        );
        normalizar_harmony(&mut g["choices"][0]["message"], &catalogo());
        assert_eq!(
            g["choices"][0]["message"]["content"],
            "Primera parte.\nSegunda parte."
        );
    }

    #[test]
    fn llamada_python_lee_los_escapes_como_python() {
        let texto = |s: &str| {
            llamada_python(s).map(|(_, a)| a["x"].as_str().unwrap_or_default().to_owned())
        };
        assert_eq!(texto(r#"f(x="a\u00e9b")"#).as_deref(), Some("aéb"));
        assert_eq!(texto(r#"f(x="\x41\U0001F600")"#).as_deref(), Some("A😀"));
        assert_eq!(texto(r#"f(x="\ud83d\ude00")"#).as_deref(), Some("😀"));
        // Python deja la barra en un escape que no conoce: sin ella, `\d+` buscaba la letra d.
        assert_eq!(
            texto(r#"f(x="grep '\d+' a")"#).as_deref(),
            Some(r"grep '\d+' a")
        );
        assert_eq!(texto(r#"f(x="C:\users")"#).as_deref(), Some(r"C:\users"));
        assert_eq!(texto(r#"f(x="a\\b\"c\n")"#).as_deref(), Some("a\\b\"c\n"));
    }

    #[test]
    fn bloque_cercado_con_otra_cerca_dentro_o_antes() {
        let dentro = "Lo escribo.\n```json\n{\"name\": \"bash\", \"arguments\": {\"comando\": \"cat <<'E' > a.md\\n```sh\\nls\\n```\\nE\"}}\n```";
        let (prosa, l) = llamadas_universales(dentro, &catalogo()).expect("cerca dentro del JSON");
        assert_eq!((prosa.as_str(), l.len()), ("Lo escribo.", 1));
        let antes = "Así:\n```python\nprint(1)\n```\nAhora:\n```json\n{\"name\": \"bash\", \"arguments\": {\"comando\": \"ls\"}}\n```";
        let (prosa, l) = llamadas_universales(antes, &catalogo()).expect("cerca antes");
        assert_eq!(l.len(), 1);
        assert!(prosa.ends_with("Ahora:") && prosa.contains("print(1)"));
        assert!(llamadas_universales("Ejemplo:\n```python\nprint(1)\n```", &catalogo()).is_none());
    }

    #[test]
    fn sin_herramientas_nativas_no_toca_las_llamadas() {
        let mut v = con(r#"[TOOL_CALLS][{"name": "leer_archivo", "arguments": {}}]"#);
        let antes = v.clone();
        dialecto_para("mistral").normalizar(&mut v, false, &catalogo());
        assert_eq!(v, antes);
    }
}
