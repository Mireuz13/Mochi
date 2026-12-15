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
        if !nativas_activas || self.marcas_llamada().is_empty() {
            return;
        }
        let Some(m) = v.pointer_mut("/choices/0/message") else {
            return;
        };
        if m["tool_calls"].as_array().is_some_and(|a| !a.is_empty()) {
            return;
        }
        if let Some(contenido) = m["content"].as_str()
            && let Some((prosa, llamadas)) =
                llamadas_en_texto(contenido, self.marcas_llamada(), herramientas)
        {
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
    "<|im_end|>",
    "</s>",
];

fn nombre_conocido(nombre: &str, herramientas: &[HerramientaNativa]) -> bool {
    if matches!(nombre, "finalizar" | "continuar" | "esperar_hijo") || herramientas.is_empty() {
        return !nombre.trim().is_empty();
    }
    let norm = normalizar_nombre_nativo(nombre);
    herramientas.iter().any(|h| {
        h.nombre == nombre
            || nombre_herramienta_nativa(&h.nombre) == nombre
            || normalizar_nombre_nativo(&h.nombre) == norm
    })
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
    let mut t = contenido.trim();
    while let Some(sin) = FINES_DE_TURNO.iter().find_map(|f| t.strip_suffix(f)) {
        t = sin.trim_end();
    }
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

    #[test]
    fn sin_herramientas_nativas_no_toca_las_llamadas() {
        let mut v = con(r#"[TOOL_CALLS][{"name": "leer_archivo", "arguments": {}}]"#);
        let antes = v.clone();
        dialecto_para("mistral").normalizar(&mut v, false, &catalogo());
        assert_eq!(v, antes);
    }
}
