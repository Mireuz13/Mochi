//! Qué clase de llamada hizo el modelo (solo lectura, comprobación) y arreglo de los nombres de argumento en inglés.
//!
//! El registro de reglas que vivía aquí (interruptor `footguns`) se quitó el 2026-12-13: perdió su comparación
//! (65 contra 67 de 72) y lo que detectaba ya lo cubren `reparar_alias`, `freno_lectura_v2` y `cierre_oportuno`.

use serde_json::Value;

pub(crate) fn es_comando_build_o_test(nombre: &str, args: &Value) -> bool {
    if nombre != "bash" {
        return false;
    }
    if crate::contexto::cambia_codigo(nombre, args) {
        return false;
    }
    let Some(cmd) = args["comando"].as_str() else {
        return false;
    };
    let c = cmd.trim();
    if c.contains("--version") || c.contains(" -V") || c.ends_with(" -V") {
        return false;
    }
    // Revisar cada sub-comando separado por `&&`, `;` o `\n`, quitando prefijos `VAR=1`, `timeout N`, `env`.
    for tramo in c.split(['&', ';', '\n']) {
        let mut toks = tramo.split_whitespace().peekable();
        while let Some(&t) = toks.peek() {
            if t == "env" || (t.contains('=') && !t.starts_with('-')) {
                toks.next();
            } else if t == "timeout" {
                toks.next();
                while let Some(&flag) = toks.peek() {
                    if flag.starts_with('-') {
                        toks.next();
                    } else {
                        break;
                    }
                }
                let _ = toks.next(); // duración
            } else {
                break;
            }
        }
        let resto: Vec<&str> = toks.take(5).collect();
        let Some(&p0) = resto.first() else { continue };
        let p1 = resto.get(1).copied().unwrap_or("");
        let p2 = resto.get(2).copied().unwrap_or("");
        let es_cargo = p0 == "cargo" && matches!(p1, "build" | "test" | "check" | "clippy");
        let es_py = matches!(p0, "pytest" | "rustc")
            || ((p0 == "python"
                || p0 == "python3"
                || p0.ends_with("/python")
                || p0.ends_with("/python3"))
                && p1 == "-m"
                && matches!(p2, "unittest" | "pytest" | "py_compile"));
        let es_otros =
            (p0 == "npm" && p1 == "test") || (p0 == "go" && matches!(p1, "test" | "build"));
        if es_cargo || es_py || es_otros {
            return true;
        }
    }
    false
}

pub(crate) fn es_solo_lectura(nombre: &str, args: &Value) -> bool {
    if matches!(
        nombre,
        "leer_archivo"
            | "listar"
            | "buscar"
            | "buscar_memoria"
            | "leer_evento"
            | "buscar_conocimiento"
            | "leer_skill"
            | "consultar_hecho"
            | "cronologia_hecho"
    ) {
        return true;
    }
    if nombre != "bash" || crate::contexto::cambia_codigo(nombre, args) {
        return false;
    }
    let Some(cmd) = args["comando"].as_str() else {
        return false;
    };
    // Evitar falso positivo sobre redirecciones o ediciones in-place a archivos no-código (`cat > Cargo.toml`, `sed -i ... README.md`).
    if cmd.contains("sed -i")
        || cmd.contains("tee ")
        || cmd.contains(">>")
        || cmd.contains(" >")
        || cmd.contains("\t>")
    {
        return false;
    }
    // Mirar solo la primera palabra del comando COMPLETO (en vez de cada tramo separado por `;`/`&&`/`\n`,
    // como sí hace `cambia_codigo`) hacía que un `bash` legítimamente de solo lectura, pero con varios
    // tramos como `grep ...; echo "=== otra sección ==="; sed -n ...`, no contara para `freno_lectura`:
    // el primer tramo con `echo`/`printf` tumbaba la clasificación entera a "no es lectura", diluyendo el
    // conteo y dejando pasar rachas largas de lectura sin disparar el freno (visto 2026-12-11, tarea
    // qwen-hero: así de compuestos eran casi todos los `bash` de la racha que llegó a 15+ pasos).
    crate::contexto::tramos_por_separadores(cmd)
        .iter()
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .all(|tramo| {
            matches!(
                tramo.split_whitespace().next().unwrap_or(""),
                "cat"
                    | "sed"
                    | "grep"
                    | "rg"
                    | "head"
                    | "tail"
                    | "ls"
                    | "wc"
                    | "find"
                    | "tree"
                    | "echo"
                    | "printf"
                    | "true"
                    | ":"
            )
        })
}

/// Alias de argumentos en inglés que los modelos traen de su entrenamiento (`command`, `path`, `old_str`…).
/// Siempre activo desde 2026-12-04 (MiniCPM5 perdía ~1 de cada 5 pasos con `bash {"command": …}`): renombra solo
/// si falta el nombre propio del harness, y devuelve la nota que se le muestra al modelo.
pub fn reparar_alias(nombre: &str, argumentos: &Value) -> Option<(Value, String)> {
    const ALIAS: &[(&str, &str, &[&str])] = &[
        ("bash", "comando", &["command", "cmd", "script"]),
        (
            "leer_archivo",
            "ruta",
            &["path", "file_path", "file", "filename", "archivo"],
        ),
        (
            "leer_archivo",
            "desde",
            &["offset", "start_line", "from", "line", "start", "inicio"],
        ),
        (
            "leer_archivo",
            "lineas",
            &["limit", "lines", "count", "num_lines", "max_lines"],
        ),
        (
            "escribir_archivo",
            "ruta",
            &["path", "file_path", "file", "filename", "archivo"],
        ),
        (
            "escribir_archivo",
            "contenido",
            &["content", "text", "contents", "file_text"],
        ),
        ("escribir_archivo", "anexar", &["append"]),
        (
            "editar_archivo",
            "ruta",
            &["path", "file_path", "file", "filename", "archivo"],
        ),
        ("editar_archivo", "todas", &["replace_all", "all"]),
        (
            "editar_archivo",
            "texto_viejo",
            &[
                "text_viejo",
                "viejo",
                "viejo_texto",
                "old",
                "old_text",
                "old_str",
                "old_string",
                "search",
                "original",
                "original_text",
                "before",
                "buscar",
                "anterior",
                "target",
            ],
        ),
        (
            "editar_archivo",
            "texto_nuevo",
            &[
                "text_nuevo",
                "nuevo",
                "nuevo_texto",
                "contenido",
                "new",
                "new_text",
                "new_str",
                "new_string",
                "replace",
                "replacement",
                "reemplazo",
                "after",
                "sustituto",
            ],
        ),
        ("listar", "ruta", &["path", "dir", "directory", "carpeta"]),
        (
            "buscar",
            "patron",
            &["pattern", "query", "regex", "texto", "text", "search"],
        ),
        (
            "buscar",
            "ruta",
            &["path", "dir", "directory", "carpeta", "archivo"],
        ),
        ("buscar_memoria", "consulta", &["query", "q"]),
        ("buscar_conocimiento", "consulta", &["query", "q"]),
        ("cargar_herramientas", "consulta", &["query", "q"]),
        ("leer_evento", "id", &["evento", "event_id"]),
        ("leer_evento", "desde", &["start", "inicio"]),
        (
            "finalizar",
            "respuesta",
            &[
                "answer",
                "result",
                "final_answer",
                "response",
                "message",
                "summary",
                "resumen",
                "text",
                "content",
                "output",
            ],
        ),
    ];
    let obj = argumentos.as_object()?;
    let mut nuevo = obj.clone();
    let mut cambios = Vec::new();
    // Si el modelo llamó `editar_archivo` solo con `contenido` (sin ningún alias de `texto_viejo`),
    // conserva `contenido` para que el trabajador lo aplique como escritura completa en vez de fallar.
    let tiene_viejo = nombre == "editar_archivo"
        && (nuevo.get("texto_viejo").is_some_and(|v| !v.is_null())
            || ALIAS
                .iter()
                .find(|(h, p, _)| *h == "editar_archivo" && *p == "texto_viejo")
                .is_some_and(|(_, _, al)| {
                    al.iter()
                        .any(|a| nuevo.get(*a).is_some_and(|v| !v.is_null()))
                }));
    for (herramienta, propio, alias) in ALIAS {
        if *herramienta != nombre || nuevo.get(*propio).is_some_and(|v| !v.is_null()) {
            continue;
        }
        if let Some(a) = alias.iter().find(|a| {
            !(nombre == "editar_archivo"
                && *propio == "texto_nuevo"
                && **a == "contenido"
                && !tiene_viejo)
                && nuevo.get(**a).is_some_and(|v| !v.is_null())
        }) && let Some(v) = nuevo.remove(*a)
        {
            nuevo.insert((*propio).to_owned(), v);
            cambios.push(format!("`{a}` → `{propio}`"));
        }
    }
    // `bash {"comando": ["ls", "-la"]}` (forma de argv que usan Codex y otros agentes): se une como lo haría la shell.
    if nombre == "bash"
        && let Some(Value::Array(partes)) = nuevo.get("comando")
        && !partes.is_empty()
        && let Some(textos) = partes.iter().map(Value::as_str).collect::<Option<Vec<_>>>()
    {
        let unido = unir_argv(&textos);
        nuevo.insert("comando".to_owned(), Value::from(unido));
        cambios.push("`comando` lista → texto".to_owned());
    }
    // Coerción suave de enteros/booleanos pasados como texto (`"desde": "40"` -> `40`, `"todas": "true"` -> `true`).
    for clave in ["desde", "lineas", "id", "offset", "max_resultados"] {
        if let Some(Value::String(s)) = nuevo.get(clave)
            && let Ok(n) = s.trim().parse::<u64>()
        {
            nuevo.insert(clave.to_owned(), Value::from(n));
            cambios.push(format!("`{clave}` texto → número"));
        }
    }
    for clave in ["todas", "anexar"] {
        if let Some(Value::String(s)) = nuevo.get(clave) {
            let b = match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "si" | "sí" | "yes" => Some(true),
                "false" | "0" | "no" => Some(false),
                _ => None,
            };
            if let Some(val) = b {
                nuevo.insert(clave.to_owned(), Value::from(val));
                cambios.push(format!("`{clave}` texto → booleano"));
            }
        }
    }
    if cambios.is_empty() {
        return None;
    }
    Some((
        Value::Object(nuevo),
        format!(
            "el harness corrigió el nombre de argumento {} y ejecutó la llamada; usa los nombres del esquema",
            cambios.join(", ")
        ),
    ))
}

/// Une un argv en una línea de shell. `["bash", "-lc", "…"]` es el comando mismo; el resto se cita con `'…'` si hace
/// falta.
fn unir_argv(partes: &[&str]) -> String {
    if let [shell, opcion, script] = partes
        && matches!(*shell, "bash" | "sh" | "zsh" | "/bin/bash" | "/bin/sh")
        && matches!(*opcion, "-c" | "-lc")
    {
        return (*script).to_owned();
    }
    partes
        .iter()
        .map(|p| {
            if !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_./=:,+@%".contains(c))
            {
                (*p).to_owned()
            } else {
                format!("'{}'", p.replace('\'', "'\\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    #[test]
    fn es_solo_lectura_reconoce_bash_compuesto_con_echo_de_titulo_entre_tramos() {
        // Antes se miraba solo la primera palabra del comando COMPLETO: un `echo` de título entre
        // tramos de grep/sed (muy común para separar secciones en una sola llamada) hacía que todo
        // el `bash` se clasificara como "no es lectura", diluyendo el conteo de `freno_lectura`.
        let args = json!({
            "comando": "grep -rn \"hero\" front/index.html | head -20; echo \"=== css ===\"; sed -n '1,40p' front/css/explorarte.css"
        });
        assert!(es_solo_lectura("bash", &args));

        let args2 =
            json!({"comando": "echo \"=== landing.js ===\"; sed -n '1,60p' front/js/landing.js"});
        assert!(es_solo_lectura("bash", &args2));
    }

    #[test]
    fn es_solo_lectura_sigue_rechazando_un_tramo_de_escritura_aunque_otros_sean_lectura() {
        let args =
            json!({"comando": "grep -n hero front/index.html; printf 'x' >> front/index.html"});
        assert!(!es_solo_lectura("bash", &args));

        let args2 = json!({"comando": "echo hola; python3 generar.py"});
        assert!(!es_solo_lectura("bash", &args2));
    }

    #[test]
    fn renombra_command_y_respeta_el_nombre_propio() {
        let (v, nota) = reparar_alias("bash", &json!({"command": "ls"})).unwrap();
        assert_eq!(v, json!({"comando": "ls"}));
        assert!(nota.contains("command"));
        assert!(reparar_alias("bash", &json!({"comando": "ls", "command": "x"})).is_none());
        let (v, _) = reparar_alias(
            "editar_archivo",
            &json!({"path": "a.rs", "old_str": "a", "new_str": "b"}),
        )
        .unwrap();
        assert_eq!(
            v,
            json!({"ruta": "a.rs", "texto_viejo": "a", "texto_nuevo": "b"})
        );
        assert!(reparar_alias("leer_archivo", &json!({"ruta": "a"})).is_none());
    }

    #[test]
    fn repara_text_nuevo_y_alias_spanglish_de_editar_archivo() {
        let (v, nota) = reparar_alias(
            "editar_archivo",
            &json!({"ruta": "src/http.rs", "texto_viejo": "fn a()", "text_nuevo": "fn b()"}),
        )
        .unwrap();
        assert_eq!(
            v,
            json!({"ruta": "src/http.rs", "texto_viejo": "fn a()", "texto_nuevo": "fn b()"})
        );
        assert!(nota.contains("text_nuevo"));
        let (v2, _) = reparar_alias(
            "editar_archivo",
            &json!({"ruta": "src/lib.rs", "text_viejo": "x", "contenido": "y"}),
        )
        .unwrap();
        assert_eq!(
            v2,
            json!({"ruta": "src/lib.rs", "texto_viejo": "x", "texto_nuevo": "y"})
        );
    }
}
