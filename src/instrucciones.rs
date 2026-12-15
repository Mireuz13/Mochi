//! Lectura de instrucciones del proyecto (`CONSOLA.md`, `AGENTS.md`, `CLAUDE.md`) y memoria plana
//! en archivos por alcance (`general` / `proyecto`) para la capa OOP.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const ARCHIVOS_PROYECTO: &[&str] = &["CONSOLA.md", "AGENTS.md", "CLAUDE.md"];
pub const MAX_INSTRUCCIONES: usize = 6000;

fn expanduser(p: &str) -> String {
    let h = crate::herramientas::normpath(&std::env::var("HOME").unwrap_or_else(|_| "/".into()));
    if p == "~" {
        h
    } else if let Some(r) = p.strip_prefix("~/") {
        format!("{h}/{r}")
    } else {
        p.to_string()
    }
}

fn strip_texto(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

fn prefijo(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

pub fn instrucciones_proyecto(cwd: &str) -> String {
    let base = PathBuf::from(expanduser(cwd));
    for nombre in ARCHIVOS_PROYECTO {
        let p = base.join(nombre);
        if p.is_file()
            && let Ok(b) = std::fs::read(&p)
        {
            let t = String::from_utf8_lossy(&b);
            let t = strip_texto(&t);
            if !t.is_empty() {
                return format!(
                    "Instrucciones del proyecto ({nombre}):\n{}",
                    prefijo(t, MAX_INSTRUCCIONES)
                );
            }
        }
    }
    String::new()
}

pub fn archivo_memoria(estado: &Path, cwd: &str, alcance: &str) -> PathBuf {
    let carpeta = estado.join("memoria");
    if alcance == "general" {
        return carpeta.join("general.md");
    }
    let ruta = crate::herramientas::realpath(&expanduser(cwd));
    let nombre_base = ruta.rsplit('/').next().unwrap_or("");
    let re = regex::Regex::new(r"[^A-Za-z0-9_-]+").expect("regex nombre");
    let nombre = prefijo(&re.replace_all(nombre_base, "-"), 40);
    let nombre = if nombre.is_empty() {
        "raiz".to_string()
    } else {
        nombre
    };
    let h = hex::encode(Sha256::digest(ruta.as_bytes()));
    carpeta.join(format!("{nombre}-{}.md", &h[..8]))
}

fn texto_arg(args: &Value, k: &str) -> String {
    match args.get(k) {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => String::new(),
        Some(Value::Bool(true)) => "True".into(),
        Some(v) => v.to_string(),
    }
}

pub fn recordar(estado: &Path, args: &Value, cwd: &str) -> Result<String, String> {
    let nota = texto_arg(args, "nota")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if nota.chars().count() < 8 {
        return Err("la nota es demasiado corta: escribe el hecho completo en una frase".into());
    }
    let alcance = match args.get("alcance") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => "proyecto".to_string(),
        Some(Value::String(s)) if s.is_empty() => "proyecto".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    };
    if alcance != "proyecto" && alcance != "general" {
        return Err("alcance debe ser proyecto o general".into());
    }
    let p = archivo_memoria(estado, cwd, &alcance);
    let _ = std::fs::create_dir_all(p.parent().expect("carpeta"));
    let previo = if p.is_file() {
        std::fs::read_to_string(&p).map_err(|e| e.to_string())?
    } else {
        String::new()
    };
    if previo.contains(&nota) {
        return Ok("esa nota ya estaba guardada".into());
    }
    let fecha_iso = crate::temporal::fecha_utc(crate::tipos::ahora());
    let fecha = fecha_iso.get(..10).unwrap_or("hoy");
    std::fs::write(&p, format!("{previo}- [{fecha}] {}\n", prefijo(&nota, 500)))
        .map_err(|e| e.to_string())?;
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
    Ok(format!(
        "guardado en la memoria ({alcance}); estará disponible en las próximas sesiones"
    ))
}
