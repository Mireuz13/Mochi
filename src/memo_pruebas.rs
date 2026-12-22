//! Memoria del mundo para comprobaciones: si ningún archivo del proyecto cambió desde la última vez que se corrió la
//! misma prueba, su resultado es el mismo y no se vuelve a correr.
//!
//! Es la regla de los sistemas de construcción con «trazas que verifican» (Mokhov, Mitchell y Peyton Jones 2018,
//! «Build Systems à la Carte», ICFP): una tarea cuyas entradas tienen la misma huella que en una corrida anterior
//! devuelve el resultado guardado. Aquí la tarea es el núcleo de la prueba (lo que va antes del primer `|`) y la
//! entrada, el contenido de todo el proyecto. Es memoria del mundo en el sentido de CoALA (Sumers et al. 2023):
//! el harness sabe cómo está el proyecto y qué dio la prueba en ese estado.
//!
//! Medido en la corrida de Pampa del 19-12 (30 min por brazo, L4): «rama» corrió 28 veces el mismo núcleo de prueba
//! sin escribir nada entremedio (230 s, el 13 % del turno), casi siempre para ver otra parte de la misma salida
//! (`| tail -20`, luego `| grep FALLA | head`). Con la memoria, esas corridas leen la salida guardada y le aplican
//! el filtro nuevo; la salida es la misma byte a byte.
//!
//! Solo se toca un trozo de la forma `NÚCLEO 2>&1 [| filtros]`, con un núcleo que [`crate::contexto`] reconoce como
//! comprobación y sin redirecciones propias. Un comando con heredoc, sustitución, subshell, segundo plano o
//! `pipefail` pasa intacto. La huella deja fuera cachés que no cambian el resultado (`__pycache__`, `target`, …).
//! Topes del harness, sin fuente: 20.000 archivos y 64 MB por proyecto.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const MAX_ARCHIVOS: usize = 20_000;
const MAX_BYTES: u64 = 64 << 20;
const IGNORADAS: &[&str] = &[
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "target",
];

/// Huella del contenido del proyecto: rutas relativas, tamaños y contenido de cada archivo. `None` si es demasiado
/// grande o no se puede leer: entonces no hay memoria y la prueba corre como siempre.
pub fn huella_proyecto(raiz: &Path) -> Option<String> {
    let mut archivos: Vec<(String, PathBuf)> = Vec::new();
    let mut pila = vec![raiz.to_path_buf()];
    let mut total = 0u64;
    while let Some(dir) = pila.pop() {
        for e in std::fs::read_dir(&dir).ok()?.flatten() {
            let nombre = e.file_name().to_string_lossy().into_owned();
            let tipo = e.file_type().ok()?;
            if tipo.is_dir() {
                if !IGNORADAS.contains(&nombre.as_str()) {
                    pila.push(e.path());
                }
            } else if tipo.is_file() || tipo.is_symlink() {
                if nombre.ends_with(".pyc") {
                    continue;
                }
                total += e.metadata().ok()?.len();
                let rel = e
                    .path()
                    .strip_prefix(raiz)
                    .ok()?
                    .to_string_lossy()
                    .into_owned();
                archivos.push((rel, e.path()));
                if archivos.len() > MAX_ARCHIVOS || total > MAX_BYTES {
                    return None;
                }
            }
        }
    }
    archivos.sort();
    let mut h = Sha256::new();
    for (rel, ruta) in &archivos {
        h.update(rel.as_bytes());
        h.update([0]);
        match std::fs::symlink_metadata(ruta) {
            Ok(m) if m.file_type().is_symlink() => {
                h.update(std::fs::read_link(ruta).ok()?.to_string_lossy().as_bytes());
            }
            _ => h.update(std::fs::read(ruta).ok()?),
        }
        h.update([0]);
    }
    Some(hex::encode(&h.finalize()[..16]))
}

/// Un trozo de prueba reconocido en el comando.
#[derive(Debug, Clone, PartialEq)]
pub struct Prueba {
    /// El núcleo sin el `2>&1` final.
    pub nucleo: String,
    pub clave: String,
    pub reutiliza: bool,
}

/// El comando reescrito y las pruebas que tocó. `None` si no hay nada que memorizar.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub comando: String,
    pub pruebas: Vec<Prueba>,
}

/// Trozos de primer nivel separados por `;`, `&&`, `||` o salto de línea, fuera de comillas. Devuelve cada trozo
/// con el separador que lo sigue, para rearmar el comando igual. `None` si hay construcciones que no se reescriben.
fn trozos(comando: &str) -> Option<Vec<(String, String)>> {
    if comando.contains("<<")
        || comando.contains("$(")
        || comando.contains('`')
        || comando.to_lowercase().contains("pipefail")
    {
        return None;
    }
    let b = comando.as_bytes();
    let (mut simple, mut doble, mut escape) = (false, false, false);
    let mut out = Vec::new();
    let mut actual = String::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if escape {
            escape = false;
        } else if c == '\\' && !simple {
            escape = true;
        } else if c == '\'' && !doble {
            simple = !simple;
        } else if c == '"' && !simple {
            doble = !doble;
        } else if !simple && !doble {
            let dos = comando.get(i..i + 2).unwrap_or("");
            if dos == "&&" || dos == "||" {
                out.push((std::mem::take(&mut actual), dos.to_owned()));
                i += 2;
                continue;
            }
            match c {
                ';' | '\n' => {
                    out.push((std::mem::take(&mut actual), c.to_string()));
                    i += 1;
                    continue;
                }
                // Segundo plano, subshells o grupos: no se reescribe.
                '&' if comando.get(i..i + 2) != Some("&>")
                    && b.get(i.wrapping_sub(1)) != Some(&b'>') =>
                {
                    return None;
                }
                '(' | ')' | '{' | '}' => return None,
                _ => {}
            }
        }
        // Avanza por caracteres UTF-8 completos.
        let largo = comando[i..].chars().next().map_or(1, char::len_utf8);
        actual.push_str(&comando[i..i + largo]);
        i += largo;
        continue;
    }
    if simple || doble {
        return None;
    }
    out.push((actual, String::new()));
    Some(out)
}

/// El núcleo de un trozo `NÚCLEO 2>&1 [| filtros]` que es una comprobación, y los filtros.
fn nucleo_de(trozo: &str) -> Option<(String, Vec<String>)> {
    let etapas = crate::tuberia::etapas(trozo);
    let primero = etapas[0].trim();
    let nucleo = primero.strip_suffix("2>&1")?.trim_end();
    if nucleo.is_empty()
        || nucleo.contains('>')
        || nucleo.contains('<')
        || etapas
            .iter()
            .skip(1)
            .any(|e| e.trim_start().starts_with('&'))
        || !crate::contexto::es_comprobacion_pub(nucleo)
    {
        return None;
    }
    Some((
        nucleo.to_owned(),
        etapas[1..].iter().map(|e| e.trim().to_owned()).collect(),
    ))
}

/// Un trozo que cambia la carpeta o el entorno de lo que viene después en el mismo comando.
fn cambia_entorno(trozo: &str) -> bool {
    let t = trozo.trim_start();
    let palabra = t.split_whitespace().next().unwrap_or_default();
    matches!(
        palabra,
        "cd" | "pushd"
            | "popd"
            | "export"
            | "unset"
            | "source"
            | "."
            | "set"
            | "ulimit"
            | "umask"
            | "alias"
    ) || palabra.split_once('=').is_some_and(|(nombre, _)| {
        !nombre.is_empty()
            && nombre
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

fn clave(nucleo: &str, huella: &str) -> String {
    let mut h = Sha256::new();
    h.update(nucleo.as_bytes());
    h.update([0]);
    h.update(huella.as_bytes());
    hex::encode(&h.finalize()[..12])
}

fn comillas(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}

/// Si el comando tiene al menos una prueba que se pueda memorizar. Es barato: evita calcular la huella del proyecto
/// para los comandos que no son pruebas.
pub fn hay_prueba(comando: &str) -> bool {
    trozos(comando).is_some_and(|t| t.iter().any(|(trozo, _)| nucleo_de(trozo).is_some()))
}

/// Reescribe `comando` para guardar o reutilizar el resultado de sus pruebas. `huella` es la del proyecto antes de
/// correr; `dir_host` es donde están los resultados vistos desde el harness y `dir_comando`, la misma carpeta vista
/// desde el comando (son distintas dentro de la jaula).
pub fn planear(comando: &str, huella: &str, dir_host: &Path, dir_comando: &str) -> Option<Plan> {
    let trozos = trozos(comando)?;
    let mut pruebas = Vec::new();
    let mut nuevo = String::with_capacity(comando.len() + 256);
    // Lo que antes de la prueba cambia dónde o con qué corre (`cd sub &&`, `export X=1;`) entra en la clave: la misma
    // prueba en otra carpeta es otra prueba.
    let mut entorno = String::new();
    for (trozo, sep) in &trozos {
        let reescrito = match nucleo_de(trozo) {
            Some((nucleo, filtros)) => {
                let k = clave(&format!("{entorno}{nucleo}"), huella);
                let reutiliza = dir_host.join(format!("{k}.out")).is_file()
                    && dir_host.join(format!("{k}.code")).is_file();
                let base = format!("{dir_comando}/{k}");
                let leer = format!(
                    "(cat {out}; exit \"$(cat {code})\")",
                    out = comillas(&format!("{base}.out")),
                    code = comillas(&format!("{base}.code"))
                );
                let tubo = filtros
                    .iter()
                    .map(|f| format!(" | {f}"))
                    .collect::<String>();
                pruebas.push(Prueba {
                    nucleo: nucleo.clone(),
                    clave: k.clone(),
                    reutiliza,
                });
                let espacio = if trozo.starts_with(char::is_whitespace) {
                    " "
                } else {
                    ""
                };
                if reutiliza {
                    format!("{espacio}{{ {leer}{tubo}; }}")
                } else {
                    format!(
                        "{espacio}{{ {{ {nucleo}\n}} > {tmp} 2>&1; echo $? > {code}; mv {tmp} {out}; {leer}{tubo}; }}",
                        tmp = comillas(&format!("{base}.tmp")),
                        code = comillas(&format!("{base}.code")),
                        out = comillas(&format!("{base}.out")),
                    )
                }
            }
            None => {
                if cambia_entorno(trozo) {
                    entorno.push_str(trozo.trim());
                    entorno.push('\0');
                }
                trozo.clone()
            }
        };
        nuevo.push_str(&reescrito);
        nuevo.push_str(sep);
    }
    (!pruebas.is_empty()).then_some(Plan {
        comando: nuevo,
        pruebas,
    })
}

/// Tras correr: si la prueba cambió el proyecto (por ejemplo, creó un archivo de datos), el mismo resultado vale
/// también para el estado nuevo, que es desde donde se volvería a correr.
pub fn tras_correr(plan: &Plan, huella_nueva: Option<&str>, dir_host: &Path) {
    let Some(huella) = huella_nueva else {
        return;
    };
    for p in plan.pruebas.iter().filter(|p| !p.reutiliza) {
        let k = clave(&p.nucleo, huella);
        if k == p.clave {
            continue;
        }
        for ext in ["out", "code"] {
            let _ = std::fs::copy(
                dir_host.join(format!("{}.{ext}", p.clave)),
                dir_host.join(format!("{k}.{ext}")),
            );
        }
    }
}

/// Nota para el modelo cuando se reutilizó un resultado.
pub fn nota(plan: &Plan) -> Option<String> {
    let reusadas: Vec<&str> = plan
        .pruebas
        .iter()
        .filter(|p| p.reutiliza)
        .map(|p| p.nucleo.as_str())
        .collect();
    (!reusadas.is_empty()).then(|| {
        format!(
            "Memoria del mundo: ningún archivo cambió desde la última vez que corriste `{}`: reutilicé ese resultado \
             en vez de correrlo otra vez, así que es el mismo. Para un resultado distinto, cambia el código primero.",
            reusadas.join("`, `")
        )
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn correr(comando: &str, cwd: &Path) -> (i32, String) {
        let o = std::process::Command::new("bash")
            .arg("-c")
            .arg(comando)
            .current_dir(cwd)
            .output()
            .unwrap();
        (
            o.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&o.stdout).into_owned(),
        )
    }

    #[test]
    fn la_misma_prueba_sin_cambios_reusa_su_salida_y_da_lo_mismo() {
        let dir = tempfile::tempdir().unwrap();
        let proyecto = dir.path().join("p");
        let memo = dir.path().join("memo");
        std::fs::create_dir_all(proyecto.join("tests")).unwrap();
        std::fs::create_dir_all(&memo).unwrap();
        // Una «prueba» que cuenta cuántas veces corrió y falla con código 1.
        std::fs::write(
            proyecto.join("tests/correr.py"),
            "import sys\nfor i in range(30): print('FALLA', i)\nprint('7 de 37 pasan', file=sys.stderr)\nsys.exit(1)\n",
        )
        .unwrap();
        let memo_s = memo.to_string_lossy().into_owned();
        let original = "ls tests; python3 tests/correr.py 2>&1 | tail -5";
        let (c0, s0) = correr(original, &proyecto);
        let h = huella_proyecto(&proyecto).unwrap();
        let plan = planear(original, &h, &memo, &memo_s).unwrap();
        assert!(!plan.pruebas[0].reutiliza);
        let (c1, s1) = correr(&plan.comando, &proyecto);
        assert_eq!(
            (c1, &s1),
            (c0, &s0),
            "la primera vez corre igual que sin memoria"
        );
        // Otro filtro, sin cambiar nada: reusa y filtra lo guardado.
        let otro = "python3 tests/correr.py 2>&1 | grep -c FALLA";
        let (c2, s2) = correr(otro, &proyecto);
        let plan2 = planear(otro, &huella_proyecto(&proyecto).unwrap(), &memo, &memo_s).unwrap();
        assert!(plan2.pruebas[0].reutiliza);
        assert_eq!(correr(&plan2.comando, &proyecto), (c2, s2));
        assert!(nota(&plan2).unwrap().contains("python3 tests/correr.py"));
        // Sin filtro, el código de salida de la prueba se conserva.
        let solo = "python3 tests/correr.py 2>&1";
        let plan3 = planear(solo, &huella_proyecto(&proyecto).unwrap(), &memo, &memo_s).unwrap();
        assert!(plan3.pruebas[0].reutiliza);
        assert_eq!(correr(&plan3.comando, &proyecto), correr(solo, &proyecto));
        assert_eq!(
            correr(&format!("{} && echo ok", plan3.comando), &proyecto).0,
            1
        );
        // Un cambio en el proyecto vuelve a correrla.
        std::fs::write(proyecto.join("pampa.py"), "x = 1\n").unwrap();
        let plan4 = planear(otro, &huella_proyecto(&proyecto).unwrap(), &memo, &memo_s).unwrap();
        assert!(!plan4.pruebas[0].reutiliza);
        // Los cachés no cuentan como cambio.
        let h5 = huella_proyecto(&proyecto).unwrap();
        std::fs::create_dir_all(proyecto.join("__pycache__")).unwrap();
        std::fs::write(proyecto.join("__pycache__/x.pyc"), "b").unwrap();
        assert_eq!(huella_proyecto(&proyecto).unwrap(), h5);
    }

    #[test]
    fn lo_que_no_se_puede_reescribir_seguro_pasa_intacto() {
        let memo = Path::new("/tmp/memo-no-existe");
        for comando in [
            "python3 tests/correr.py | tail -5", // sin 2>&1: stderr iría a otro lado
            "set -o pipefail; python3 tests/correr.py 2>&1 | tail", // pipefail
            "python3 tests/correr.py > salida.txt 2>&1", // redirección propia
            "(cd x && python3 tests/correr.py 2>&1)", // subshell
            "python3 tests/correr.py 2>&1 &",    // segundo plano
            "cat <<EOF > a.py\nx\nEOF\npython3 a.py 2>&1", // heredoc
            "ls pampa; cat pampa/*.py",          // no es una prueba
            "echo \"$(python3 tests/correr.py 2>&1)\"", // sustitución
        ] {
            assert_eq!(planear(comando, "h", memo, "/tmp/memo"), None, "{comando}");
        }
        // Lo que no es prueba queda igual dentro de un comando que sí tiene una.
        let plan = planear(
            "ls pampa; wc -l pampa/*.py 2>/dev/null; python3 tests/correr.py 2>&1 | tail -20",
            "h",
            memo,
            "/tmp/memo",
        )
        .unwrap();
        assert!(
            plan.comando
                .starts_with("ls pampa; wc -l pampa/*.py 2>/dev/null; {")
        );
        assert!(plan.comando.ends_with("| tail -20; }"));
    }

    #[test]
    fn la_misma_prueba_en_otra_carpeta_o_con_otro_entorno_es_otra() {
        let dir = tempfile::tempdir().unwrap();
        let memo = dir.path().join("memo");
        std::fs::create_dir_all(&memo).unwrap();
        // Una corrida guardada de `make test` en la raíz.
        let base = planear("make test 2>&1", "h", &memo, "/m").unwrap();
        std::fs::write(memo.join(format!("{}.out", base.pruebas[0].clave)), "ok").unwrap();
        std::fs::write(memo.join(format!("{}.code", base.pruebas[0].clave)), "0").unwrap();
        assert!(planear("make test 2>&1", "h", &memo, "/m").unwrap().pruebas[0].reutiliza);
        assert!(
            planear("ls; make test 2>&1 | tail", "h", &memo, "/m")
                .unwrap()
                .pruebas[0]
                .reutiliza,
            "un ls antes no cambia nada"
        );
        for otro in [
            "cd sub && make test 2>&1",
            "export DEBUG=1; make test 2>&1",
            "DEBUG=1; make test 2>&1",
            "source venv/bin/activate && make test 2>&1",
        ] {
            assert!(
                !planear(otro, "h", &memo, "/m").unwrap().pruebas[0].reutiliza,
                "{otro}"
            );
        }
        assert_ne!(
            planear("cd a && make test 2>&1", "h", &memo, "/m")
                .unwrap()
                .pruebas[0]
                .clave,
            planear("cd b && make test 2>&1", "h", &memo, "/m")
                .unwrap()
                .pruebas[0]
                .clave
        );
    }
}
