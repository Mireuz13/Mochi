//! Lo que dice una línea de salida de pruebas, por formato, en un solo lugar.
//!
//! Antes `contexto` tenía estos reconocedores sueltos (`prueba_fallida`, `cuenta_de_casos`, `cuenta_de_node`) y la
//! memoria del mundo necesitaba los mismos más los casos que pasan. Cada formato es un [`LectorPruebas`]; las cuentas
//! agregadas (`test result:`, `Ran N tests`, el resumen de pytest) siguen en `contexto::leer_comprobacion`.

/// Un hecho que una línea afirma sobre las pruebas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hecho<'a> {
    /// Un caso falló; `motivo` es lo que la misma línea dice (vacío si el formato lo da aparte).
    Falla { id: &'a str, motivo: &'a str },
    /// Un caso pasó.
    Pasa { id: &'a str },
    /// Cuenta en la misma línea, en (pasan, total).
    Cuenta { pasan: u32, total: u32 },
}

/// Un formato de salida de pruebas.
pub trait LectorPruebas: Sync {
    fn nombre(&self) -> &'static str;
    fn leer<'a>(&self, linea: &'a str) -> Option<Hecho<'a>>;
}

/// `cargo test`: `test a::b ... ok`, `test a::b ... FAILED` y `---- a::b stdout ----`.
pub struct Cargo;
/// El de los proyectos del harness (Pampa): `FALLA etapa/caso.pampa: motivo` y `86 de 203 casos pasan`.
pub struct Propio;
/// `unittest -v`: `FAIL: test_x (mod.Clase)`, `ERROR: …` y `test_x (mod.Clase) ... ok`.
pub struct Unittest;
/// `pytest -v` y su resumen corto: `a.py::t PASSED`, `a.py::t FAILED`, `FAILED a.py::t - motivo`.
pub struct Pytest;
/// `node --test`: `ℹ pass 3` y `ℹ fail 1` (`#` en su otro formato).
pub struct Node;

pub const LECTORES: &[&dyn LectorPruebas] = &[&Cargo, &Propio, &Unittest, &Pytest, &Node];

impl LectorPruebas for Cargo {
    fn nombre(&self) -> &'static str {
        "cargo"
    }
    fn leer<'a>(&self, l: &'a str) -> Option<Hecho<'a>> {
        if let Some(id) = l
            .strip_prefix("test ")
            .and_then(|r| r.strip_suffix(" ... ok"))
        {
            return Some(Hecho::Pasa { id });
        }
        l.strip_prefix("test ")
            .and_then(|r| r.strip_suffix(" ... FAILED"))
            .or_else(|| l.strip_prefix("---- ")?.strip_suffix(" stdout ----"))
            .map(|id| Hecho::Falla { id, motivo: "" })
    }
}

impl LectorPruebas for Propio {
    fn nombre(&self) -> &'static str {
        "propio"
    }
    fn leer<'a>(&self, l: &'a str) -> Option<Hecho<'a>> {
        if let Some((id, motivo)) = l.strip_prefix("FALLA ").and_then(|r| r.split_once(':'))
            && !id.is_empty()
            && !id.contains(' ')
        {
            return Some(Hecho::Falla {
                id,
                motivo: motivo.trim(),
            });
        }
        cuenta_escrita(l).map(|(pasan, total)| Hecho::Cuenta { pasan, total })
    }
}

impl LectorPruebas for Unittest {
    fn nombre(&self) -> &'static str {
        "unittest"
    }
    fn leer<'a>(&self, l: &'a str) -> Option<Hecho<'a>> {
        let es_prueba = |n: &str| {
            ["test", "setUp", "tearDown"]
                .iter()
                .any(|p| n.starts_with(p))
        };
        if let Some(r) = l
            .strip_prefix("FAIL: ")
            .or_else(|| l.strip_prefix("ERROR: "))
        {
            let (id, _) = r.strip_suffix(')')?.split_once(" (")?;
            return es_prueba(id).then_some(Hecho::Falla { id, motivo: "" });
        }
        let (id, _) = l.strip_suffix(" ... ok")?.split_once(" (")?;
        es_prueba(id).then_some(Hecho::Pasa { id })
    }
}

impl LectorPruebas for Pytest {
    fn nombre(&self) -> &'static str {
        "pytest"
    }
    fn leer<'a>(&self, l: &'a str) -> Option<Hecho<'a>> {
        if let Some(r) = l
            .strip_prefix("FAILED ")
            .or_else(|| l.strip_prefix("ERROR "))
        {
            let (id, motivo) = r.split_once(" - ").unwrap_or((r, ""));
            return id.contains("::").then_some(Hecho::Falla {
                id: id.trim(),
                motivo,
            });
        }
        let (id, estado) = l.split_once(' ')?;
        if !id.contains("::") {
            return None;
        }
        match estado.split_whitespace().next()? {
            "PASSED" => Some(Hecho::Pasa { id }),
            "FAILED" | "ERROR" => Some(Hecho::Falla { id, motivo: "" }),
            _ => None,
        }
    }
}

impl LectorPruebas for Node {
    fn nombre(&self) -> &'static str {
        "node"
    }
    fn leer<'a>(&self, l: &'a str) -> Option<Hecho<'a>> {
        let (pasan, fallan) = cuenta_de_node(l)?;
        Some(Hecho::Cuenta {
            pasan,
            total: pasan + fallan,
        })
    }
}

/// El primer hecho que reconoce algún formato.
pub fn leer(linea: &str) -> Option<Hecho<'_>> {
    LECTORES.iter().find_map(|x| x.leer(linea))
}

/// Nombre de la prueba que esta línea da por fallida, en cualquier formato.
pub fn prueba_fallida(l: &str) -> Option<&str> {
    LECTORES.iter().find_map(|x| match x.leer(l)? {
        Hecho::Falla { id, .. } => Some(id),
        _ => None,
    })
}

/// Lo que cuenta `node --test`, en (pasan, fallan).
pub fn cuenta_de_node(l: &str) -> Option<(u32, u32)> {
    let r = l.strip_prefix("ℹ ").or_else(|| l.strip_prefix("# "))?;
    let n = |clave: &str| r.strip_prefix(clave)?.parse::<u32>().ok();
    n("pass ")
        .map(|n| (n, 0))
        .or_else(|| n("fail ").map(|n| (0, n)))
}

/// Una cuenta escrita a mano por el ejecutor de pruebas de un proyecto, en (pasan, total): «86 de 203 casos pasan»,
/// «pasan 14 de 14», «12 of 15 tests passed». El proyecto continuo de 10 horas (2026-12-16) solo dice eso y «FALLA …»:
/// 226 de 247 rechazos por «ya pasó» cayeron sobre corridas que fallaban, y el aviso lo mandaba a cerrar el turno.
pub fn cuenta_escrita(l: &str) -> Option<(u32, u32)> {
    let baja = l.to_lowercase();
    if !["pasan", "pasaron", "passed", "pass "]
        .iter()
        .any(|p| baja.contains(p))
    {
        return None;
    }
    let t: Vec<&str> = baja
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ':' | '(' | ')'))
        .filter(|x| !x.is_empty())
        .collect();
    t.windows(3).find_map(|w| {
        let a = w[0].parse::<u32>().ok()?;
        let b = w[2].parse::<u32>().ok()?;
        (matches!(w[1], "de" | "of") && a <= b && b > 0).then_some((a, b))
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn cada_formato_dice_lo_suyo() {
        assert_eq!(leer("test a::b ... ok"), Some(Hecho::Pasa { id: "a::b" }));
        assert_eq!(prueba_fallida("test a::b ... FAILED"), Some("a::b"));
        assert_eq!(prueba_fallida("---- a::b stdout ----"), Some("a::b"));
        assert_eq!(
            leer("FALLA 06_c/04.pampa: salida [], se esperaba ['1']"),
            Some(Hecho::Falla {
                id: "06_c/04.pampa",
                motivo: "salida [], se esperaba ['1']"
            })
        );
        assert_eq!(
            leer("200 de 203 casos pasan"),
            Some(Hecho::Cuenta {
                pasan: 200,
                total: 203
            })
        );
        assert_eq!(prueba_fallida("FAIL: test_x (m.C)"), Some("test_x"));
        assert_eq!(
            leer("test_x (m.C) ... ok"),
            Some(Hecho::Pasa { id: "test_x" })
        );
        assert_eq!(
            leer("FAILED tests/a.py::test_x - AssertionError: 1 != 2"),
            Some(Hecho::Falla {
                id: "tests/a.py::test_x",
                motivo: "AssertionError: 1 != 2"
            })
        );
        assert_eq!(
            leer("tests/a.py::test_y PASSED  [ 50%]"),
            Some(Hecho::Pasa {
                id: "tests/a.py::test_y"
            })
        );
        assert_eq!(leer("ℹ fail 2"), Some(Hecho::Cuenta { pasan: 0, total: 2 }));
        // El resumen de unittest no es una prueba de pytest.
        assert_eq!(leer("FAILED (failures=1)"), None);
        assert_eq!(prueba_fallida("FALLA de red: algo"), None);
    }
}
