//! Lectura de tuberías de shell (`a | b | c`) en un solo lugar.
//!
//! Antes había tres detectores con reglas distintas (`contexto`, `oop::conductas` y `trabajador`), y los tres
//! partían el comando por cada `|`, así que `cmd || tail x` o `grep -E "a|b" f` contaban como tubería. Aquí se
//! parte solo por el `|` simple que está fuera de comillas; `||` no es tubería y `|&` sí lo es.

/// Programas que recortan la salida: el modelo deja de ver el resumen completo de las pruebas.
pub const RECORTAN: &[&str] = &["tail", "head"];

/// Programas que filtran la salida y, sin `pipefail`, devuelven su propio código de salida en vez del de la prueba.
pub const FILTRAN: &[&str] = &["tail", "head", "grep", "rg", "sed", "awk"];

/// Trozos de la tubería, en orden. Un comando sin tubería devuelve un solo trozo.
pub fn etapas(comando: &str) -> Vec<&str> {
    let b = comando.as_bytes();
    let mut out = Vec::new();
    let mut inicio = 0;
    let (mut simple, mut doble, mut escape) = (false, false, false);
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if escape {
            escape = false;
        } else if c == b'\\' && !simple {
            escape = true;
        } else if c == b'\'' && !doble {
            simple = !simple;
        } else if c == b'"' && !simple {
            doble = !doble;
        } else if c == b'|' && !simple && !doble {
            if b.get(i + 1) == Some(&b'|') {
                i += 2;
                continue;
            }
            out.push(&comando[inicio..i]);
            inicio = i + 1;
        }
        i += 1;
    }
    out.push(&comando[inicio..]);
    out
}

/// Primera palabra de cada etapa posterior a la primera (`|&` deja un `&` delante, que se salta).
fn programas_tras_pipe(comando: &str) -> impl Iterator<Item = &str> {
    etapas(comando).into_iter().skip(1).map(|e| {
        e.trim_start_matches('&')
            .split_whitespace()
            .next()
            .unwrap_or_default()
    })
}

/// El comando tiene al menos una tubería real.
pub fn tiene_pipe(comando: &str) -> bool {
    etapas(comando).len() > 1
}

/// Alguna etapa después de la primera empieza con uno de `programas`.
pub fn canaliza_a(comando: &str, programas: &[&str]) -> bool {
    programas_tras_pipe(comando).any(|p| programas.contains(&p))
}

/// La tubería puede esconder un código de salida distinto de 0: filtra la salida y no activa `pipefail`.
pub fn puede_enmascarar_salida(comando: &str) -> bool {
    !comando.to_lowercase().contains("pipefail") && canaliza_a(comando, FILTRAN)
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn parte_solo_por_pipe_simple_fuera_de_comillas() {
        assert_eq!(etapas("a | b|c"), vec!["a ", " b", "c"]);
        assert_eq!(etapas("a || tail x"), vec!["a || tail x"]);
        assert_eq!(etapas("grep -E 'a|b' f"), vec!["grep -E 'a|b' f"]);
        assert_eq!(etapas(r#"grep "a|b" f | head"#).len(), 2);
        assert_eq!(etapas(r"echo a\|b").len(), 1);
    }

    #[test]
    fn reconoce_programas_tras_la_tuberia() {
        assert!(canaliza_a("cargo test 2>&1 | tail -20", RECORTAN));
        assert!(canaliza_a("pytest |& head", RECORTAN));
        assert!(!canaliza_a("cargo test || tail log", RECORTAN));
        assert!(!canaliza_a("tail -f x | wc -l", RECORTAN));
        assert!(tiene_pipe("ls | wc -l"));
        assert!(!tiene_pipe("a || b"));
    }

    #[test]
    fn pipefail_quita_el_enmascarado() {
        assert!(puede_enmascarar_salida("pytest | grep FAIL"));
        assert!(!puede_enmascarar_salida(
            "set -o pipefail; pytest | grep FAIL"
        ));
        assert!(!puede_enmascarar_salida("pytest | wc -l"));
    }
}
