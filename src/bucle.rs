//! Detección de bucles de repetición en la salida del modelo (razonamiento o texto).
//!
//! Un modelo chico con decodificación greedy puede quedar repitiendo el mismo fragmento hasta gastar
//! todo el tope de salida: en la novena ronda, 21 respuestas se cortaron a los 8.704 tokens "antes de
//! que empezara la llamada" (~3 min de GPU cada una). Idea tomada del `repetition_guard` de Hermes
//! Agent: solo cuenta como bucle una repetición EXACTA y larga que domina el final del texto, así que
//! código parecido (brazos de un `match`, filas de una tabla) no la dispara.

/// Por debajo de esto no se mira: textos cortos repiten legítimamente.
const MIN_TEXTO: usize = 1_500;
/// Solo se mira el final del texto: el bucle está al final y el costo queda acotado.
const COLA: usize = 12_000;
/// Largo del ancla con que se busca el período.
const ANCLA: usize = 80;
/// Copias exactas mínimas del fragmento repetido.
const MIN_COPIAS: usize = 4;
/// Bytes mínimos de texto en bucle.
const MIN_BUCLE: usize = 1_200;

/// Si el final de `texto` es un bucle, devuelve el fragmento que se repite (recortado a ~160 bytes).
pub fn detectar(texto: &str) -> Option<String> {
    if texto.len() < MIN_TEXTO {
        return None;
    }
    let mut inicio = texto.len().saturating_sub(COLA);
    while !texto.is_char_boundary(inicio) {
        inicio += 1;
    }
    let cola = &texto.as_bytes()[inicio..];
    periodico(cola).or_else(|| lineas(&texto[inicio..]))
}

/// Un fragmento de cualquier largo repetido seguido al final: se busca la aparición anterior del ancla
/// final y se mide cuánto del final coincide con sí mismo desplazado por ese período.
fn periodico(b: &[u8]) -> Option<String> {
    let n = b.len();
    if n < ANCLA * 2 {
        return None;
    }
    let ancla = &b[n - ANCLA..];
    // Períodos candidatos: apariciones anteriores del ancla, de la más cercana a la más lejana.
    let mut fin = n - ANCLA;
    for _ in 0..6 {
        let pos = buscar_atras(&b[..fin + ANCLA - 1], ancla)?;
        let periodo = n - ANCLA - pos;
        if periodo == 0 {
            return None;
        }
        let mut corrida = 0;
        while corrida + periodo < n && b[n - 1 - corrida] == b[n - 1 - corrida - periodo] {
            corrida += 1;
        }
        let corrida = corrida + periodo;
        if corrida >= MIN_BUCLE && corrida >= periodo * MIN_COPIAS {
            let unidad = &b[n - periodo..];
            return Some(muestra(unidad));
        }
        fin = pos;
        if fin < ANCLA {
            return None;
        }
    }
    None
}

fn buscar_atras(pajar: &[u8], aguja: &[u8]) -> Option<usize> {
    if pajar.len() < aguja.len() {
        return None;
    }
    (0..=pajar.len() - aguja.len())
        .rev()
        .find(|&i| &pajar[i..i + aguja.len()] == aguja)
}

/// Ventana corta para detectar ciclos de varias líneas sin diluirlos con prefijo normal.
const COLA_LINEAS: usize = 4_096;

/// Pocas líneas repetidas que cubren la mayor parte del final (cubre tanto bucles con contador como
/// bloques cíclicos de 2–8 frases repetidas).
fn lineas(t: &str) -> Option<String> {
    if let Some(m) = lineas_en(t) {
        return Some(m);
    }
    if t.len() > COLA_LINEAS {
        let mut ini = t.len() - COLA_LINEAS;
        while !t.is_char_boundary(ini) {
            ini += 1;
        }
        return lineas_en(&t[ini..]);
    }
    None
}

fn lineas_en(t: &str) -> Option<String> {
    let todas: Vec<&str> = t.lines().map(str::trim).filter(|l| l.len() >= 12).collect();
    if todas.len() < 8 {
        return None;
    }
    let mut cuenta: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for l in &todas {
        *cuenta.entry(l).or_default() += 1;
    }
    let distintas = cuenta.len();
    let (linea, max_veces) = cuenta
        .iter()
        .max_by_key(|(l, v)| (**v, l.len(), *l))
        .map(|(l, v)| (*l, *v))?;
    // Caso 1: una línea dominante repetida >= 6 veces (bucles con contador en la línea siguiente).
    if max_veces >= 6 && distintas * 4 <= todas.len() && max_veces * linea.len() * 3 >= t.len() {
        return Some(muestra(linea.as_bytes()));
    }
    // Caso 2: bloque cíclico de varias líneas repetidas (>= 4 veces cada una) que domina la ventana.
    let cubierto_ciclo: usize = cuenta
        .iter()
        .filter(|(_, v)| **v >= 4)
        .map(|(l, v)| l.len() * *v)
        .sum();
    (max_veces >= 4 && distintas * 3 <= todas.len() && cubierto_ciclo * 2 >= t.len())
        .then(|| muestra(linea.as_bytes()))
}

fn muestra(b: &[u8]) -> String {
    let s = String::from_utf8_lossy(b);
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    crate::tipos::cortar(&s, 160).to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detecta_un_razonamiento_en_bucle() {
        let previo = "Primero leo el error del compilador y veo qué préstamo falla. ".repeat(3);
        let unidad = "Wait, the borrow checker complains because `local_coop` is borrowed mutably in the \
                      loop. Let me think again about how to split the slice. ";
        let texto = format!("{previo}{}", unidad.repeat(12));
        let f = detectar(&texto).expect("bucle");
        assert!(f.contains("borrow"), "{f}");
    }

    #[test]
    fn el_codigo_parecido_no_es_bucle() {
        let mut codigo = String::new();
        for i in 0..200 {
            codigo.push_str(&format!(
                "            Op::Variante{i} => self.aplicar_{i}(&mut estado, valor + {i}),\n"
            ));
        }
        assert_eq!(detectar(&codigo), None);
        let texto: String = (0..80)
            .map(|i| {
                format!(
                    "Paso {i}: reviso el módulo {i} y compruebo su prueba número {}.\n",
                    i * 7
                )
            })
            .collect();
        assert_eq!(detectar(&texto), None);
    }

    #[test]
    fn detecta_lineas_repetidas_con_contador() {
        let mut t = String::from("Voy a compilar.\n");
        for i in 0..60 {
            t.push_str("Necesito revisar otra vez el préstamo de la sociedad antes de editar.\n");
            t.push_str(&format!("intento {i}\n"));
        }
        assert!(detectar(&t).is_some());
    }

    #[test]
    fn detecta_bloque_ciclico_en_cola_corta() {
        let mut t = "Texto normal inicial variado sobre la arquitectura del sistema.\n".repeat(120);
        for i in 0..10 {
            t.push_str("Wait, let me re-check the borrow on inner.events again.\n");
            t.push_str("Actually maybe splitting the struct fields helps here.\n");
            t.push_str("Hold on, let me inspect the signature one more time.\n");
            t.push_str(&format!("paso {i}\n"));
        }
        assert!(detectar(&t).is_some());
    }
}
