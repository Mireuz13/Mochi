//! Qué razonamiento de pasos anteriores se le devuelve al modelo en el historial nativo.
//!
//! Caso real (2026-12-12, `mdlite`): el motor cortó un borrador por largo y el harness lo reenvió tal cual. El modelo
//! lo copió letra por letra durante 37 pasos, con la frase de corte incluida, y en cada uno volvió a pedir `listar .`.
//! Subir la temperatura no lo saca de ahí: con varias copias en el contexto, la siguiente es casi segura.
//!
//! Segundo caso (2026-12-13, tareas reales): el 27 % de los razonamientos era copia de otro anterior. Los bucles no
//! siempre copian letra por letra («Estoy repitiendo, cambio de estrategia» y el mismo párrafo de siempre), así que se
//! mide qué parte está repetida y no si el texto es idéntico. Una copia suelta, en cambio, es sana: el modelo repasa su
//! plan justo antes de ejecutarlo. Ahí «haz algo distinto» sería un mal consejo, así que hacen falta dos seguidas o casi.
use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::motor::PasoHerramienta;

/// Frase con la que PolyStrata cierra un razonamiento que llegó a su tope (`REASONING_WRAP_UP` de `serve/server.py`).
const FRASE_DE_CORTE: &str = "I have thought about this long enough; time to give my answer.";
/// Parte copiada desde la que un razonamiento cuenta como repetido. No es un valor delicado: en 339 razonamientos reales
/// quita 98 con 0,5 y 88 con 0,8.
const COPIA: f64 = 0.6;
/// Dos copias sin escribir nada son un bucle si están a lo más a estos turnos. Medido el 2026-12-13: se conservan 82 de 93
/// copias del uso real y en 545 pruebas bajan de 94 a 60.
const CERCA: usize = 6;

/// Desde cuántos caracteres un razonamiento vuelve solo con su conclusión, y cuántos del final se conservan.
const LARGO: usize = 1000;
const FINAL: usize = 800;

/// Si el motor cerró ese razonamiento porque llegó a su tope.
pub fn cortado(razonamiento: &str) -> bool {
    razonamiento.trim_end().ends_with(FRASE_DE_CORTE)
}

/// El final de un razonamiento largo, desde el comienzo de un párrafo o de una frase: ahí está lo que decidió. El resto
/// son las vueltas que dio para llegar, y tenerlas a la vista lo invita a darlas de nuevo. `None` si ya es corto.
pub fn conclusion(razonamiento: &str) -> Option<&str> {
    let r = razonamiento.trim();
    let r = r.strip_suffix(FRASE_DE_CORTE).unwrap_or(r).trim_end();
    if r.chars().nth(LARGO).is_none() {
        return None;
    }
    let cola = &r[r.char_indices().nth_back(FINAL - 1).map_or(0, |(i, _)| i)..];
    let corte = ["\n\n", "\n", ". "]
        .iter()
        .find_map(|m| {
            cola.find(m)
                .filter(|i| *i < cola.len() / 2)
                .map(|i| i + m.len())
        })
        .or_else(|| cola.find(' '))
        .unwrap_or(0);
    Some(cola[corte..].trim_start())
}

/// Un turno del modelo, visto para decidir si su razonamiento se le devuelve.
pub struct Turno<'a> {
    pub razonamiento: &'a str,
    /// Dejó algo escrito en el proyecto.
    pub escribio: bool,
    /// Copia lo que ya pensó, no escribió nada y otro turno cercano hizo lo mismo.
    pub en_bucle: bool,
}

fn escribe(p: &PasoHerramienta) -> bool {
    !p.resultado.starts_with("ERROR:")
        && match p.nombre.as_str() {
            "escribir_archivo" | "editar_archivo" => true,
            "bash" => p.argumentos["comando"]
                .as_str()
                .is_some_and(crate::contexto::edita_codigo_por_bash),
            _ => false,
        }
}

/// Lo que el modelo ya pensó, en tramos de 8 palabras seguidas.
#[derive(Default)]
pub struct YaPensado(HashSet<u64>);

impl YaPensado {
    fn tramos(texto: &str) -> Vec<u64> {
        let palabras: Vec<String> = texto
            .split(|c: char| !c.is_alphanumeric())
            .filter(|p| !p.is_empty())
            .map(str::to_lowercase)
            .collect();
        let huella = |tramo: &[String]| {
            let mut h = DefaultHasher::new();
            tramo.hash(&mut h);
            h.finish()
        };
        palabras.windows(8).map(huella).collect()
    }

    pub fn agregar(&mut self, texto: &str) {
        self.0.extend(Self::tramos(texto));
    }

    /// Si la mayor parte del texto ya estaba, palabra por palabra. Una frase corta no cuenta: coincidir ahí no es copiar.
    pub fn es_copia(&self, texto: &str) -> bool {
        let tramos = Self::tramos(texto);
        let copiados = tramos.iter().filter(|t| self.0.contains(t)).count();
        tramos.len() >= 8 && copiados as f64 >= COPIA * tramos.len() as f64
    }
}

/// Decide si el razonamiento de un turno se reenvía. `Some(nota)` lo quita y agrega la nota al resultado de su última
/// herramienta. La nota no va en el razonamiento: ahí el modelo la toma como propia y la copia (medido 2026-12-12).
/// La decisión depende solo de ese turno y de los anteriores: no cambia después, así que no rompe la caché KV.
pub trait FiltroDeRazonamiento: Send + Sync {
    fn quitar(&self, turno: &Turno<'_>) -> Option<&'static str>;
}

/// Borrador cortado por el motor en un turno que no dejó nada escrito.
pub struct CortadoSinEscribir;

impl FiltroDeRazonamiento for CortadoSinEscribir {
    fn quitar(&self, t: &Turno<'_>) -> Option<&'static str> {
        (cortado(t.razonamiento) && !t.escribio).then_some(
            "Tu razonamiento se cortó por largo y este paso no escribió nada. No redactes código al pensar: \
             escríbelo directo con escribir_archivo, un archivo a la vez.",
        )
    }
}

/// Razonamiento que el modelo viene copiando sin avanzar.
pub struct CopiaEnBucle;

impl FiltroDeRazonamiento for CopiaEnBucle {
    fn quitar(&self, t: &Turno<'_>) -> Option<&'static str> {
        t.en_bucle.then_some(
            "Tu razonamiento de este paso fue casi idéntico al de uno anterior. Haz algo distinto.",
        )
    }
}

/// Aplica la cadena a los pasos del historial; el primer filtro que responde manda. Lo que nadie quita vuelve entero, o
/// solo con su conclusión si `resumir`. Devuelve cuántos turnos cambió.
pub fn filtrar(
    pasos: &mut [PasoHerramienta],
    cadena: &[&dyn FiltroDeRazonamiento],
    resumir: bool,
) -> usize {
    let mut ya = YaPensado::default();
    let mut ultima_copia: Option<usize> = None;
    let (mut cambiados, mut i, mut n) = (0, 0, 0);
    while i < pasos.len() {
        let lote = pasos[i].lote_id;
        let mut fin = i + 1;
        while lote.is_some() && fin < pasos.len() && pasos[fin].lote_id == lote {
            fin += 1;
        }
        n += 1;
        if let Some(original) = pasos[i].razonamiento.clone() {
            let escribio = pasos[i..fin].iter().any(escribe);
            let copia = !escribio && ya.es_copia(&original);
            let en_bucle = copia && ultima_copia.is_some_and(|u| n - u <= CERCA);
            if copia {
                ultima_copia = Some(n);
            }
            let turno = Turno {
                razonamiento: &original,
                escribio,
                en_bucle,
            };
            if let Some(nota) = cadena.iter().find_map(|f| f.quitar(&turno)) {
                for p in &mut pasos[i..fin] {
                    p.razonamiento = None;
                }
                pasos[fin - 1]
                    .resultado
                    .push_str(&format!("\n[harness] {nota}"));
                cambiados += 1;
            } else if resumir && let Some(corto) = conclusion(&original) {
                for p in &mut pasos[i..fin] {
                    p.razonamiento = Some(corto.to_owned());
                }
                cambiados += 1;
            }
            ya.agregar(&original);
        }
        i = fin;
    }
    cambiados
}

/// La cadena de producción.
pub fn cadena() -> [&'static dyn FiltroDeRazonamiento; 2] {
    [&CortadoSinEscribir, &CopiaEnBucle]
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn paso(lote: i64, nombre: &str, resultado: &str, razon: &str) -> PasoHerramienta {
        PasoHerramienta {
            id: lote + 1,
            nombre: nombre.into(),
            argumentos: serde_json::json!({}),
            resultado: resultado.into(),
            lote_id: Some(lote),
            razonamiento: Some(razon.into()),
            texto_asistente: None,
            aviso_previo: None,
            orden_argumentos: vec![],
        }
    }

    fn cortado() -> String {
        format!("{}\n\n{FRASE_DE_CORTE}", "fn render() {} ".repeat(60))
    }

    #[test]
    fn el_borrador_cortado_que_no_escribio_no_vuelve_al_modelo() {
        let mut p = vec![paso(1, "listar", "SPEC.md", &cortado())];
        assert_eq!(filtrar(&mut p, &cadena(), false), 1);
        assert_eq!(
            p[0].razonamiento, None,
            "ni el borrador ni la nota van como pensamiento del modelo"
        );
        assert!(
            p[0].resultado.starts_with("SPEC.md\n[harness] ")
                && p[0].resultado.contains("escribir_archivo")
        );
    }

    #[test]
    fn el_cortado_que_si_escribio_se_conserva_y_el_fallido_no() {
        let c = cortado();
        let mut ok = vec![
            paso(1, "bash", "ok", &c),
            paso(1, "escribir_archivo", "creado: a.rs", &c),
        ];
        assert_eq!(filtrar(&mut ok, &cadena(), false), 0);
        let mut mal = vec![paso(1, "editar_archivo", "ERROR: no calza", &c)];
        assert_eq!(filtrar(&mut mal, &cadena(), false), 1);
        let mut por_bash = vec![paso(1, "bash", "ok", &c)];
        por_bash[0].argumentos =
            serde_json::json!({"comando": "cat > src/main.rs <<'F'\nfn main() {}\nF"});
        assert_eq!(
            filtrar(&mut por_bash, &cadena(), false),
            0,
            "escribir por bash también es escribir"
        );
    }

    const PLAN: &str = "Faltan bibliotecas de Blender. Suelen estar en la misma carpeta del programa o en una carpeta \
                        lib. Voy a revisar dónde están; pueden estar en otra parte. Busco de forma más amplia.";
    const OTRO: &str = "Dejo esa búsqueda: sin Blender, escribo el modelo a mano en el archivo de la escena y lo pruebo \
                        con las pruebas del servidor antes de seguir con los estilos de la portada.";

    /// Filtra un turno por texto y devuelve a cuáles se les quitó el razonamiento.
    fn quitados(turnos: &[(&str, &str)]) -> Vec<usize> {
        let mut p: Vec<_> = turnos
            .iter()
            .zip((1..).step_by(2))
            .map(|((h, r), lote)| paso(lote, h, "ok", r))
            .collect();
        let n = filtrar(&mut p, &cadena(), false);
        let quitados: Vec<_> = (0..p.len())
            .filter(|i| p[*i].razonamiento.is_none())
            .collect();
        assert!(
            quitados
                .iter()
                .all(|i| p[*i].resultado.contains("Haz algo distinto"))
        );
        assert_eq!(n, quitados.len());
        quitados
    }

    #[test]
    fn el_bucle_se_corta_desde_la_segunda_copia_aunque_cambie_el_comienzo() {
        let variado = format!("Estoy repitiendo el mismo comando. Cambio de estrategia. {PLAN}");
        let corta = ("bash", "Run tests.");
        let turnos = [
            ("bash", PLAN),
            ("bash", PLAN),
            ("bash", &variado),
            ("leer_archivo", PLAN),
            ("bash", OTRO),
            corta,
            corta,
            corta,
        ];
        assert_eq!(quitados(&turnos), [2, 3]);
    }

    #[test]
    fn repasar_el_plan_antes_de_actuar_no_es_un_bucle() {
        // Caso real (2026-12-13): repasó el plan, hizo tres ediciones correctas y el harness le pidió «algo distinto».
        assert!(
            quitados(&[
                ("bash", PLAN),
                ("editar_archivo", PLAN),
                ("editar_archivo", PLAN),
                ("bash", PLAN)
            ])
            .is_empty()
        );
        // Dos copias muy separadas tampoco.
        let mut lejos = vec![("bash", PLAN), ("bash", PLAN)];
        lejos.extend([("bash", "Sigo."); CERCA]);
        lejos.push(("bash", PLAN));
        assert!(quitados(&lejos).is_empty());
        lejos.remove(2);
        assert_eq!(quitados(&lejos), [lejos.len() - 1]);
    }

    #[test]
    fn de_un_razonamiento_largo_vuelve_la_conclusion() {
        assert_eq!(conclusion("Corto y al grano."), None);
        let vueltas = "Espera, quizá el puerto está ocupado y por eso falla la prueba. ".repeat(20);
        let decide =
            "Decisión: cambio el puerto a uno libre y vuelvo a correr las pruebas. ".repeat(8);
        let r = format!("{vueltas}\n\n{decide}\n{FRASE_DE_CORTE}\n");
        assert_eq!(
            conclusion(&r),
            Some(decide.trim()),
            "parte en el párrafo y sin la frase de corte"
        );
        // Sin párrafos parte en una frase; sin espacios ni puntos no se rompe, tampoco con letras de varios bytes.
        let seguido = conclusion(&vueltas).unwrap();
        assert!(
            seguido.starts_with("Espera, quizá") && seguido.chars().count() <= FINAL,
            "{seguido}"
        );
        assert_eq!(
            conclusion(&"ñ".repeat(3000)).unwrap().chars().count(),
            FINAL
        );

        let largo = format!("{vueltas}\n\n{decide}");
        let mut p = vec![
            paso(1, "bash", "ok", &largo),
            paso(1, "bash", "ok", &largo),
            paso(3, "bash", "ok", "Sigo."),
        ];
        assert_eq!(filtrar(&mut p, &cadena(), true), 1);
        let quedan: Vec<_> = p
            .iter()
            .map(|x| (x.razonamiento.as_deref(), x.resultado.as_str()))
            .collect();
        assert_eq!(
            quedan,
            [
                (Some(decide.trim()), "ok"),
                (Some(decide.trim()), "ok"),
                (Some("Sigo."), "ok")
            ]
        );
    }

    /// Agregar pasos no cambia lo ya enviado: si cambiara, cada turno releería todo el historial.
    #[test]
    fn lo_ya_enviado_no_cambia_al_crecer_el_historial() {
        let c = cortado();
        let base: Vec<_> = (0..6)
            .map(|k| {
                paso(
                    k * 2 + 1,
                    if k % 3 == 2 {
                        "escribir_archivo"
                    } else {
                        "listar"
                    },
                    "ok",
                    &c,
                )
            })
            .collect();
        let vista = |n: usize, resumir: bool| {
            let mut v = base[..n].to_vec();
            filtrar(&mut v, &cadena(), resumir);
            v.into_iter()
                .map(|p| (p.razonamiento, p.resultado))
                .collect::<Vec<_>>()
        };
        for n in 1..base.len() {
            for resumir in [false, true] {
                assert_eq!(vista(n, resumir)[..], vista(n + 1, resumir)[..n]);
            }
        }
    }
}
