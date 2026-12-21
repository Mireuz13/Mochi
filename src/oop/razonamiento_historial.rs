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

/// Si el último paso de `pasos` fue un razonamiento que el motor cortó por su tope sin que el paso escribiera nada.
pub fn ultimo_cortado_sin_escribir(pasos: &[PasoHerramienta]) -> bool {
    let Some(ultimo) = pasos.last() else {
        return false;
    };
    let inicio = match ultimo.lote_id {
        Some(l) => pasos
            .iter()
            .rposition(|p| p.lote_id != Some(l))
            .map_or(0, |i| i + 1),
        None => pasos.len() - 1,
    };
    let lote = &pasos[inicio..];
    lote.iter()
        .find_map(|p| p.razonamiento.as_deref())
        .is_some_and(cortado)
        && !lote.iter().any(escribe)
}

/// Caracteres por token del razonamiento, medido en Pampa (19-12): los cortados a 3.072 tokens median ~12.000.
const CARACTERES_POR_TOKEN: f64 = 3.9;
/// Razonamientos terminados solos que hacen falta para estimar, y cuántos de los últimos se miran.
const MUESTRAS_MIN: usize = 8;
const MUESTRAS_MAX: usize = 32;
/// Límites del tope adaptativo, en tokens: el piso es el del esfuerzo «low» y el techo el tope fijo de hoy.
const TOPE_PISO: f64 = 1024.0;
const TOPE_TECHO: f64 = 3072.0;

/// Tope de razonamiento para el próximo paso, a partir del largo de los razonamientos que el modelo terminó solo:
/// mediana + 4·(1,4826·MAD), entre 1.024 y 3.072 tokens. Es el estimador del plazo de retransmisión de TCP (Jacobson
/// 1988, RFC 6298: SRTT + 4·RTTVAR), que acota la espera por lo que suele tardar y no por el peor caso, con media y
/// desvío cambiados por mediana y desviación absoluta mediana (Hampel 1974; Rousseeuw y Croux 1993: 1,4826·MAD estima
/// σ en una normal y no se mueve con hasta la mitad de valores atípicos). Los pasos sin razonamiento no cuentan.
///
/// Por qué: en Pampa (19-12) el largo era bimodal. De 486 razonamientos que terminaron solos, el 99 % midió menos de
/// 600 tokens y solo 3 más de 2.000; otros 19 llegaron al tope de 3.072 (~50 s cada uno). De esos 22 largos, 21 pasos
/// no escribieron nada. Pensar más no ayudó: con presupuesto acotado no pensar rinde igual o mejor (Ma et al. 2025,
/// arXiv 2504.09858) y las cadenas más cortas aciertan más (Hassid et al. 2025, arXiv 2505.17813). Con media + 4σ,
/// esos pocos largos que terminaban solos justo bajo el tope inflaban el desvío y el tope quedaba en 3.072: en la
/// corrida de Colab del 20-12 («rama»), 3.072 casi todo el turno. En las cuatro corridas guardadas del 19 y 20-12, de
/// 39 pasos con más de 1.024 tokens de razonamiento solo 2 escribieron código.
/// `None` con menos de 8 muestras: se queda el tope de siempre.
pub fn tope_adaptativo<'a>(razonamientos: impl IntoIterator<Item = &'a str>) -> Option<u32> {
    let largos: Vec<f64> = razonamientos
        .into_iter()
        .filter(|r| !r.trim().is_empty() && !cortado(r))
        .map(|r| r.chars().count() as f64 / CARACTERES_POR_TOKEN)
        .collect();
    let largos = &largos[largos.len().saturating_sub(MUESTRAS_MAX)..];
    if largos.len() < MUESTRAS_MIN {
        return None;
    }
    let mediana = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    };
    let med = mediana(&mut largos.to_vec());
    let mad = mediana(&mut largos.iter().map(|x| (x - med).abs()).collect());
    Some(
        (med + 4.0 * 1.4826 * mad)
            .clamp(TOPE_PISO, TOPE_TECHO)
            .round() as u32,
    )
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
    fn el_tope_adaptativo_sigue_lo_que_el_modelo_suele_pensar() {
        let corto = "x".repeat(400); // ~100 tokens
        assert_eq!(
            tope_adaptativo(vec![corto.as_str(); 7]),
            None,
            "pocas muestras"
        );
        assert_eq!(tope_adaptativo(vec![corto.as_str(); 8]), Some(1024), "piso");
        // Los cortados no cuentan: miden el tope y no lo que el modelo necesitaba.
        let c = cortado();
        let mut con_cortes = vec![corto.as_str(); 8];
        con_cortes.extend([c.as_str(); 5]);
        assert_eq!(tope_adaptativo(con_cortes), Some(1024));
        // Unos pocos largos que terminaron solos no suben el tope (con media + 4σ lo llevaban al techo)...
        let largo = "x".repeat(8000);
        let mut pocos = vec![corto.as_str(); 6];
        pocos.extend([largo.as_str(); 2]);
        assert_eq!(tope_adaptativo(pocos), Some(1024));
        // ...ni cuentan los pasos sin razonamiento.
        let mut vacios = vec![""; 20];
        vacios.extend([corto.as_str(); 7]);
        assert_eq!(tope_adaptativo(vacios), None, "los vacíos no son muestras");
        // Un modelo que piensa largo de verdad sube el tope, hasta el de siempre.
        let medio = "x".repeat(6000); // ~1.540 tokens
        let mut variado = vec![medio.as_str(); 5];
        variado.extend([corto.as_str(); 3]);
        let t = tope_adaptativo(variado).unwrap();
        assert!(t > 1500 && t <= 3072, "{t}");
        let muy_largo = "x".repeat(13_000);
        assert_eq!(
            tope_adaptativo(vec![muy_largo.as_str(); 8]),
            Some(3072),
            "techo"
        );
    }

    #[test]
    fn el_ultimo_cortado_sin_escribir_mira_solo_el_ultimo_lote() {
        let c = cortado();
        assert!(!ultimo_cortado_sin_escribir(&[]));
        assert!(ultimo_cortado_sin_escribir(&[
            paso(1, "listar", "x", "corto"),
            paso(2, "leer_archivo", "x", &c),
            paso(2, "listar", "x", &c),
        ]));
        assert!(
            !ultimo_cortado_sin_escribir(&[
                paso(1, "listar", "x", &c),
                paso(2, "listar", "x", "corto")
            ]),
            "un corte anterior ya no cuenta"
        );
        assert!(
            !ultimo_cortado_sin_escribir(&[
                paso(2, "listar", "x", &c),
                paso(2, "escribir_archivo", "creado: a", &c)
            ]),
            "el lote escribió"
        );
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
