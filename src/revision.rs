//! Revisión al cerrar, con ojos frescos: el mismo modelo, sin la conversación, compara lo que se pidió con los archivos como
//! quedaron. Lo que anota vuelve a quien hizo el trabajo, que lo comprueba y lo corrige; y se revisa otra vez mientras haya
//! cambios. De 138 tareas cerradas con sus propias pruebas en verde, 30 tenían fallas (2026-12-14).

use crate::aprendizaje::fallas;
use crate::guardias::{CompuertaCierre, ContextoCierre, FuturoLocal, RechazoCierre};
use crate::motor::FabricaMotores;
use crate::tipos::cortar;
use anyhow::Result;
use serde_json::{Value, json};
use std::{collections::HashMap, sync::Arc, time::Duration};

/// Vueltas como máximo. El ciclo termina antes: cuando la revisión no anota nada, o lo anotado no llevó a ningún cambio.
///
/// La primera revisión es abierta; las siguientes solo comprueban lo anotado. Con todas abiertas el revisor seguía encontrando
/// detalles, y en la cuarta vuelta pedía lo contrario que en la tercera: 13 minutos en vez de 4 (2026-12-14).
const VUELTAS_MAX: usize = 3;
/// Un archivo de hasta este tamaño va entero; de uno mayor, solo lo que cambió y su alrededor.
const ENTERO_MAX: usize = 40_000;
/// Todo lo que recibe el revisor de los archivos.
const ARCHIVOS_MAX: usize = 120_000;
/// Líneas alrededor de cada cambio en un archivo grande.
const ALREDEDOR: usize = 30;
const SIN_FALLAS: &str = "SIN FALLAS";

pub struct CompuertaRevision {
    fabrica: Arc<dyn FabricaMotores>,
}

impl CompuertaRevision {
    pub fn nueva(fabrica: Arc<dyn FabricaMotores>) -> Self {
        Self { fabrica }
    }
}

impl CompuertaCierre for CompuertaRevision {
    fn nombre(&self) -> &'static str {
        "revision"
    }

    fn evaluar<'a>(
        &'a self,
        ctx: &'a ContextoCierre<'a>,
    ) -> FuturoLocal<'a, Option<RechazoCierre>> {
        Box::pin(async move {
            if !crate::mejoras::activa("revision")
                || !ctx.perfil.bash
                || ctx.tarea.max_pasos <= crate::contexto::TOPE_FIJO
                || crate::contexto::rechazos_de(ctx.db, &ctx.tarea.id, "revision")? >= VUELTAS_MAX
                || crate::contexto::solo_queda_cerrar(ctx.db, ctx.tarea)?
            {
                return Ok(None);
            }
            let mut pasos = ctx.db.ultimos_pasos(&ctx.tarea.id, 500)?;
            pasos.reverse();
            let anterior = ultima_revision(ctx)?;
            let recientes: Vec<_> = pasos.iter().filter(|e| e.id > anterior).cloned().collect();
            if crate::contexto::archivos_cambiados(&recientes).is_empty() {
                return Ok(None);
            }
            let archivos =
                archivos_como_quedaron(ctx, &crate::contexto::archivos_cambiados(&pasos))?;
            if archivos.is_empty() {
                return Ok(None);
            }
            // La revisión ayuda, no bloquea: si nadie responde o el tiempo se acaba, la tarea cierra como cerraba antes.
            let queda = (ctx.tarea.limite - crate::tipos::ahora() - 60)
                .clamp(1, crate::revisores::PLAZO_TOTAL_S) as u64;
            let respuesta = match tokio::time::timeout(
                Duration::from_secs(queda),
                self.preguntar(ctx, &archivos),
            )
            .await
            {
                Ok(Ok(respuesta)) => respuesta,
                fallo => {
                    let error = fallo.map_or_else(
                        |_| "se acabó el tiempo".to_owned(),
                        |r| r.map_or_else(|e| format!("{e:#}"), |_| String::new()),
                    );
                    let registro = json!({"quien": "nadie", "respuesta": "", "fallas": false, "error": cortar(&error, 300)});
                    ctx.db.registrar_evento_tarea(
                        &ctx.tarea.sesion,
                        &ctx.tarea.id,
                        "revision",
                        &registro.to_string(),
                    )?;
                    return Ok(None);
                }
            };
            if !encontro_fallas(&respuesta)
                || crate::contexto::solo_queda_cerrar(ctx.db, ctx.tarea)?
            {
                return Ok(None);
            }
            Ok(Some(
                RechazoCierre::nuevo(format!(
                    "alguien que no vio cómo lo hiciste comparó lo que te pidieron con los archivos, y anotó esto:\n\n{respuesta}\n\n\
                     Puede equivocarse: reproduce cada punto antes de tocar nada. Corrige los que sean ciertos, vuelve a probar y \
                     entrega tu respuesta final completa. Si ninguno lo es, repítela."
                ))
                .con_campo("revision", json!(true)),
            ))
        })
    }
}

impl CompuertaRevision {
    /// Lo que respondió el primer revisor que atendió, o nada. Cada intento queda anotado.
    async fn preguntar(&self, ctx: &ContextoCierre<'_>, archivos: &str) -> Result<String> {
        let trabajo = pedido_de_revision(ctx, archivos)?;
        let modelo = crate::experiencia::modelo_de(
            ctx.db
                .linaje(&ctx.perfil.id)?
                .iter()
                .find_map(|p| p.motor.as_ref()),
        );
        let privada =
            crate::revisores::por_que_es_privado(ctx.db, ctx.tarea, &ctx.perfil.proyecto)?
                .is_some();
        let hechas = revisiones_hechas(ctx)?;
        let mut turno = Vec::new();
        for revisor in crate::revisores::para(ctx, &self.fabrica, &trabajo)? {
            turno.push(revisor.nombre());
            let pedido = format!("{trabajo}\n\n{}", encargo(&hechas, &turno));
            let inicio = std::time::Instant::now();
            let (texto, error) = match revisor.revisar(&pedido).await {
                Ok(texto) => (cortar(texto.trim(), 6000).to_owned(), None),
                Err(e) => (
                    String::new(),
                    Some(cortar(&format!("{e:#}"), 300).to_owned()),
                ),
            };
            let hay_fallas = encontro_fallas(&texto);
            let registro = json!({"quien": revisor.nombre(), "respuesta": texto, "fallas": hay_fallas,
                                  "segundos": inicio.elapsed().as_secs(), "error": error, "modelo": modelo, "privada": privada,
                                  "reglas": if hay_fallas { vec![] } else { fallas::reglas(&texto) }});
            ctx.db.registrar_evento_tarea(
                &ctx.tarea.sesion,
                &ctx.tarea.id,
                "revision",
                &registro.to_string(),
            )?;
            if error.is_none() {
                return Ok(texto);
            }
        }
        Ok(String::new())
    }
}

/// Una revisión que sí se hizo: quién, y su lista si anotó fallas.
struct Hecha {
    quien: String,
    lista: Option<String>,
}

/// Lo que se le pide al último de `turno`, que son los revisores en orden de preferencia hasta él. Comprueba lo anotado si la
/// revisión completa ya la hizo él o uno mejor. Si la hizo el de respaldo, porque el preferido no respondía, al volver la hace él:
/// comprobando solo la lista del otro, dio por bueno un `csvq` al que le fallaban cinco comprobaciones (2026-12-14).
fn encargo(hechas: &[Hecha], turno: &[String]) -> String {
    let ya_hubo_completa = hechas.iter().any(|h| turno.contains(&h.quien));
    match hechas.iter().find_map(|h| h.lista.as_ref()) {
        Some(lista) if ya_hubo_completa => {
            let reglas = if crate::mejoras::activa("recordar_fallas") {
                fallas::encargo()
            } else {
                String::new()
            };
            format!("# Las fallas que se anotaron\n\n{lista}\n\n{COMPROBAR}{reglas}")
        }
        _ => REVISAR.to_owned(),
    }
}

/// ¿La respuesta trae fallas? «SIN FALLAS» cuenta si abre la respuesta o si ocupa una línea entera: el modelo local explica primero y
/// lo dice al final. Nombrado dentro de una frase no cuenta.
fn encontro_fallas(respuesta: &str) -> bool {
    let limpia = |l: &str| {
        l.trim_matches(|c: char| !c.is_alphanumeric())
            .to_uppercase()
    };
    let todo = limpia(respuesta);
    !todo.is_empty()
        && !todo.starts_with(SIN_FALLAS)
        && !respuesta.lines().any(|l| limpia(l) == SIN_FALLAS)
}

/// Dónde quedó la última revisión que anotó algo: lo cambiado después es lo que falta mirar.
fn ultima_revision(ctx: &ContextoCierre<'_>) -> Result<i64> {
    Ok(ctx
        .db
        .recientes_tarea(&ctx.tarea.id, "cierre_sin_comprobar", 32)?
        .into_iter()
        .find(|e| serde_json::from_str::<Value>(&e.contenido).is_ok_and(|v| v["revision"] == true))
        .map_or(0, |e| e.id))
}

/// Las revisiones de esta tarea que sí se hicieron, de la última a la primera.
fn revisiones_hechas(ctx: &ContextoCierre<'_>) -> Result<Vec<Hecha>> {
    Ok(ctx
        .db
        .recientes_tarea(&ctx.tarea.id, "revision", 16)?
        .iter()
        .filter_map(|e| serde_json::from_str::<Value>(&e.contenido).ok())
        .filter(|v| v["error"].is_null())
        .map(|v| Hecha {
            quien: v["quien"].as_str().unwrap_or_default().to_owned(),
            lista: v["respuesta"]
                .as_str()
                .filter(|_| v["fallas"] == true)
                .map(str::to_owned),
        })
        .collect())
}

const REVISAR: &str = "# Qué hacer\n\n\
    Busca qué no cumple el pedido. Toma cada requisito, uno por uno, y sigue el código que lo resuelve con un caso concreto, \
    incluidos los casos límite y las entradas que el autor no probó. No des nada por bueno porque tenga pruebas: las escribió la \
    misma persona.\n\n\
    Anota solo fallas reales, que se puedan mostrar con una entrada y un resultado. Nada de estilo, ni mejoras, ni dudas. Del resto \
    del proyecto no ves nada: lo que dependa de un archivo que no está aquí no es una falla.\n\n\
    Responde con una lista de cinco como máximo, de la más grave a la más leve. Por cada una: archivo y línea, con qué entrada se \
    ve, qué pasa y qué debería pasar. Si no encuentras ninguna, responde solo: SIN FALLAS.";

const COMPROBAR: &str = "# Qué hacer\n\n\
    Esa lista salió de una revisión completa, y la persona dice que ya corrigió lo que era cierto. Toma cada falla, una por una, y \
    sigue el código con la entrada que describe: ¿ahora pasa lo que debía pasar? Mira también si al corregir se rompió algo que el \
    pedido exige.\n\n\
    Anota solo las que siguen ocurriendo y lo que se haya roto: archivo y línea, con qué entrada se ve, qué pasa y qué debería \
    pasar. Si una de la lista no era una falla, porque el pedido no la exige, déjala fuera. No busques nada más: la revisión \
    completa ya se hizo. Si todo quedó bien, responde solo: SIN FALLAS.";

/// Lo que recibe quien revisa: lo que se pidió y los archivos. Al final va su encargo.
fn pedido_de_revision(ctx: &ContextoCierre<'_>, archivos: &str) -> Result<String> {
    let objetivo = &ctx.tarea.objetivo;
    let spec = crate::contexto::especificacion_del_proyecto(&ctx.perfil.proyecto)
        .map(|(nombre, texto)| format!("\n\n{nombre}:\n\n{texto}"))
        .unwrap_or_default();
    // «Haz lo mismo con el otro» no se entiende sin lo que se pidió antes.
    let antes: String = ctx
        .db
        .pedidos_anteriores(ctx.tarea, 3)?
        .iter()
        .map(|p| format!("\n- {}", cortar(p, 600).replace('\n', " ")))
        .collect();
    let antes = if antes.is_empty() {
        antes
    } else {
        format!(
            "\n\nPara entender ese pedido, lo que le habían pedido antes en la misma conversación. Ya se entregó, no lo revises:{antes}"
        )
    };
    Ok(format!(
        "Vas a revisar un trabajo que hizo otra persona. No viste cómo lo hizo: solo tienes lo que le pidieron y los archivos \
         como quedaron.\n\n# Lo que le pidieron\n\n{objetivo}{spec}{antes}\n\n# Los archivos\n\n{archivos}"
    ))
}

/// Los archivos cambiados, con sus números de línea. De los grandes va lo que cambió respecto de como estaban al empezar.
fn archivos_como_quedaron(ctx: &ContextoCierre<'_>, rutas: &[String]) -> Result<String> {
    let (mut partes, mut no_caben) = (Vec::<String>::new(), Vec::<String>::new());
    let mut total = 0;
    for (real, nombre) in crate::contexto::que_siguen_en(&ctx.perfil.proyecto, rutas)? {
        let Ok(texto) = std::fs::read_to_string(&real) else {
            continue;
        };
        let antes = crate::checkpoints::primera_version(ctx.db, &ctx.tarea.id, &nombre)?;
        if antes.is_some() && !partes.iter().any(|p| p == MARCAS) {
            partes.insert(0, MARCAS.to_owned());
        }
        let parte = como_quedo(&nombre, antes.as_deref(), &texto);
        if total + parte.len() > ARCHIVOS_MAX {
            no_caben.push(nombre);
            continue;
        }
        total += parte.len();
        partes.push(parte);
    }
    if !no_caben.is_empty() {
        partes.push(format!(
            "(Estos también cambiaron, pero no caben aquí: {}. No los viste: no digas que faltan.)",
            no_caben.join(", ")
        ));
    }
    Ok(partes.join("\n\n"))
}

/// Sin esto el revisor anotaba fallas de lo que ya estaba, y el modelo salía a corregir lo que nadie pidió: 12 de los 18 minutos de
/// un turno que cambiaba tres líneas (2026-12-14).
const MARCAS: &str = "Un `+` antes del número marca las líneas que escribió o cambió ahora. Las demás ya estaban y no son parte de este \
    trabajo: de ellas anota solo lo que el pedido nombra o lo que el cambio rompió.";

/// Un archivo con sus números de línea, y marcado lo que es de esta tarea. `antes` es `None` si es nuevo, o si lo cambió un comando y no
/// se sabe cómo estaba: ahí no hay nada que distinguir. De uno grande va solo lo que cambió y su alrededor.
fn como_quedo(nombre: &str, antes: Option<&str>, texto: &str) -> String {
    let nueva = lineas_nuevas(antes.unwrap_or_default(), texto);
    let marca = |i: usize| if antes.is_some() && nueva[i] { "+" } else { "" };
    if texto.len() <= ENTERO_MAX {
        return format!("=== {nombre} ===\n{}", numeradas(texto, |_| true, marca));
    }
    let mut cerca = vec![false; nueva.len()];
    for i in (0..nueva.len()).filter(|&i| nueva[i]) {
        let hasta = (i + ALREDEDOR + 1).min(cerca.len());
        cerca[i.saturating_sub(ALREDEDOR)..hasta].fill(true);
    }
    format!(
        "=== {nombre} (solo lo que cambió y su alrededor) ===\n{}",
        numeradas(texto, |i| cerca[i], marca)
    )
}

/// Qué líneas de `texto` no estaban en `antes`. El comienzo y el final en común se apartan primero: un `}` de más no marca otro igual
/// que está lejos del cambio.
fn lineas_nuevas(antes: &str, texto: &str) -> Vec<bool> {
    let (a, b): (Vec<&str>, Vec<&str>) = (antes.lines().collect(), texto.lines().collect());
    let ini = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let fin = a[ini..]
        .iter()
        .rev()
        .zip(b[ini..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let mut quedan = HashMap::<&str, usize>::new();
    for linea in &a[ini..a.len() - fin] {
        *quedan.entry(linea).or_default() += 1;
    }
    let mut nueva = vec![false; b.len()];
    for i in ini..b.len() - fin {
        match quedan.get_mut(b[i]) {
            Some(n) if *n > 0 => *n -= 1,
            _ => nueva[i] = true,
        }
    }
    nueva
}

/// Las líneas que pide `va`, numeradas y con su marca; un «…» señala cada salto.
fn numeradas(
    texto: &str,
    va: impl Fn(usize) -> bool,
    marca: impl Fn(usize) -> &'static str,
) -> String {
    let mut salida = String::new();
    let mut salto = false;
    for (i, linea) in texto.lines().enumerate() {
        if va(i) {
            salida.push_str(&format!("{}{}\t{linea}\n", marca(i), i + 1));
            salto = false;
        } else if !salto {
            salida.push_str("…\n");
            salto = true;
        }
    }
    salida
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_preferido_hace_su_revision_completa_aunque_el_de_respaldo_haya_revisado_antes() {
        let hecha = |quien: &str, lista: Option<&str>| Hecha {
            quien: quien.into(),
            lista: lista.map(str::to_owned),
        };
        let turno = |t: &[&str]| t.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let completa = |hechas: &[Hecha], t: &[&str]| encargo(hechas, &turno(t)) == REVISAR;
        assert!(completa(&[], &["ember"]) && completa(&[], &["ember", "local"]));
        // El local revisó porque ember no respondía: al volver, ember parte de cero, y después ya comprueba lo suyo.
        assert!(completa(&[hecha("local", Some("1. a"))], &["ember"]));
        let despues = [hecha("ember", Some("1. b")), hecha("local", Some("1. a"))];
        let e = encargo(&despues, &turno(&["ember"]));
        assert!(
            e.contains("1. b") && !e.contains("1. a") && e.contains("No busques nada más"),
            "{e}"
        );
        // Si ember ya hizo la completa y ahora no responde, el local solo comprueba: con otra lista suya no se termina nunca.
        assert!(!completa(
            &[hecha("ember", Some("1. b"))],
            &["ember", "local"]
        ));
        assert!(!completa(&[hecha("local", Some("1. a"))], &["local"]));
    }

    #[test]
    fn sin_fallas_cuenta_si_abre_la_respuesta_o_va_solo_en_una_linea() {
        assert!(
            !encontro_fallas("SIN FALLAS")
                && !encontro_fallas("Sin fallas.")
                && !encontro_fallas("**SIN FALLAS**\n\n(Verificado: …)")
                && !encontro_fallas("  ")
        );
        assert!(!encontro_fallas(
            "1. El corte: corregido.\n2. El límite: corregido.\n\n**SIN FALLAS**.\nse_cae: aguanta un corte"
        ));
        assert!(encontro_fallas(
            "1. a.rs:3 falla con 0.\n\nLo demás, SIN FALLAS."
        ));
    }

    #[test]
    fn de_un_archivo_grande_va_solo_lo_que_cambio() {
        let antes: String = (0..5000).map(|i| format!("linea {i}\n")).collect();
        let ahora = antes.replace("linea 2500\n", "linea 2500 corregida\n");
        let texto = como_quedo("a.txt", Some(&antes), &ahora);
        assert!(
            texto.contains("\n2500\tlinea 2499\n+2501\tlinea 2500 corregida\n2502\t"),
            "{texto}"
        );
        assert!(
            texto.contains("=\n…\n2471\tlinea 2470\n") && texto.ends_with("2531\tlinea 2530\n…\n"),
            "{texto}"
        );
    }

    #[test]
    fn de_un_archivo_que_ya_estaba_se_marca_solo_lo_nuevo() {
        let antes = "fn a() {\n}\n\nfn b() {\n}\n\nfn c() {\n}\n";
        let ahora = "fn a() {\n}\n\nfn b() {\n    x();\n    if y {\n    }\n}\n\nfn c() {\n}\n";
        let esperado = "=== a.rs ===\n1\tfn a() {\n2\t}\n3\t\n4\tfn b() {\n+5\t    x();\n+6\t    if y {\n+7\t    }\n8\t}\n9\t\n10\tfn c() {\n11\t}\n";
        assert_eq!(como_quedo("a.rs", Some(antes), ahora), esperado);
        // En uno nuevo no hay nada que distinguir.
        assert_eq!(
            como_quedo("a.rs", None, "a\nb\n"),
            "=== a.rs ===\n1\ta\n2\tb\n"
        );
        // Borrar no marca nada, y un archivo vacío no falla.
        assert_eq!(lineas_nuevas("a\nb\nc\n", "a\nc\n"), [false, false]);
        assert!(lineas_nuevas("a\n", "").is_empty() && lineas_nuevas("a\na\n", "a\n") == [false]);
    }
}
