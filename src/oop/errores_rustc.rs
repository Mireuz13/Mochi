//! `errores_con_causa`: los errores de `cargo check` con las líneas que los explican.
//!
//! El formato corto de cargo da una línea por error y deja fuera lo que rustc señala en otras: dónde se usa `self`
//! dentro del hilo, dónde se tomó el préstamo, o «usa `!` para invocar la macro». Con Glimmer, un `cannot move out of
//! self` tuvo parado a SocioNet 20 pasos por un `self.grid` que estaba 50 líneas más abajo; con Qwen4, un `eprintln(`
//! sin `!` costó 23, siete de ellos repitiendo el mismo chequeo corto. En las trazas guardadas hay 258 tramos distintos
//! sin compilar (sin contar copias de una misma corrida): 1.202 pasos y 2,2 horas.
//!
//! Además cargo guarda los mensajes como los pidió quien compiló primero: tras el chequeo corto del harness, el `cargo
//! check` del modelo también le mostraba las advertencias resumidas. Pidiéndolos en JSON quedan guardados completos.

use crate::tipos::cortar;
use crate::trabajador::DiagnosticoTrasEdicion;
use serde::Deserialize;
use std::{cmp::Reverse, collections::HashSet, path::Path, time::Duration};
use tokio::process::Command;

/// Errores que se muestran.
const ERRORES_MAX: usize = 6;
/// Todo el aviso, en bytes. Las líneas de los errores van siempre; los detalles, mientras quepan.
const TEXTO_MAX: usize = 2_600;
/// Caracteres de código por línea.
const CODIGO_MAX: usize = 160;
/// Líneas del código que se muestran por error, además de la suya.
const SENALES_MAX: usize = 3;
/// Lo que se lee de cargo: cada mensaje trae la explicación larga de su código (2 a 6 KB).
const SALIDA_MAX: usize = 4 * 1024 * 1024;

#[derive(Deserialize)]
struct Linea {
    message: Mensaje,
}

#[derive(Deserialize)]
struct Mensaje {
    message: String,
    code: Option<Codigo>,
    level: String,
    #[serde(default)]
    spans: Vec<Tramo>,
    #[serde(default)]
    children: Vec<Mensaje>,
}

#[derive(Deserialize)]
struct Codigo {
    code: String,
}

#[derive(Deserialize)]
struct Tramo {
    file_name: String,
    line_start: usize,
    line_end: usize,
    column_start: usize,
    column_end: usize,
    is_primary: bool,
    label: Option<String>,
    suggested_replacement: Option<String>,
    #[serde(default)]
    text: Vec<Texto>,
    expansion: Option<Box<Expansion>>,
}

#[derive(Deserialize)]
struct Texto {
    text: String,
}

/// De dónde salió un tramo que está dentro de una macro.
#[derive(Deserialize)]
struct Expansion {
    span: Tramo,
}

impl Tramo {
    /// Dónde se ve en el proyecto: lo que está dentro de una macro de otra biblioteca apunta a donde se la llamó.
    fn en_el_proyecto(&self) -> Option<&Self> {
        let mut tramo = self;
        while tramo.file_name.starts_with(['/', '<']) {
            tramo = &tramo.expansion.as_ref()?.span;
        }
        Some(tramo)
    }

    fn codigo(&self) -> String {
        self.text
            .first()
            .map(|t| alrededor(&t.text, self.column_start))
            .unwrap_or_default()
    }

    fn misma_linea(&self, otro: &Self) -> bool {
        self.line_start == otro.line_start && self.file_name == otro.file_name
    }

    /// Lo que señala dentro de su línea; vacío si abarca varias.
    fn trozo(&self) -> String {
        let (desde, hasta) = (self.column_start.max(1) - 1, self.column_end.max(1) - 1);
        match self.text.first() {
            Some(t) if self.line_start == self.line_end => {
                t.text.chars().take(hasta).skip(desde).collect()
            }
            _ => String::new(),
        }
    }

    /// «línea 247», con el archivo si no es el del error.
    fn lugar(&self, del_error: &Self) -> String {
        if self.file_name == del_error.file_name {
            format!("línea {}", self.line_start)
        } else {
            format!("{}:{}", self.file_name, self.line_start)
        }
    }
}

impl Mensaje {
    /// La línea como quedaría con lo que sugiere rustc. Si da varias alternativas para el mismo lugar, la primera.
    fn sugerencia(&self, del_error: &Tramo) -> Option<String> {
        let mut partes: Vec<&Tramo> = Vec::new();
        for t in &self.spans {
            let nueva = t.suggested_replacement.is_some()
                && t.line_start == t.line_end
                && !t.file_name.starts_with(['/', '<'])
                && partes.first().is_none_or(|p| p.misma_linea(t))
                && partes
                    .iter()
                    .all(|p| p.column_start != t.column_start && !se_pisan(p, t));
            if nueva {
                partes.push(t);
            }
        }
        let lugar = partes.first()?.lugar(del_error);
        let mut linea: Vec<char> = partes[0]
            .text
            .first()
            .map(|t| t.text.chars().collect())
            .unwrap_or_default();
        partes.sort_by_key(|t| Reverse(t.column_start));
        for t in &partes {
            let hasta = t.column_end.saturating_sub(1).min(linea.len());
            let desde = t.column_start.saturating_sub(1).min(hasta);
            let nuevo = t.suggested_replacement.as_deref().unwrap_or_default();
            linea.splice(desde..hasta, nuevo.chars());
        }
        let columna = partes.last()?.column_start;
        let texto: String = linea.into_iter().collect();
        let texto = match texto.contains('\n') {
            // Una línea que se agrega (`use …;`, `#[derive(…)]`): va lo nuevo, y al lado la que sigue.
            true => {
                let lineas: Vec<&str> = texto
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect();
                alrededor(&lineas.join(" ⏎ "), 1)
            }
            false => alrededor(&texto, columna),
        };
        (!texto.is_empty()).then(|| format!("{lugar}: {texto}"))
    }

    /// Lo que rustc propone hacer, de preferencia con el cambio escrito.
    fn ayuda(&self, del_error: &Tramo) -> Option<String> {
        // Clonar para que compile cambia lo que hace el programa: lo escrito en la copia se pierde.
        const RUIDO: [&str; 3] = [
            "performance cost",
            "items from traits can only be used",
            "for more information",
        ];
        let ayudas: Vec<&Self> = self
            .children
            .iter()
            .filter(|h| h.level == "help" && !RUIDO.iter().any(|r| h.message.contains(r)))
            .collect();
        ayudas
            .iter()
            .find_map(|h| {
                let cambio = h.sugerencia(del_error)?;
                Some(format!("ayuda: {}: {cambio}", una_linea(&h.message)))
            })
            .or_else(|| Some(format!("ayuda: {}", una_linea(&ayudas.first()?.message))))
    }

    /// Dónde está definido lo que se usó mal, los campos que sí existen o el rasgo que falta.
    fn nota(&self, del_error: &Tramo) -> Option<String> {
        self.children
            .iter()
            .filter(|n| n.level == "note")
            .find_map(|n| {
                let texto = una_linea(&n.message);
                if texto.ends_with("defined here") {
                    let t = n.spans.iter().find(|t| t.is_primary)?;
                    let fuera = t.file_name.starts_with(['/', '<']);
                    return (!fuera)
                        .then(|| format!("{texto}, {}: {}", t.lugar(del_error), t.codigo()));
                }
                (texto.starts_with("available field") || texto.contains("perhaps you need to"))
                    .then_some(texto)
            })
    }
}

fn se_pisan(a: &Tramo, b: &Tramo) -> bool {
    a.column_start < b.column_end && b.column_start < a.column_end
}

fn una_linea(texto: &str) -> String {
    texto.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// La línea sin sangría y, si es larga, el trozo alrededor de la columna que señala rustc (que cuenta desde 1).
fn alrededor(linea: &str, columna: usize) -> String {
    let sangria = linea.chars().take_while(|c| c.is_whitespace()).count();
    let letras: Vec<char> = linea.trim().chars().collect();
    if letras.len() <= CODIGO_MAX {
        return letras.into_iter().collect();
    }
    let centro = columna.saturating_sub(1 + sangria);
    let desde = centro
        .saturating_sub(CODIGO_MAX / 3)
        .min(letras.len() - CODIGO_MAX);
    let hasta = desde + CODIGO_MAX;
    let trozo: String = letras[desde..hasta].iter().collect();
    format!(
        "{}{trozo}{}",
        if desde > 0 { "…" } else { "" },
        if hasta < letras.len() { "…" } else { "" }
    )
}

/// Qué tan útil es una etiqueta para encontrar la causa (0, la que más); `None` si solo acompaña.
fn interes(etiqueta: &str) -> Option<u8> {
    const RUIDO: [&str; 10] = [
        "binding `",
        "has type `",
        "inside of this loop",
        "within this `",
        "required by a bound introduced",
        "this reinitialization might",
        "in this macro",
        "in this derive",
        "in this expansion",
        "arguments to this ",
    ];
    if etiqueta.trim().is_empty() || RUIDO.iter().any(|r| etiqueta.starts_with(r)) {
        None
    } else if etiqueta.contains("due to use") {
        Some(0)
    } else if etiqueta.starts_with("argument requires") || etiqueta.starts_with("lifetime ") {
        Some(2)
    } else {
        Some(1)
    }
}

/// Las líneas que rustc señala además de la del error, cada una con su código y lo que dice de ella.
fn senales(m: &Mensaje, del_error: &Tramo) -> Vec<String> {
    let mut vistas = HashSet::new();
    let mut elegidas: Vec<(u8, &Tramo, String)> = m
        .spans
        .iter()
        .filter(|t| !t.is_primary)
        .filter_map(|t| {
            let etiqueta = una_linea(t.label.as_deref()?);
            Some((interes(&etiqueta)?, t.en_el_proyecto()?, etiqueta))
        })
        // «cannot borrow as mutable» puede venir una vez por cada uso: con la primera basta.
        .filter(|(_, _, etiqueta)| vistas.insert(etiqueta.clone()))
        .collect();
    elegidas.sort_by_key(|(interes, ..)| *interes);
    elegidas.truncate(SENALES_MAX);
    elegidas.sort_by_key(|(_, t, _)| (t.file_name != del_error.file_name, t.line_start));

    let mut lineas: Vec<(&Tramo, String)> = Vec::new();
    for (_, t, mut etiqueta) in elegidas {
        // El código de la línea del error ya se mostró: falta saber a qué parte se refiere.
        let trozo = t.trozo();
        if t.misma_linea(del_error) && (1..=60).contains(&trozo.chars().count()) {
            etiqueta = format!("`{trozo}` {etiqueta}");
        }
        match lineas.iter_mut().find(|(otro, _)| otro.misma_linea(t)) {
            Some((_, dice)) => *dice = format!("{dice}; {etiqueta}"),
            None => lineas.push((t, etiqueta)),
        }
    }
    lineas
        .into_iter()
        .map(|(t, dice)| match t.misma_linea(del_error) {
            true => format!("{}: {dice}", t.lugar(del_error)),
            false => format!("{}, {dice}: {}", t.lugar(del_error), t.codigo()),
        })
        .collect()
}

/// Un error listo para mostrar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ErrorRustc {
    /// Igual que en el formato corto de cargo: `ruta:línea:columna: error[E…]: mensaje: etiqueta`.
    pub(crate) principal: String,
    /// Las líneas que lo explican y la ayuda de rustc.
    pub(crate) detalles: Vec<String>,
}

impl ErrorRustc {
    fn de(m: &Mensaje) -> Option<Self> {
        let codigo = m
            .code
            .as_ref()
            .map(|c| format!("[{}]", c.code))
            .unwrap_or_default();
        let texto = una_linea(&m.message);
        let Some(lugar) = m
            .spans
            .iter()
            .filter(|t| t.is_primary)
            .find_map(Tramo::en_el_proyecto)
        else {
            return (!texto.starts_with("aborting due to")).then(|| Self {
                principal: format!("error{codigo}: {texto}"),
                detalles: Vec::new(),
            });
        };
        let etiquetas: Vec<String> = m
            .spans
            .iter()
            .filter(|t| t.is_primary)
            .filter_map(|t| t.label.as_deref())
            .map(una_linea)
            .filter(|l| !l.is_empty() && !texto.contains(l.as_str()))
            .collect();
        let etiquetas = match etiquetas.is_empty() {
            true => String::new(),
            false => format!(": {}", etiquetas.join(", ")),
        };
        let mut detalles = vec![format!("línea {}: {}", lugar.line_start, lugar.codigo())];
        detalles.extend(senales(m, lugar));
        detalles.extend(m.ayuda(lugar));
        detalles.extend(m.nota(lugar));
        Some(Self {
            principal: format!(
                "{}:{}:{}: error{codigo}: {texto}{etiquetas}",
                lugar.file_name, lugar.line_start, lugar.column_start
            ),
            detalles,
        })
    }
}

/// Los errores de una salida de `cargo check --message-format=json`, una vez cada uno: la biblioteca y sus pruebas se
/// compilan por separado y repiten los mismos.
pub(crate) fn leer(salida: &str) -> Vec<ErrorRustc> {
    let mut vistos = HashSet::new();
    salida
        .lines()
        .filter(|l| l.starts_with('{') && l.contains("\"compiler-message\""))
        .filter_map(|l| serde_json::from_str::<Linea>(l).ok())
        .filter(|l| l.message.level.starts_with("error"))
        .filter_map(|l| ErrorRustc::de(&l.message))
        .filter(|e| vistos.insert(e.principal.clone()))
        .collect()
}

/// Los primeros errores con sus detalles. Un detalle que ya salió en otro error no se repite.
pub(crate) fn mostrar(errores: &[ErrorRustc]) -> String {
    let principales: Vec<&str> = errores
        .iter()
        .take(ERRORES_MAX)
        .map(|e| cortar(&e.principal, 300))
        .collect();
    let mut queda = TEXTO_MAX.saturating_sub(principales.iter().map(|l| l.len() + 1).sum());
    let mut mostrados = HashSet::new();
    let mut lineas = Vec::new();
    for (error, principal) in errores.iter().zip(&principales) {
        lineas.push((*principal).to_owned());
        for detalle in &error.detalles {
            if !mostrados.insert(detalle.as_str()) {
                continue;
            }
            let detalle = format!("    {}", cortar(detalle, 2 * CODIGO_MAX));
            if detalle.len() + 1 > queda {
                queda = 0;
                break;
            }
            queda -= detalle.len() + 1;
            lineas.push(detalle);
        }
    }
    if errores.len() > principales.len() {
        lineas.push(format!("… y {} más", errores.len() - principales.len()));
    }
    lineas.join("\n")
}

/// Un `cargo check` ya hecho en el aislamiento del proyecto.
pub(crate) struct Chequeo {
    ok: bool,
    errores: Vec<ErrorRustc>,
    /// Lo que cargo escribió aparte: ahí van los problemas del manifiesto y de las dependencias.
    aparte: String,
}

impl Chequeo {
    /// El comando que se le nombra al modelo. Sin `--message-format`: si lo copia, que le salga completo.
    pub(crate) const COMANDO: &str = "cargo check --all-targets";

    pub(crate) fn corresponde(proyecto: &Path) -> bool {
        crate::mejoras::activa("errores_con_causa") && proyecto.join("Cargo.toml").is_file()
    }

    /// `None` si no se pudo correr.
    pub(crate) async fn correr(proyecto: &Path, plazo: Duration) -> Option<Self> {
        let comando = format!("{} --message-format=json", Self::COMANDO);
        let cwd = proyecto.to_str()?.to_owned();
        let (argv, entorno) =
            tokio::task::spawn_blocking(move || crate::aislamiento::comando(&comando, &cwd, None))
                .await
                .ok()?
                .ok()?;
        let argv = crate::trabajador::con_toolchains(argv);
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..]).env_clear().envs(entorno);
        let out = crate::proceso::proceso(cmd, b"", plazo, SALIDA_MAX)
            .await
            .ok()?;
        Some(Self {
            ok: out.estado.success(),
            errores: leer(&out.stdout),
            aparte: out.stderr,
        })
    }

    /// La nota que se pega a la salida de una edición.
    fn nota(&self) -> Option<String> {
        if self.errores.is_empty() {
            return crate::trabajador::resumen_cargo_check(&self.aparte, self.ok);
        }
        let n = self.errores.len();
        Some(format!(
            "\n[harness] cargo check tras esta edición: {n} error{} (si estás a mitad de un cambio en varios archivos, \
             termínalo antes de corregir):\n{}",
            if n == 1 { "" } else { "es" },
            mostrar(&self.errores)
        ))
    }

    /// Los errores solos, para la compilación que el harness hace por el modelo. Vacío si compila.
    pub(crate) fn texto(&self) -> String {
        if self.ok {
            return String::new();
        }
        let errores = match self.errores.is_empty() {
            false => mostrar(&self.errores),
            true => cortar(self.aparte.trim(), TEXTO_MAX).to_owned(),
        };
        format!("{errores}\nerror: could not compile")
    }
}

/// Reemplaza al chequeo corto en la cadena de diagnósticos tras editar.
pub struct CargoConCausa;

impl DiagnosticoTrasEdicion for CargoConCausa {
    fn nombre(&self) -> &'static str {
        "cargo_check_con_causa"
    }
    fn aplica(&self, proyecto: &Path, ruta: &str) -> bool {
        ruta.ends_with(".rs") && Chequeo::corresponde(proyecto)
    }
    fn diagnosticar<'a>(
        &'a self,
        proyecto: &'a Path,
        _ruta: &'a str,
        plazo: Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>> {
        Box::pin(async move { Chequeo::correr(proyecto, plazo).await?.nota() })
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Salida real de `cargo check --all-targets --message-format=json` (rustc 1.100), sin las explicaciones largas.
    const MUESTRA: &str = include_str!("../../tests/fixtures/errores_rustc.jsonl");

    fn error(codigo: &str, n: usize) -> ErrorRustc {
        let marca = format!("error[{codigo}]");
        leer(MUESTRA)
            .into_iter()
            .filter(|e| e.principal.contains(&marca))
            .nth(n)
            .unwrap_or_else(|| panic!("falta {codigo}"))
    }

    #[test]
    fn cada_error_sale_una_vez_y_su_linea_es_la_del_formato_corto() {
        let e = leer(MUESTRA);
        assert_eq!(e.len(), 9, "{e:#?}");
        assert!(e.iter().any(|e| e.principal
            == "src/lib.rs:11:30: error[E0505]: cannot move out of `self` because it is borrowed: move out of `self` occurs here"));
    }

    #[test]
    fn un_prestamo_muestra_donde_se_usa_lo_que_se_movio() {
        let d = error("E0505", 0).detalles;
        assert_eq!(
            d,
            [
                "línea 11: ambito.spawn(move || {",
                "línea 7, borrow of `self.pesos` occurs here: let mut resto = &mut self.pesos[..];",
                "línea 11: argument requires that `self.pesos` is borrowed for `'1`",
                "línea 13, move occurs due to use in closure: *x += (t % self.grilla) as i8;",
            ],
            "sin `.clone()`: compilaría, pero lo escrito en la copia se perdería"
        );
    }

    #[test]
    fn la_ayuda_trae_la_linea_corregida() {
        let falta_use = error("E0425", 0).detalles;
        assert_eq!(
            falta_use[1],
            "ayuda: consider importing this struct: línea 1: use std::collections::HashMap;"
        );
        let falta_dato = error("E0061", 0).detalles;
        assert!(
            falta_dato
                .contains(&"línea 40: `()` argument #1 of type `&[u8]` is missing".to_owned())
                && falta_dato.contains(
                    &"ayuda: provide the argument: línea 40: m.len() + largo(/* &[u8] */)"
                        .to_owned()
                )
                && falta_dato.contains(
                    &"function defined here, línea 26: pub fn largo(datos: &[u8]) -> usize {"
                        .to_owned()
                ),
            "{falta_dato:?}"
        );
    }

    #[test]
    fn lo_que_esta_en_la_biblioteca_estandar_no_se_muestra() {
        let d = error("E0599", 1).detalles.join("\n");
        assert!(d.contains("use std::io::Write;"), "{d}");
        assert!(!d.contains("/rustc/"), "{d}");
    }

    #[test]
    fn el_aviso_tiene_tope_y_no_repite_detalles() {
        let e = leer(MUESTRA);
        let texto = mostrar(&e);
        assert!(texto.len() <= TEXTO_MAX + 20, "{}", texto.len());
        assert!(texto.ends_with("… y 3 más"), "{texto}");
        // Los tres errores de `self` señalan la misma línea del hilo.
        let prestamos: Vec<ErrorRustc> = e
            .into_iter()
            .filter(|e| e.principal.contains("`self`"))
            .collect();
        let texto = mostrar(&prestamos);
        assert_eq!(
            texto.matches("línea 11: ambito.spawn(move || {").count(),
            1,
            "{texto}"
        );
        // Con muchos errores largos, las líneas principales no ceden su lugar a los detalles.
        let largos: Vec<ErrorRustc> = (0..8)
            .map(|i| ErrorRustc {
                principal: format!("src/a.rs:{i}:1: error[E0308]: {}", "x".repeat(400)),
                detalles: vec![format!("línea {i}: {}", "y".repeat(300))],
            })
            .collect();
        let texto = mostrar(&largos);
        assert_eq!(texto.matches("error[E0308]").count(), ERRORES_MAX);
        assert!(texto.len() <= TEXTO_MAX + 20, "{}", texto.len());
    }

    #[test]
    fn varias_alternativas_para_el_mismo_lugar_dan_solo_la_primera() {
        let parte = |inicio: usize, fin: usize, nuevo: &str| {
            serde_json::json!({"file_name": "src/a.rs", "line_start": 3, "line_end": 3, "column_start": inicio,
                "column_end": fin, "is_primary": true, "label": null, "suggested_replacement": nuevo,
                "text": [{"text": "    let r = Fila(3);"}], "expansion": null})
        };
        let ayuda = |partes: Vec<serde_json::Value>| -> Mensaje {
            serde_json::from_value(serde_json::json!({"message": "usa esto", "code": null, "level": "help", "spans": partes,
                "children": []}))
            .unwrap()
        };
        let del_error: Tramo = serde_json::from_value(parte(13, 17, "")).unwrap();
        // Un cambio en tres partes se aplica completo.
        let literal = ayuda(vec![
            parte(17, 18, " { "),
            parte(18, 18, "dia: "),
            parte(19, 20, " }"),
        ]);
        assert_eq!(
            literal.sugerencia(&del_error).unwrap(),
            "línea 3: let r = Fila { dia: 3 };"
        );
        let imports = ayuda(vec![parte(1, 1, "use a::R;\n"), parte(1, 1, "use b::R;\n")]);
        assert_eq!(
            imports.sugerencia(&del_error).unwrap(),
            "línea 3: use a::R; ⏎ let r = Fila(3);"
        );
    }

    #[test]
    fn de_una_linea_larga_se_ve_el_trozo_que_senala_rustc() {
        let linea = format!("    {}ERROR{}", "a".repeat(400), "b".repeat(400));
        let v = alrededor(&linea, 405);
        assert!(
            v.contains("ERROR") && v.starts_with('…') && v.ends_with('…'),
            "{v}"
        );
        assert_eq!(v.chars().count(), CODIGO_MAX + 2);
        assert_eq!(alrededor("    corta", 5), "corta");
        assert_eq!(alrededor("", 1), "");
    }

    #[test]
    fn sin_errores_de_rustc_vale_lo_que_dijo_cargo() {
        let c = |ok, aparte: &str| Chequeo {
            ok,
            errores: Vec::new(),
            aparte: aparte.to_owned(),
        };
        assert!(
            c(true, "    Finished `dev` profile\n")
                .nota()
                .unwrap()
                .contains("compila sin errores")
        );
        assert_eq!(c(true, "").texto(), "");
        // Proyecto a medio armar: sin nota, como antes.
        assert_eq!(
            c(false, "error: can't find bin `x` at path `src/main.rs`\n").nota(),
            None
        );
        let manifiesto = c(false, "error: failed to parse manifest at `Cargo.toml`\n");
        assert!(
            manifiesto
                .nota()
                .unwrap()
                .contains("failed to parse manifest")
        );
        assert!(crate::contexto::salida_no_compila(&manifiesto.texto()));
        // Una salida cortada a la mitad deja JSON incompleto: se salta, no rompe.
        assert!(
            leer("{\"reason\":\"compiler-message\",\"mess\n[… 900 bytes omitidos …]\n").is_empty()
        );
    }
}
