//! Memoria del mundo (`mundo_jepa`, experimental): en qué estado están las pruebas del proyecto, de un turno a otro.
//!
//! Es la memoria semántica sobre el mundo de CoALA (Sumers, Yao, Narasimhan y Griffiths 2023, «Cognitive Architectures
//! for Language Agents», arXiv 2309.02427): hechos del entorno que el agente conserva, aparte de la memoria de trabajo
//! (el paso en curso) y la episódica (lecciones y experiencias). No tiene tabla propia: se deriva del registro de eventos
//! del harness, que es el flujo de memoria de Generative Agents (Park et al. 2023, arXiv 2304.03442). Al cerrar cada
//! tarea se guarda una foto como evento `mundo` de esa tarea; en cada paso se toma la última foto del proyecto y se le
//! repasan los eventos de la tarea en curso.
//!
//! * **Qué guarda**: cada caso de prueba con su estado, su tipo de falla ([`Firma`]) y si alguna vez pasó; cuántos pasan
//!   y el mejor resultado; los archivos tocados desde el mejor. Un *bloque* son las ediciones entre dos corridas.
//! * **Qué estima**: para cada grupo de casos que fallan (misma etapa y misma firma), la tasa θ con que un bloque sobre
//!   ese grupo gana al menos un caso, con [`Cuenta`] (Thompson con olvido; prior por firma de [`Priors`]).
//! * **Qué le dice al modelo**: solo hechos medidos y una acción (cuántos pasan contra el mejor, qué se rompió y qué se
//!   tocó desde entonces, en qué grupo seguir). Nunca la estimación: en PreVision (Li et al. 2026, arXiv 2612.04946)
//!   agregar al prompt el pronóstico de un modelo del mundo externo empeoró al agente. La estimación la usa el harness
//!   para elegir el grupo.
//!
//! Sin fuente, decisiones de este harness: las firmas (salen del texto de los motivos de Pampa), el valor del foco
//! θ̃·mín(n, 3) y que los casos rotos vayan siempre primero.

use crate::oop::credito::{Azar, Beta, Cuenta};
use crate::{lector_pruebas::Hecho, persistencia::Almacen, tipos::Evento, tipos::Tarea};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{Mutex, OnceLock},
};

/// Variable con otro archivo de priors en vez del que trae el binario.
pub const ENV_PRIORS: &str = "HARNESS_VIVO_MUNDO_PRIORS";
/// Tipo del evento con la foto de la memoria al cerrar una tarea.
pub const TIPO_EVENTO: &str = "mundo";
/// Casos que puede ganar un bloque, a lo más, para el valor del foco.
const GANANCIA_MAXIMA: f64 = 3.0;
/// Bloques seguidos sin ganar casos desde los que el aviso dice que conviene dejar ese grupo.
const BLOQUES_AGOTADO: u32 = 3;
/// Largo máximo del aviso.
const AVISO_MAXIMO: usize = 1_600;

/// Tipo de falla de un caso, leído del motivo que da el corredor de pruebas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Firma {
    /// Falta un mensaje de error que la prueba espera.
    FaltaError,
    /// La salida no es la esperada.
    SalidaDistinta,
    /// Aparece un error que no debía.
    ErrorInesperado,
    /// El programa se cae (traceback, panic).
    SeCae,
    /// Se pasa del tiempo.
    Tiempo,
    /// No reporta todos los errores de sintaxis.
    Sintaxis,
    /// Termina con otro código de salida.
    CodigoSalida,
    Otra,
}

impl Firma {
    /// El orden importa: un motivo puede traer varias cosas y manda la más grave.
    pub fn de(motivo: &str) -> Self {
        let m = motivo.to_lowercase();
        if m.contains("traceback") || m.contains("se cayó") || m.contains("panicked") {
            Self::SeCae
        } else if m.contains("tardó más") || m.contains("timed out") || m.contains("timeout") {
            Self::Tiempo
        } else if m.contains("falta un error en la línea") {
            Self::Sintaxis
        } else if m.contains("errores inesperados") {
            Self::ErrorInesperado
        } else if m.contains("falta en errores") {
            Self::FaltaError
        } else if m.starts_with("salida") || m.contains("assert") {
            Self::SalidaDistinta
        } else if m.starts_with("código") {
            Self::CodigoSalida
        } else {
            Self::Otra
        }
    }

    fn texto(self) -> &'static str {
        match self {
            Self::FaltaError => "falta un error",
            Self::SalidaDistinta => "salida distinta",
            Self::ErrorInesperado => "error inesperado",
            Self::SeCae => "se cae",
            Self::Tiempo => "se pasa del tiempo",
            Self::Sintaxis => "no reporta todos los errores de sintaxis",
            Self::CodigoSalida => "código de salida distinto",
            Self::Otra => "otra falla",
        }
    }
}

/// Prior de θ por firma: Beta(κ·tasa, κ·(1 − tasa)), estimado de trazas con `harness-vivo mundo-priors`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Priors {
    pub kappa: f64,
    pub tasa_defecto: f64,
    pub firmas: BTreeMap<Firma, TasaFirma>,
    #[serde(default)]
    pub fuente: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TasaFirma {
    pub tasa: f64,
    /// Observaciones con que se estimó.
    pub n: u64,
}

impl Priors {
    pub fn de_cuentas(
        cuentas: &BTreeMap<Firma, (u64, u64)>,
        kappa: f64,
        fuente: Vec<String>,
    ) -> Self {
        // Laplace: (éxitos + 1) / (n + 2), para que una firma rara no quede en 0 ni en 1.
        let tasa = |g: u64, n: u64| (g as f64 + 1.0) / (n as f64 + 2.0);
        let (g, n) = cuentas
            .values()
            .fold((0, 0), |(a, b), (g, n)| (a + g, b + n));
        Self {
            kappa,
            tasa_defecto: tasa(g, n),
            firmas: cuentas
                .iter()
                .map(|(f, &(g, n))| {
                    (
                        *f,
                        TasaFirma {
                            tasa: tasa(g, n),
                            n,
                        },
                    )
                })
                .collect(),
            fuente,
        }
    }

    fn beta(&self, firma: Firma) -> Beta {
        let t = self
            .firmas
            .get(&firma)
            .map_or(self.tasa_defecto, |t| t.tasa);
        Beta::con_media(t, self.kappa)
    }

    /// Los del binario (`assets/mundo-base/priors.json`) o los de [`ENV_PRIORS`].
    pub fn actuales() -> &'static Self {
        static P: OnceLock<Priors> = OnceLock::new();
        P.get_or_init(|| {
            std::env::var(ENV_PRIORS)
                .ok()
                .and_then(|r| std::fs::read_to_string(r).ok())
                .and_then(|t| serde_json::from_str(&t).ok())
                .unwrap_or_else(|| {
                    serde_json::from_str(include_str!("../../assets/mundo-base/priors.json"))
                        .expect("priors del binario")
                })
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Caso {
    pub firma: Firma,
    pub falla: bool,
    pub paso_alguna_vez: bool,
    /// Motivo de la última falla, corto (vacío mientras pasa: solo se muestra el de los que fallan).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub motivo: String,
}

/// Lo que dejó el último bloque.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ResumenBloque {
    pub ganados: Vec<String>,
    pub rotos: Vec<String>,
    /// Los que esta corrida mostró fallando: un roto que no está aquí se sabe por corridas anteriores.
    #[serde(default)]
    pub vistos: BTreeSet<String>,
    /// La cuenta del proyecto salió de esta corrida (y no de una anterior).
    #[serde(default)]
    pub cuenta_fresca: bool,
}

/// Resultado de un bloque para un grupo: el dato con que se aprenden los priors.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Intento {
    pub grupo: String,
    pub firma: Firma,
    pub gano: bool,
    /// El modelo apuntó a este grupo: la corrida lo filtraba. En una corrida de todas no se sabe a qué apuntaba.
    pub dirigido: bool,
    /// Contexto del intento, para medir si una cabeza aprendida supera a los priors por firma.
    pub casos: usize,
    pub sin_ganar: u32,
    pub ediciones: u32,
    pub bloque: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct MemoriaMundo {
    pub casos: BTreeMap<String, Caso>,
    /// Hubo una corrida de todas las pruebas con la lista completa de fallas.
    pub completa_vista: bool,
    /// (pasan, total) de la última corrida de todas las pruebas.
    pub pasan: Option<(u32, u32)>,
    pub mejor: Option<(u32, u32)>,
    pub tocados_desde_mejor: BTreeSet<String>,
    pub ediciones_bloque: u32,
    pub bloques: u32,
    /// Crédito de cada grupo (sin el prior, que se suma al elegir).
    pub grupos: BTreeMap<String, Cuenta>,
    pub sin_ganar: BTreeMap<String, u32>,
    pub foco: Option<String>,
    pub ultima_recortada: bool,
    pub ultimo: ResumenBloque,
    /// Hay algo nuevo que contar en el próximo paso.
    #[serde(skip)]
    pub novedad: bool,
}

/// Lo que dice una corrida de pruebas.
#[derive(Debug, Default, PartialEq)]
struct Corrida {
    fallan: Vec<(String, String)>,
    pasan_ids: Vec<String>,
    /// Filtros con que se corrió (`correr.py 06`, `cargo test nombre`); vacío = todas.
    filtros: Vec<String>,
    /// Lista completa de fallas: sin filtro de salida ni salida cortada, o con tantas FALLA como dice la cuenta.
    completa: bool,
    /// (pasan, total) si la corrida fue de todas las pruebas y dio una sola cuenta.
    cuenta: Option<(u32, u32)>,
    reconocida: bool,
}

/// Palabras que lanzan pruebas y no son filtros.
fn es_lanzador(t: &str) -> bool {
    matches!(
        t,
        "python"
            | "python3"
            | "-m"
            | "pytest"
            | "unittest"
            | "cargo"
            | "test"
            | "npm"
            | "node"
            | "run"
            | "go"
            | "./..."
            | "env"
            | "timeout"
            | "time"
            | "sh"
            | "bash"
            | "uv"
            | "poetry"
            | "yarn"
            | "pnpm"
    ) || t.starts_with('-')
        || t.ends_with(".py")
        || t.ends_with(".js")
        || t.ends_with(".sh")
        || t.contains('=')
        || t.chars().all(|c| c.is_ascii_digit()) && t.len() > 3
}

/// Filtros de un tramo de comando que corre pruebas (solo la primera etapa de la tubería).
fn filtros_de(tramo: &str) -> Vec<String> {
    let primera = crate::tuberia::etapas(tramo)
        .into_iter()
        .next()
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut toks = primera.split_whitespace();
    while let Some(t) = toks.next() {
        // `timeout 60` y las opciones de `unittest discover` que llevan un valor: carpetas y patrón de archivos, no
        // filtros de casos. Sin esto, `discover -s tests -t .` dejaba «tests» y «.» como filtros y una corrida
        // completa que pasaba no borraba las fallas viejas (brazo «mundo», tareas largas, 2026-12-18).
        if matches!(
            t,
            "timeout"
                | "-s"
                | "-t"
                | "-p"
                | "--start-directory"
                | "--top-level-directory"
                | "--pattern"
        ) {
            toks.next();
            continue;
        }
        if matches!(t, "discover" | "." | "./") {
            continue;
        }
        if t.contains('>') || t.contains('<') || t == "&" {
            continue;
        }
        let t = t.trim_matches(|c| c == '"' || c == '\'');
        if t.is_empty() || es_lanzador(t) {
            continue;
        }
        out.push(t.to_owned());
    }
    out
}

fn leer_corrida(comando: &str, salida: &str) -> Corrida {
    let tramos: Vec<&str> = comando
        .split(['\n', ';'])
        .flat_map(|t| t.split("&&"))
        .map(str::trim)
        .filter(|t| !t.is_empty() && crate::contexto::es_comprobacion_pub(t))
        .collect();
    let comp = crate::contexto::leer_comprobacion_con_comando(comando, salida);
    let mut c = Corrida {
        reconocida: comp.corrio_pruebas,
        completa: !comp.salida_recortada
            && !tramos
                .iter()
                .any(|t| crate::tuberia::canaliza_a(t, crate::tuberia::FILTRAN)),
        ..Default::default()
    };
    let mut todas = tramos.is_empty();
    for t in &tramos {
        let f = filtros_de(t);
        todas |= f.is_empty();
        c.filtros.extend(f);
    }
    if todas {
        c.filtros.clear();
    }
    let mut cuentas = Vec::new();
    let lineas: Vec<&str> = salida.lines().map(str::trim_end).collect();
    for (i, l) in lineas.iter().enumerate() {
        match crate::lector_pruebas::leer(l) {
            Some(Hecho::Falla { id, motivo }) => {
                let motivo = if motivo.is_empty() {
                    motivo_del_bloque(&lineas[i + 1..]).unwrap_or_default()
                } else {
                    motivo.to_owned()
                };
                match c.fallan.iter_mut().find(|(x, _)| x == id) {
                    // `pytest -v` nombra la falla sin motivo y su resumen corto la repite con él.
                    Some((_, m)) if m.is_empty() => *m = motivo,
                    Some(_) => {}
                    None => c.fallan.push((id.to_owned(), motivo)),
                }
            }
            Some(Hecho::Pasa { id }) => c.pasan_ids.push(id.to_owned()),
            Some(Hecho::Cuenta { pasan, total }) => cuentas.push((pasan, total)),
            None => {}
        }
    }
    // Una lista de fallas pasada por `tail` o `grep` sigue completa si cuadra con la cuenta: tantas FALLA como
    // casos que no pasan. Así un `| tail -5` con tres fallas no deja ciego al harness.
    if let [(p, t)] = cuentas.as_slice()
        && tramos.len() <= 1
        && t.saturating_sub(*p) as usize == c.fallan.len()
    {
        c.completa = true;
    }
    if c.filtros.is_empty() && tramos.len() <= 1 {
        c.cuenta = match cuentas.as_slice() {
            [(p, t)] => Some((*p, *t)),
            // Sin línea de cuenta, contar FALLA/ok solo vale si se vio la salida entera: un `| grep FALLA | head -40`
            // deja 14 FALLA y ningún ok, y eso no es «pasan 0 de 14» (corrida del brazo «mundo», 2026-12-17).
            [] if c.completa && comp.pasan + comp.fallan > 0 => {
                Some((comp.pasan, comp.pasan + comp.fallan))
            }
            _ => None,
        };
    }
    c.reconocida |= !c.fallan.is_empty() || !cuentas.is_empty();
    c
}

/// Motivo de una falla que `unittest`, `pytest` o `cargo test` dan en un bloque aparte, tras la línea que la
/// nombra: la última línea de excepción del bloque (`NameError: name 'totl' is not defined`). Sin él, el aviso
/// decía `test_sin_ventas ()` y la firma quedaba en «otra falla» (tareas largas del 18-12, brazo «mundo»).
/// Una excepción que no es de aserción se escribe como en el corredor de Pampa, «se cayó: …», para que la firma
/// sea la misma.
fn motivo_del_bloque(siguientes: &[&str]) -> Option<String> {
    let mut motivo = None;
    for l in siguientes.iter().take(80) {
        if l.starts_with("======") || crate::lector_pruebas::leer(l).is_some() {
            break;
        }
        if l.starts_with("Ran ") && motivo.is_some() {
            break;
        }
        let t = l.trim();
        if let Some(resto) = t.strip_prefix("thread '")
            && let Some((_, donde)) = resto.split_once("' panicked at ")
        {
            motivo = Some(format!("panicked at {}", donde.trim_end_matches(':')));
            continue;
        }
        let nombre = t.split(':').next().unwrap_or_default();
        let clase = nombre.rsplit('.').next().unwrap_or_default();
        let es_excepcion = !l.starts_with(' ')
            && t.contains(':')
            && !nombre.contains(' ')
            && clase.starts_with(|c: char| c.is_ascii_uppercase())
            && ["Error", "Exception", "Exit", "Interrupt"]
                .iter()
                .any(|f| clase.len() > f.len() && clase.ends_with(f));
        if es_excepcion {
            motivo = Some(if nombre.ends_with("AssertionError") {
                t.to_owned()
            } else {
                format!("se cayó: {t}")
            });
        }
    }
    motivo
}

/// Etapa de un caso: `06_clausuras/04.pampa` → `06_clausuras`; `mod::sub::prueba` → `mod::sub`.
pub fn etapa(id: &str) -> &str {
    if let Some((e, _)) = id.split_once('/') {
        e
    } else if let Some((e, _)) = id.rsplit_once("::") {
        e
    } else {
        "general"
    }
}

/// El número de una etapa numerada (`06_clausuras` → 6). `None` si no empieza con dígitos seguidos de `_`.
fn numero_de_etapa(etapa: &str) -> Option<u32> {
    let (n, resto) = etapa.split_once('_')?;
    (!n.is_empty() && !resto.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
        .then(|| n.parse().ok())
        .flatten()
}

fn grupo_de(id: &str, firma: Firma) -> String {
    format!("{} · {}", etapa(id), firma.texto())
}

/// Si el caso entra en lo que corrió el filtro. Un caso con ruta (`06_clausuras/04.pampa`) entra por prefijo, como
/// filtran los corredores por etapa: `03` no incluye `14_programas/03_bfs.pampa`. Uno sin ruta (`mod::prueba`, de
/// `cargo test`) entra por subcadena, que es como filtra cargo.
fn en_alcance(id: &str, filtros: &[String]) -> bool {
    filtros.is_empty()
        || filtros.iter().any(|f| {
            let f = f.as_str();
            if !id.contains('/') {
                // `unittest` filtra por ruta con puntos (`tests.test_x.Clase.test_y`) y nombra el caso por su método.
                return id.contains(f) || f.ends_with(&format!(".{id}"));
            }
            id.starts_with(f)
                || f.ends_with(id)
                || f.rsplit_once('/')
                    .is_some_and(|(_, ult)| !ult.is_empty() && id.starts_with(ult))
        })
}

/// `caso (motivo)`, o solo el caso si no hay motivo.
fn con_motivo(id: &str, motivo: &str) -> String {
    if motivo.is_empty() {
        id.to_owned()
    } else {
        format!("{id} ({})", corto(motivo, 80))
    }
}

fn corto(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_owned()
    } else {
        format!("{}…", s.chars().take(n).collect::<String>())
    }
}

impl MemoriaMundo {
    /// Lee un evento de la tarea. Devuelve los intentos del bloque que cerró, si cerró uno.
    pub fn observar(&mut self, ev: &Evento, priors: &Priors) -> Vec<Intento> {
        if ev.tipo != "herramienta" && ev.tipo != "fallo_herramienta" {
            return Vec::new();
        }
        let Ok(v) = serde_json::from_str::<Value>(&ev.contenido) else {
            return Vec::new();
        };
        if ev.tipo == "fallo_herramienta" && crate::contexto::es_bloqueo_previo_sin_ejecutar(&v) {
            return Vec::new();
        }
        let nombre = v["nombre"].as_str().unwrap_or_default();
        let args = &v["argumentos"];
        if ev.tipo == "herramienta" && crate::contexto::cambia_codigo(nombre, args) {
            let ruta = args["ruta"].as_str().unwrap_or("(editado con bash)");
            self.tocados_desde_mejor.insert(ruta.to_owned());
            self.ediciones_bloque += 1;
        }
        let comando = args["comando"].as_str().unwrap_or_default();
        if nombre == "bash" && crate::contexto::es_comprobacion_pub(comando) {
            let salida = v["salida"]
                .as_str()
                .filter(|s| !s.is_empty())
                .or_else(|| v["error"].as_str())
                .unwrap_or_default();
            let texto = crate::experiencia::texto_de_comprobacion(salida);
            return self.observar_corrida(&leer_corrida(comando, &texto), priors);
        }
        Vec::new()
    }

    fn observar_corrida(&mut self, c: &Corrida, priors: &Priors) -> Vec<Intento> {
        if !c.reconocida {
            return Vec::new();
        }
        let antes_texto = self.texto();
        self.ultima_recortada = !c.completa;
        // Antes de la corrida: qué fallaba dentro de su alcance.
        let antes: BTreeMap<String, (Firma, bool)> = self
            .casos
            .iter()
            .filter(|(id, _)| en_alcance(id, &c.filtros))
            .map(|(id, k)| (id.clone(), (k.firma, k.falla)))
            .collect();
        let total_igual = c
            .cuenta
            .zip(self.pasan)
            .is_some_and(|((_, t), (_, t0))| t == t0);
        let mut ultimo = ResumenBloque::default();
        let fallan: BTreeSet<&str> = c.fallan.iter().map(|(id, _)| id.as_str()).collect();
        ultimo.vistos = c.fallan.iter().map(|(id, _)| id.clone()).collect();
        for (id, motivo) in &c.fallan {
            let firma = Firma::de(motivo);
            let nuevo_roto = match self.casos.get(id) {
                Some(k) => !k.falla && k.paso_alguna_vez,
                // Uno que no estaba en la lista de una corrida completa anterior, con el mismo total, pasaba.
                None => self.completa_vista && c.filtros.is_empty() && total_igual,
            };
            let k = self.casos.entry(id.clone()).or_insert(Caso {
                firma,
                falla: true,
                paso_alguna_vez: nuevo_roto,
                motivo: String::new(),
            });
            k.falla = true;
            k.firma = firma;
            k.paso_alguna_vez |= nuevo_roto;
            k.motivo = corto(motivo, 140);
            if nuevo_roto {
                ultimo.rotos.push(id.clone());
            }
        }
        for id in &c.pasan_ids {
            let k = self.casos.entry(id.clone()).or_insert(Caso {
                firma: Firma::Otra,
                falla: false,
                paso_alguna_vez: true,
                motivo: String::new(),
            });
            if k.falla {
                ultimo.ganados.push(id.clone());
            }
            k.falla = false;
            k.paso_alguna_vez = true;
            k.motivo.clear();
        }
        if c.completa {
            for (id, k) in self.casos.iter_mut() {
                if k.falla && en_alcance(id, &c.filtros) && !fallan.contains(id.as_str()) {
                    k.falla = false;
                    k.paso_alguna_vez = true;
                    k.motivo.clear();
                    if !ultimo.ganados.contains(id) {
                        ultimo.ganados.push(id.clone());
                    }
                }
            }
            if c.filtros.is_empty() {
                self.completa_vista = true;
            }
        }
        if let Some(cuenta) = c.cuenta {
            ultimo.cuenta_fresca = true;
            self.pasan = Some(cuenta);
            if self.mejor.is_none_or(|(p, _)| cuenta.0 > p) {
                self.mejor = Some(cuenta);
                self.tocados_desde_mejor.clear();
            }
        }
        // Cierra el bloque si hubo ediciones: cada grupo que fallaba dentro del alcance es un intento.
        let mut intentos = Vec::new();
        if self.ediciones_bloque > 0 {
            let mut por_grupo: BTreeMap<String, (Firma, bool)> = BTreeMap::new();
            let mut tamano: BTreeMap<String, usize> = BTreeMap::new();
            for (id, (firma, fallaba)) in &antes {
                if *fallaba {
                    let g = grupo_de(id, *firma);
                    *tamano.entry(g.clone()).or_default() += 1;
                    let e = por_grupo.entry(g).or_insert((*firma, false));
                    e.1 |= ultimo.ganados.contains(id);
                }
            }
            for (g, (firma, gano)) in por_grupo {
                let contexto = (
                    tamano[&g],
                    self.sin_ganar.get(&g).copied().unwrap_or(0),
                    self.ediciones_bloque,
                    self.bloques,
                );
                // En una corrida de todas, el intento es el foco o un grupo que ganó; los demás no se tocaron.
                if !c.filtros.is_empty() || gano || self.foco.as_deref() == Some(g.as_str()) {
                    self.grupos.entry(g.clone()).or_default().observar(gano);
                    if gano {
                        self.sin_ganar.insert(g.clone(), 0);
                    } else {
                        *self.sin_ganar.entry(g.clone()).or_default() += 1;
                    }
                    intentos.push(Intento {
                        grupo: g,
                        firma,
                        gano,
                        dirigido: !c.filtros.is_empty(),
                        casos: contexto.0,
                        sin_ganar: contexto.1,
                        ediciones: contexto.2,
                        bloque: contexto.3,
                    });
                }
            }
            self.bloques += 1;
            self.ediciones_bloque = 0;
        }
        self.ultimo = ultimo;
        self.foco = self.elegir_foco(priors);
        // Solo se avisa si el estado cambió: repetir lo mismo tras cada corrida es ruido que el modelo aprende a saltarse.
        self.novedad |= self.texto() != antes_texto;
        intentos
    }

    pub fn rotos(&self) -> Vec<&str> {
        self.casos
            .iter()
            .filter(|(_, k)| k.falla && k.paso_alguna_vez)
            .map(|(id, _)| id.as_str())
            .collect()
    }

    /// Grupos con casos que fallan y nunca pasaron: (grupo, firma, casos).
    fn grupos_que_fallan(&self) -> BTreeMap<String, (Firma, Vec<&str>)> {
        let mut g: BTreeMap<String, (Firma, Vec<&str>)> = BTreeMap::new();
        for (id, k) in &self.casos {
            if k.falla && !k.paso_alguna_vez {
                g.entry(grupo_de(id, k.firma))
                    .or_insert((k.firma, Vec::new()))
                    .1
                    .push(id.as_str());
            }
        }
        g
    }

    /// Thompson: el grupo con mayor θ̃·mín(n, 3). Determinista para el mismo número de bloques.
    ///
    /// Si las etapas van numeradas (`01_lexico`, `02_expresiones`…), solo compiten los grupos de la primera etapa que
    /// falla y no se agotó: en una cadena así una etapa usa lo de las anteriores, y arreglar una temprana suele arreglar
    /// casos de las siguientes, nunca al revés. En Pampa (19-12) «mundo» mandó 7 veces a seguir con la etapa 13 o 14 mientras la 01
    /// y la 02 fallaban, contra lo que pedían el objetivo y el mensaje de cada turno.
    fn elegir_foco(&self, priors: &Priors) -> Option<String> {
        let mut azar =
            Azar::nuevo(0x9e37_79b9_7f4a_7c15 ^ u64::from(self.bloques).wrapping_mul(0x1000_0001));
        let grupos = self.grupos_que_fallan();
        let agotado = |g: &String| self.sin_ganar.get(g).is_some_and(|n| *n >= BLOQUES_AGOTADO);
        // La primera etapa numerada con algún grupo que no se agotó; si la temprana ya se intentó sin ganar nada,
        // pasa la siguiente (como «Déjalos para después»).
        let primera = grupos
            .iter()
            .filter(|(g, _)| !agotado(g))
            .filter_map(|(g, _)| numero_de_etapa(g.split(" · ").next().unwrap_or_default()))
            .min();
        grupos
            .into_iter()
            .filter(
                |(g, _)| match numero_de_etapa(g.split(" · ").next().unwrap_or_default()) {
                    Some(n) => primera.is_none_or(|p| n == p),
                    None => true,
                },
            )
            .map(|(g, (firma, casos))| {
                let creencia = self
                    .grupos
                    .get(&g)
                    .copied()
                    .unwrap_or_default()
                    .posterior(priors.beta(firma));
                let valor = creencia.muestra(&mut azar) * (casos.len() as f64).min(GANANCIA_MAXIMA);
                (g, valor)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(g, _)| g)
    }

    /// El aviso para el modelo: hechos medidos y una acción, o `None` si no hay nada nuevo.
    pub fn aviso(&self) -> Option<String> {
        if self.novedad { self.texto() } else { None }
    }

    /// El texto del estado, haya o no novedad.
    fn texto(&self) -> Option<String> {
        if self.casos.is_empty() && self.pasan.is_none() {
            return None;
        }
        let mut l =
            vec!["Estado de las pruebas (lo lleva el harness con tus corridas):".to_owned()];
        let cuando = if self.ultimo.cuenta_fresca {
            "Pasan"
        } else {
            "En tu última corrida de todas pasaban"
        };
        match (self.pasan, self.mejor) {
            (Some((p, t)), Some((m, _))) if m > p => l.push(format!(
                "- {cuando} {p} de {t} casos; el mejor resultado fue {m}."
            )),
            (Some((p, t)), _) => l.push(format!("- {cuando} {p} de {t} casos.")),
            _ => {}
        }
        if !self.ultimo.ganados.is_empty() {
            l.push(format!(
                "- Tu último cambio arregló {}: {}.",
                self.ultimo.ganados.len(),
                lista(
                    &self
                        .ultimo
                        .ganados
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>(),
                    3
                )
            ));
        }
        let (rotos, rotos_antes): (Vec<&str>, Vec<&str>) = self
            .rotos()
            .into_iter()
            .partition(|id| self.ultimo.vistos.contains(*id));
        let fallan = self.grupos_que_fallan();
        if !rotos.is_empty() {
            let detalle: Vec<String> = rotos
                .iter()
                .take(3)
                .map(|id| con_motivo(id, &self.casos[*id].motivo))
                .collect();
            let mut s = format!(
                "- Rompiste {} que ya pasaba{}: {}{}.",
                rotos.len(),
                if rotos.len() == 1 { "" } else { "n" },
                detalle.join("; "),
                if rotos.len() > 3 {
                    format!(" y {} más", rotos.len() - 3)
                } else {
                    String::new()
                }
            );
            if !self.tocados_desde_mejor.is_empty() {
                s.push_str(&format!(
                    " Desde el mejor resultado tocaste: {}.",
                    lista(
                        &self
                            .tocados_desde_mejor
                            .iter()
                            .map(String::as_str)
                            .collect::<Vec<_>>(),
                        5
                    )
                ));
            }
            s.push_str(" Arréglalos primero, o deja esos archivos como estaban.");
            l.push(s);
        } else if let Some(f) = &self.foco
            && let Some((_, casos)) = fallan.get(f)
        {
            let ej: Vec<String> = casos
                .iter()
                .take(3)
                .map(|id| con_motivo(id, &self.casos[*id].motivo))
                .collect();
            l.push(format!(
                "- Sigue con {f}, {} caso{}: {}.",
                casos.len(),
                if casos.len() == 1 { "" } else { "s" },
                ej.join("; ")
            ));
        }
        if !rotos_antes.is_empty() {
            l.push(format!(
                "- Según corridas anteriores, también falla{} lo que ya pasaba: {}. Esta corrida no los incluyó.",
                if rotos_antes.len() == 1 { "" } else { "n" },
                lista(&rotos_antes, 4)
            ));
        }
        let agotados: Vec<String> = self
            .sin_ganar
            .iter()
            .filter(|(g, n)| **n >= BLOQUES_AGOTADO && fallan.contains_key(*g))
            .map(|(g, n)| format!("{g} ({n} intentos sin arreglar ninguno)"))
            .collect();
        if !agotados.is_empty() {
            l.push(format!("- Déjalos para después: {}.", agotados.join(", ")));
        }
        let resto: Vec<String> = fallan
            .iter()
            .filter(|(g, _)| Some(*g) != self.foco.as_ref() || !rotos.is_empty())
            .map(|(g, (_, c))| format!("{g} ({})", c.len()))
            .collect();
        if !resto.is_empty() {
            l.push(format!(
                "- También fallan: {}.",
                lista(&resto.iter().map(String::as_str).collect::<Vec<_>>(), 6)
            ));
        }
        if self.ultima_recortada {
            l.push(
                "- Tu última corrida vino recortada; esto es lo que falla según las anteriores."
                    .to_owned(),
            );
        }
        let mut s = l.join("\n");
        if s.len() > AVISO_MAXIMO {
            let corte = s
                .char_indices()
                .take_while(|(i, _)| *i < AVISO_MAXIMO)
                .last()
                .map_or(0, |(i, _)| i);
            s.truncate(corte);
            s.push('…');
        }
        Some(s)
    }
}

fn lista(xs: &[&str], n: usize) -> String {
    let mut s = xs.iter().take(n).copied().collect::<Vec<_>>().join(", ");
    if xs.len() > n {
        s.push_str(&format!(" y {} más", xs.len() - n));
    }
    s
}

/// La última foto guardada de este proyecto (misma clave que `experiencia`: la primera línea de la especificación).
fn ultima_foto(db: &Almacen, clave: &str) -> Result<Option<MemoriaMundo>> {
    use rusqlite::OptionalExtension;
    let texto: Option<String> = db
        .db
        .query_row(
            "SELECT contenido FROM eventos WHERE tipo=?1 AND json_valid(contenido)
             AND json_extract(contenido,'$.proyecto')=?2
             ORDER BY id DESC LIMIT 1",
            rusqlite::params![TIPO_EVENTO, clave],
            |r| r.get(0),
        )
        .optional()?;
    Ok(texto
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| serde_json::from_value(v["memoria"].clone()).ok()))
}

/// Lo leído de la tarea en curso: (tarea, último evento leído, memoria). Evita repasar la tarea entera en cada paso.
fn cache() -> &'static Mutex<Option<(String, i64, MemoriaMundo)>> {
    static C: OnceLock<Mutex<Option<(String, i64, MemoriaMundo)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(None))
}

/// La memoria del proyecto al día con los eventos de la tarea: la foto más reciente más lo que pasó desde que empezó.
/// Deja la copia en el caché con `novedad` apagada: lo nuevo se cuenta una vez.
fn al_dia(db: &Almacen, tarea: &Tarea, proyecto: &Path) -> Result<MemoriaMundo> {
    let mut guarda = cache().lock().unwrap_or_else(|e| e.into_inner());
    let (mut desde, mut m) = match guarda.take() {
        Some((t, cursor, m)) if t == tarea.id => (cursor, m),
        _ => {
            let mut m =
                ultima_foto(db, &crate::experiencia::clave_proyecto(proyecto))?.unwrap_or_default();
            // Tarea nueva sobre un proyecto conocido: se cuenta dónde quedó.
            m.novedad = !m.casos.is_empty() || m.pasan.is_some();
            (0, m)
        }
    };
    let priors = Priors::actuales();
    for ev in db.eventos_tarea_desde(&tarea.id, desde)? {
        m.observar(&ev, priors);
        desde = ev.id;
    }
    let mut guardada = m.clone();
    guardada.novedad = false;
    *guarda = Some((tarea.id.clone(), desde, guardada));
    Ok(m)
}

/// La última foto guardada de este proyecto (para iniciar la memoria al empezar o al medir el efecto de sus avisos).
pub(crate) fn foto_inicial(db: &Almacen, proyecto: &Path) -> Result<Option<MemoriaMundo>> {
    ultima_foto(db, &crate::experiencia::clave_proyecto(proyecto))
}

/// Pone la memoria al día y devuelve el aviso de este paso, si hay algo nuevo (y el grupo de control lo entrega).
pub fn aviso_del_paso(db: &Almacen, tarea: &Tarea, proyecto: &Path) -> Result<Option<String>> {
    if !crate::mejoras::activa("mundo_jepa") {
        return Ok(None);
    }
    let m = al_dia(db, tarea, proyecto)?;
    let Some(texto) = m.aviso() else {
        return Ok(None);
    };
    let clase = if !m.rotos().is_empty() {
        "rotos"
    } else {
        "foco"
    };
    let estado = super::efecto_mundo::EstadoAvisoMundo {
        pasan: m.pasan.map_or(0, |(p, _)| p as usize),
        fallan: m.casos.values().filter(|k| k.falla).count(),
        rotos: m.rotos().len(),
    };
    if !super::efecto_mundo::entregar(db, tarea, clase, estado)? {
        return Ok(None);
    }
    Ok(Some(texto))
}

/// Al cerrar la tarea, guarda la foto del proyecto como evento de esa tarea.
pub fn guardar_al_cerrar(db: &Almacen, tarea: &Tarea, proyecto: &Path) -> Result<()> {
    if !crate::mejoras::activa("mundo_jepa") {
        return Ok(());
    }
    let m = al_dia(db, tarea, proyecto)?;
    *cache().lock().unwrap_or_else(|e| e.into_inner()) = None;
    if m.casos.is_empty() && m.pasan.is_none() {
        return Ok(());
    }
    let foto = json!({"proyecto": crate::experiencia::clave_proyecto(proyecto), "memoria": m});
    db.registrar_evento_tarea(&tarea.sesion, &tarea.id, TIPO_EVENTO, &foto.to_string())?;
    Ok(())
}

/// Lo que se usa para estimar los priors.
#[derive(Debug, Default)]
pub struct CuentasPriors {
    pub por_firma: BTreeMap<Firma, (u64, u64)>,
    /// Los intentos dirigidos de las trazas, en orden (sesión, evento), con su tarea.
    pub intentos: Vec<(String, Intento)>,
}

impl CuentasPriors {
    fn sumar(&mut self, firma: Firma, gano: bool) {
        let e = self.por_firma.entry(firma).or_default();
        e.0 += u64::from(gano);
        e.1 += 1;
    }

    /// Repasa las tareas de una traza, sesión por sesión y en orden, con la misma memoria que corre en producción.
    pub fn de_traza(&mut self, ruta: &Path) -> Result<()> {
        use rusqlite::{Connection, OpenFlags};
        let db = Connection::open_with_flags(ruta, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let mut st = db.prepare(
            "SELECT e.id,e.sesion,e.tarea,e.tipo,e.contenido,e.fecha FROM eventos e
             WHERE e.tipo IN ('herramienta','fallo_herramienta') ORDER BY e.sesion, e.id",
        )?;
        let eventos = st
            .query_map([], |r| {
                Ok(Evento {
                    id: r.get(0)?,
                    sesion: r.get(1)?,
                    tarea: r.get(2)?,
                    tipo: r.get(3)?,
                    contenido: r.get(4)?,
                    fecha: r.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        // Priors planos mientras se cuenta, para no aprender de lo que se está estimando.
        let plano = Priors::de_cuentas(&BTreeMap::new(), 2.0, Vec::new());
        let mut sesion = String::new();
        let mut m = MemoriaMundo::default();
        for ev in &eventos {
            if ev.sesion != sesion {
                sesion.clone_from(&ev.sesion);
                m = MemoriaMundo::default();
            }
            // Solo los intentos dirigidos: en una traza vieja el modelo nunca vio el foco que eligió la réplica, así que
            // contar ese foco como intento fallido bajaría la tasa con bloques que no apuntaban ahí.
            for i in m.observar(ev, &plano).into_iter().filter(|i| i.dirigido) {
                self.sumar(i.firma, i.gano);
                self.intentos.push((ev.tarea.clone(), i));
            }
        }
        Ok(())
    }

    /// Turnos de `progreso.json` (proyecto continuo): cada caso que fallaba en un turno con la lista completa es un intento,
    /// ganado si al turno siguiente pasa. Es más grueso que un bloque, así que da tasas más altas.
    pub fn de_progreso(&mut self, ruta: &Path) -> Result<()> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(ruta)?)?;
        let turnos = v["turnos"].as_array().cloned().unwrap_or_default();
        let fallan = |t: &Value| -> Option<BTreeMap<String, String>> {
            let e = &t["eval"];
            let lista = e["fallan"].as_array()?;
            let faltan = e["total"].as_u64()? - e["pasan"].as_u64()?;
            (lista.len() as u64 == faltan).then(|| {
                lista
                    .iter()
                    .filter_map(|x| {
                        Some((
                            x[0].as_str()?.to_owned(),
                            x[1].as_str().unwrap_or("").to_owned(),
                        ))
                    })
                    .collect()
            })
        };
        for par in turnos.windows(2) {
            let (Some(a), Some(b)) = (fallan(&par[0]), fallan(&par[1])) else {
                continue;
            };
            for (id, motivo) in &a {
                self.sumar(Firma::de(motivo), !b.contains_key(id));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn priors() -> Priors {
        let mut c = BTreeMap::new();
        c.insert(Firma::FaltaError, (1, 9));
        c.insert(Firma::ErrorInesperado, (5, 9));
        Priors::de_cuentas(&c, 4.0, Vec::new())
    }

    fn ev(tipo: &str, v: Value) -> Evento {
        Evento {
            id: 0,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: tipo.into(),
            contenido: v.to_string(),
            fecha: 0,
        }
    }

    fn pruebas(comando: &str, salida: &str) -> Evento {
        ev(
            "herramienta",
            serde_json::json!({"nombre": "bash", "argumentos": {"comando": comando}, "salida": salida}),
        )
    }

    fn editar(ruta: &str) -> Evento {
        ev(
            "herramienta",
            serde_json::json!({"nombre": "editar_archivo", "argumentos": {"ruta": ruta, "texto_viejo": "a", "texto_nuevo": "b"}}),
        )
    }

    const TODAS: &str = "FALLA 06_clausuras/06_orden.pampa: salida ['81'], se esperaba ['81', '51']; errores inesperados: ['x']\n\
                         FALLA 11_dic/09_clave.pampa: falta en errores: 'clave no encontrada'\n\
                         FALLA 11_dic/12_literal.pampa: falta en errores: 'clave inválida'\n\
                         200 de 203 casos pasan";

    #[test]
    fn con_etapas_numeradas_el_foco_va_a_la_primera_que_falla() {
        assert_eq!(numero_de_etapa("06_clausuras"), Some(6));
        assert_eq!(numero_de_etapa("parser"), None);
        assert_eq!(numero_de_etapa("06"), None);
        let p = priors();
        let salida = "FALLA 02_expresiones/01_suma.pampa: salida [], se esperaba ['3']\n\
                      FALLA 14_programas/01_a.pampa: salida [], se esperaba ['1']\n\
                      FALLA 14_programas/02_b.pampa: salida [], se esperaba ['1']\n\
                      FALLA 14_programas/03_c.pampa: salida [], se esperaba ['1']\n\
                      FALLA 13_errores/01_x.pampa: salida [], se esperaba ['1']\n\
                      198 de 203 casos pasan";
        // Con cualquier semilla de Thompson, el foco es la etapa 02 aunque la 14 tenga más casos.
        for bloques in 0..20 {
            let mut m = MemoriaMundo {
                bloques,
                ..Default::default()
            };
            m.observar(&pruebas("python3 tests/correr.py", salida), &p);
            assert!(
                m.foco
                    .as_deref()
                    .is_some_and(|f| f.starts_with("02_expresiones")),
                "{:?}",
                m.foco
            );
        }
    }

    #[test]
    fn firma_manda_la_mas_grave() {
        assert_eq!(
            Firma::de("salida [], se esperaba ['1']; errores inesperados: ['x']"),
            Firma::ErrorInesperado
        );
        assert_eq!(
            Firma::de("falta en errores: 'x'; 19 líneas de error: ['Traceback (most…"),
            Firma::SeCae
        );
        assert_eq!(
            Firma::de("errores inesperados: ['se cayó en pampa/i.py:3 en f: IndexError: x']"),
            Firma::SeCae
        );
        assert_eq!(Firma::de("tardó más de 5 s"), Firma::Tiempo);
        assert_eq!(
            Firma::de("falta un error en la línea 2; falta un error en la línea 3"),
            Firma::Sintaxis
        );
        assert_eq!(
            Firma::de("salida ['B.m'], se esperaba ['A.m']"),
            Firma::SalidaDistinta
        );
        assert_eq!(Firma::de("código 70, se esperaba 65"), Firma::CodigoSalida);
    }

    #[test]
    fn lee_alcance_y_recortes() {
        let c = leer_corrida(
            "python3 tests/correr.py 06 2>&1",
            "FALLA 06_a/x.pampa: salida []\n11 de 12 casos pasan",
        );
        assert_eq!(c.filtros, vec!["06".to_owned()]);
        assert!(
            c.completa && c.cuenta.is_none(),
            "una etapa no es la cuenta total"
        );
        let c = leer_corrida("python3 tests/correr.py 2>&1 | tail -5", TODAS);
        assert!(
            c.filtros.is_empty() && c.completa,
            "tres FALLA y faltan tres: cuadra"
        );
        let c = leer_corrida(
            "python3 tests/correr.py 2>&1 | tail -3",
            TODAS.split_once('\n').unwrap().1,
        );
        assert!(!c.completa, "se ven dos de las tres");
        assert_eq!(c.cuenta, Some((200, 203)));
        let c = leer_corrida(
            "cargo test parser",
            "test parser::a ... ok\ntest parser::b ... FAILED\ntest result: FAILED. 1 passed; 1 failed",
        );
        assert_eq!(c.filtros, vec!["parser".to_owned()]);
        assert_eq!(c.pasan_ids, vec!["parser::a".to_owned()]);
        assert_eq!(c.fallan[0].0, "parser::b");
    }

    #[test]
    fn aprende_del_bloque_y_detecta_lo_roto() {
        let p = priors();
        let mut m = MemoriaMundo::default();
        m.observar(&pruebas("python3 tests/correr.py", TODAS), &p);
        assert_eq!(m.pasan, Some((200, 203)));
        assert!(m.foco.is_some());
        // Arregla las dos de 11 y rompe 05 (que antes pasaba: no estaba en la lista completa con el mismo total).
        m.observar(&editar("pampa/dic.py"), &p);
        let intentos = m.observar(
            &pruebas(
                "python3 tests/correr.py",
                "FALLA 06_clausuras/06_orden.pampa: salida ['81']; errores inesperados: ['x']\n\
                 FALLA 05_fun/02_ret.pampa: salida [], se esperaba ['3']\n\
                 201 de 203 casos pasan",
            ),
            &p,
        );
        assert!(
            intentos
                .iter()
                .any(|i| i.gano && i.firma == Firma::FaltaError),
            "{intentos:?}"
        );
        assert_eq!(m.rotos(), vec!["05_fun/02_ret.pampa"]);
        assert_eq!(m.mejor, Some((201, 203)));
        let aviso = m.aviso().unwrap();
        assert!(
            aviso.contains("Rompiste 1 que ya pasaba: 05_fun/02_ret.pampa"),
            "{aviso}"
        );
        assert!(aviso.contains("arregló 2"), "{aviso}");
    }

    #[test]
    fn una_corrida_recortada_no_da_por_arreglado_lo_que_no_ve() {
        let p = priors();
        let mut m = MemoriaMundo::default();
        m.observar(&pruebas("python3 tests/correr.py", TODAS), &p);
        m.observar(&editar("a.py"), &p);
        m.observar(
            &pruebas(
                "python3 tests/correr.py | tail -1",
                "200 de 203 casos pasan",
            ),
            &p,
        );
        assert_eq!(m.casos.values().filter(|k| k.falla).count(), 3);
        assert!(m.aviso().unwrap().contains("vino recortada"));
        // Una etapa sola no toca lo de las otras.
        m.observar(&editar("a.py"), &p);
        m.observar(
            &pruebas("python3 tests/correr.py 06", "12 de 12 casos pasan"),
            &p,
        );
        assert!(!m.casos["06_clausuras/06_orden.pampa"].falla);
        assert!(m.casos["11_dic/09_clave.pampa"].falla);
    }

    #[test]
    fn unittest_discover_completo_borra_las_fallas_viejas() {
        let p = priors();
        let mut m = MemoriaMundo::default();
        let falla = "FAIL: test_respeta_el_plazo (tests.test_api.Api.test_respeta_el_plazo)\n\
                     ----------------------------------------------------------------------\n\
                     Ran 2 tests in 0.001s\n\nFAILED (failures=1)";
        m.observar(
            &pruebas(
                "python3 -m unittest discover -s tests -t . 2>&1 | tail -20",
                falla,
            ),
            &p,
        );
        assert!(m.casos["test_respeta_el_plazo"].falla);
        m.observar(&editar("servicio/reloj.py"), &p);
        let ok = "..\n----------------------------------------------------------------------\nRan 2 tests in 0.000s\n\nOK";
        m.observar(
            &pruebas("python3 -m unittest discover -s tests -t .", ok),
            &p,
        );
        assert!(!m.casos["test_respeta_el_plazo"].falla);
        let aviso = m.aviso().unwrap_or_default();
        assert!(!aviso.contains("Sigue con"), "{aviso}");
        assert_eq!(
            filtros_de("python3 -m unittest discover -s tests -t . -p 'test_*.py'"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn una_corrida_filtrada_sin_cuenta_no_pisa_el_total() {
        let p = priors();
        let mut m = MemoriaMundo::default();
        m.observar(&pruebas("python3 tests/correr.py", TODAS), &p);
        let antes = m.pasan;
        m.observar(&editar("a.py"), &p);
        m.observar(
            &pruebas(
                "python3 tests/correr.py 2>&1 | grep -E \"FALLA|pasan\" | head -40",
                "FALLA 06_clausuras/06_orden.pampa: salida []\nFALLA 11_dic/09_clave.pampa: salida []",
            ),
            &p,
        );
        assert_eq!(m.pasan, antes);
        assert!(!m.aviso().unwrap_or_default().contains("Pasan 0 de 2"));
    }

    #[test]
    fn el_foco_cambia_cuando_un_grupo_no_avanza() {
        let p = priors();
        let mut m = MemoriaMundo::default();
        let salida = "FALLA 06_c/a.pampa: salida []; errores inesperados: ['x']\n\
                      FALLA 06_c/b.pampa: salida []; errores inesperados: ['x']\n\
                      FALLA 13_s/a.pampa: falta un error en la línea 2\n\
                      FALLA 13_s/b.pampa: falta un error en la línea 2\n\
                      199 de 203 casos pasan";
        m.observar(&pruebas("python3 tests/correr.py", salida), &p);
        let mut focos = BTreeSet::new();
        for _ in 0..12 {
            focos.insert(m.foco.clone().unwrap());
            m.observar(&editar("x.py"), &p);
            m.observar(&pruebas("python3 tests/correr.py", salida), &p);
        }
        assert_eq!(
            focos.len(),
            2,
            "sin ganar nada, prueba también el otro grupo: {focos:?}"
        );
        assert!(m.aviso().unwrap().contains("Déjalos para después"));
    }

    #[test]
    fn priors_del_binario_cargan() {
        let p = Priors::actuales();
        assert!(p.kappa > 0.0 && !p.firmas.is_empty());
    }

    #[test]
    fn la_foto_del_proyecto_pasa_de_una_tarea_a_la_siguiente() -> Result<()> {
        use crate::tipos::{MotorConfig, ahora};
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir(&proyecto)?;
        std::fs::write(proyecto.join("SPEC.md"), "# Intérprete de prueba\n")?;
        let db = Almacen::abrir(&dir.path().join("e.sqlite"))?;
        let motor = MotorConfig::Polystrata {
            url: "http://127.0.0.1:1".into(),
            modelo: "m".into(),
        };
        db.crear_raiz("raiz", &proyecto, motor, 131_072, false, false)?;
        let sesion = db.crear_sesion("raiz", None)?.id;
        let t1 = db.encolar(&sesion, "x", 60, 0, ahora(), ahora() + 600)?;
        let e = pruebas("python3 tests/correr.py", TODAS);
        db.registrar_evento_tarea(&sesion, &t1.id, &e.tipo, &e.contenido)?;
        let m1 = al_dia(&db, &t1, &proyecto)?;
        assert_eq!(m1.pasan, Some((200, 203)));
        assert!(m1.aviso().is_some(), "la corrida es novedad");
        assert!(
            al_dia(&db, &t1, &proyecto)?.aviso().is_none(),
            "y se cuenta una vez"
        );
        // La foto se guarda a mano aquí (el interruptor está apagado en pruebas).
        let foto =
            json!({"proyecto": crate::experiencia::clave_proyecto(&proyecto), "memoria": m1});
        db.registrar_evento_tarea(&sesion, &t1.id, TIPO_EVENTO, &foto.to_string())?;
        *cache().lock().unwrap() = None;
        let t2 = db.encolar(&sesion, "y", 60, 0, ahora(), ahora() + 600)?;
        let m2 = al_dia(&db, &t2, &proyecto)?;
        assert_eq!(m2.casos, m1.casos);
        assert!(
            m2.aviso().unwrap().contains("Pasan 200 de 203"),
            "la tarea nueva empieza sabiendo dónde quedó"
        );
        Ok(())
    }

    #[test]
    fn una_lista_cortada_que_cuadra_con_la_cuenta_es_completa() {
        let salida = "FALLA a/1.pampa: falta en errores: 'x'\nFALLA b/2.pampa: salida [], se esperaba ['1']\n201 de 203 casos pasan";
        let c = leer_corrida("python3 tests/correr.py 2>&1 | tail -5", salida);
        assert!(c.completa, "dos FALLA y la cuenta dice que faltan dos");
        let c = leer_corrida(
            "python3 tests/correr.py 2>&1 | tail -3",
            &salida.replacen("200", "199", 1).replace("201 de", "199 de"),
        );
        assert!(!c.completa, "faltan cuatro y se ven dos");
        let c = leer_corrida(
            "python3 tests/correr.py 06 2>&1 | tail -5",
            "FALLA 06_x/1.pampa: falta en errores: 'x'\n14 de 15 casos pasan",
        );
        assert!(
            c.completa && c.cuenta.is_none(),
            "la cuenta de un filtro vale para su alcance, no para el proyecto"
        );
    }

    /// Cuántas corridas de pruebas ve completas la memoria en una traza real y cuántos casos ve arreglarse.
    /// `HARNESS_VIVO_REPLAY_ESTADO=…/estado.sqlite cargo test --lib medir_visibilidad -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn medir_visibilidad_en_traza_real() -> Result<()> {
        use rusqlite::{Connection, OpenFlags};
        let Ok(ruta) = std::env::var("HARNESS_VIVO_REPLAY_ESTADO") else {
            return Ok(());
        };
        let db = Connection::open_with_flags(&ruta, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let mut st = db.prepare(
            "SELECT contenido FROM eventos WHERE tipo='herramienta' ORDER BY sesion, id",
        )?;
        let filas = st
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let (mut corridas, mut completas, mut con_cuenta, mut ganados) = (0, 0, 0, 0);
        let (mut avisos, mut largo, mut rompiste, mut frescos) = (0, 0, 0, 0);
        let mut m = MemoriaMundo::default();
        let plano = Priors::de_cuentas(&BTreeMap::new(), 2.0, Vec::new());
        for c in &filas {
            let v: Value = serde_json::from_str(c)?;
            let comando = v["argumentos"]["comando"].as_str().unwrap_or_default();
            if v["nombre"] == "bash" && crate::contexto::es_comprobacion_pub(comando) {
                let salida = crate::experiencia::texto_de_comprobacion(
                    v["salida"].as_str().unwrap_or_default(),
                );
                let k = leer_corrida(comando, &salida);
                if k.reconocida {
                    corridas += 1;
                    completas += usize::from(k.completa);
                    con_cuenta += usize::from(k.cuenta.is_some());
                    m.observar_corrida(&k, &plano);
                    ganados += m.ultimo.ganados.len();
                    if let Some(a) = m.aviso().inspect(|_| m.novedad = false) {
                        avisos += 1;
                        largo += a.len();
                        if a.contains("Rompiste") && rompiste < 4 && std::env::var("VER").is_ok() {
                            eprintln!(
                                "--- {comando}\n{}\n>>> {a}",
                                salida.lines().take(6).collect::<Vec<_>>().join("\n")
                            );
                        }
                        rompiste += usize::from(a.contains("Rompiste"));
                        if a.contains("Rompiste") {
                            let vistos = m
                                .rotos()
                                .iter()
                                .filter(|id| k.fallan.iter().any(|(x, _)| x == *id))
                                .count();
                            frescos += usize::from(vistos == m.rotos().len());
                        }
                    }
                }
            }
        }
        eprintln!(
            "corridas {corridas}, completas {completas}, con cuenta del proyecto {con_cuenta}, casos ganados vistos {ganados}"
        );
        eprintln!(
            "avisos {avisos}, largo medio {} caracteres, con «Rompiste» {rompiste} (todos vistos en esa misma corrida: {frescos})",
            largo / avisos.max(1)
        );
        Ok(())
    }

    #[test]
    fn el_filtro_de_una_etapa_no_alcanza_casos_de_otra_con_el_mismo_numero() {
        let f = vec!["03".to_owned()];
        assert!(en_alcance("03_variables/05.pampa", &f));
        assert!(
            !en_alcance("14_programas/03_bfs.pampa", &f),
            "esto daba «Rompiste» falsos"
        );
        assert!(en_alcance(
            "03_variables/05.pampa",
            &["tests/casos/03_variables".to_owned()]
        ));
        assert!(en_alcance(
            "03_variables/05.pampa",
            &["tests/casos/03_variables/05.pampa".to_owned()]
        ));
        assert!(en_alcance("parser::a", &["parser".to_owned()]));
    }
    #[test]
    fn traza_informe_en_cascada_no_deja_fallas_viejas() {
        // Tareas largas del 18-12, brazo «mundo»: después de que todo pasó, el aviso seguía mandando a
        // `test_sin_ventas` y el modelo pasó ~10 pasos dudando del harness.
        let p = priors();
        let mut m = MemoriaMundo::default();
        let corridas: &[(&str, &str)] = &[
            (
                "python3 -m unittest discover -s tests -t . 2>&1 | tail -30",
                "comprobación falló (exit enmascarado por pipe).\nE\n======================================================================\nERROR: tests.test_informe (unittest.loader._FailedTest.tests.test_informe)\n----------------------------------------------------------------------\nImportError: Failed to import test module: tests.test_informe\nTraceback (most recent call last):\n  File \"/usr/lib/python3.13/unittest/loader.py\", line 403, in _find_test_path\n    module = self._get_module_from_name(name)\n  File \"/usr/lib/python3.13/unittest/loader.py\", line 346, in _get_module_from_name\n    __import__(name)\n    ~~~~~~~~~~^^^^^^\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/tests/test_informe.py\", line 4, in <module>\n    from informe.principal import generar\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/informe/principal.py\", line 2, in <module>\n    from .formato import miles, moneda\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/informe/formato.py\", line 1\n    def miles(n: int) -> str\n                            ^\nSyntaxError: expected ':'\n\n\n----------------------------------------------------------------------\nRan 1 test in 0.000s\n\nFAILED (errors=1)\n",
            ),
            (
                "python3 -m unittest discover -s tests -t . 2>&1 | tail -30",
                "comprobación falló (exit enmascarado por pipe).\n----------------------------------------------------------------------\nTraceback (most recent call last):\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/tests/test_informe.py\", line 10, in test_informe\n    texto = generar(ventas, date(2026, 11, 1), date(2026, 12, 30))\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/informe/principal.py\", line 9, in generar\n    f\"Informe {periodo(desde, hasta)}\",\n               ~~~~~~~^^^^^^^^^^^^^^\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/informe/fechas.py\", line 14, in periodo\n    return f\"{desde.day} de {nombre_mes(desde)} al {hasta.day} de {nombre_mes(hasta)} de {hasta.year}\"\n                                                                   ~~~~~~~~~~^^^^^^^\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/informe/fechas.py\", line 8, in nombre_mes\n    return MESES[d.month]\n           ~~~~~^^^^^^^^^\nIndexError: list index out of range\n\n======================================================================\nERROR: test_sin_ventas (tests.test_informe.Informe.test_sin_ventas)\n----------------------------------------------------------------------\nTraceback (most recent call last):\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/tests/test_informe.py\", line 19, in test_sin_ventas\n    texto = generar([], date(2026, 1, 1), date(2026, 1, 31))\n  File \"/root/.cache/harness-vivo/ab_largas/mundo/ws_L2_informe_en_cascada_r9/informe/principal.py\", line 12, in generar\n    f\"Total: {moneda(totl)}\",\n                     ^^^^\nNameError: name 'totl' is not defined. Did you mean: 'total'?\n\n----------------------------------------------------------------------\nRan 3 tests in 0.002s\n\nFAILED (errors=2)\n",
            ),
            (
                "python3 -m unittest discover -s tests -t . 2>&1 | tail -30",
                "...\n----------------------------------------------------------------------\nRan 3 tests in 0.000s\n\nOK\n",
            ),
            (
                "python3 -m unittest discover -s tests -t .",
                "\nstderr:\n...\n----------------------------------------------------------------------\nRan 3 tests in 0.000s\n\nOK\n",
            ),
            (
                "python3 -m unittest tests.test_informe.Informe.test_sin_ventas",
                "\nstderr:\n.\n----------------------------------------------------------------------\nRan 1 test in 0.000s\n\nOK\n",
            ),
        ];
        for (i, (cmd, salida)) in corridas.iter().enumerate() {
            if i > 0 {
                m.observar(&editar("informe/principal.py"), &p);
            }
            m.observar(&pruebas(cmd, salida), &p);
        }
        let aviso = m.aviso().unwrap_or_default();
        assert!(!aviso.contains("Sigue con"), "{aviso}");
        assert!(
            m.casos.values().all(|k| !k.falla),
            "{:?}",
            m.casos.keys().collect::<Vec<_>>()
        );
    }

    #[test]
    fn el_motivo_de_unittest_y_pytest_sale_de_su_bloque() {
        let unittest = "======================================================================\n\
                        ERROR: test_sin_ventas (tests.test_informe.Informe.test_sin_ventas)\n\
                        ----------------------------------------------------------------------\n\
                        Traceback (most recent call last):\n  \
                        File \"/w/informe/principal.py\", line 12, in generar\n    \
                        f\"Total: {moneda(totl)}\",\n\
                        NameError: name 'totl' is not defined. Did you mean: 'total'?\n\n\
                        ======================================================================\n\
                        FAIL: test_total (tests.test_informe.Informe.test_total)\n\
                        ----------------------------------------------------------------------\n\
                        Traceback (most recent call last):\n  \
                        File \"/w/tests/test_informe.py\", line 9, in test_total\n\
                        AssertionError: '1.000' != '1000'\n\n\
                        ----------------------------------------------------------------------\n\
                        Ran 3 tests in 0.002s\n\nFAILED (failures=1, errors=1)";
        let c = leer_corrida("python3 -m unittest discover -s tests -t .", unittest);
        assert_eq!(
            c.fallan,
            vec![
                (
                    "test_sin_ventas".to_owned(),
                    "se cayó: NameError: name 'totl' is not defined. Did you mean: 'total'?"
                        .to_owned()
                ),
                (
                    "test_total".to_owned(),
                    "AssertionError: '1.000' != '1000'".to_owned()
                ),
            ]
        );
        assert_eq!(Firma::de(&c.fallan[0].1), Firma::SeCae);
        assert_eq!(Firma::de(&c.fallan[1].1), Firma::SalidaDistinta);
        // `pytest -v` nombra la falla sin motivo; el resumen corto la repite con él.
        let pytest = "tests/test_a.py::test_uno FAILED\ntests/test_a.py::test_dos PASSED\n\
                      FAILED tests/test_a.py::test_uno - assert 1 == 2";
        let c = leer_corrida("pytest -v", pytest);
        assert_eq!(
            c.fallan,
            vec![(
                "tests/test_a.py::test_uno".to_owned(),
                "assert 1 == 2".to_owned()
            )]
        );
        // Sin motivo, el aviso nombra el caso sin paréntesis vacíos.
        assert_eq!(con_motivo("test_x", ""), "test_x");
    }

    #[test]
    fn una_prueba_de_unittest_corrida_sola_borra_su_falla() {
        let p = priors();
        let mut m = MemoriaMundo::default();
        let falla = "ERROR: test_sin_ventas (tests.test_informe.Informe.test_sin_ventas)\n\
                     ----------------------------------------------------------------------\n\
                     NameError: name 'totl' is not defined\n\n\
                     ----------------------------------------------------------------------\n\
                     Ran 3 tests in 0.002s\n\nFAILED (errors=1)";
        m.observar(
            &pruebas("python3 -m unittest discover -s tests -t .", falla),
            &p,
        );
        assert!(m.casos["test_sin_ventas"].falla);
        m.observar(&editar("informe/principal.py"), &p);
        let ok = ".\n----------------------------------------------------------------------\nRan 1 test in 0.000s\n\nOK";
        m.observar(
            &pruebas(
                "python3 -m unittest tests.test_informe.Informe.test_sin_ventas",
                ok,
            ),
            &p,
        );
        assert!(!m.casos["test_sin_ventas"].falla);
        assert!(!en_alcance(
            "test_con_ventas",
            &["tests.test_informe.Informe.test_sin_ventas".into()]
        ));
    }
}

#[cfg(test)]
mod pruebas_foto_grande {
    use super::*;
    use crate::tipos::{MotorConfig, ahora};

    /// El corte del brazo «mundo» del 21-12: una foto con los 203 casos de Pampa pasa de 32 KB.
    #[test]
    fn foto_de_203_casos_se_guarda_y_se_vuelve_a_leer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        let sesion = db.crear_sesion("raiz", None)?;
        let tarea = db.encolar(
            &sesion.id,
            "Escribe el intérprete",
            20,
            1,
            ahora(),
            ahora() + 600,
        )?;
        let mut m = MemoriaMundo::default();
        for i in 0..203 {
            let etapa = format!("{:02}_etapa", i % 14 + 1);
            m.casos.insert(
                format!("{etapa}/caso_numero_{i:03}_con_nombre_largo.pmp"),
                Caso {
                    firma: Firma::SalidaDistinta,
                    falla: i % 3 == 0,
                    paso_alguna_vez: true,
                    motivo: "salida distinta: se esperaba «[1, 2, 3]» y salió «[1, 2]» en la línea 4 del caso".repeat(2)
                        .chars().take(140).collect(),
                },
            );
        }
        m.pasan = Some((148, 203));
        let foto = json!({"proyecto": "pampa", "memoria": m}).to_string();
        db.registrar_evento_tarea(&sesion.id, &tarea.id, TIPO_EVENTO, &foto)?;
        // Antes: el evento quedaba cortado a 32 KB, con JSON inválido, y esta lectura fallaba con «malformed JSON».
        ultima_foto(&db, "pampa")?;
        // Una base con un evento así (la del 21-12) sigue sirviendo: se lo salta.
        db.db.execute(
            "INSERT INTO eventos(sesion,tarea,tipo,contenido,fecha) VALUES(?1,?2,?3,'{\"proyecto\":\"pampa\",\"mem',0)",
            rusqlite::params![sesion.id, tarea.id, TIPO_EVENTO],
        )?;
        ultima_foto(&db, "pampa")?;
        Ok(())
    }
}
