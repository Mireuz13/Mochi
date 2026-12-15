use crate::{
    memoria::{
        PasajeVisto, TipoFuente,
        reranker::{sanitizar_identificador, sanitizar_segmento},
    },
    persistencia::Almacen,
    temporal,
    tipos::*,
};
use anyhow::Result;
use regex::Regex;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    sync::LazyLock,
};

#[derive(Debug, Clone, Serialize)]
pub struct CandidatoCierre {
    pub perfil: String,
    pub senal: Option<i64>,
    #[serde(skip)]
    pub activo: bool,
}

pub(crate) fn candidato(
    db: &Almacen,
    linaje: &[Perfil],
    tarea: &str,
) -> Result<Option<CandidatoCierre>> {
    if let Some(p) = linaje
        .iter()
        .find(|p| p.especializacion == Some(Especializacion::CierreVerificable))
    {
        return Ok(Some(CandidatoCierre {
            perfil: p.id.clone(),
            senal: None,
            activo: true,
        }));
    }
    let senal = db
        .recientes_tarea(tarea, "cierre_sin_evidencia", 1)?
        .first()
        .map(|e| e.id);
    let Some(senal) = senal else {
        return Ok(None);
    };
    let Some(p) = db.especialista_cierre(&linaje[0].id)? else {
        return Ok(None);
    };
    let activa = db
        .recientes_tarea(tarea, "decision", 1)?
        .first()
        .and_then(|e| serde_json::from_str::<Value>(&e.contenido).ok())
        .is_some_and(|e| e["especialista_cierre"]["perfil"] == p.id);
    Ok(Some(CandidatoCierre {
        perfil: p.id,
        senal: Some(senal),
        activo: activa,
    }))
}

pub(crate) trait PoliticaCierre {
    fn evidencias(&self, db: &Almacen, tarea: &Tarea, c: &Criterio) -> Result<Vec<String>>;
}

struct CierreBase;
struct CierreVerificable(CierreBase);

impl PoliticaCierre for CierreBase {
    fn evidencias(&self, db: &Almacen, tarea: &Tarea, c: &Criterio) -> Result<Vec<String>> {
        db.evidencias_pendientes(&tarea.id, c)
    }
}

impl PoliticaCierre for CierreVerificable {
    fn evidencias(&self, db: &Almacen, tarea: &Tarea, c: &Criterio) -> Result<Vec<String>> {
        let mut pendientes = self.0.evidencias(db, tarea, c)?;
        // Revalidar revisiones sólo después de verificar la existencia en el padre.
        // Esto evita pedirle al agente ejecutar dos veces la misma operación.
        if !pendientes.is_empty() {
            return Ok(pendientes);
        }
        let perfil = db.sesion(&tarea.sesion)?.perfil;
        let comandos = db.recursos(&perfil, "herramienta")?;
        let observaciones = if c.observaciones.is_empty() {
            Vec::new()
        } else {
            db.recursos(&perfil, "observacion")?
        };
        let requisitos = [
            (
                "herramienta",
                "nombre",
                "perfil_herramienta",
                "revision_herramienta",
                c.herramientas.as_slice(),
            ),
            (
                "observacion",
                "clave",
                "perfil_observacion",
                "revision_observacion",
                c.observaciones.as_slice(),
            ),
        ];
        let mut stmt = db.db.prepare(
            "SELECT EXISTS(SELECT 1 FROM eventos WHERE tarea=?1 AND tipo=?2 AND
             CASE WHEN json_valid(contenido) THEN json_extract(contenido,?3)=?4 AND
               json_extract(contenido,?5)=?6 AND json_extract(contenido,?7)=?8 ELSE 0 END)",
        )?;
        for (tipo, campo, padre, revision, esperadas) in requisitos {
            if esperadas.is_empty() {
                continue;
            }
            let recursos = if tipo == "herramienta" {
                &comandos
            } else {
                &observaciones
            };
            for requisito in esperadas {
                let clave = if tipo == "herramienta" {
                    let Some(alias) = requisito.strip_prefix("comando.") else {
                        continue;
                    };
                    alias.to_owned()
                } else {
                    requisito.to_ascii_lowercase()
                };
                let Some(r) = recursos.iter().find(|r| r.clave == clave) else {
                    pendientes.push(format!("la fuente {requisito} ya no está disponible"));
                    continue;
                };
                if tipo == "observacion" && !temporal::observacion_con_fuente_vigente(r, &comandos)
                {
                    pendientes.push(format!(
                        "la observación {requisito} necesita una fuente registrada vigente"
                    ));
                    continue;
                }
                let (etiqueta, valor) = if tipo == "herramienta" {
                    ("herramienta", requisito.as_str())
                } else {
                    ("observacion_confirmada", clave.as_str())
                };
                let vigente: bool = stmt.query_row(
                    params![
                        tarea.id,
                        etiqueta,
                        format!("$.{campo}"),
                        valor,
                        format!("$.{padre}"),
                        r.perfil,
                        format!("$.{revision}"),
                        r.revision,
                    ],
                    |r| r.get(0),
                )?;
                if !vigente {
                    pendientes.push(format!(
                        "la evidencia de {requisito} debe corresponder a la revisión vigente {}",
                        r.revision
                    ));
                }
            }
        }
        Ok(pendientes)
    }
}

fn politica(especializado: bool) -> &'static dyn PoliticaCierre {
    static BASE: CierreBase = CierreBase;
    static ESPECIALISTA: CierreVerificable = CierreVerificable(CierreBase);
    if especializado { &ESPECIALISTA } else { &BASE }
}

pub(crate) fn evidencias(
    db: &Almacen,
    tarea: &Tarea,
    c: &Criterio,
    especializado: bool,
) -> Result<Vec<String>> {
    politica(especializado).evidencias(db, tarea, c)
}

pub(crate) fn orientar(
    db: &Almacen,
    tarea: &Tarea,
    criterio: Option<&Criterio>,
    comandos: &[Recurso],
    fuentes: &[String],
) -> Result<String> {
    let Some(c) = criterio else {
        return Ok(String::new());
    };
    let pendientes = evidencias(db, tarea, c, true)?;
    if pendientes.is_empty() {
        return Ok("Los requisitos operativos de cierre están comprobados en esta tarea. Si ya tienes el resultado solicitado, finaliza con esa evidencia.".into());
    }
    let mut texto = format!(
        "Continúa desde el avance guardado y verifica estas operaciones pendientes antes de cerrar. Conserva los efectos ya confirmados.\n{}",
        pendientes.join("\n")
    );
    for n in &c.herramientas {
        if let Some(alias) = n.strip_prefix("comando.")
            && comandos.iter().any(|r| r.clave == alias)
            && pendientes
                .iter()
                .any(|p| *p == format!("falta ejecutar {n} con éxito en esta tarea"))
        {
            let llamada = json!({"accion":"herramienta","nombre":n,"argumentos":{}});
            texto.push_str(&format!("\nLlamada aprobada {llamada}"));
        }
    }
    if !fuentes.is_empty() {
        texto.push_str(&format!(
            "\nFuentes disponibles de observación\n{}",
            fuentes.join("\n")
        ));
    }
    Ok(texto)
}

// ---------------------------------------------------------------------------
// Atribución verificada de PDFs y fuentes de conocimiento (`rag_reranker`)
// ---------------------------------------------------------------------------

/// Cita de fuente extraída de una respuesta (`doc_id#pagina` o `fuente_id#chunk`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitaExtraida {
    pub id_cita: String,
    pub doc_id: String,
    pub pagina: String,
    pub contexto: String,
}

/// Cita que no pudo verificarse contra los pasajes recuperados en la sesión.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CitaInvalida {
    pub id_cita: String,
    pub doc_id: String,
    pub pagina: String,
    pub motivo: String,
}

/// Atribución individual de un documento visto (`vista`) y verificado (`verificado` / `ayudo`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtribucionFuente {
    pub id_cita: String,
    pub doc_id: String,
    pub pagina: String,
    pub tipo_fuente: TipoFuente,
    pub puntaje_recall: f32,
    pub puntaje_reranker: f32,
    pub posicion_recall: usize,
    pub posicion_rerank: usize,
    pub vista: bool,
    pub verificado: bool,
    pub ayudo: bool,
    pub motivo: String,
    /// Clave estable anonimizada (sin rutas ni contenido) para `memoria.recuperar` y `experiencia`.
    pub clave_anonima: String,
}

/// Informe consolidado de verificación de citas y atribución de fuentes al cierre.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InformeAtribucionFuentes {
    pub citas_encontradas: Vec<CitaExtraida>,
    pub citas_invalidas: Vec<CitaInvalida>,
    pub atribuciones: Vec<AtribucionFuente>,
}

impl InformeAtribucionFuentes {
    pub fn aprobado(&self) -> bool {
        self.citas_invalidas.is_empty()
    }
}

/// Observador OOP `Send + Sync` para publicar eventos `SOURCE_VERIFIED` hacia AG-UI sin acoplar HTTP.
pub trait ObservadorFuentes: Send + Sync {
    fn al_verificar_fuente(&self, atribucion: &AtribucionFuente);
}

/// Genera una clave estable y anonimizada para una fuente `(doc_id, pagina)` sin fugas personales.
pub fn clave_fuente_anonima(doc_id: &str, pagina: &str) -> String {
    let doc = sanitizar_identificador(doc_id).to_ascii_lowercase();
    let pag = sanitizar_segmento(pagina).to_ascii_lowercase();
    let digest = Sha256::digest(format!("{doc}#{pag}").as_bytes());
    format!("src_{}", hex::encode(&digest[..8]))
}

static RE_CITA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"([A-Za-z0-9][A-Za-z0-9._/-]{0,127})#([A-Za-z0-9_-]{1,32})").expect("regex citas")
});

const PREFIJOS_NO_DOC: &[&str] = &[
    "pr", "issue", "mr", "bug", "ticket", "pull", "commit", "c", "f", "paso", "step", "task",
    "tarea", "evento", "event", "todo", "fixme", "err", "error", "ref",
];

/// Extrae citas en formato `doc_id#pagina` o `fuente_id#chunk` evitando falsos positivos de URLs y `PR#12`.
pub fn extraer_citas(texto: &str) -> Vec<CitaExtraida> {
    let mut salida = Vec::new();
    for cap in RE_CITA.captures_iter(texto) {
        let Some(m) = cap.get(0) else { continue };
        let Some(doc_m) = cap.get(1) else { continue };
        let Some(pag_m) = cap.get(2) else { continue };

        // Ignorar anclas dentro de URLs (`https://host/ruta#sec1`) o mitades de palabra,
        // pero SÍ capturar rutas relativas a documentos como `docs/falso.pdf#p99` (K10).
        let prefijo = &texto[..m.start()];
        if prefijo
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | ':'))
        {
            continue;
        }
        if prefijo.ends_with("://") || prefijo.ends_with("//") {
            continue;
        }
        let ult_token = prefijo
            .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\'' | '`'))
            .next()
            .unwrap_or("");
        if ult_token.contains("://")
            || ult_token.starts_with("http")
            || ult_token.starts_with("www.")
        {
            continue;
        }

        let pag = pag_m.as_str();
        // Exigir al menos un dígito en página/chunk (ej. `p12`, `3`, `chunk2`, `c0`, `l40`).
        if !pag.chars().any(|c| c.is_ascii_digit()) {
            continue;
        }
        let doc = doc_m.as_str().trim_start_matches('/');
        if doc.is_empty()
            || doc.contains("://")
            || PREFIJOS_NO_DOC.contains(&doc.to_ascii_lowercase().as_str())
        {
            continue;
        }
        let inicio_win = retroceder_borde_utf8(texto, m.start().saturating_sub(140));
        let fin_win = avanzar_borde_utf8(texto, (m.end() + 140).min(texto.len()));
        let ventana = &texto[inicio_win..fin_win];
        let clausula =
            extraer_clausula_local(ventana, m.start() - inicio_win, m.end() - inicio_win);

        salida.push(CitaExtraida {
            id_cita: format!("{doc}#{pag}"),
            doc_id: doc.to_owned(),
            pagina: pag.to_owned(),
            contexto: clausula,
        });
    }
    salida
}

fn retroceder_borde_utf8(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn avanzar_borde_utf8(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn extraer_clausula_local(ventana: &str, inicio_rel: usize, fin_rel: usize) -> String {
    let antes = &ventana[..inicio_rel.min(ventana.len())];
    let despues = &ventana[fin_rel.min(ventana.len())..];
    // K10: cortar también en fronteras de oración `. ` (punto seguido de espacio/salto) para no
    // mezclar palabras de la oración anterior/siguiente con la afirmación de la cita actual.
    let izq_puntuacion = antes.rfind(['\n', ';', '!', '?']).map(|i| i + 1);
    let izq_punto = antes.rfind(". ").map(|i| i + 2);
    let izq = match (izq_puntuacion, izq_punto) {
        (Some(a), Some(b)) => a.max(b),
        (a, b) => a.or(b).unwrap_or(0),
    };
    let der_puntuacion = despues.find(['\n', ';', '!', '?']);
    let der_punto = despues.find(". ");
    let der_rel = match (der_puntuacion, der_punto) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let der = der_rel.map_or(ventana.len(), |i| fin_rel + i);
    ventana[izq..der.min(ventana.len())].trim().to_owned()
}

fn pagina_canonica(pag: &str) -> (Option<&'static str>, String) {
    let low = sanitizar_segmento(pag).to_ascii_lowercase();
    // K10: preservar la categoría del prefijo (`p` vs `c` vs `s` vs `l`) para no confundir
    // página 1 (`p1`) con chunk 1 (`c1`) o línea 1 (`l1`).
    for (pref, cat) in [
        ("pagina", "p"),
        ("pag", "p"),
        ("page", "p"),
        ("chunk", "c"),
        ("sec", "s"),
        ("p", "p"),
        ("c", "c"),
        ("l", "l"),
    ] {
        if let Some(resto) = low.strip_prefix(pref)
            && !resto.is_empty()
            && resto.chars().all(|c| c.is_ascii_digit())
        {
            return (
                Some(cat),
                resto.trim_start_matches('0').to_owned().if_empty_zero(),
            );
        }
    }
    if low.chars().all(|c| c.is_ascii_digit()) {
        return (None, low.trim_start_matches('0').to_owned().if_empty_zero());
    }
    (Some("raw"), low)
}

trait EmptyZero {
    fn if_empty_zero(self) -> String;
}

impl EmptyZero for String {
    fn if_empty_zero(self) -> String {
        if self.is_empty() {
            "0".to_owned()
        } else {
            self
        }
    }
}

fn pagina_coincide(esperada: &str, citada: &str) -> bool {
    let e = sanitizar_segmento(esperada).to_ascii_lowercase();
    let c = sanitizar_segmento(citada).to_ascii_lowercase();
    if e == c {
        return true;
    }
    let (cat_e, num_e) = pagina_canonica(&e);
    let (cat_c, num_c) = pagina_canonica(&c);
    if num_e != num_c {
        return false;
    }
    match (cat_e, cat_c) {
        (a, b) if a == b => true,
        // Un número pelado (`12`) equivale a página `p12` / `page12`, no a chunk ni línea si se mezclan categorías.
        (Some("p"), None) | (None, Some("p")) => true,
        _ => false,
    }
}

fn normalizar_texto_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter_map(|raw| {
            let es_sigla_o_codigo = raw.len() == 3
                && (raw.bytes().all(|b| b.is_ascii_digit())
                    || raw.bytes().all(|b| b.is_ascii_uppercase()));
            let norm: String = raw
                .chars()
                .flat_map(char::to_lowercase)
                .map(|c| match c {
                    'á' | 'à' | 'ä' | 'â' => 'a',
                    'é' | 'è' | 'ë' | 'ê' => 'e',
                    'í' | 'ì' | 'ï' | 'î' => 'i',
                    'ó' | 'ò' | 'ö' | 'ô' => 'o',
                    'ú' | 'ù' | 'ü' | 'û' => 'u',
                    'ñ' => 'n',
                    otro => otro,
                })
                .collect();
            // K10: conservar tokens técnicos de 3 caracteres (códigos HTTP `200`/`404` o siglas `WAL`/`SQL`/`API`).
            let largo = norm.chars().count();
            if (largo >= 4 || (largo == 3 && es_sigla_o_codigo)) && !es_relleno_cita(&norm) {
                Some(norm)
            } else {
                None
            }
        })
        .collect()
}

fn es_relleno_cita(t: &str) -> bool {
    matches!(
        t,
        "segun"
            | "cita"
            | "fuente"
            | "fuentes"
            | "documento"
            | "documentos"
            | "pagina"
            | "paginas"
            | "verificado"
            | "confirmado"
            | "resumen"
            | "entregable"
            | "respuesta"
            | "aprobado"
            | "tambien"
            | "donde"
            | "como"
            | "para"
            | "sobre"
            | "entre"
            | "desde"
            | "hasta"
            | "esta"
            | "este"
            | "estos"
            | "estas"
            | "solo"
            | "tiene"
            | "indica"
            | "describe"
            | "detalla"
            | "muestra"
            | "concluye"
            | "based"
            | "from"
            | "with"
            | "that"
            | "this"
            | "page"
            | "source"
    )
}

fn extraer_entrecomillados(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    for delimitador in ['"', '«'] {
        let cierre = if delimitador == '«' { '»' } else { '"' };
        let mut resto = s;
        while let Some(i) = resto.find(delimitador) {
            let tras = &resto[i + delimitador.len_utf8()..];
            let Some(j) = tras.find(cierre) else { break };
            let frag = tras[..j].trim();
            if frag.chars().count() >= 12 {
                out.push(frag.to_owned());
            }
            resto = &tras[j + cierre.len_utf8()..];
        }
    }
    out
}

fn contenido_corresponde(
    contexto_cita: &str,
    texto_pasaje: &str,
    doc_id: &str,
    pagina: &str,
) -> bool {
    let tokens_pasaje: HashSet<String> =
        normalizar_texto_tokens(texto_pasaje).into_iter().collect();
    if tokens_pasaje.is_empty() {
        return true;
    }

    // Si la cláusula incluye una cita textual entre comillas (>= 12 chars), validar >= 50 % de tokens.
    let entrecomillados = extraer_entrecomillados(contexto_cita);
    for q in entrecomillados {
        let q_toks = normalizar_texto_tokens(&q);
        if q_toks.len() >= 2 {
            let hits = q_toks.iter().filter(|t| tokens_pasaje.contains(*t)).count();
            if hits * 2 < q_toks.len() {
                return false;
            }
        }
    }

    let excluidos: HashSet<String> = normalizar_texto_tokens(doc_id)
        .into_iter()
        .chain(normalizar_texto_tokens(pagina))
        .collect();
    let ctx_toks: Vec<String> = normalizar_texto_tokens(contexto_cita)
        .into_iter()
        .filter(|t| !excluidos.contains(t))
        .collect();
    // Si la cláusula tiene afirmaciones sustantivas (>= 3 tokens de contenido), exigir al menos 1 cruce léxico.
    ctx_toks.len() < 3 || ctx_toks.iter().any(|t| tokens_pasaje.contains(t))
}

/// Evalúa todas las citas presentes en `respuesta` contra los pasajes recuperados (`vistos`),
/// calculando citas inválidas y la atribución `ayudo`/`vista` por documento visto.
pub fn evaluar_atribucion_fuentes(
    vistos: &[PasajeVisto],
    respuesta: &str,
) -> InformeAtribucionFuentes {
    let citas = extraer_citas(respuesta);
    let mut citas_invalidas = Vec::new();
    let mut citas_validas_ids: HashSet<String> = HashSet::new();
    let mut ids_con_fallo: HashSet<String> = HashSet::new();

    for cita in &citas {
        let doc_norm = sanitizar_identificador(&cita.doc_id).to_ascii_lowercase();
        let del_doc: Vec<&PasajeVisto> = vistos
            .iter()
            .filter(|v| sanitizar_identificador(&v.doc_id).to_ascii_lowercase() == doc_norm)
            .collect();
        if del_doc.is_empty() {
            citas_invalidas.push(CitaInvalida {
                id_cita: cita.id_cita.clone(),
                doc_id: cita.doc_id.clone(),
                pagina: cita.pagina.clone(),
                motivo: "documento no recuperado en esta sesión".to_owned(),
            });
            continue;
        }
        let Some(pasaje) = del_doc
            .iter()
            .find(|v| pagina_coincide(&v.pagina, &cita.pagina))
        else {
            let paginas: Vec<&str> = del_doc.iter().map(|v| v.pagina.as_str()).collect();
            citas_invalidas.push(CitaInvalida {
                id_cita: cita.id_cita.clone(),
                doc_id: cita.doc_id.clone(),
                pagina: cita.pagina.clone(),
                motivo: format!(
                    "página/fragmento '{}' inexistente en los pasajes recuperados (disponibles: {})",
                    cita.pagina,
                    paginas.join(", ")
                ),
            });
            for v in &del_doc {
                ids_con_fallo.insert(v.id_cita.clone());
            }
            continue;
        };
        if !contenido_corresponde(&cita.contexto, &pasaje.texto, &cita.doc_id, &cita.pagina) {
            citas_invalidas.push(CitaInvalida {
                id_cita: cita.id_cita.clone(),
                doc_id: cita.doc_id.clone(),
                pagina: cita.pagina.clone(),
                motivo: "el contenido citado no coincide con el pasaje recuperado".to_owned(),
            });
            ids_con_fallo.insert(pasaje.id_cita.clone());
            continue;
        }
        citas_validas_ids.insert(pasaje.id_cita.clone());
    }

    let aprobado = citas_invalidas.is_empty();
    let mut atribuciones = Vec::with_capacity(vistos.len());
    for v in vistos {
        let verificado = citas_validas_ids.contains(&v.id_cita);
        let ayudo = aprobado && verificado;
        let motivo = if ayudo {
            "citado y verificado en entregable final".to_owned()
        } else if ids_con_fallo.contains(&v.id_cita) {
            "cita inválida o sin correspondencia con el pasaje".to_owned()
        } else if verificado {
            "citado válidamente pero cierre rechazado por otras citas inválidas".to_owned()
        } else {
            "recuperado (vista=1) pero no citado en el entregable final".to_owned()
        };
        atribuciones.push(AtribucionFuente {
            id_cita: v.id_cita.clone(),
            doc_id: v.doc_id.clone(),
            pagina: v.pagina.clone(),
            tipo_fuente: v.tipo_fuente,
            puntaje_recall: v.puntaje_recall,
            puntaje_reranker: v.puntaje_reranker,
            posicion_recall: v.posicion_recall,
            posicion_rerank: v.posicion_rerank,
            vista: true,
            verificado,
            ayudo,
            motivo,
            clave_anonima: clave_fuente_anonima(&v.doc_id, &v.pagina),
        });
    }

    InformeAtribucionFuentes {
        citas_encontradas: citas,
        citas_invalidas,
        atribuciones,
    }
}

/// Recupera los pasajes entregados (`fuente_vista`) estrictamente en esta `tarea`,
/// deduplicados por `id_cita` (sin arrastrar fuentes de otras tareas de la sesión).
pub fn fuentes_vistas_de_tarea(
    db: &Almacen,
    _sesion: &str,
    tarea: &str,
) -> Result<Vec<PasajeVisto>> {
    let mut por_cita: BTreeMap<String, PasajeVisto> = BTreeMap::new();
    let mut orden: Vec<String> = Vec::new();
    let de_tarea: Vec<String> = db
        .db
        .prepare(
            "SELECT contenido FROM eventos WHERE tarea=?1 AND tipo='fuente_vista' ORDER BY id",
        )?
        .query_map([tarea], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for raw in de_tarea {
        if let Ok(p) = serde_json::from_str::<PasajeVisto>(&raw) {
            if !por_cita.contains_key(&p.id_cita) {
                orden.push(p.id_cita.clone());
            }
            por_cita.insert(p.id_cita.clone(), p);
        }
    }

    Ok(orden
        .into_iter()
        .filter_map(|k| por_cita.remove(&k))
        .collect())
}

/// Compuerta de verificación de citas para `CompuertaEvidencia` (activa solo con `rag_reranker`).
pub(crate) fn verificar_citas_cierre(
    db: &Almacen,
    tarea: &Tarea,
    respuesta: &str,
) -> Result<Option<crate::guardias::RechazoCierre>> {
    // K10: acotar a 2 rechazos por tarea (evita bucle infinito si persiste una mención no verificable).
    if crate::contexto::rechazos_de(db, &tarea.id, "evidencia_fuentes")? >= 2 {
        return Ok(None);
    }
    let vistos = fuentes_vistas_de_tarea(db, &tarea.sesion, &tarea.id)?;
    // Si la tarea no recuperó ninguna fuente RAG, no interceptar menciones normales como `PR#12` o `C#12`.
    if vistos.is_empty() {
        return Ok(None);
    }
    let citas = extraer_citas(respuesta);
    if citas.is_empty() {
        return Ok(None);
    }
    let informe = evaluar_atribucion_fuentes(&vistos, respuesta);
    if informe.aprobado() {
        return Ok(None);
    }
    let detalle = informe
        .citas_invalidas
        .iter()
        .take(8)
        .map(|c| format!("- `{}`: {}", c.id_cita, c.motivo))
        .collect::<Vec<_>>()
        .join("\n");
    let motivo = format!(
        "Tu cierre contiene citas de fuentes que no pasaron la verificación:\n{detalle}\n\
         Corrige las citas para referenciar únicamente documentos y páginas/fragmentos recuperados \
         que respalden exactamente lo afirmado, o elimina las citas sin respaldo."
    );
    // K10: usar únicamente `evidencia_fuentes` (no `evidencia`) para no desactivar `cierre_sin_evidencia`.
    Ok(Some(
        crate::guardias::RechazoCierre::nuevo(motivo)
            .con_campo("evidencia_fuentes", json!(true))
            .con_campo(
                "citas_invalidas",
                serde_json::to_value(&informe.citas_invalidas)?,
            ),
    ))
}

/// Registra en `Almacen` la atribución anonimizada (`atribucion_fuentes`) al cerrar la tarea o
/// ensamblaje final y notifica al [`ObservadorFuentes`] (`SOURCE_VERIFIED` en AG-UI SSE).
pub fn registrar_atribucion_cierre(
    db: &Almacen,
    tarea: &Tarea,
    respuesta_final: &str,
    aprobada: bool,
    observador: Option<&dyn ObservadorFuentes>,
) -> Result<Option<InformeAtribucionFuentes>> {
    let vistos = fuentes_vistas_de_tarea(db, &tarea.sesion, &tarea.id)?;
    if vistos.is_empty() {
        return Ok(None);
    }
    let mut informe = evaluar_atribucion_fuentes(&vistos, respuesta_final);
    if !aprobada {
        for a in &mut informe.atribuciones {
            a.ayudo = false;
        }
    }
    let payload = json!({
        "aprobada": aprobada && informe.aprobado(),
        "vistas": informe.atribuciones.len(),
        "ayudaron": informe.atribuciones.iter().filter(|a| a.ayudo).count(),
        "atribuciones": informe.atribuciones,
    });
    db.registrar_evento_tarea(
        &tarea.sesion,
        &tarea.id,
        "atribucion_fuentes",
        &payload.to_string(),
    )?;
    if let Some(obs) = observador {
        for a in &informe.atribuciones {
            obs.al_verificar_fuente(a);
        }
    }
    Ok(Some(informe))
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn una_observacion_pierde_vigencia_si_cambia_su_comando() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir(&proyecto)?;
        let mut db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)?;
        db.recurso(
            "raiz",
            "herramienta",
            "medir",
            Some("cat lectura1"),
            "medición",
        )?;
        temporal::vincular(
            &db,
            "raiz",
            temporal::NuevaObservacion {
                clave: "lectura",
                asunto: "Lectura de prueba",
                comando: "medir",
                valor_json: "/valor",
                desde_json: None,
            },
        )?;
        let sesion = db.crear_sesion("raiz", None)?;
        let tarea = db.encolar(&sesion.id, "Mide la lectura", 5, 1, ahora(), ahora() + 60)?;
        let r = db.reclamar(ahora(), 10)?.unwrap();
        let prueba =
            json!({"clave":"lectura","perfil_observacion":"raiz","revision_observacion":1});
        db.completar(&r, "observacion_confirmada", &prueba.to_string(), false, 0)?;
        let criterio = Criterio {
            observaciones: vec!["lectura".into()],
            ..Default::default()
        };
        assert!(evidencias(&db, &tarea, &criterio, true)?.is_empty());
        db.recurso(
            "raiz",
            "herramienta",
            "medir",
            Some("cat lectura2"),
            "medición",
        )?;
        assert!(evidencias(&db, &tarea, &criterio, false)?.is_empty());
        assert_eq!(
            evidencias(&db, &tarea, &criterio, true)?,
            vec!["la observación lectura necesita una fuente registrada vigente"]
        );
        Ok(())
    }

    #[test]
    fn k10_citas_rutas_prefijos_oraciones_y_siglas_tecnicas() {
        // 1. Captura `docs/falso.pdf#p99` pero ignora URLs y `PR#12`/`issue#42`.
        let texto =
            "Revisar PR#12 e issue#42 y https://ejemplo.com/doc#p1; ver docs/falso.pdf#p99.";
        let citas = extraer_citas(texto);
        assert_eq!(citas.len(), 1, "citas inesperadas: {citas:?}");
        assert_eq!(citas[0].id_cita, "docs/falso.pdf#p99");

        // 2. Preserva categoría de prefijo (`p1` != `c1` != `l1`, pero `p1` == `1` == `pagina1`).
        assert!(pagina_coincide("p1", "1"));
        assert!(pagina_coincide("pagina1", "p1"));
        assert!(!pagina_coincide("p1", "c1"));
        assert!(!pagina_coincide("p1", "l1"));

        // 3. Corta en fronteras de oración `. ` para no mezclar citas vecinas y conserva siglas de 3 letras (`WAL`, `200`).
        let vistos = vec![PasajeVisto {
            id_cita: "manual.pdf#p2".into(),
            doc_id: "manual.pdf".into(),
            pagina: "p2".into(),
            tipo_fuente: TipoFuente::Pdf,
            texto: "El motor usa modo WAL y responde HTTP 200 al comprobar salud.".into(),
            puntaje_recall: 1.0,
            puntaje_reranker: 1.0,
            posicion_recall: 1,
            posicion_rerank: 1,
            vista: 1,
        }];
        let ok = evaluar_atribucion_fuentes(
            &vistos,
            "Usa WAL con HTTP 200 (manual.pdf#p2). Otra oración ajena con palabras inventadas.",
        );
        assert!(
            ok.aprobado(),
            "debió aprobar WAL/200: {:?}",
            ok.citas_invalidas
        );

        let mal = evaluar_atribucion_fuentes(
            &vistos,
            "El motor usa modo WAL. Invento absoluto sin relacion alguna (manual.pdf#p2).",
        );
        assert!(
            !mal.aprobado(),
            "K10: cortar en `. ` debe detectar afirmación sin cruce en su propia oración"
        );
    }
}
