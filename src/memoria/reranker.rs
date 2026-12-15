//! Etapa 2 de Agentic RAG: `Reranker` polimórfico (`Send + Sync`), soporte ONNX ocioso y
//! registro de pasajes vistos por sesión (`vista = 1`).
//!
//! - [`RerankerIdentidad`]: degradación *no-op* que preserva los puntajes de recall inicial.
//! - [`RerankerLexico`]: respaldo determinista offline (BM25 ligero + coincidencia de frase).
//! - [`RerankerOnnx`]: carga ociosa (*lazy*) desde `HARNESS_VIVO_RERANKER_ONNX` o ruta explícita,
//!   con lote acotado a [`MAX_CANDIDATOS_RERANKER`] (= 50), plazo máximo y degradación segura a
//!   [`RerankerLexico`] si no existe el modelo local o falla la inferencia.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
#[cfg(feature = "memoria-onnx")]
use std::time::{Duration, Instant};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
};

/// Tope estricto de candidatos de Etapa 1 aceptados por el reranker (protege latencia y memoria).
pub const MAX_CANDIDATOS_RERANKER: usize = 50;
/// `top_k` por omisión devuelto por `buscar_conocimiento`.
pub const DEFAULT_TOP_K_CONOCIMIENTO: usize = 5;
/// `top_k` máximo devuelto por `buscar_conocimiento` (protege la ventana de 36k tokens).
pub const MAX_TOP_K_CONOCIMIENTO: usize = 8;
/// Variable de entorno para la carpeta o archivo `.onnx` del Cross-Encoder local.
pub const ENV_RERANKER_ONNX: &str = "HARNESS_VIVO_RERANKER_ONNX";
/// Variable de entorno para el plazo máximo (ms) del reranking ONNX.
pub const ENV_RERANKER_TIMEOUT_MS: &str = "HARNESS_VIVO_RERANKER_TIMEOUT_MS";
/// Plazo por defecto (ms) del reranking ONNX antes de degradar al respaldo léxico.
pub const DEFAULT_RERANKER_TIMEOUT_MS: u64 = 5_000;

/// Clasificación de la fuente de un pasaje recuperable por `buscar_conocimiento`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TipoFuente {
    Pdf,
    Nota,
    McpWeb,
    McpYoutube,
    Memoria,
}

impl TipoFuente {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
            Self::Nota => "nota",
            Self::McpWeb => "mcp_web",
            Self::McpYoutube => "mcp_youtube",
            Self::Memoria => "memoria",
        }
    }

    pub fn desde_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pdf" => Some(Self::Pdf),
            "nota" | "notas" | "note" | "markdown" => Some(Self::Nota),
            "mcp_web" | "web" => Some(Self::McpWeb),
            "mcp_youtube" | "youtube" => Some(Self::McpYoutube),
            "memoria" | "evento" => Some(Self::Memoria),
            _ => None,
        }
    }
}

/// Filtro opcional aceptado por `buscar_conocimiento`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FiltroFuente {
    Todos,
    Pdf,
    Nota,
    McpWeb,
    McpYoutube,
}

impl FiltroFuente {
    pub fn desde_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "todos" | "all" | "*" => Some(Self::Todos),
            "pdf" => Some(Self::Pdf),
            "nota" | "notas" => Some(Self::Nota),
            "mcp_web" | "web" => Some(Self::McpWeb),
            "mcp_youtube" | "youtube" => Some(Self::McpYoutube),
            _ => None,
        }
    }

    pub fn admite(self, tipo: TipoFuente) -> bool {
        match self {
            Self::Todos => true,
            Self::Pdf => tipo == TipoFuente::Pdf,
            Self::Nota => tipo == TipoFuente::Nota,
            Self::McpWeb => tipo == TipoFuente::McpWeb,
            Self::McpYoutube => tipo == TipoFuente::McpYoutube,
        }
    }
}

/// Pasaje candidato producido por la Etapa 1 (recall FTS5 + E5 o fuentes estructuradas).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidatoPasaje {
    /// Identificador estable de cita (`doc_id#pagina` o `fuente_id#chunk`).
    pub id_cita: String,
    pub doc_id: String,
    pub pagina: String,
    pub tipo_fuente: TipoFuente,
    pub texto: String,
    pub puntaje_recall: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evento_id: Option<i64>,
}

impl CandidatoPasaje {
    pub fn nuevo(
        doc_id: impl Into<String>,
        pagina: impl Into<String>,
        tipo_fuente: TipoFuente,
        texto: impl Into<String>,
        puntaje_recall: f32,
    ) -> Self {
        let doc_id = sanitizar_identificador(&doc_id.into());
        let pagina = sanitizar_segmento(&pagina.into());
        let id_cita = format!("{doc_id}#{pagina}");
        Self {
            id_cita,
            doc_id,
            pagina,
            tipo_fuente,
            texto: texto.into(),
            puntaje_recall,
            evento_id: None,
        }
    }

    pub fn con_evento(mut self, evento_id: i64) -> Self {
        self.evento_id = Some(evento_id);
        self
    }
}

/// Elimina directorios o rutas locales del `doc_id` para evitar fugas personales en citas/telemetría.
pub fn sanitizar_identificador(raw: &str) -> String {
    let base = Path::new(raw.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_else(|| raw.trim());
    let limpio: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let limpio = limpio.trim_matches('_');
    if limpio.is_empty() {
        "doc".to_owned()
    } else {
        limpio.chars().take(96).collect()
    }
}

/// Limpia el identificador de página o chunk (`p12`, `3`, `chunk2`, etc.).
pub fn sanitizar_segmento(raw: &str) -> String {
    let limpio: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .take(32)
        .collect();
    if limpio.is_empty() {
        "0".to_owned()
    } else {
        limpio
    }
}

/// Resultado de Etapa 2 tras aplicar un [`Reranker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResultadoRerank {
    pub candidato: CandidatoPasaje,
    pub puntaje_reranker: f32,
    pub posicion_recall: usize,
    pub posicion_rerank: usize,
}

/// Contrato OOP `Send + Sync` para reordenar candidatos de Etapa 1 `(consulta, pasaje)`.
pub trait Reranker: Send + Sync {
    fn nombre(&self) -> &'static str;
    fn puntuar(&self, consulta: &str, candidatos: &[CandidatoPasaje]) -> Result<Vec<f32>>;
}

/// Degradación *no-op*: devuelve los puntajes de recall sin reordenar.
#[derive(Debug, Default, Clone, Copy)]
pub struct RerankerIdentidad;

impl Reranker for RerankerIdentidad {
    fn nombre(&self) -> &'static str {
        "identidad"
    }

    fn puntuar(&self, _consulta: &str, candidatos: &[CandidatoPasaje]) -> Result<Vec<f32>> {
        Ok(candidatos.iter().map(|c| c.puntaje_recall).collect())
    }
}

/// Respaldo determinista offline (BM25 ligero + coincidencia de frase y cobertura léxica).
#[derive(Debug, Default, Clone, Copy)]
pub struct RerankerLexico;

impl RerankerLexico {
    fn tokenizar(texto: &str) -> Vec<String> {
        texto
            .split(|c: char| !c.is_alphanumeric())
            .map(normalizar_token)
            .filter(|t| t.chars().count() >= 2 && !es_stopword(t))
            .collect()
    }
}

fn normalizar_token(s: &str) -> String {
    s.chars()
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
        .collect()
}

fn es_stopword(t: &str) -> bool {
    matches!(
        t,
        "el" | "la"
            | "los"
            | "las"
            | "un"
            | "una"
            | "unos"
            | "unas"
            | "de"
            | "del"
            | "en"
            | "con"
            | "por"
            | "para"
            | "que"
            | "se"
            | "su"
            | "sus"
            | "al"
            | "lo"
            | "es"
            | "son"
            | "como"
            | "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "are"
            | "was"
            | "into"
    )
}

impl Reranker for RerankerLexico {
    fn nombre(&self) -> &'static str {
        "lexico_bm25"
    }

    fn puntuar(&self, consulta: &str, candidatos: &[CandidatoPasaje]) -> Result<Vec<f32>> {
        if candidatos.is_empty() {
            return Ok(Vec::new());
        }
        let q_tokens = Self::tokenizar(consulta);
        if q_tokens.is_empty() {
            return Ok(candidatos.iter().map(|c| c.puntaje_recall).collect());
        }
        let q_unicos: Vec<String> = {
            let mut vistos = HashSet::new();
            q_tokens
                .iter()
                .filter(|t| vistos.insert((*t).clone()))
                .cloned()
                .collect()
        };
        let consulta_norm = normalizar_token(consulta.trim());
        let docs_tokens: Vec<Vec<String>> = candidatos
            .iter()
            .map(|c| Self::tokenizar(&c.texto))
            .collect();
        let n_docs = docs_tokens.len() as f64;
        let avgdl = (docs_tokens.iter().map(Vec::len).sum::<usize>() as f64 / n_docs).max(1.0);

        let mut df: HashMap<&str, usize> = HashMap::new();
        for toks in &docs_tokens {
            let unicos: HashSet<&str> = toks.iter().map(String::as_str).collect();
            for t in unicos {
                *df.entry(t).or_insert(0) += 1;
            }
        }

        const K1: f64 = 1.2;
        const B: f64 = 0.75;
        let mut out = Vec::with_capacity(candidatos.len());
        for (cand, toks) in candidatos.iter().zip(&docs_tokens) {
            let dl = toks.len() as f64;
            let mut tf_map: HashMap<&str, usize> = HashMap::new();
            for t in toks {
                *tf_map.entry(t.as_str()).or_insert(0) += 1;
            }
            let mut bm25 = 0.0f64;
            let mut cubiertos = 0usize;
            for qt in &q_unicos {
                let tf = *tf_map.get(qt.as_str()).unwrap_or(&0) as f64;
                if tf > 0.0 {
                    cubiertos += 1;
                    let df_t = *df.get(qt.as_str()).unwrap_or(&0) as f64;
                    let idf = ((n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0).ln();
                    let denom = tf + K1 * (1.0 - B + B * (dl / avgdl));
                    bm25 += idf * ((tf * (K1 + 1.0)) / denom.max(1e-6));
                }
            }
            let cobertura = cubiertos as f64 / q_unicos.len() as f64;
            let doc_norm = normalizar_token(&cand.texto);
            let bonus_frase = if consulta_norm.len() >= 6 && doc_norm.contains(&consulta_norm) {
                1.5
            } else {
                0.0
            };
            let combinado = bm25 + 2.0 * cobertura + bonus_frase;
            // Mapea de forma monótona a [0.0, 1.0) mezclando suavemente el recall como desempate.
            let norm = (combinado / (1.0 + combinado)) as f32;
            let recall_clamped = cand.puntaje_recall.clamp(0.0, 1.0);
            let score = (0.95 * norm + 0.05 * recall_clamped).clamp(0.0, 1.0);
            out.push(score);
        }
        Ok(out)
    }
}

#[cfg(feature = "memoria-onnx")]
struct MotorOnnxInterno {
    tokenizer: tokenizers::Tokenizer,
    sesion: Mutex<ort::session::Session>,
}

#[cfg(feature = "memoria-onnx")]
impl MotorOnnxInterno {
    fn abrir(ruta: &Path) -> Result<Self> {
        use ort::session::Session;
        use tokenizers::{PaddingParams, Tokenizer, TruncationParams};

        let (modelo, tok) = if ruta.is_file() {
            let dir = ruta.parent().unwrap_or_else(|| Path::new("."));
            (ruta.to_path_buf(), dir.join("tokenizer.json"))
        } else {
            let cuantizado = ruta.join("model_quantized.onnx");
            let estandar = ruta.join("model.onnx");
            let modelo = if cuantizado.is_file() {
                cuantizado
            } else {
                estandar
            };
            (modelo, ruta.join("tokenizer.json"))
        };
        ensure!(
            modelo.is_file(),
            "modelo ONNX de reranker inexistente: {}",
            modelo.display()
        );
        ensure!(
            tok.is_file(),
            "tokenizer.json de reranker inexistente: {}",
            tok.display()
        );

        let mut tokenizer = Tokenizer::from_file(&tok).map_err(|e| anyhow::anyhow!("{e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 512,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let pad_token = ["<pad>", "[PAD]", "<|endoftext|>"]
            .into_iter()
            .find_map(|tok_name| tokenizer.token_to_id(tok_name).map(|id| (id, tok_name)));
        if let Some((pad_id, pad_str)) = pad_token {
            tokenizer.with_padding(Some(PaddingParams {
                pad_id,
                pad_token: pad_str.to_owned(),
                ..Default::default()
            }));
        } else {
            tokenizer.with_padding(Some(PaddingParams::default()));
        }

        let sesion = Session::builder()?
            .with_intra_threads(crate::contexto::hilos_onnx(
                "HARNESS_VIVO_RERANKER_HILOS",
                4,
            ))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(&modelo)?;

        Ok(Self {
            tokenizer,
            sesion: Mutex::new(sesion),
        })
    }

    fn puntuar_lote(
        &self,
        consulta: &str,
        candidatos: &[CandidatoPasaje],
        limite: Instant,
    ) -> Result<Vec<f32>> {
        use ort::value::Tensor;

        let mut scores = Vec::with_capacity(candidatos.len());
        for micro in candidatos.chunks(8) {
            ensure!(Instant::now() <= limite, "plazo del reranker ONNX excedido");
            let pares: Vec<(String, String)> = micro
                .iter()
                .map(|c| {
                    (
                        crate::tipos::cortar(consulta, 1024).to_owned(),
                        crate::tipos::cortar(&c.texto, 2048).to_owned(),
                    )
                })
                .collect();
            let items = self
                .tokenizer
                .encode_batch(pares, true)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let forma = [items.len(), items[0].len()];
            let ids: Vec<i64> = items
                .iter()
                .flat_map(|e| e.get_ids().iter().copied().map(i64::from))
                .collect();
            let mask: Vec<i64> = items
                .iter()
                .flat_map(|e| e.get_attention_mask().iter().copied().map(i64::from))
                .collect();
            let mut worker = self
                .sesion
                .lock()
                .map_err(|_| anyhow::anyhow!("sesión ONNX reranker inutilizable"))?;
            let mut entradas = ort::inputs![
                "input_ids" => Tensor::from_array((forma, ids))?,
                "attention_mask" => Tensor::from_array((forma, mask))?
            ];
            if worker.inputs().iter().any(|i| i.name() == "token_type_ids") {
                let tipos: Vec<i64> = items
                    .iter()
                    .flat_map(|e| e.get_type_ids().iter().copied().map(i64::from))
                    .collect();
                entradas.push((
                    "token_type_ids".into(),
                    Tensor::from_array((forma, tipos))?.into(),
                ));
            }
            let outputs = worker.run(entradas)?;
            ensure!(
                outputs.len() > 0,
                "el modelo ONNX no devolvió tensor de logits"
            );
            let salida = outputs.get("logits").unwrap_or(&outputs[0]);
            let (shape, data) = salida.try_extract_tensor::<f32>()?;
            ensure!(
                !shape.is_empty() && shape[0] == micro.len() as i64,
                "forma de logits inesperada en reranker ONNX: {shape:?}"
            );
            let clases = if shape.len() >= 2 {
                shape[1].max(1) as usize
            } else {
                1
            };
            for fila in data.chunks_exact(clases) {
                let logit = if clases == 1 {
                    fila[0]
                } else {
                    fila[1] - fila[0]
                };
                let prob = 1.0 / (1.0 + (-logit).exp());
                scores.push(if prob.is_finite() { prob } else { 0.0 });
            }
        }
        Ok(scores)
    }
}

/// Cross-Encoder ONNX con carga estrictamente ociosa (*lazy*), lote acotado (máx. 50) y
/// degradación automática y segura a [`RerankerLexico`] si no hay modelo local o falla la inferencia.
pub struct RerankerOnnx {
    #[cfg_attr(not(feature = "memoria-onnx"), allow(dead_code))]
    ruta: Option<PathBuf>,
    timeout_ms: u64,
    max_candidatos: usize,
    respaldo: RerankerLexico,
    /// `true` cuando la última invocación degradó al respaldo léxico (por ausencia, timeout o error).
    ultimo_respaldo: AtomicBool,
    #[cfg(feature = "memoria-onnx")]
    motor: OnceLock<std::result::Result<MotorOnnxInterno, String>>,
    #[cfg(not(feature = "memoria-onnx"))]
    motor: OnceLock<std::result::Result<(), String>>,
}

impl RerankerOnnx {
    /// Crea el reranker sin tocar disco ni red (la carga ocurre solo en el primer `puntuar`).
    pub fn nuevo(ruta: Option<PathBuf>) -> Self {
        let timeout_ms = std::env::var(ENV_RERANKER_TIMEOUT_MS)
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(DEFAULT_RERANKER_TIMEOUT_MS, |v| v.clamp(100, 60_000));
        Self {
            ruta,
            timeout_ms,
            max_candidatos: MAX_CANDIDATOS_RERANKER,
            respaldo: RerankerLexico,
            ultimo_respaldo: AtomicBool::new(false),
            motor: OnceLock::new(),
        }
    }

    /// Lee `HARNESS_VIVO_RERANKER_ONNX` sin abrir archivos todavía (carga ociosa).
    pub fn desde_env() -> Self {
        let ruta = std::env::var_os(ENV_RERANKER_ONNX)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::nuevo(ruta)
    }

    pub fn con_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms.clamp(100, 60_000);
        self
    }

    pub fn con_max_candidatos(mut self, max: usize) -> Self {
        self.max_candidatos = max.clamp(1, MAX_CANDIDATOS_RERANKER);
        self
    }

    /// Indica si ya se intentó inicializar la sesión ONNX (permite probar carga ociosa).
    pub fn inicializado(&self) -> bool {
        self.motor.get().is_some()
    }

    /// Indica si el modelo ONNX cargó correctamente y está activo (sin degradar).
    pub fn onnx_activo(&self) -> bool {
        #[cfg(feature = "memoria-onnx")]
        {
            self.motor.get().is_some_and(Result::is_ok)
        }
        #[cfg(not(feature = "memoria-onnx"))]
        {
            false
        }
    }

    /// Motivo de degradación registrado tras el primer intento, si aplica.
    pub fn motivo_respaldo(&self) -> Option<&str> {
        self.motor
            .get()
            .and_then(|r| r.as_ref().err())
            .map(String::as_str)
    }
}

impl Reranker for RerankerOnnx {
    fn nombre(&self) -> &'static str {
        if self.onnx_activo() && !self.ultimo_respaldo.load(AtomicOrdering::Relaxed) {
            "onnx_cross_encoder"
        } else {
            "onnx_respaldo_lexico"
        }
    }

    fn puntuar(&self, consulta: &str, candidatos: &[CandidatoPasaje]) -> Result<Vec<f32>> {
        if candidatos.is_empty() {
            return Ok(Vec::new());
        }
        let acotados = &candidatos[..candidatos.len().min(self.max_candidatos)];
        #[cfg(feature = "memoria-onnx")]
        {
            let estado = self.motor.get_or_init(|| match &self.ruta {
                Some(ruta) => MotorOnnxInterno::abrir(ruta).map_err(|e| e.to_string()),
                None => Err("HARNESS_VIVO_RERANKER_ONNX no configurado".to_owned()),
            });
            if let Ok(motor) = estado {
                let limite = Instant::now() + Duration::from_millis(self.timeout_ms);
                if let Ok(mut puntajes) = motor.puntuar_lote(consulta, acotados, limite) {
                    self.ultimo_respaldo.store(false, AtomicOrdering::Relaxed);
                    if candidatos.len() > acotados.len() {
                        puntajes.resize(candidatos.len(), 0.0);
                    }
                    return Ok(puntajes);
                }
            }
        }
        #[cfg(not(feature = "memoria-onnx"))]
        {
            let _ = self
                .motor
                .get_or_init(|| Err("compilado sin feature memoria-onnx".to_owned()));
        }
        self.ultimo_respaldo.store(true, AtomicOrdering::Relaxed);
        let mut respaldo = self.respaldo.puntuar(consulta, acotados)?;
        if candidatos.len() > acotados.len() {
            respaldo.resize(candidatos.len(), 0.0);
        }
        Ok(respaldo)
    }
}

/// Aplica el [`Reranker`] sobre hasta [`MAX_CANDIDATOS_RERANKER`] candidatos y selecciona `top_k`
/// (`1..=8`), preservando trazabilidad de posición en recall vs rerank.
pub fn reranquear(
    reranker: &dyn Reranker,
    consulta: &str,
    mut candidatos: Vec<CandidatoPasaje>,
    top_k: usize,
) -> Result<Vec<ResultadoRerank>> {
    if candidatos.is_empty() {
        return Ok(Vec::new());
    }
    candidatos.truncate(MAX_CANDIDATOS_RERANKER);
    let puntajes = reranker.puntuar(consulta, &candidatos)?;
    ensure!(
        puntajes.len() == candidatos.len(),
        "el reranker '{}' devolvió {} puntajes para {} candidatos",
        reranker.nombre(),
        puntajes.len(),
        candidatos.len()
    );

    let mut ordenados: Vec<(usize, f32, CandidatoPasaje)> = candidatos
        .into_iter()
        .zip(puntajes)
        .enumerate()
        .map(|(pos_recall, (cand, s))| (pos_recall, if s.is_finite() { s } else { 0.0 }, cand))
        .collect();

    ordenados.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.puntaje_recall.total_cmp(&a.2.puntaje_recall))
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| Ordering::Equal)
    });

    let k = top_k.clamp(1, MAX_TOP_K_CONOCIMIENTO);
    Ok(ordenados
        .into_iter()
        .take(k)
        .enumerate()
        .map(
            |(pos_rerank, (pos_recall, puntaje_reranker, candidato))| ResultadoRerank {
                candidato,
                puntaje_reranker,
                posicion_recall: pos_recall,
                posicion_rerank: pos_rerank,
            },
        )
        .collect())
}

// ---------------------------------------------------------------------------
// Registro de pasajes vistos por sesión (`vista = 1`) para atribución al cierre
// ---------------------------------------------------------------------------

/// Registro de un pasaje efectivamente entregado al agente (`vista = 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PasajeVisto {
    pub id_cita: String,
    pub doc_id: String,
    pub pagina: String,
    pub tipo_fuente: TipoFuente,
    pub texto: String,
    pub puntaje_recall: f32,
    pub puntaje_reranker: f32,
    pub posicion_recall: usize,
    pub posicion_rerank: usize,
    #[serde(default = "uno_u32")]
    pub vista: u32,
}

fn uno_u32() -> u32 {
    1
}

impl From<&ResultadoRerank> for PasajeVisto {
    fn from(r: &ResultadoRerank) -> Self {
        Self {
            id_cita: r.candidato.id_cita.clone(),
            doc_id: r.candidato.doc_id.clone(),
            pagina: r.candidato.pagina.clone(),
            tipo_fuente: r.candidato.tipo_fuente,
            texto: r.candidato.texto.clone(),
            puntaje_recall: r.candidato.puntaje_recall,
            puntaje_reranker: r.puntaje_reranker,
            posicion_recall: r.posicion_recall,
            posicion_rerank: r.posicion_rerank,
            vista: 1,
        }
    }
}

/// Almacén thread-safe (`Send + Sync`) de fuentes entregadas (`vista = 1`) por sesión.
#[derive(Default)]
pub struct RegistroFuentesSesion {
    por_sesion: Mutex<BTreeMap<String, Vec<PasajeVisto>>>,
}

impl RegistroFuentesSesion {
    pub fn nuevo() -> Self {
        Self::default()
    }

    /// Registra los pasajes entregados al agente en `sesion` (deduplicando por `id_cita`).
    pub fn registrar_vistos(&self, sesion: &str, pasajes: &[PasajeVisto]) {
        let mut g = self.por_sesion.lock().expect("lock fuentes sesion");
        let lista = g.entry(sesion.to_owned()).or_default();
        for p in pasajes {
            if let Some(prev) = lista.iter_mut().find(|x| x.id_cita == p.id_cita) {
                prev.vista = prev.vista.saturating_add(1);
                if p.puntaje_reranker > prev.puntaje_reranker {
                    prev.puntaje_reranker = p.puntaje_reranker;
                    prev.posicion_rerank = p.posicion_rerank;
                }
            } else {
                lista.push(p.clone());
            }
        }
    }

    pub fn vistos(&self, sesion: &str) -> Vec<PasajeVisto> {
        self.por_sesion
            .lock()
            .expect("lock fuentes sesion")
            .get(sesion)
            .cloned()
            .unwrap_or_default()
    }

    pub fn limpiar(&self, sesion: &str) {
        self.por_sesion
            .lock()
            .expect("lock fuentes sesion")
            .remove(sesion);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn reranker_lexico_reordena_ruido_de_recall_y_promueve_pasajes_relevantes() -> Result<()> {
        let candidatos = vec![
            CandidatoPasaje::nuevo(
                "ruido_1.pdf",
                "p1",
                TipoFuente::Pdf,
                "Notas administrativas generales sobre horarios y café de oficina.",
                0.99,
            ),
            CandidatoPasaje::nuevo(
                "ruido_2.pdf",
                "p2",
                TipoFuente::Pdf,
                "Resumen trimestral de mobiliario y sillas ergonómicas.",
                0.95,
            ),
            CandidatoPasaje::nuevo(
                "manual_wal.pdf",
                "p14",
                TipoFuente::Pdf,
                "SQLite WAL permite lectores concurrentes mientras un escritor agrega páginas al registro write-ahead.",
                0.42,
            ),
            CandidatoPasaje::nuevo(
                "guia_sqlite.pdf",
                "p7",
                TipoFuente::Pdf,
                "Configurar PRAGMA journal_mode=WAL y busy_timeout reduce bloqueos SQLITE_BUSY en concurrencia.",
                0.38,
            ),
        ];

        let top = reranquear(
            &RerankerLexico,
            "SQLite WAL concurrencia lectores escritor",
            candidatos,
            2,
        )?;
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].candidato.doc_id, "manual_wal.pdf");
        assert_eq!(top[1].candidato.doc_id, "guia_sqlite.pdf");
        assert!(top[0].puntaje_reranker >= top[1].puntaje_reranker);
        Ok(())
    }

    #[test]
    fn reranker_onnx_es_ocioso_y_degrada_limpiamente_sin_modelo_local() -> Result<()> {
        let reranker = RerankerOnnx::nuevo(Some(PathBuf::from("ruta/inexistente/reranker")));
        // Construcción ociosa: no intenta abrir disco ni falla al crear.
        assert!(!reranker.inicializado());
        assert!(!reranker.onnx_activo());

        let candidatos = vec![
            CandidatoPasaje::nuevo(
                "a.pdf",
                "p1",
                TipoFuente::Pdf,
                "Texto irrelevante sin coincidencia.",
                0.9,
            ),
            CandidatoPasaje::nuevo(
                "b.pdf",
                "p4",
                TipoFuente::Pdf,
                "Caché KV y prefijo inmutable para inferencia local rápida.",
                0.3,
            ),
        ];
        let res = reranquear(&reranker, "caché KV prefijo inmutable", candidatos, 2)?;
        assert!(reranker.inicializado());
        assert!(!reranker.onnx_activo());
        assert!(reranker.motivo_respaldo().is_some());
        assert_eq!(res[0].candidato.doc_id, "b.pdf");
        Ok(())
    }

    #[test]
    fn sanitizar_identificador_elimina_rutas_personales() {
        assert_eq!(
            sanitizar_identificador("/home/usuario/docs/privados/paper_rag.pdf"),
            "paper_rag.pdf"
        );
        assert_eq!(sanitizar_segmento("p12"), "p12");
    }
}
