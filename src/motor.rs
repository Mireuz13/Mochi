use crate::oop::{CapacidadesMotor, PerfilLatente};
use crate::proceso::proceso;
use crate::tipos::{Decision, MotorConfig, cortar};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{OnceLock, RwLock},
    time::Duration,
};
use tokio::process::Command;

const MAX_RESPUESTA: usize = 512 * 1024;
/// K7: el framing SSE consume ~200 B/token; acotar por separado los bytes crudos del stream (8 MiB)
/// y el texto reconstruido (2 MiB) para no abortar respuestas válidas de 4K–8K tokens.
const MAX_RESPUESTA_SSE: usize = 8 * 1024 * 1024;
const MAX_CONTENIDO_SSE: usize = 2 * 1024 * 1024;
const MAX_MEDICION: usize = 4 * 1024 * 1024;

pub type Futuro<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

/// Control de razonamiento en pedidos OpenAI-compatibles (`PolyStrata` / `Strata`).
#[derive(Debug, Clone)]
pub enum Razonar {
    PorDefecto,
    Apagado,
    Nivel(String),
}

/// Constructor de cuerpo JSON para `/v1/chat/completions`.
#[derive(Debug, Clone)]
pub struct Pedido {
    pub mensajes: Vec<Value>,
    pub herramientas: Option<Vec<Value>>,
    pub max_tokens: u32,
    pub razonar: Razonar,
    pub tope_razonamiento: Option<u32>,
    pub temperatura: Option<f32>,
}

/// Temperatura de muestreo: `HARNESS_VIVO_TEMPERATURA` solo sirve para recolectar trayectorias variadas
/// (barrido T ∈ {0, 0.2, 0.35}); en modo determinista o con un valor inválido queda en 0.
pub fn temperatura_recoleccion(determinista: bool, valor: Option<&str>) -> f32 {
    if determinista {
        return 0.0;
    }
    valor
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|t| t.is_finite() && (0.0..=2.0).contains(t))
        .unwrap_or(0.0)
}

/// Semilla fija bajo `HARNESS_VIVO_DETERMINISTA=1` (2026-12-06). Con temperatura 0 el motor es voraz, pero su
/// recuperación de razonamiento repetido sube la temperatura a 1,0 y, sin semilla, muestrea distinto en cada corrida:
/// una de las fuentes de no determinismo de las A/B. Fuera del modo determinista no se manda.
pub(crate) fn semilla_determinista(determinista: bool) -> Option<u64> {
    determinista.then_some(1)
}

impl Pedido {
    pub fn simple(texto: &str, max_tokens: u32) -> Self {
        Self {
            mensajes: vec![json!({"role": "user", "content": texto})],
            herramientas: None,
            max_tokens,
            razonar: Razonar::Apagado,
            tope_razonamiento: None,
            // HARNESS_VIVO_TEMPERATURA (2026-12-05): solo para recolectar trayectorias variadas; evaluar siempre con 0.
            // Bajo HARNESS_VIVO_DETERMINISTA=1 se ignora y queda en 0.
            temperatura: Some(temperatura_recoleccion(
                crate::mejoras::determinista(),
                std::env::var("HARNESS_VIVO_TEMPERATURA").ok().as_deref(),
            )),
        }
    }

    pub fn cuerpo(&self, modelo: &str) -> Value {
        let mut c = json!({
            "model": modelo,
            "messages": self.mensajes,
            "max_tokens": self.max_tokens,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if let Some(t) = self.temperatura {
            c["temperature"] = json!(t);
        }
        if let Some(semilla) = semilla_determinista(crate::mejoras::determinista()) {
            c["seed"] = json!(semilla);
        }
        if let Some(h) = &self.herramientas {
            c["tools"] = json!(h);
        }
        match &self.razonar {
            Razonar::PorDefecto => {}
            Razonar::Apagado => c["chat_template_kwargs"] = json!({"enable_thinking": false}),
            Razonar::Nivel(n) => c["reasoning_effort"] = json!(n),
        }
        if let Some(t) = self.tope_razonamiento {
            c["reasoning_budget_tokens"] = json!(t);
        }
        c
    }
}

pub struct Solicitud<'a> {
    pub prompt: &'a str,
    pub proyecto: &'a Path,
    pub razonamiento: u8,
    pub presupuesto: u32,
    pub plazo: Duration,
}

pub struct Entrada<'a> {
    pub prompt: &'a str,
    pub razonamiento: u8,
    pub presupuesto: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Ventana {
    pub tokens: u32,
    pub margen: u32,
    pub razonamiento_nativo: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtefactoServido {
    pub ruta: PathBuf,
    pub huella_configuracion: String,
}

#[derive(Debug, Clone, Default)]
pub struct RespuestaAcotada {
    pub texto: String,
    pub entrada: Option<u32>,
    pub entrada_cache: Option<u32>,
    pub salida: Option<u32>,
    /// Tokens escritos pensando (`usage.completion_tokens_details.reasoning_tokens`), si el motor los informa.
    pub razonamiento: Option<u32>,
    /// Texto del razonamiento del paso (`reasoning_content`), para guardarlo en la trayectoria (2026-12-05).
    pub razonamiento_texto: Option<String>,
    /// Texto libre (`message.content`) emitido junto a `tool_calls`, si existe (preserva exact-match KV).
    pub texto_asistente: Option<String>,
    /// Orden original de las claves JSON de la primera llamada (preserva `<parameter=...>` en Qwen4 KV).
    pub orden_argumentos: Vec<String>,
    /// Orden original de las claves JSON de cada llamada en `en_cola`.
    pub orden_argumentos_cola: Vec<Vec<String>>,
    /// Reparaciones aplicadas a la llamada nativa o llamadas adicionales descartadas.
    pub aviso: Option<String>,
    /// Lecturas o escrituras adicionales del mismo turno que el harness ejecutará en orden.
    pub en_cola: Vec<Decision>,
}

impl From<String> for RespuestaAcotada {
    fn from(texto: String) -> Self {
        Self {
            texto,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct HerramientaNativa {
    pub nombre: String,
    pub descripcion: String,
    pub parametros: Value,
}

#[derive(Debug, Clone)]
pub struct PasoHerramienta {
    pub id: i64,
    pub nombre: String,
    pub argumentos: Value,
    pub resultado: String,
    /// ID de la decisión LLM que originó este paso; pasos consecutivos con igual `lote_id`
    /// se agrupan en un solo mensaje `assistant` con múltiples `tool_calls` (exact-match KV).
    pub lote_id: Option<i64>,
    /// Razonamiento (`reasoning_content`) emitido por el modelo en el turno `lote_id`.
    pub razonamiento: Option<String>,
    /// Contenido textual (`message.content`) emitido junto a `tool_calls`, si no estuvo vacío.
    pub texto_asistente: Option<String>,
    /// Aviso final del turno anterior (`nativa.aviso_final`), persistido en la decisión para
    /// reinsertarlo como mensaje `user` estable antes del `assistant` del lote (caché KV).
    pub aviso_previo: Option<String>,
    /// Orden original de las claves de `argumentos` tal como las emitió el modelo.
    pub orden_argumentos: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ConversacionNativa {
    /// Mensaje de sistema con la parte fija del perfil.
    pub sistema: Option<String>,
    pub herramientas: Vec<HerramientaNativa>,
    pub pasos: Vec<PasoHerramienta>,
    pub aviso_final: Option<String>,
    /// Directivas latentes (Latent Harness) planificadas para el turno; vacío en MVP o sin soporte.
    pub latente: PerfilLatente,
    /// Escape de bucle tras rechazos de repetición consecutiva: `(temperatura, semilla, presence_penalty)`
    /// para romper el atractor `T=0` (y loops cortos resistentes solo a temperatura en `hv-v410-largas`).
    /// `None` = sin escape (0 % pérdida KV cuando no hay bucle).
    pub escape_bucle: Option<(f32, u64, f32)>,
    /// Esfuerzo explícito por turno (`"none" | "low" | "medium" | "high" | "max"`), sin env var global.
    pub esfuerzo_usuario: Option<String>,
    /// Tope de razonamiento estimado con lo que el modelo suele pensar en esta tarea (`tope_razonamiento_adaptativo`).
    /// Solo baja el tope cuando no hay esfuerzo explícito.
    pub tope_adaptativo: Option<u32>,
    /// En este turno solo queda responder (`contexto::toca_cerrar`): la respuesta final llega en el `hito` de `continuar`.
    ///
    /// Con el puro aviso el modelo pensaba «ya está, escribo el resumen» y llamaba otra vez a `bash`. Sin herramientas en el pedido
    /// hay que releer la conversación entera, y así y todo la llamaba en 2 de 3. Nombrar la herramienta: 3 de 3 (2026-12-14).
    pub cerrar: bool,
}

/// La herramienta en la que el modelo escribe su respuesta final cuando solo queda cerrar.
const HERRAMIENTA_DE_CIERRE: &str = "continuar";

impl RespuestaAcotada {
    /// Lo que el modelo escribió en `HERRAMIENTA_DE_CIERRE` es su respuesta final. Si llamó otra cosa, queda como está.
    fn como_cierre(mut self) -> Self {
        if let Ok(Decision::Continuar { hito, .. }) = serde_json::from_str(&self.texto)
            && !hito.trim().is_empty()
            && let Ok(texto) = serde_json::to_string(&Decision::Finalizar { respuesta: hito })
        {
            self.texto = texto;
            self.en_cola.clear();
            self.orden_argumentos_cola.clear();
        }
        self
    }
}

/// Parámetros de escape `(temperatura, semilla, presence_penalty)` cuando hay `n >= 1` bloqueos de
/// repetición seguidos; `None` si `n == 0`. Escala temperatura hasta 1.0 y `presence_penalty` hasta 1.2
/// (mismo mecanismo que `PolyStrata` para salir de bucles locales) variando la semilla en cada paso.
pub(crate) fn temperatura_escape_bucle(bloqueos_seguidos: usize) -> Option<(f32, u64, f32)> {
    match bloqueos_seguidos {
        0 => None,
        1 => Some((0.60, 138, 0.4)),
        2 => Some((0.80, 175, 0.8)),
        n => Some((1.00, 101 + (n as u64) * 37, 1.2)),
    }
}

type MapaCapacidades = HashMap<(String, String), CapacidadesMotor>;

fn cache_capacidades() -> &'static RwLock<MapaCapacidades> {
    static CACHE: OnceLock<RwLock<MapaCapacidades>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Capacidades del motor para una configuración: usa lo sondeado una vez en la sesión si existe,
/// o el perfil por defecto de la familia del motor.
/// Si el `/props` de un llama.cpp acepta herramientas nativas: el fork de Strata lo anuncia con
/// `strata_native_tools`, y el llama.cpp de siempre arrancado con `--jinja` con `chat_template_caps` cuando la plantilla del
/// modelo sabe llamar herramientas (Llama 3.x, Mistral, Hermes, Qwen, Granite…). Sin esto cualquier modelo que no sea el
/// de Strata quedaba en el contrato JSON en texto, que los modelos chicos siguen peor.
fn llama_cpp_con_herramientas(props: &Value) -> bool {
    [
        "/capabilities/strata_native_tools",
        "/chat_template_caps/supports_tool_calls",
        "/chat_template_caps/supports_tools",
    ]
    .iter()
    .any(|p| props.pointer(p).and_then(Value::as_bool) == Some(true))
}

pub fn capacidades_de_config(config: &MotorConfig) -> CapacidadesMotor {
    match config {
        MotorConfig::Polystrata { url, modelo } => {
            if let Ok(g) = cache_capacidades().read()
                && let Some(c) = g.get(&(url.clone(), modelo.clone()))
            {
                return c.clone();
            }
            CapacidadesMotor::polystrata()
        }
        MotorConfig::Local { url, modelo } => {
            if let Ok(g) = cache_capacidades().read()
                && let Some(c) = g.get(&(url.clone(), modelo.clone()))
            {
                return c.clone();
            }
            CapacidadesMotor::llama_cpp()
        }
        MotorConfig::Demo => CapacidadesMotor::basico("demo"),
        MotorConfig::Codex { .. } | MotorConfig::Claude { .. } => CapacidadesMotor::basico("cli"),
    }
}

pub trait Motor: Send + Sync {
    fn responder<'a>(&'a self, solicitud: Solicitud<'a>) -> Futuro<'a, String>;

    fn capacidades(&self) -> CapacidadesMotor {
        CapacidadesMotor::basico("personalizado")
    }

    /// Sondea las capacidades reales del servidor una vez por sesión y las guarda en caché.
    fn sondear_capacidades(&self, _plazo: Duration) -> Futuro<'_, CapacidadesMotor> {
        let c = self.capacidades();
        Box::pin(async move { Ok(c) })
    }

    fn ventana(&self, _plazo: Duration) -> Futuro<'_, Option<Ventana>> {
        Box::pin(async { Ok(None) })
    }

    fn artefacto_servido(&self, _plazo: Duration) -> Futuro<'_, Option<ArtefactoServido>> {
        Box::pin(async { Ok(None) })
    }

    fn contar<'a>(&'a self, _entrada: Entrada<'a>, _plazo: Duration) -> Futuro<'a, Option<u32>> {
        Box::pin(async { Ok(None) })
    }

    fn contar_herramientas<'a>(
        &'a self,
        entrada: Entrada<'a>,
        _nativa: &'a ConversacionNativa,
        plazo: Duration,
    ) -> Futuro<'a, Option<u32>> {
        self.contar(entrada, plazo)
    }

    fn responder_acotado<'a>(
        &'a self,
        solicitud: Solicitud<'a>,
        _salida: u32,
    ) -> Futuro<'a, RespuestaAcotada> {
        Box::pin(async move { self.responder(solicitud).await.map(Into::into) })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        solicitud: Solicitud<'a>,
        salida: Option<u32>,
        _nativa: &'a ConversacionNativa,
    ) -> Futuro<'a, RespuestaAcotada> {
        match salida {
            Some(max) => self.responder_acotado(solicitud, max),
            None => Box::pin(async move { self.responder(solicitud).await.map(Into::into) }),
        }
    }
}

pub struct Motores;

pub trait FabricaMotores: Send + Sync {
    fn crear(&self, config: &MotorConfig) -> Result<Box<dyn Motor>>;
}

pub(crate) fn cliente_http_compartido() -> Result<reqwest::Client> {
    static CLIENTE: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    if let Some(c) = CLIENTE.get() {
        return Ok(c.clone());
    }
    let nuevo = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .pool_idle_timeout(Duration::from_secs(90))
        .build()?;
    let _ = CLIENTE.set(nuevo.clone());
    Ok(CLIENTE.get().cloned().unwrap_or(nuevo))
}

impl FabricaMotores for Motores {
    fn crear(&self, config: &MotorConfig) -> Result<Box<dyn Motor>> {
        config.validar()?;
        let http = cliente_http_compartido()?;
        Ok(Box::new(MotorIntegrado {
            config: config.clone(),
            http,
        }))
    }
}

struct MotorIntegrado {
    config: MotorConfig,
    http: reqwest::Client,
}

impl Motor for MotorIntegrado {
    fn capacidades(&self) -> CapacidadesMotor {
        capacidades_de_config(&self.config)
    }

    fn sondear_capacidades(&self, plazo: Duration) -> Futuro<'_, CapacidadesMotor> {
        Box::pin(async move {
            let (url, modelo, es_poly) = match &self.config {
                MotorConfig::Polystrata { url, modelo } => (url.clone(), modelo.clone(), true),
                MotorConfig::Local { url, modelo } => (url.clone(), modelo.clone(), false),
                _ => return Ok(self.capacidades()),
            };
            if let Ok(g) = cache_capacidades().read()
                && let Some(c) = g.get(&(url.clone(), modelo.clone()))
            {
                return Ok(c.clone());
            }
            let mut caps = if es_poly {
                CapacidadesMotor::polystrata()
            } else {
                CapacidadesMotor::llama_cpp()
            };
            if let Some((base, _, _)) = self.datos_ventana() {
                let pedido = if es_poly {
                    self.http.get(format!("{base}/v1/models"))
                } else {
                    self.http
                        .get(format!("{base}/props"))
                        .query(&[("model", modelo.as_str())])
                };
                if let Ok(Some(datos)) = self.preconsulta(pedido, plazo).await {
                    if es_poly {
                        if let Some(m) = datos["data"]
                            .as_array()
                            .and_then(|arr| arr.iter().find(|x| x["id"] == modelo))
                        {
                            caps.ventana_tokens = entero(m, "/meta/n_ctx");
                            caps.soporta_latente = m
                                .pointer("/meta/latent_harness")
                                .or_else(|| m.pointer("/capabilities/latent"))
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                        }
                    } else {
                        caps.ventana_tokens = entero(&datos, "/default_generation_settings/n_ctx");
                        if llama_cpp_con_herramientas(&datos) {
                            caps.herramientas_nativas = true;
                        }
                        if datos
                            .pointer("/capabilities/latent")
                            .and_then(Value::as_bool)
                            == Some(true)
                        {
                            caps.soporta_latente = true;
                        }
                    }
                }
            }
            if let Ok(mut g) = cache_capacidades().write() {
                g.insert((url, modelo), caps.clone());
            }
            Ok(caps)
        })
    }

    fn responder<'a>(&'a self, s: Solicitud<'a>) -> Futuro<'a, String> {
        let vacia = ConversacionNativa::default();
        Box::pin(async move { Ok(self.responder_con_limite(s, None, &vacia).await?.texto) })
    }

    fn responder_acotado<'a>(
        &'a self,
        s: Solicitud<'a>,
        salida: u32,
    ) -> Futuro<'a, RespuestaAcotada> {
        Box::pin(async move {
            let vacia = ConversacionNativa::default();
            self.responder_con_limite(s, Some(salida), &vacia).await
        })
    }

    fn responder_con_herramientas<'a>(
        &'a self,
        s: Solicitud<'a>,
        salida: Option<u32>,
        nativa: &'a ConversacionNativa,
    ) -> Futuro<'a, RespuestaAcotada> {
        Box::pin(async move {
            let r = self.responder_con_limite(s, salida, nativa).await?;
            Ok(if nativa.cerrar { r.como_cierre() } else { r })
        })
    }

    fn artefacto_servido(&self, plazo: Duration) -> Futuro<'_, Option<ArtefactoServido>> {
        Box::pin(async move {
            let Some((base, modelo, _)) = self.datos_ventana() else {
                return Ok(None);
            };
            let consulta = self
                .http
                .get(format!("{base}/props"))
                .query(&[("model", modelo)]);
            let Some(props) = self.preconsulta(consulta, plazo).await? else {
                return Ok(None);
            };
            if props["model_alias"] != modelo {
                return Ok(None);
            }
            let Some(ruta) = props["model_path"]
                .as_str()
                .map(PathBuf::from)
                .filter(|p| p.is_absolute())
            else {
                return Ok(None);
            };
            let configuracion = json!({
                "plantilla": props["chat_template"],
                "generacion": props["default_generation_settings"],
                "version": props["build_info"],
                "slots": props["total_slots"],
            });
            Ok(Some(ArtefactoServido {
                ruta,
                huella_configuracion: hex::encode(Sha256::digest(serde_json::to_vec(
                    &configuracion,
                )?)),
            }))
        })
    }

    fn ventana(&self, plazo: Duration) -> Futuro<'_, Option<Ventana>> {
        Box::pin(async move {
            // Reutiliza `ventana_tokens` ya descubierta en `cache_capacidades()` para evitar
            // un `GET /v1/models` redundante en cada turno.
            if let Some((_, _, poly)) = self.datos_ventana()
                && let MotorConfig::Polystrata { url, modelo } | MotorConfig::Local { url, modelo } =
                    &self.config
                && let Ok(g) = cache_capacidades().read()
                && let Some(tokens) = g
                    .get(&(url.clone(), modelo.clone()))
                    .and_then(|c| c.ventana_tokens)
                    .filter(|&n| n > 0)
            {
                return Ok(Some(Ventana {
                    tokens,
                    margen: 16,
                    razonamiento_nativo: poly,
                }));
            }
            let Some((base, modelo, poly)) = self.datos_ventana() else {
                return Ok(None);
            };
            let pedido = if poly {
                self.http.get(format!("{base}/v1/models"))
            } else {
                self.http
                    .get(format!("{base}/props"))
                    .query(&[("model", modelo)])
            };
            let Some(datos) = self.preconsulta(pedido, plazo).await? else {
                return Ok(None);
            };
            let tokens = if poly {
                datos["data"]
                    .as_array()
                    .and_then(|motores| motores.iter().find(|m| m["id"] == modelo))
                    .and_then(|m| entero(m, "/meta/n_ctx"))
            } else {
                entero(&datos, "/default_generation_settings/n_ctx")
            };
            let Some(tokens) = tokens.filter(|&n| n > 0) else {
                return Ok(None);
            };
            if let MotorConfig::Polystrata { url, modelo } | MotorConfig::Local { url, modelo } =
                &self.config
            {
                let prev_nativas = cache_capacidades().read().ok().and_then(|g| {
                    g.get(&(url.clone(), modelo.clone()))
                        .map(|c| c.herramientas_nativas)
                });
                let mut caps = if poly {
                    CapacidadesMotor::polystrata()
                } else {
                    CapacidadesMotor::llama_cpp()
                };
                caps.ventana_tokens = Some(tokens);
                if poly {
                    if let Some(m) = datos["data"]
                        .as_array()
                        .and_then(|arr| arr.iter().find(|x| x["id"] == *modelo))
                    {
                        caps.soporta_latente = m
                            .pointer("/meta/latent_harness")
                            .or_else(|| m.pointer("/capabilities/latent"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                    }
                } else {
                    if datos
                        .pointer("/capabilities/latent")
                        .and_then(Value::as_bool)
                        == Some(true)
                    {
                        caps.soporta_latente = true;
                    }
                    if llama_cpp_con_herramientas(&datos) || prev_nativas == Some(true) {
                        caps.herramientas_nativas = true;
                    }
                }
                if let Ok(mut g) = cache_capacidades().write() {
                    g.insert((url.clone(), modelo.clone()), caps);
                }
            }
            Ok(Some(Ventana {
                tokens,
                // PolyStrata reserva ocho tokens en el servidor. Mantén espacio adicional.
                margen: 16,
                razonamiento_nativo: poly,
            }))
        })
    }

    fn contar<'a>(&'a self, e: Entrada<'a>, plazo: Duration) -> Futuro<'a, Option<u32>> {
        Box::pin(async move {
            let vacia = ConversacionNativa::default();
            self.contar_con_herramientas(e, &vacia, plazo).await
        })
    }

    fn contar_herramientas<'a>(
        &'a self,
        e: Entrada<'a>,
        nativa: &'a ConversacionNativa,
        plazo: Duration,
    ) -> Futuro<'a, Option<u32>> {
        self.contar_con_herramientas(e, nativa, plazo)
    }
}

impl MotorIntegrado {
    fn contar_con_herramientas<'a>(
        &'a self,
        e: Entrada<'a>,
        nativa: &'a ConversacionNativa,
        plazo: Duration,
    ) -> Futuro<'a, Option<u32>> {
        Box::pin(async move {
            let Some((base, modelo, poly)) = self.datos_ventana() else {
                return Ok(None);
            };
            if poly {
                let mensajes = mensajes_anthropic(e.prompt, nativa);
                let mut cuerpo = json!({"model":modelo,"messages":mensajes});
                if let Some(sistema) = &nativa.sistema {
                    cuerpo["system"] = json!(sistema);
                }
                if !nativa.herramientas.is_empty() {
                    cuerpo["tools"] = json!(herramientas_anthropic(&nativa.herramientas));
                }
                cuerpo["thinking"] = json!({"type":"adaptive"});
                match razonamiento_del_pedido(nativa, e.razonamiento, e.presupuesto.min(4096)).0 {
                    Razonar::Apagado => cuerpo["thinking"] = json!({"type":"disabled"}),
                    Razonar::Nivel(n) => cuerpo["output_config"] = json!({"effort": n}),
                    Razonar::PorDefecto => {}
                }
                if e.razonamiento > 0 && e.presupuesto > 0 {
                    cuerpo["reasoning_budget_tokens"] = json!(e.presupuesto);
                }
                let pedido = self
                    .http
                    .post(format!("{base}/v1/messages/count_tokens"))
                    .json(&cuerpo);
                let Some(r) = self.preconsulta(pedido, plazo).await? else {
                    return Ok(None);
                };
                return entero(&r, "/input_tokens")
                    .map(Some)
                    .context("conteo de entrada PolyStrata inválido");
            }
            let caps = self.capacidades();
            let usar_nativas = caps.herramientas_nativas && !nativa.herramientas.is_empty();
            let mensajes = if usar_nativas || !nativa.pasos.is_empty() || nativa.sistema.is_some() {
                Value::Array(mensajes_openai(e.prompt, nativa))
            } else {
                json!([{"role":"user","content":e.prompt}])
            };
            // K8: incluir `sistema`, `pasos` y `herramientas` al medir tokens en MotorConfig::Local
            // con herramientas nativas (`strata_native_tools` / llama.cpp), evitando desbordar `n_ctx`.
            let mut req_tpl = json!({"model":modelo,"messages":mensajes});
            let mut extra_herramientas_tokens = 0u32;
            if usar_nativas {
                let tools = herramientas_openai(&nativa.herramientas);
                let tools_bytes = serde_json::to_string(&tools).map(|s| s.len()).unwrap_or(0);
                let mut con_tools = req_tpl.clone();
                con_tools["tools"] = Value::Array(tools);
                let resp_tools = self
                    .preconsulta(
                        self.http
                            .post(format!("{base}/apply-template"))
                            .json(&con_tools),
                        plazo,
                    )
                    .await;
                if let Ok(Some(r)) = resp_tools
                    && let Some(texto) = r["prompt"].as_str()
                {
                    let pedido = self.http.post(format!("{base}/tokenize")).json(
                        &json!({"model":modelo,"content":texto,"add_special":true,"parse_special":true}),
                    );
                    let Some(rt) = self.preconsulta(pedido, plazo).await? else {
                        return Ok(None);
                    };
                    let tokens = rt["tokens"]
                        .as_array()
                        .context("conteo de entrada llama.cpp inválido")?;
                    return Ok(Some(u32::try_from(tokens.len())?));
                }
                // Si el backend no acepta `tools` en `/apply-template`, sumar estimación conservadora.
                extra_herramientas_tokens = u32::try_from(tools_bytes / 3 + 64).unwrap_or(1024);
                req_tpl["messages"] = Value::Array(mensajes_openai(e.prompt, nativa));
            }
            let pedido = self
                .http
                .post(format!("{base}/apply-template"))
                .json(&req_tpl);
            let Some(r) = self.preconsulta(pedido, plazo).await? else {
                return Ok(None);
            };
            let texto = r["prompt"].as_str().context("plantilla de chat inválida")?;
            let pedido = self.http.post(format!("{base}/tokenize")).json(
                &json!({"model":modelo,"content":texto,"add_special":true,"parse_special":true}),
            );
            let Some(r) = self.preconsulta(pedido, plazo).await? else {
                return Ok(None);
            };
            let tokens = r["tokens"]
                .as_array()
                .context("conteo de entrada llama.cpp inválido")?;
            let total = u32::try_from(tokens.len())?.saturating_add(extra_herramientas_tokens);
            Ok(Some(total))
        })
    }
    fn datos_ventana(&self) -> Option<(&str, &str, bool)> {
        let (url, modelo, poly) = match &self.config {
            MotorConfig::Local { url, modelo } => (url, modelo, false),
            MotorConfig::Polystrata { url, modelo } => (url, modelo, true),
            _ => return None,
        };
        Some((url.trim_end_matches('/').strip_suffix("/v1")?, modelo, poly))
    }

    async fn preconsulta(
        &self,
        pedido: reqwest::RequestBuilder,
        plazo: Duration,
    ) -> Result<Option<Value>> {
        let resp = pedido
            .timeout(plazo.min(Duration::from_secs(3)))
            .send()
            .await?;
        if matches!(resp.status().as_u16(), 404 | 405 | 501) {
            return Ok(None);
        }
        let bytes = leer_http_acotado(resp.error_for_status()?, MAX_MEDICION).await?;
        Ok(Some(serde_json::from_slice(&bytes)?))
    }

    /// Envía el pedido. Si el motor lo rechaza porque la conversación y la salida no caben juntas, lo repite con la
    /// salida que sí cabe: volver a mandar el mismo daría el mismo rechazo en cada reintento, hasta perder la tarea.
    async fn enviar_chat(
        &self,
        url: &str,
        cuerpo: &mut Value,
        plazo: Duration,
    ) -> Result<reqwest::Response> {
        let url = format!("{}/chat/completions", url.trim_end_matches('/'));
        let mut ajustado = false;
        loop {
            let pedido = self.http.post(&url).timeout(plazo).json(cuerpo);
            let resp = pedido.send().await?;
            let Err(error) = resp.error_for_status_ref() else {
                return Ok(resp);
            };
            let datos = leer_http_acotado(resp, MAX_MEDICION)
                .await
                .unwrap_or_default();
            let motivo = motivo_del_rechazo(&datos);
            if !ajustado && let Some(cabe) = salida_que_cabe(&motivo) {
                cuerpo["max_tokens"] = json!(cabe);
                ajustado = true;
                continue;
            }
            let error = anyhow::Error::new(error);
            return Err(match motivo.is_empty() {
                true => error,
                false => error.context(format!("el motor rechazó el pedido: {motivo}")),
            });
        }
    }

    fn responder_con_limite<'a>(
        &'a self,
        s: Solicitud<'a>,
        salida: Option<u32>,
        nativa: &'a ConversacionNativa,
    ) -> Futuro<'a, RespuestaAcotada> {
        Box::pin(async move {
            match &self.config {
                MotorConfig::Demo => Ok(serde_json::to_string(&Decision::Finalizar {
                    respuesta: format!(
                        "Motor de demostración. Recibió {} bytes de contexto, esfuerzo R{}.",
                        s.prompt.len(),
                        s.razonamiento
                    ),
                })?
                .into()),
                MotorConfig::Local { url, modelo } | MotorConfig::Polystrata { url, modelo } => {
                    let caps = self.capacidades();
                    let usar_nativas = caps.herramientas_nativas && !nativa.herramientas.is_empty();
                    let mut cuerpo = if caps.herramientas_nativas {
                        let tope = s.presupuesto.min(4096);
                        let mut pedido = Pedido::simple(s.prompt, salida.unwrap_or(2048 + tope));
                        // Mantener el esfuerzo del chat_template estable entre turnos (como harness-lite)
                        // para evitar invalidar la caché KV; modular razonamiento vía `reasoning_budget_tokens`.
                        pedido.razonar = Razonar::PorDefecto;
                        if usar_nativas {
                            pedido.mensajes = mensajes_openai(s.prompt, nativa);
                            pedido.herramientas = Some(herramientas_openai(&nativa.herramientas));
                        }
                        if caps.tope_razonamiento_por_paso {
                            (pedido.razonar, pedido.tope_razonamiento) =
                                razonamiento_del_pedido(nativa, s.razonamiento, tope);
                        }
                        let mut cuerpo = pedido.cuerpo(modelo);
                        if let Some((temp, sem, pp)) = nativa.escape_bucle {
                            cuerpo["temperature"] = json!(temp);
                            cuerpo["seed"] = json!(sem);
                            cuerpo["presence_penalty"] = json!(pp);
                        }
                        if nativa.cerrar
                            && usar_nativas
                            && matches!(self.config, MotorConfig::Polystrata { .. })
                        {
                            cuerpo["tool_choice"] = json!({"type": "function", "function": {"name": HERRAMIENTA_DE_CIERRE}});
                        }
                        cuerpo
                    } else {
                        let mut c = json!({"model":modelo,"temperature":temperatura_recoleccion(crate::mejoras::determinista(),
                            std::env::var("HARNESS_VIVO_TEMPERATURA").ok().as_deref()),"max_tokens":salida.unwrap_or(2048),
                            "messages":[{"role":"user","content":s.prompt}]});
                        if let Some(semilla) = semilla_determinista(crate::mejoras::determinista())
                        {
                            c["seed"] = json!(semilla);
                        }
                        c
                    };
                    if caps.soporta_latente
                        && let Some(lat) = nativa.latente.a_valor_polystrata()
                    {
                        cuerpo["strata_latent"] = lat;
                    }
                    // Con motores que soportan streaming y cancelación al desconectar, leemos en SSE
                    // para cortar un razonamiento en bucle apenas aparece.
                    let vigilar = caps.herramientas_nativas
                        && caps.streaming
                        && caps.cancelacion_al_desconectar
                        && crate::mejoras::activa("bucle_razonamiento");
                    cuerpo["stream"] = json!(vigilar);
                    // Con stream, `include_usage` trae el conteo de tokens en el último trozo (llama.cpp no lo
                    // manda sin pedirlo, y sin conteo se apaga la ventana por tokens).
                    if vigilar {
                        cuerpo["stream_options"] = json!({"include_usage": true});
                    } else {
                        cuerpo.as_object_mut().unwrap().remove("stream_options");
                    }
                    let resp = self.enviar_chat(url, &mut cuerpo, s.plazo).await?;
                    let mut v: Value = if vigilar {
                        leer_sse(resp, MAX_RESPUESTA_SSE).await?
                    } else {
                        serde_json::from_slice(&leer_http_acotado(resp, MAX_RESPUESTA).await?)?
                    };
                    normalizar_respuesta(&mut v, modelo, usar_nativas, &nativa.herramientas);
                    let extraida = extraer_respuesta_local(&v, usar_nativas, &nativa.herramientas)
                        .context("el motor local no devolvió contenido textual")?;
                    Ok(RespuestaAcotada {
                        texto: extraida.texto,
                        aviso: extraida.aviso,
                        en_cola: extraida.en_cola,
                        texto_asistente: extraida.texto_asistente,
                        orden_argumentos: extraida.orden_argumentos,
                        orden_argumentos_cola: extraida.orden_argumentos_cola,
                        entrada: entero(&v, "/usage/prompt_tokens"),
                        entrada_cache: entero(&v, "/usage/prompt_tokens_details/cached_tokens"),
                        salida: entero(&v, "/usage/completion_tokens"),
                        razonamiento: entero(
                            &v,
                            "/usage/completion_tokens_details/reasoning_tokens",
                        ),
                        razonamiento_texto: texto_razonamiento(&v),
                    })
                }
                MotorConfig::Codex { modelo } => {
                    let mut cmd = Command::new("codex");
                    cmd.current_dir(s.proyecto)
                        .args([
                            "-a",
                            "never",
                            "exec",
                            "--json",
                            "--ephemeral",
                            "--ignore-user-config",
                            "--sandbox",
                            "read-only",
                            "--skip-git-repo-check",
                            "--color",
                            "never",
                            "-c",
                            "mcp_servers={}",
                            "--disable",
                            "shell_tool",
                            "--disable",
                            "multi_agent_v2",
                            "-c",
                            "web_search=\"disabled\"",
                            "-c",
                        ])
                        .arg(format!(
                            "model_reasoning_effort=\"{}\"",
                            esfuerzo(s.razonamiento)
                        ));
                    if let Some(m) = modelo {
                        cmd.args(["--model", m]);
                    }
                    cmd.arg("-");
                    let salida = proceso(cmd, s.prompt.as_bytes(), s.plazo, MAX_RESPUESTA).await?;
                    salida.verificar("Codex")?;
                    let texto = salida
                        .stdout
                        .lines()
                        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                        .filter(|e| {
                            e["type"] == "item.completed" && e["item"]["type"] == "agent_message"
                        })
                        .filter_map(|e| e["item"]["text"].as_str().map(str::to_owned))
                        .next_back();
                    texto
                        .map(Into::into)
                        .context("Codex no devolvió un mensaje final en JSONL")
                }
                MotorConfig::Claude { modelo } => {
                    let mut cmd = Command::new("claude");
                    cmd.current_dir(s.proyecto).args([
                        "--print",
                        "--restricted",
                        "--strict-mcp-config",
                        "--tools",
                        "",
                        "--no-session-persistence",
                        "--output-format",
                        "json",
                        "--effort",
                        esfuerzo(s.razonamiento),
                    ]);
                    if let Some(m) = modelo {
                        cmd.args(["--model", m]);
                    }
                    let salida = proceso(cmd, s.prompt.as_bytes(), s.plazo, MAX_RESPUESTA).await?;
                    salida.verificar("Claude")?;
                    let v: Value = serde_json::from_str(&salida.stdout)?;
                    ensure!(v["is_error"] != true, "Claude devolvió un error");
                    v["result"]
                        .as_str()
                        .map(|s| s.to_owned().into())
                        .context("Claude no devolvió resultado textual")
                }
            }
        })
    }
}

/// Lo que el motor explica en el cuerpo de un error HTTP (`{"error":{"message":…}}`), en una línea.
fn motivo_del_rechazo(datos: &[u8]) -> String {
    let texto = String::from_utf8_lossy(datos);
    let v: Value = serde_json::from_str(&texto).unwrap_or_default();
    let motivo = v.pointer("/error/message").and_then(Value::as_str);
    let motivo = motivo.unwrap_or(&texto);
    cortar(
        &motivo.split_whitespace().collect::<Vec<_>>().join(" "),
        400,
    )
    .to_owned()
}

/// La salida que el motor dice que cabe cuando rechaza un pedido por la ventana (PolyStrata: «Send a smaller max_tokens
/// (at most 3000 here)»). `None` si no alcanza ni para una respuesta corta.
fn salida_que_cabe(motivo: &str) -> Option<u32> {
    let (_, resto) = motivo.split_once("at most ")?;
    let fin = resto.find(|c: char| !c.is_ascii_digit())?;
    resto[..fin].parse().ok().filter(|n| *n >= 256)
}

fn entero(v: &Value, puntero: &str) -> Option<u32> {
    v.pointer(puntero)?.as_u64()?.try_into().ok()
}

fn esfuerzo(n: u8) -> &'static str {
    match n {
        0 | 1 => "low",
        2 => "medium",
        _ => "high",
    }
}

pub(crate) async fn leer_http_acotado(
    mut resp: reqwest::Response,
    limite: usize,
) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        ensure!(
            data.len() + chunk.len() <= limite,
            "respuesta HTTP demasiado grande"
        );
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

/// Lee una respuesta SSE de chat completions y la arma con la misma forma que la respuesta sin
/// streaming (como `openai_collect` de PolyStrata). Corta en cuanto el razonamiento o el texto entra en
/// bucle: deja `finish_reason: "length"` y el fragmento repetido en `harness_bucle`.
async fn leer_sse(mut resp: reqwest::Response, limite: usize) -> Result<Value> {
    let es_sse = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("event-stream"));
    if !es_sse {
        // El servidor ignoró `stream`: respuesta JSON completa.
        return Ok(serde_json::from_slice(
            &leer_http_acotado(resp, limite).await?,
        )?);
    }
    #[derive(Default)]
    struct AcumLlamada {
        id: Option<String>,
        name: String,
        arguments: String,
    }
    let mut pendiente: Vec<u8> = Vec::new();
    let (mut contenido, mut razon) = (String::new(), String::new());
    let mut llamadas: std::collections::BTreeMap<u64, AcumLlamada> =
        std::collections::BTreeMap::new();
    let mut calls_bytes: usize = 0;
    let (mut uso, mut leidos, mut revisado) = (Value::Null, 0usize, 0usize);
    let mut finish_reason: Option<String> = None;
    let mut partial_call: Option<Value> = None;
    let mut bucle: Option<String> = None;
    let mut hubo_done = false;
    let mut procesar_evento = |evento: &[u8]| -> Result<bool> {
        for linea in String::from_utf8_lossy(evento).lines() {
            let Some(datos) = linea.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if datos == "[DONE]" {
                hubo_done = true;
                return Ok(true);
            }
            let Ok(c) = serde_json::from_str::<Value>(datos) else {
                continue;
            };
            if let Some(e) = c.get("error") {
                bail!(
                    "el motor devolvió un error: {}",
                    cortar(&e.to_string(), 300)
                );
            }
            if c["usage"].is_object() {
                uso = c["usage"].clone();
            }
            if let Some(p) = c.get("strata_partial_call")
                && !p.is_null()
            {
                partial_call = Some(p.clone());
            }
            if let Some(fr) = c
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
            {
                finish_reason = Some(fr.to_owned());
            }
            let Some(d) = c.pointer("/choices/0/delta") else {
                continue;
            };
            contenido.push_str(d["content"].as_str().unwrap_or_default());
            razon.push_str(
                d["reasoning_content"]
                    .as_str()
                    .or(d["reasoning"].as_str())
                    .unwrap_or_default(),
            );
            for tc in d["tool_calls"].as_array().into_iter().flatten() {
                let i = tc["index"].as_u64().unwrap_or(llamadas.len() as u64);
                let cur = llamadas.entry(i).or_default();
                if let Some(id) = tc["id"].as_str() {
                    cur.id = Some(id.to_owned());
                }
                if let Some(t) = tc["function"]["name"].as_str() {
                    cur.name.push_str(t);
                    calls_bytes += t.len();
                }
                if let Some(t) = tc["function"]["arguments"].as_str() {
                    cur.arguments.push_str(t);
                    calls_bytes += t.len();
                }
            }
            // Evaluar bucles en fronteras deterministas de eventos SSE (O(1) en memoria/CPU por delta).
            ensure!(
                contenido.len() + razon.len() + calls_bytes <= MAX_CONTENIDO_SSE,
                "contenido SSE demasiado grande"
            );
            if razon.len() + contenido.len() >= revisado + 1_500 {
                revisado = razon.len() + contenido.len();
                bucle =
                    crate::bucle::detectar(&razon).or_else(|| crate::bucle::detectar(&contenido));
                if bucle.is_some() {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    };
    let buscar_sep = |buf: &[u8]| -> Option<(usize, usize)> {
        let lf = buf.windows(2).position(|w| w == b"\n\n").map(|i| (i, 2));
        let crlf = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|i| (i, 4));
        match (lf, crlf) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (a, b) => a.or(b),
        }
    };
    let mut detectado_bucle = false;
    'leer: while let Some(chunk) = resp.chunk().await? {
        leidos += chunk.len();
        ensure!(leidos <= limite, "respuesta HTTP demasiado grande");
        pendiente.extend_from_slice(&chunk);
        while let Some((i, sep_len)) = buscar_sep(&pendiente) {
            let evento: Vec<u8> = pendiente.drain(..i + sep_len).collect();
            if procesar_evento(&evento)? {
                detectado_bucle = true;
                break 'leer;
            }
        }
    }
    if !detectado_bucle && !pendiente.is_empty() {
        let _ = procesar_evento(&pendiente)?;
    }
    drop(procesar_evento);
    drop(resp); // cierra la conexión: PolyStrata cancela la generación
    // M7: un EOF limpio sin `finish_reason`, sin `[DONE]` y sin bucle es una conexión cortada a medias,
    // nunca un cierre `"stop"` normal.
    ensure!(
        bucle.is_some() || finish_reason.is_some() || hubo_done,
        "el stream SSE terminó antes de recibir finish_reason ni [DONE]"
    );
    let fin = if bucle.is_some() {
        "length"
    } else {
        finish_reason.as_deref().unwrap_or("stop")
    };
    // Conservar `tool_calls` parciales en `length` (respuesta_cortada extrae ruta/líneas y nunca las ejecuta)
    // y en `stop` (extraer_respuesta_local las pasa por `reparar::reparar`, igual que sin streaming).
    let calls: Vec<Value> = llamadas
        .into_values()
        .map(|a| {
            json!({
                "id": a.id,
                "type": "function",
                "function": {"name": a.name, "arguments": a.arguments}
            })
        })
        .collect();
    let mut mensaje = json!({"role": "assistant",
        "content": if contenido.is_empty() { Value::Null } else { json!(contenido) }});
    if !razon.is_empty() {
        mensaje["reasoning_content"] = json!(razon);
    }
    if !calls.is_empty() {
        mensaje["tool_calls"] = json!(calls);
    }
    let mut v = json!({"choices": [{"index": 0, "message": mensaje, "finish_reason": fin}],
        "usage": uso});
    if let Some(p) = partial_call {
        v["strata_partial_call"] = p;
    }
    if let Some(f) = bucle {
        if v["usage"]["completion_tokens"].is_null() {
            // Sin conteo del motor (cortado antes del último trozo): ~4 bytes por token.
            v["usage"] = json!({"completion_tokens": (razon.len() + contenido.len()) / 4});
        }
        v["harness_bucle"] = json!(f);
    }
    Ok(v)
}

pub(crate) fn nombre_herramienta_nativa(nombre: &str) -> String {
    if let Some(alias) = nombre.strip_prefix("comando.") {
        format!("comando__{alias}")
    } else {
        nombre.to_owned()
    }
}

/// Extrae las claves de primer nivel de un objeto JSON en el orden exacto en que aparecieron.
/// Permite re-serializar `function.arguments` preservando el orden `<parameter=...>` de Qwen4
/// sin duplicar el cuerpo completo en SQLite.
pub(crate) fn orden_claves_json(crudo: &str) -> Vec<String> {
    let b = crudo.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n && b[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= n || b[i] != b'{' {
        return Vec::new();
    }
    let mut orden = Vec::new();
    let mut prof: usize = 0;
    while i < n {
        match b[i] {
            b'{' | b'[' => {
                prof += 1;
                i += 1;
            }
            b'}' | b']' => {
                prof = prof.saturating_sub(1);
                i += 1;
                if prof == 0 {
                    break;
                }
            }
            b'"' => {
                let ini = i;
                i += 1;
                let mut esc = false;
                while i < n {
                    let c = b[i];
                    i += 1;
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        break;
                    }
                }
                if prof == 1 && i <= n && b[i - 1] == b'"' {
                    let mut j = i;
                    while j < n && b[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < n
                        && b[j] == b':'
                        && let Ok(clave) = serde_json::from_str::<String>(&crudo[ini..i])
                        && !orden.contains(&clave)
                    {
                        orden.push(clave);
                    }
                }
            }
            _ => i += 1,
        }
    }
    orden
}

/// Serializa un objeto JSON respetando el orden de claves indicado (claves restantes al final).
pub(crate) fn serializar_argumentos_con_orden(args: &Value, orden: &[String]) -> String {
    if !orden.is_empty()
        && let Value::Object(map) = args
    {
        let mut vistos = std::collections::HashSet::with_capacity(map.len());
        let mut partes = Vec::with_capacity(map.len());
        for k in orden {
            if let Some(v) = map.get(k)
                && vistos.insert(k.as_str())
                && let (Ok(kj), Ok(vj)) = (serde_json::to_string(k), serde_json::to_string(v))
            {
                partes.push(format!("{kj}:{vj}"));
            }
        }
        for (k, v) in map {
            if vistos.insert(k.as_str())
                && let (Ok(kj), Ok(vj)) = (serde_json::to_string(k), serde_json::to_string(v))
            {
                partes.push(format!("{kj}:{vj}"));
            }
        }
        return format!("{{{}}}", partes.join(","));
    }
    serde_json::to_string(args).unwrap_or_else(|_| "{}".into())
}

fn mensajes_openai(prompt: &str, nativa: &ConversacionNativa) -> Vec<Value> {
    let mut msgs = Vec::new();
    if let Some(sistema) = &nativa.sistema {
        msgs.push(json!({"role": "system", "content": sistema}));
    }
    msgs.push(json!({"role": "user", "content": prompt}));
    let mut i = 0;
    while i < nativa.pasos.len() {
        let lid = nativa.pasos[i].lote_id;
        let mut fin = i + 1;
        if let Some(l) = lid {
            while fin < nativa.pasos.len() && nativa.pasos[fin].lote_id == Some(l) {
                fin += 1;
            }
        }
        let grupo = &nativa.pasos[i..fin];
        let mut calls = Vec::with_capacity(grupo.len());
        let mut resultados = Vec::with_capacity(grupo.len());
        let mut razon: Option<&str> = None;
        let mut texto_asist: Option<&str> = None;
        let mut aviso_prev: Option<&str> = None;
        for p in grupo {
            let id = format!("call_ev_{}", p.id);
            let nombre = nombre_herramienta_nativa(&p.nombre);
            let args = serializar_argumentos_con_orden(&p.argumentos, &p.orden_argumentos);
            calls.push(json!({
                "id": id,
                "type": "function",
                "function": {"name": nombre, "arguments": args}
            }));
            resultados.push((id, p.resultado.as_str()));
            if razon.is_none() {
                razon = p.razonamiento.as_deref().filter(|s| !s.is_empty());
            }
            if texto_asist.is_none() {
                texto_asist = p.texto_asistente.as_deref().filter(|s| !s.is_empty());
            }
            if aviso_prev.is_none() {
                aviso_prev = p.aviso_previo.as_deref().filter(|s| !s.trim().is_empty());
            }
        }
        let mut msg_asist = json!({
            "role": "assistant",
            "content": texto_asist.unwrap_or(""),
            "tool_calls": calls,
        });
        if let Some(r) = razon {
            msg_asist["reasoning_content"] = json!(r);
        }
        // El aviso del turno anterior va como mensaje `user` estable ANTES del `assistant` del
        // lote (una sola vez por grupo), para que no desaparezca entre turnos y rompa el caché KV.
        if let Some(av) = aviso_prev {
            msgs.push(json!({"role": "user", "content": av}));
        }
        msgs.push(msg_asist);
        for (id, res) in resultados {
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": res,
            }));
        }
        i = fin;
    }
    if let Some(aviso) = &nativa.aviso_final
        && !aviso.trim().is_empty()
    {
        msgs.push(json!({"role": "user", "content": aviso}));
    }
    msgs
}

/// Los mismos mensajes que [`mensajes_openai`] en el formato de `count_tokens`. Lo que falte aquí se cuenta de menos: sin
/// el razonamiento de los pasos anteriores faltaban hasta 2.309 tokens de 32K, el pedido no cabía y el motor lo rechazaba
/// (22-12: dos de dos corridas largas perdidas al releer varios archivos juntos).
fn mensajes_anthropic(prompt: &str, nativa: &ConversacionNativa) -> Vec<Value> {
    let mut msgs = vec![json!({"role": "user", "content": prompt})];
    let mut i = 0;
    while i < nativa.pasos.len() {
        let lid = nativa.pasos[i].lote_id;
        let mut fin = i + 1;
        if let Some(l) = lid {
            while fin < nativa.pasos.len() && nativa.pasos[fin].lote_id == Some(l) {
                fin += 1;
            }
        }
        let grupo = &nativa.pasos[i..fin];
        let mut uses = Vec::with_capacity(grupo.len() + 2);
        let mut results = Vec::with_capacity(grupo.len());
        let primero = |campo: fn(&PasoHerramienta) -> Option<&str>| {
            grupo
                .iter()
                .find_map(|p| campo(p).filter(|s| !s.is_empty()))
        };
        if let Some(r) = primero(|p| p.razonamiento.as_deref()) {
            uses.push(json!({"type": "thinking", "thinking": r}));
        }
        if let Some(t) = primero(|p| p.texto_asistente.as_deref()) {
            uses.push(json!({"type": "text", "text": t}));
        }
        // Mismo aviso previo que en `mensajes_openai`, para que el conteo de tokens lo incluya. Anthropic alterna
        // `user` y `assistant`: va como texto en el mensaje `user` anterior.
        if let Some(av) = grupo
            .iter()
            .find_map(|p| p.aviso_previo.as_deref().filter(|s| !s.trim().is_empty()))
            && let Some(ultimo) = msgs.last_mut()
        {
            if let Some(texto) = ultimo["content"].as_str().map(str::to_owned) {
                ultimo["content"] = json!([{"type": "text", "text": texto}]);
            }
            if let Some(bloques) = ultimo["content"].as_array_mut() {
                bloques.push(json!({"type": "text", "text": av}));
            }
        }
        for p in grupo {
            let id = format!("call_ev_{}", p.id);
            let nombre = nombre_herramienta_nativa(&p.nombre);
            let input = if p.argumentos.is_object() {
                p.argumentos.clone()
            } else {
                json!({})
            };
            uses.push(json!({"type": "tool_use", "id": id, "name": nombre, "input": input}));
            results.push(json!({"type": "tool_result", "tool_use_id": id, "content": p.resultado}));
        }
        msgs.push(json!({"role": "assistant", "content": uses}));
        msgs.push(json!({"role": "user", "content": results}));
        i = fin;
    }
    if let Some(aviso) = &nativa.aviso_final
        && !aviso.trim().is_empty()
    {
        msgs.push(json!({"role": "user", "content": aviso}));
    }
    msgs
}

pub(crate) fn herramientas_openai(lista: &[HerramientaNativa]) -> Vec<Value> {
    lista
        .iter()
        .map(|h| {
            json!({
                "type": "function",
                "function": {
                    "name": h.nombre,
                    "description": h.descripcion,
                    "parameters": h.parametros,
                }
            })
        })
        .collect()
}

fn herramientas_anthropic(lista: &[HerramientaNativa]) -> Vec<Value> {
    lista
        .iter()
        .map(|h| {
            json!({
                "name": h.nombre,
                "description": h.descripcion,
                "input_schema": h.parametros,
            })
        })
        .collect()
}

pub(crate) fn normalizar_nombre_nativo(nombre: &str) -> String {
    if let Some(alias) = nombre.strip_prefix("comando__") {
        format!("comando.{alias}")
    } else {
        nombre.to_owned()
    }
}

fn llamada_a_decision(nombre: &str, args: Value) -> Option<String> {
    let args = match args {
        Value::Object(m) => Value::Object(m),
        Value::Null => json!({}),
        Value::String(s) => serde_json::from_str::<Value>(&s)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({})),
        _ => json!({}),
    };
    let decision = match nombre {
        "continuar" => Decision::Continuar {
            hito: args["hito"].as_str().unwrap_or_default().to_owned(),
            // M7: saturar en `u32::MAX` en vez de truncar silenciosamente con `as u32`.
            esperar_segundos: args["esperar_segundos"]
                .as_u64()
                .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX)),
        },
        "esperar_hijo" => Decision::EsperarHijo {
            tarea: args["tarea"].as_str().unwrap_or_default().to_owned(),
            hito: args["hito"].as_str().unwrap_or_default().to_owned(),
            max_espera_segundos: args["max_espera_segundos"]
                .as_u64()
                .map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
        },
        "finalizar" => {
            // `answer`, `result`… en vez de `respuesta`: sin esto la tarea cerraba con la respuesta vacía.
            let args = crate::footguns::reparar_alias("finalizar", &args).map_or(args, |(v, _)| v);
            Decision::Finalizar {
                respuesta: args["respuesta"].as_str().unwrap_or_default().to_owned(),
            }
        }
        otro => Decision::Herramienta {
            nombre: normalizar_nombre_nativo(otro),
            argumentos: args,
        },
    };
    serde_json::to_string(&decision).ok()
}

/// Marca del aviso cuando el modelo pidió varias herramientas en un mismo turno.
pub(crate) const LLAMADAS_DESCARTADAS: &str = "llamadas adicionales descartadas";

/// Catálogo para `crate::reparar`: herramientas nativas más las acciones de control.
fn catalogo_reparacion(lista: &[HerramientaNativa]) -> Vec<crate::reparar::Herramienta> {
    let mut catalogo = lista
        .iter()
        .map(|h| crate::reparar::Herramienta {
            nombre: h.nombre.clone(),
            props: h.parametros["properties"]
                .as_object()
                .map(|m| {
                    m.iter()
                        .map(|(k, v)| (k.clone(), v["type"].clone()))
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect::<Vec<_>>();
    for (nombre, props) in [
        ("finalizar", vec![("respuesta", "string")]),
        (
            "continuar",
            vec![("hito", "string"), ("esperar_segundos", "integer")],
        ),
        (
            "esperar_hijo",
            vec![("tarea", "string"), ("hito", "string")],
        ),
    ] {
        if !catalogo.iter().any(|h| h.nombre == nombre) {
            catalogo.push(crate::reparar::Herramienta {
                nombre: nombre.into(),
                props: props
                    .into_iter()
                    .map(|(k, t)| (k.into(), json!(t)))
                    .collect(),
            });
        }
    }
    catalogo
}

/// Herramientas sin efectos: si el modelo pide varias en un turno, el harness las ejecuta
/// en orden en los pasos siguientes sin volver a llamar al modelo.
pub(crate) const SOLO_LECTURA: &[&str] = &[
    "leer_archivo",
    "listar",
    "buscar",
    "leer_evento",
    "leer_skill",
    "consultar_hecho",
    "cronologia_hecho",
    "buscar_memoria",
    "buscar_conocimiento",
];

/// Herramientas de escritura en disco que pueden ejecutarse en lote en un solo turno cuando
/// operan sobre archivos (`ruta`) distintos (cierra la brecha de rondas frente a Pi en proyectos
/// multiarchivo manteniendo checkpoints y sandbox por archivo).
pub(crate) const ESCRITURAS_LOTE: &[&str] = &["escribir_archivo", "editar_archivo"];

/// Máximo de llamadas adicionales encolables en un mismo turno.
const MAX_EN_COLA: usize = 16;

/// Marca del aviso cuando el harness puso lecturas adicionales en cola.
pub(crate) const LLAMADAS_EN_COLA: &str = "lecturas adicionales en cola";
/// Marca del aviso cuando el harness puso escrituras/ediciones en archivos distintos en cola.
pub(crate) const LLAMADAS_ESCRITURA_EN_COLA: &str = "escrituras adicionales en cola";

/// Lo que se extrajo de la respuesta: la decisión, un aviso para el modelo y las llamadas en cola.
pub(crate) struct Extraida {
    pub texto: String,
    pub aviso: Option<String>,
    pub en_cola: Vec<Decision>,
    pub texto_asistente: Option<String>,
    pub orden_argumentos: Vec<String>,
    pub orden_argumentos_cola: Vec<Vec<String>>,
}

/// Nombre, argumentos reparados, nota de reparación y orden original de claves de una llamada nativa.
fn interpretar_llamada(
    l: &Value,
    herramientas: &[HerramientaNativa],
) -> Option<(String, Value, String, Vec<String>)> {
    let func = l.get("function")?;
    let nombre = func.get("name").and_then(Value::as_str)?;
    let crudo = match func.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        None | Some(Value::Null) => "{}".into(),
        Some(otro) => otro.to_string(),
    };
    let orden = orden_claves_json(&crudo);
    if herramientas.is_empty() {
        let args = serde_json::from_str(&crudo).unwrap_or(Value::Null);
        return Some((nombre.to_owned(), args, String::new(), orden));
    }
    let r = crate::reparar::reparar(
        nombre,
        &crudo,
        false,
        true,
        &catalogo_reparacion(herramientas),
    );
    let mut nota = r.nota;
    if r.args.is_none() {
        if !nota.is_empty() {
            nota.push_str("; ");
        }
        nota.push_str("argumentos sin JSON válido; se enviaron vacíos");
    }
    Some((r.nombre, r.args.unwrap_or(Value::Null), nota, orden))
}

fn resumen_llamada(nombre: &str, args: &Value) -> String {
    let args = cortar(&args.to_string(), 200).replace(['\n', '\r'], " ");
    format!("{} {args}", normalizar_nombre_nativo(nombre))
}

/// Devuelve la decisión, un aviso cuando hubo que reparar o descartar llamadas, y las lecturas
/// adicionales que el harness ejecutará en orden.
/// Razonamiento del paso (`reasoning_content` o `reasoning`), recortado a `MAX_RAZONAMIENTO_GUARDADO` bytes en un
/// límite de carácter; `None` si está vacío.
/// 26 KB: el evento `decision` sin razonamiento pesa ≤ 4,9 KB (máx. medido en 1.553 eventos reales), así que el total
/// queda bajo los 32 KB de `acotar_evento` y el razonamiento no se recorta al guardarlo.
pub(crate) const MAX_RAZONAMIENTO_GUARDADO: usize = 26 * 1024;

pub(crate) fn texto_razonamiento(v: &Value) -> Option<String> {
    let m = v.pointer("/choices/0/message")?;
    let t = m["reasoning_content"]
        .as_str()
        .or(m["reasoning"].as_str())?
        .trim();
    if t.is_empty() {
        return None;
    }
    let mut fin = t.len().min(MAX_RAZONAMIENTO_GUARDADO);
    while !t.is_char_boundary(fin) {
        fin -= 1;
    }
    Some(t[..fin].to_owned())
}

/// Adapta la respuesta del modelo a la forma que espera el resto del harness, según el dialecto de su familia
/// (`oop::dialecto`).
pub(crate) fn normalizar_respuesta(
    v: &mut Value,
    modelo: &str,
    nativas_activas: bool,
    herramientas: &[HerramientaNativa],
) {
    crate::oop::dialecto::dialecto_para(modelo).normalizar(v, nativas_activas, herramientas);
}

fn extraer_respuesta_local(
    v: &Value,
    nativas_activas: bool,
    herramientas: &[HerramientaNativa],
) -> Option<Extraida> {
    // Una respuesta cortada por el tope de salida no es un cierre ni una llamada válida (reparar sus
    // argumentos escribiría medio archivo): vuelve al modelo como fallo con la guía para escribir por partes.
    if let Some(cortada) = respuesta_cortada(v, herramientas) {
        return Some(cortada);
    }
    let llamadas = v
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    if let Some((nombre, args, nota, orden_primera)) = llamadas
        .first()
        .and_then(|l| interpretar_llamada(l, herramientas))
        && let Some(texto) = llamada_a_decision(&nombre, args.clone())
    {
        let texto_asistente = v
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| cortar(s, 4096).to_owned());
        let mut avisos = Vec::new();
        if !nota.is_empty() {
            avisos.push(nota);
        }
        let primera = resumen_llamada(&nombre, &args);
        let primera_es_escritura = ESCRITURAS_LOTE.contains(&nombre.as_str()) && args.is_object();
        let mut rutas_escritas = std::collections::HashSet::<String>::new();
        // Rutas ya sobrescritas completamente (`escribir_archivo`) en este turno: una segunda
        // sobrescritura de la misma ruta se descarta para que no se pisen. Las `editar_archivo`
        // sobre la misma ruta SÍ se permiten (ediciones sucesivas son el caso normal).
        let mut rutas_sobrescritas = std::collections::HashSet::<String>::new();
        if primera_es_escritura && let Some(r) = ruta_de_escritura(&nombre, &args) {
            rutas_escritas.insert(r.to_owned());
            if nombre == "escribir_archivo" {
                rutas_sobrescritas.insert(r.to_owned());
            }
        }
        // Escrituras idénticas (misma herramienta y mismos argumentos) repetidas en el turno: aplicar dos veces una
        // edición cuyo texto nuevo contiene al viejo duplicaría el cambio.
        let mut escrituras_vistas: Vec<(String, Value)> = Vec::new();
        if primera_es_escritura {
            escrituras_vistas.push((
                nombre.clone(),
                crate::footguns::reparar_alias(&nombre, &args)
                    .map_or_else(|| args.clone(), |(v, _)| v),
            ));
        }
        let mut hay_bash_en_cola = false;
        let (mut en_cola, mut orden_cola, mut cola_lecturas, mut cola_escrituras, mut descartadas) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for l in llamadas.iter().skip(1) {
            let Some((n, a, _, orden_l)) = interpretar_llamada(l, herramientas) else {
                continue;
            };
            // Los alias en inglés (`path`, `file_path`, `content`…) se reparan aquí, como hará el trabajador al
            // ejecutarla: sin esto un lote de escrituras de un modelo que no usa `ruta` se descartaba entero.
            let a = crate::footguns::reparar_alias(&n, &a).map_or(a, |(v, _)| v);
            let resumen = resumen_llamada(&n, &a);
            let lectura = SOLO_LECTURA.contains(&n.as_str()) && a.is_object();
            let escritura =
                primera_es_escritura && ESCRITURAS_LOTE.contains(&n.as_str()) && a.is_object();
            if !primera_es_escritura
                && lectura
                && resumen != primera
                && !cola_lecturas.contains(&resumen)
                && en_cola.len() < MAX_EN_COLA
            {
                en_cola.push(Decision::Herramienta {
                    nombre: n,
                    argumentos: a,
                });
                orden_cola.push(orden_l);
                cola_lecturas.push(resumen);
            } else if escritura
                && !hay_bash_en_cola
                && !escrituras_vistas
                    .iter()
                    .any(|(vn, va)| *vn == n && *va == a)
                && en_cola.len() < MAX_EN_COLA
                && let Some(ruta_dst) = ruta_de_escritura(&n, &a)
                && !rutas_sobrescritas.contains(&ruta_dst)
                && !(n == "escribir_archivo" && rutas_escritas.contains(&ruta_dst))
            {
                rutas_escritas.insert(ruta_dst.clone());
                if n == "escribir_archivo" {
                    rutas_sobrescritas.insert(ruta_dst);
                }
                escrituras_vistas.push((n.clone(), a.clone()));
                en_cola.push(Decision::Herramienta {
                    nombre: n,
                    argumentos: a,
                });
                orden_cola.push(orden_l);
                cola_escrituras.push(resumen);
            } else if primera_es_escritura
                && n == "bash"
                && a.is_object()
                && !hay_bash_en_cola
                && en_cola.len() < MAX_EN_COLA
            {
                // Una comprobación `bash` al final del lote de escrituras/ediciones; una segunda
                // `bash` (o cualquier llamada posterior) se descarta.
                hay_bash_en_cola = true;
                en_cola.push(Decision::Herramienta {
                    nombre: n,
                    argumentos: a,
                });
                orden_cola.push(orden_l);
            } else if (!lectura && !escritura)
                || (resumen != primera
                    && !cola_lecturas.contains(&resumen)
                    && !cola_escrituras.contains(&resumen))
            {
                // K9: avisar también cuando se descartan llamadas por conflicto, efecto (`bash`) o tope.
                descartadas.push(resumen);
            }
        }
        if !cola_lecturas.is_empty() {
            avisos.push(format!(
                "{} {LLAMADAS_EN_COLA}: {}",
                cola_lecturas.len(),
                cola_lecturas.join(" | ")
            ));
        }
        if !cola_escrituras.is_empty() {
            avisos.push(format!(
                "{} {LLAMADAS_ESCRITURA_EN_COLA}: {}",
                cola_escrituras.len(),
                cola_escrituras.join(" | ")
            ));
        }
        if !descartadas.is_empty() {
            avisos.push(format!(
                "{} {LLAMADAS_DESCARTADAS}: {}",
                descartadas.len(),
                descartadas.join(" | ")
            ));
        }
        // Una parte por línea: los argumentos de bash pueden contener `;`.
        return Some(Extraida {
            texto,
            aviso: (!avisos.is_empty()).then(|| avisos.join("\n")),
            en_cola,
            texto_asistente,
            orden_argumentos: orden_primera,
            orden_argumentos_cola: orden_cola,
        });
    }
    extraer_contenido_local(v, nativas_activas, herramientas).map(|texto| Extraida {
        texto,
        aviso: None,
        en_cola: Vec::new(),
        texto_asistente: None,
        orden_argumentos: Vec::new(),
        orden_argumentos_cola: Vec::new(),
    })
}

/// La ruta de una escritura, también si el modelo la nombró `path`, `file_path`…
fn ruta_de_escritura(nombre: &str, args: &Value) -> Option<String> {
    let reparados = crate::footguns::reparar_alias(nombre, args);
    reparados.as_ref().map_or(args, |(v, _)| v)["ruta"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Nombre interno de la decisión que representa una respuesta cortada por `max_tokens`.
pub const RESPUESTA_CORTADA: &str = "__respuesta_cortada";

fn respuesta_cortada(v: &Value, herramientas: &[HerramientaNativa]) -> Option<Extraida> {
    if v.pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        != Some("length")
    {
        return None;
    }
    // PolyStrata adjunta la llamada que quedó a medias al cortarse (`strata_partial_call`, sin ejecutarla): es la
    // mejor fuente para saber qué archivo se estaba escribiendo y hasta qué línea.
    let parcial = v.get("strata_partial_call");
    let nombre_estructurado = parcial
        .and_then(|p| p["name"].as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            v.pointer("/choices/0/message/tool_calls/0/function/name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        });
    let contenido = v
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    // Solo buscar en `content` si hay sintaxis de llamada (`"name"` o `<function=` o `<tool_call>`),
    // nunca palabras españolas sueltas como "continuar" o "buscar" en prosa truncada.
    let herramienta = if let Some(n) = nombre_estructurado {
        herramientas
            .iter()
            .find(|h| h.nombre == n || nombre_herramienta_nativa(&h.nombre) == n)
            .map_or(n, |h| h.nombre.as_str())
    } else if contenido.contains("<tool_call>")
        || contenido.contains("<function=")
        || contenido.contains("\"name\"")
        || contenido.contains("\"accion\"")
    {
        herramientas
            .iter()
            .filter_map(|h| {
                let patrones = [
                    format!("\"{}\"", h.nombre),
                    format!("<function={}", h.nombre),
                ];
                patrones
                    .iter()
                    .filter_map(|pat| contenido.find(pat.as_str()))
                    .min()
                    .map(|i| (i, h.nombre.as_str()))
            })
            .min()
            .map_or("", |(_, n)| n)
    } else {
        ""
    };
    let crudo = format!(
        "{} {} {}",
        parcial.and_then(|p| p["name"].as_str()).unwrap_or_default(),
        v.pointer("/choices/0/message/tool_calls")
            .map(Value::to_string)
            .unwrap_or_default(),
        contenido
    );
    // Los argumentos crudos de la llamada cortada dicen qué archivo era y hasta dónde llegó,
    // para que la guía le dé al modelo un tamaño de parte concreto.
    let args = parcial
        .and_then(|p| p["text"].as_str())
        .or(v
            .pointer("/choices/0/message/tool_calls/0/function/arguments")
            .and_then(Value::as_str))
        .unwrap_or(&crudo);
    // Cuánto razonó antes del corte: si no alcanzó ni la ruta, suele ser lo que se comió el tope.
    let razonamiento = [
        "/choices/0/message/reasoning_content",
        "/choices/0/message/reasoning",
    ]
    .iter()
    .find_map(|p| v.pointer(p).and_then(Value::as_str))
    .map_or(0, |r| r.chars().count());
    let mut argumentos = json!({
        "herramienta": herramienta,
        "tokens": entero(v, "/usage/completion_tokens"),
        "ruta": ruta_cortada(args),
        "lineas": args.matches("\\n").count(),
        "razonamiento": razonamiento,
    });
    if let Some(b) = bucle_de(v) {
        argumentos["bucle"] = json!(b);
    } else if herramienta == "escribir_archivo"
        && crate::mejoras::activa("rescatar_corte")
        && let Some(contenido) = prefijo_de_cadena_json(args, "contenido")
    {
        // Lo escrito hasta el corte, para que el harness lo guarde en vez de pedirlo de nuevo (`rescatar_corte`).
        argumentos["contenido_parcial"] = json!(contenido);
        argumentos["anexar"] =
            json!(args.contains("\"anexar\":true") || args.contains("\"anexar\": true"));
    }
    let texto = serde_json::to_string(&Decision::Herramienta {
        nombre: RESPUESTA_CORTADA.into(),
        argumentos,
    })
    .ok()?;
    Some(Extraida {
        texto,
        aviso: None,
        en_cola: Vec::new(),
        texto_asistente: None,
        orden_argumentos: Vec::new(),
        orden_argumentos_cola: Vec::new(),
    })
}

/// El fragmento repetido si la respuesta cortada era un bucle: el que marcó el streaming o, sin
/// streaming, el que se ve al final del razonamiento o del texto.
fn bucle_de(v: &Value) -> Option<String> {
    if let Some(f) = v["harness_bucle"].as_str() {
        return Some(f.to_owned());
    }
    [
        "/choices/0/message/reasoning_content",
        "/choices/0/message/reasoning",
        "/choices/0/message/content",
        "/strata_partial_call/text",
    ]
    .iter()
    .filter_map(|p| v.pointer(p).and_then(Value::as_str))
    .find_map(crate::bucle::detectar)
}

/// El valor de `"ruta"` en unos argumentos JSON o XML (`<parameter=ruta>`) quizá incompletos.
/// El valor de la cadena `clave` en un JSON cortado: lo decodificado hasta el corte (o hasta la comilla que la cierra).
/// Un escape a medias al final se descarta.
pub(crate) fn prefijo_de_cadena_json(args: &str, clave: &str) -> Option<String> {
    let patron = format!("\"{clave}\"");
    let i = args.find(&patron)?;
    let resto = args[i + patron.len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start()
        .strip_prefix('"')?;
    let mut out = String::with_capacity(resto.len());
    let mut it = resto.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' => break,
            '\\' => {
                let Some(e) = it.next() else { break };
                match e {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'u' => {
                        let hex: String = it.by_ref().take(4).collect();
                        let Ok(alto) = u32::from_str_radix(&hex, 16) else {
                            break;
                        };
                        if hex.len() < 4 {
                            break;
                        }
                        let cp = if (0xD800..0xDC00).contains(&alto) {
                            // Par sustituto: `\uD83D\uDE00`.
                            let bajo: String = it.by_ref().skip(2).take(4).collect();
                            let Ok(bajo) = u32::from_str_radix(&bajo, 16) else {
                                break;
                            };
                            0x10000 + ((alto - 0xD800) << 10) + (bajo.wrapping_sub(0xDC00) & 0x3FF)
                        } else {
                            alto
                        };
                        match char::from_u32(cp) {
                            Some(ch) => out.push(ch),
                            None => break,
                        }
                    }
                    otro => out.push(otro),
                }
            }
            otro => out.push(otro),
        }
    }
    Some(out)
}

fn ruta_cortada(args: &str) -> Option<String> {
    // M7: no abortar con `?` si aparece `"ruta"` en prosa antes de `<parameter=ruta>`.
    for (i, _) in args.match_indices("\"ruta\"") {
        let resto = &args[i + 6..];
        let Some(resto) = resto
            .trim_start()
            .strip_prefix(':')
            .map(str::trim_start)
            .and_then(|s| s.strip_prefix('"'))
        else {
            continue;
        };
        if let Some(fin) = resto.find('"') {
            let ruta = &resto[..fin];
            if !ruta.is_empty() && ruta.len() <= 4096 {
                return Some(ruta.to_owned());
            }
        }
    }
    if let Some(i) = args.find("<parameter=ruta>") {
        let resto = &args[i + "<parameter=ruta>".len()..];
        let fin = resto.find("</parameter>").unwrap_or(resto.len());
        let ruta = resto[..fin].trim();
        if !ruta.is_empty() && ruta.len() <= 4096 {
            return Some(ruta.to_owned());
        }
    }
    None
}

/// Extrae una llamada a herramienta emitida por Qwen en `content` al final de la respuesta
/// (`<tool_call><function=NOMBRE><parameter=CLAVE>VALOR</parameter></function></tool_call>` o
/// `<tool_call>{"name":...}</tool_call>`), solo si la herramienta pertenece al catálogo activo.
fn extraer_tool_call_xml(contenido: &str, herramientas: &[HerramientaNativa]) -> Option<String> {
    // M7: exigir que el bloque cierre al final de `contenido` (`</tool_call>` al final) y aceptar
    // `<tool_call>` literal dentro de argumentos buscando la apertura más externa que contenga
    // una función o JSON válidos.
    let sin_cierre = contenido.trim_end().strip_suffix("</tool_call>")?;
    let mut aperturas: Vec<usize> = sin_cierre
        .match_indices("<tool_call>")
        .map(|(i, _)| i)
        .collect();
    if aperturas.is_empty() {
        return None;
    }
    // Probar desde la última apertura hacia atrás; si el contenido trae `<tool_call>` literal
    // dentro de un parámetro, la última apertura no empieza con `<function=` ni `{`, así que
    // retrocedemos hasta la apertura envolvente real.
    let cuerpo = aperturas
        .drain(..)
        .rev()
        .map(|ini| sin_cierre[ini + "<tool_call>".len()..].trim())
        .find(|c| c.starts_with("<function=") || (c.starts_with('{') && c.ends_with('}')))?;
    let (nombre, args) = llamada_de_bloque(cuerpo, herramientas)?;
    llamada_a_decision(&nombre, args)
}

/// Nombre (del catálogo) y argumentos del cuerpo de un bloque `<tool_call>…</tool_call>`, en XML de Qwen
/// (`<function=…><parameter=…>`) o en JSON (`{"name", "arguments"}`).
pub(crate) fn llamada_de_bloque(
    cuerpo: &str,
    herramientas: &[HerramientaNativa],
) -> Option<(String, Value)> {
    let resolver_nombre = |raw: &str| -> Option<String> {
        let limpio = raw.trim();
        if limpio.is_empty() {
            return None;
        }
        // M7: aceptar acciones de control (`finalizar`, `continuar`, `esperar_hijo`) emitidas en XML.
        if matches!(limpio, "finalizar" | "continuar" | "esperar_hijo") {
            return Some(limpio.to_owned());
        }
        let norm_limpio = normalizar_nombre_nativo(limpio);
        if herramientas.is_empty() {
            return Some(norm_limpio);
        }
        if let Some(h) = herramientas.iter().find(|h| {
            h.nombre == limpio
                || h.nombre == norm_limpio
                || nombre_herramienta_nativa(&h.nombre) == limpio
                || normalizar_nombre_nativo(&h.nombre) == norm_limpio
        }) {
            return Some(h.nombre.clone());
        }
        let cat = catalogo_reparacion(herramientas);
        let rep = crate::reparar::reparar(limpio, "{}", false, true, &cat);
        let norm_rep = normalizar_nombre_nativo(&rep.nombre);
        herramientas
            .iter()
            .find(|h| {
                h.nombre == rep.nombre
                    || h.nombre == norm_rep
                    || nombre_herramienta_nativa(&h.nombre) == rep.nombre
                    || normalizar_nombre_nativo(&h.nombre) == norm_rep
            })
            .map(|h| h.nombre.clone())
    };

    // Formato XML Qwen3/Qwen4: <function=NOMBRE><parameter=K>V</parameter>...</function>
    if let Some(fi) = cuerpo.find("<function=") {
        let f_resto = &cuerpo[fi + "<function=".len()..];
        let gt = f_resto.find('>')?;
        let nombre_raw = f_resto[..gt].trim();
        let nombre = resolver_nombre(nombre_raw)?;
        let f_cuerpo_total = &f_resto[gt + 1..];
        let f_fin = f_cuerpo_total
            .rfind("</function>")
            .unwrap_or(f_cuerpo_total.len());
        let mut cur = &f_cuerpo_total[..f_fin];
        let esquema_props = herramientas
            .iter()
            .find(|h| h.nombre == nombre)
            .and_then(|h| h.parametros.get("properties"))
            .and_then(Value::as_object);
        let mut mapa = serde_json::Map::new();
        while let Some(pi) = cur.find("<parameter=") {
            let p_resto = &cur[pi + "<parameter=".len()..];
            let Some(pgt) = p_resto.find('>') else { break };
            let clave = p_resto[..pgt].trim();
            let v_resto = &p_resto[pgt + 1..];
            // M7: buscar el `</parameter>` que realmente cierra el parámetro (seguido de `<parameter=` o fin),
            // para tolerar literales `</parameter>` dentro de código/texto del argumento.
            let mut pfin_elegido = None;
            let mut busqueda = 0usize;
            while let Some(rel) = v_resto[busqueda..].find("</parameter>") {
                let idx = busqueda + rel;
                let tras_cierre = v_resto[idx + "</parameter>".len()..].trim_start();
                if tras_cierre.is_empty() || tras_cierre.starts_with("<parameter=") {
                    pfin_elegido = Some(idx);
                    break;
                }
                busqueda = idx + "</parameter>".len();
            }
            let Some(pfin) = pfin_elegido.or_else(|| v_resto.find("</parameter>")) else {
                break;
            };
            let mut val_raw = &v_resto[..pfin];
            val_raw = val_raw
                .strip_prefix("\r\n")
                .or_else(|| val_raw.strip_prefix('\n'))
                .unwrap_or(val_raw);
            val_raw = val_raw
                .strip_suffix("\r\n")
                .or_else(|| val_raw.strip_suffix('\n'))
                .unwrap_or(val_raw);
            let tipo = esquema_props
                .and_then(|ps| ps.get(clave))
                .and_then(|p| p.get("type"))
                .and_then(Value::as_str);
            let valor = match tipo {
                Some("integer") => val_raw
                    .trim()
                    .parse::<i64>()
                    .map(Value::from)
                    .unwrap_or_else(|_| Value::String(val_raw.to_owned())),
                Some("number") => val_raw
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .map(Value::from)
                    .unwrap_or_else(|| Value::String(val_raw.to_owned())),
                Some("boolean") => match val_raw.trim() {
                    "true" => Value::Bool(true),
                    "false" => Value::Bool(false),
                    _ => Value::String(val_raw.to_owned()),
                },
                Some("object" | "array") => serde_json::from_str::<Value>(val_raw.trim())
                    .unwrap_or_else(|_| Value::String(val_raw.to_owned())),
                _ => Value::String(val_raw.to_owned()),
            };
            if !clave.is_empty() {
                mapa.insert(clave.to_owned(), valor);
            }
            cur = &v_resto[pfin + "</parameter>".len()..];
        }
        return Some((nombre, Value::Object(mapa)));
    }

    // Formato JSON dentro de <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    if cuerpo.starts_with('{')
        && cuerpo.ends_with('}')
        && let Ok(val) = serde_json::from_str::<Value>(cuerpo)
        && let Some(obj) = val.as_object()
        && let Some(nombre_raw) = obj.get("name").and_then(Value::as_str)
        && let Some(nombre) = resolver_nombre(nombre_raw)
    {
        let args = obj
            .get("arguments")
            .or_else(|| obj.get("args"))
            .or_else(|| obj.get("parameters"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let args = match args {
            Value::String(s) => {
                serde_json::from_str(&s).unwrap_or(Value::Object(Default::default()))
            }
            otro => otro,
        };
        return Some((nombre, args));
    }
    None
}

fn extraer_contenido_local(
    v: &Value,
    nativas_activas: bool,
    herramientas: &[HerramientaNativa],
) -> Option<String> {
    let contenido = v
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    if !nativas_activas {
        return Some(contenido.to_owned());
    }
    // Si PolyStrata dejó una llamada `<tool_call>` al final de `content` (p. ej. precedida de prosa),
    // rescatarla como llamada real en vez de cerrar la tarea prematuramente como `finalizar`.
    if let Some(xml_dec) = extraer_tool_call_xml(contenido, herramientas) {
        return Some(xml_dec);
    }
    // En modo nativo, solo aceptar una decisión textual si el mensaje entero es un JSON de decisión
    // explícito (`accion`) o una llamada a una herramienta REAL del catálogo (nunca secuestrar prosa
    // que cite un ejemplo JSON con `"name": "alice"`).
    let puro = contenido
        .strip_prefix("```json")
        .or_else(|| contenido.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(contenido);
    if puro.starts_with('{')
        && puro.ends_with('}')
        && let Ok(d) = parsear(puro)
    {
        let valida = match &d {
            Decision::Finalizar { .. }
            | Decision::Continuar { .. }
            | Decision::EsperarHijo { .. } => true,
            Decision::Herramienta { nombre, .. } => {
                herramientas.is_empty()
                    || herramientas.iter().any(|h| {
                        h.nombre == *nombre || nombre_herramienta_nativa(&h.nombre) == *nombre
                    })
            }
        };
        if valida {
            return Some(puro.to_owned());
        }
    }
    // Con herramientas nativas activas, una respuesta textual sin `tool_calls` es el cierre final.
    serde_json::to_string(&Decision::Finalizar {
        respuesta: contenido.to_owned(),
    })
    .ok()
}

fn valor_a_decision(v: Value) -> Option<Decision> {
    if let Ok(d) = serde_json::from_value::<Decision>(v.clone()) {
        return Some(d);
    }
    let obj = v.as_object()?;
    let nombre = obj.get("name").and_then(Value::as_str)?;
    let args = obj
        .get("arguments")
        .or_else(|| obj.get("args"))
        .or_else(|| obj.get("parameters"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let json = llamada_a_decision(nombre, args)?;
    serde_json::from_str(&json).ok()
}

pub fn parsear(texto: &str) -> Result<Decision> {
    let t = texto.trim();
    ensure!(t.len() <= 64 * 1024, "decisión demasiado grande");
    let json = t
        .strip_prefix("```json")
        .or_else(|| t.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(t);
    if let Ok(d) = serde_json::from_str::<Decision>(json) {
        return Ok(d);
    }
    if let Ok(v) = serde_json::from_str::<Value>(json)
        && let Some(d) = valor_a_decision(v)
    {
        return Ok(d);
    }
    // Buscar un único objeto JSON válido embebido en bloques o texto breve.
    let mut encontradas = Vec::new();
    let bytes = t.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let mut stream = serde_json::Deserializer::from_str(&t[i..]).into_iter::<Value>();
            if let Some(Ok(v)) = stream.next() {
                let avance = stream.byte_offset().max(1);
                if let Some(d) = valor_a_decision(v) {
                    encontradas.push(d);
                    if encontradas.len() > 1 {
                        bail!("el motor debe devolver un único objeto con el contrato de acciones");
                    }
                }
                i += avance;
                continue;
            }
        }
        i += 1;
    }
    if encontradas.len() == 1 {
        return Ok(encontradas.remove(0));
    }
    bail!("el motor debe devolver un único objeto con el contrato de acciones")
}

/// Qué hacer cuando el motor no atendió, según el error. `None` = es un fallo del paso (gasta reintento).
pub trait PoliticaEsperaMotor: Send + Sync {
    /// Segundos hasta volver a intentar y tope de espera seguida.
    fn esperar(&self, error: &anyhow::Error) -> Option<(i64, i64)>;
}

/// Espera mientras el motor carga o se reinicia: nadie escucha en el puerto, o contesta 503. Antes se reintentaba
/// una vez a los 2 s y la tarea moría, aunque cargar el modelo toma alrededor de un minuto.
pub struct EsperaCarga {
    pub cada_s: i64,
    pub tope_s: i64,
}

impl Default for EsperaCarga {
    fn default() -> Self {
        Self {
            cada_s: 3,
            tope_s: 180,
        }
    }
}

impl PoliticaEsperaMotor for EsperaCarga {
    fn esperar(&self, error: &anyhow::Error) -> Option<(i64, i64)> {
        error
            .chain()
            .filter_map(|e| e.downcast_ref::<reqwest::Error>())
            .any(|e| e.is_connect() || e.status() == Some(reqwest::StatusCode::SERVICE_UNAVAILABLE))
            .then_some((self.cada_s, self.tope_s))
    }
}

pub fn leer_motor(datos: &str) -> Result<MotorConfig> {
    match datos {
        "demo" => Ok(MotorConfig::Demo),
        "codex" => Ok(MotorConfig::Codex { modelo: None }),
        "claude" => Ok(MotorConfig::Claude { modelo: None }),
        otro => serde_json::from_str(otro)
            .map_err(|e| anyhow!("motor debe ser demo, codex, claude o un JSON: {e}")),
    }
}

/// Cuánto se le pide razonar al modelo y con qué tope. Vale para el pedido y para contar sus tokens: la plantilla del
/// chat escribe el nivel dentro del prompt.
fn razonamiento_del_pedido(
    nativa: &ConversacionNativa,
    razonamiento: u8,
    tope: u32,
) -> (Razonar, Option<u32>) {
    let limpio = |v: &str| Some(v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty());
    let esfuerzo = nativa.esfuerzo_usuario.as_deref().and_then(limpio);
    let esfuerzo = esfuerzo.or_else(|| limpio(&std::env::var("HARNESS_VIVO_ESFUERZO").ok()?));
    let nivel = |n: &str| Razonar::Nivel(n.into());
    match esfuerzo.as_deref() {
        Some("none" | "off" | "minimal") => (Razonar::Apagado, None),
        Some("low") => (nivel("low"), Some(1024)),
        Some("medium") => (nivel("medium"), Some(2560)),
        Some("high" | "max" | "maximo" | "máximo" | "xhigh") => (nivel("high"), Some(4096)),
        Some(_) if razonamiento == 0 && tope == 0 => (Razonar::Apagado, None),
        Some(_) => (
            Razonar::PorDefecto,
            tope_razonamiento_nativo(true, razonamiento, tope),
        ),
        // Esfuerzo "low" constante durante toda la tarea (0 % invalidación KV en Qwen4);
        // cinturón 1024/2560/3072 para evitar runaways sin guillotinar depuración.
        None => (
            nivel("low"),
            tope_razonamiento_nativo(false, razonamiento, tope)
                .map(|t| nativa.tope_adaptativo.map_or(t, |a| t.min(a))),
        ),
    }
}

/// Tope de `reasoning_budget_tokens` para el modo nativo. Sin esfuerzo explícito
/// (`reasoning_effort = "low"`, igual que Pi) NO se manda tope alguno: mandar
/// `reasoning_budget_tokens` guillotina turnos legítimos de depuración (11 guillotinas en
/// `autograd_mini`/`romanos` en la fase 5). Con esfuerzo explícito: R0 -> 64; R1..R3 con
/// `tope > 0` -> `tope`; `tope == 0` -> None.
pub(crate) fn tope_razonamiento_nativo(
    esfuerzo_explicito: bool,
    razonamiento: u8,
    tope: u32,
) -> Option<u32> {
    if !esfuerzo_explicito {
        // Tope suave: no guillotina depuración normal (<=1000 tok) ni R0, pero corta
        // runaways de 6600 tok (v47: acortador 42 902 tok en 3 turnos).
        return Some(match razonamiento {
            0 | 1 => tope.max(1024),
            2 => tope.max(2560),
            _ => tope.max(3072),
        });
    }
    if razonamiento == 0 {
        Some(64)
    } else if tope > 0 {
        Some(tope)
    } else {
        None
    }
}

#[cfg(test)]
mod pruebas_corte {
    use super::prefijo_de_cadena_json;

    #[test]
    fn el_prefijo_de_una_cadena_json_cortada_se_decodifica_hasta_el_corte() {
        let args = r#"{"ruta":"a.py","contenido":"def f():\n    return \"ñ\" \u00e9 \ud83d\ude00\n    x = 1\"#;
        assert_eq!(
            prefijo_de_cadena_json(args, "contenido").as_deref(),
            Some("def f():\n    return \"ñ\" é 😀\n    x = 1"),
            "el escape a medias del final se descarta"
        );
        let cerrado = r#"{"contenido": "uno\ndos", "anexar": true}"#;
        assert_eq!(
            prefijo_de_cadena_json(cerrado, "contenido").as_deref(),
            Some("uno\ndos")
        );
        assert_eq!(prefijo_de_cadena_json(cerrado, "ruta"), None);
    }
}

#[cfg(test)]
mod pruebas_temperatura {
    use super::temperatura_recoleccion as t;

    #[test]
    fn temperatura_por_defecto_cero_y_determinista_manda() {
        assert_eq!(t(false, None), 0.0);
        assert_eq!(t(false, Some("0.35")), 0.35);
        assert_eq!(t(false, Some(" 0.2 ")), 0.2);
        assert_eq!(t(true, Some("0.35")), 0.0);
        for malo in ["", "abc", "-0.1", "NaN", "inf", "3"] {
            assert_eq!(t(false, Some(malo)), 0.0, "{malo}");
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn extrae_tool_call_nativo_y_alias_comando() {
        let v = json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "comando__verificar", "arguments": "{}"}
                    }]
                }
            }]
        });
        let raw = extraer_respuesta_local(&v, true, &[]).unwrap().texto;
        let d = parsear(&raw).unwrap();
        match d {
            Decision::Herramienta { nombre, argumentos } => {
                assert_eq!(nombre, "comando.verificar");
                assert_eq!(argumentos, json!({}));
            }
            otro => panic!("esperado Herramienta, recibido {otro:?}"),
        }
    }

    #[test]
    fn una_respuesta_cortada_por_largo_no_escribe_medio_archivo() {
        let lista = vec![HerramientaNativa {
            nombre: "escribir_archivo".into(),
            descripcion: String::new(),
            parametros: json!({"type":"object","properties":{"ruta":{"type":"string"},"contenido":{"type":"string"}}}),
        }];
        let v = json!({"choices": [{"finish_reason": "length", "message": {"tool_calls": [
            {"function": {"name": "escribir_archivo", "arguments": "{\"ruta\": \"src/lib.rs\", \"contenido\": \"pub fn a() {\\n"}}
        ]}}], "usage": {"completion_tokens": 8192}});
        match parsear(&extraer_respuesta_local(&v, true, &lista).unwrap().texto).unwrap() {
            Decision::Herramienta { nombre, argumentos } => {
                assert_eq!(nombre, RESPUESTA_CORTADA);
                let mut esperado = json!({"herramienta": "escribir_archivo", "tokens": 8192, "ruta": "src/lib.rs", "lineas": 1, "razonamiento": 0});
                // Con `rescatar_corte` (en `cargo test` van todas las mejoras) también viaja lo ya escrito.
                if crate::mejoras::activa("rescatar_corte") {
                    esperado["contenido_parcial"] = json!("pub fn a() {\n");
                    esperado["anexar"] = json!(false);
                }
                assert_eq!(argumentos, esperado);
            }
            otro => panic!("esperado respuesta cortada, recibido {otro:?}"),
        }
        // Un texto final cortado tampoco se toma como cierre.
        let v = json!({"choices": [{"finish_reason": "length", "message": {"content": "La respuesta es"}}]});
        assert!(
            extraer_respuesta_local(&v, true, &lista)
                .unwrap()
                .texto
                .contains(RESPUESTA_CORTADA)
        );
    }

    #[test]
    fn una_respuesta_cortada_por_repetirse_dice_que_repitio() {
        // Caso real (2026-12-13): el motor cortó tres resúmenes finales que repetían una palabra 256 veces, y al modelo se
        // le decía que escribiera «el archivo» por partes.
        let texto = format!("KvLite completo. Verificado {}", "端到".repeat(256));
        let v = json!({"choices": [{"finish_reason": "length", "message": {"content": texto}}], "usage": {"completion_tokens": 770}});
        match parsear(&extraer_respuesta_local(&v, true, &[]).unwrap().texto).unwrap() {
            Decision::Herramienta { argumentos, .. } => {
                assert!(
                    argumentos["bucle"]
                        .as_str()
                        .is_some_and(|b| b.contains("端到")),
                    "{argumentos}"
                );
            }
            otro => panic!("esperado respuesta cortada, recibido {otro:?}"),
        }
    }

    #[test]
    fn la_llamada_parcial_de_polystrata_dice_que_archivo_y_hasta_que_linea() {
        let lista = vec![HerramientaNativa {
            nombre: "escribir_archivo".into(),
            descripcion: String::new(),
            parametros: json!({"type":"object","properties":{"ruta":{"type":"string"},"contenido":{"type":"string"}}}),
        }];
        // Sin tool_calls (la invariante #211 no deja ejecutar una llamada a medias), pero con la parcial adjunta.
        let v = json!({"choices": [{"finish_reason": "length", "message": {"content": null}}],
            "usage": {"completion_tokens": 8704},
            "strata_partial_call": {"name": "escribir_archivo",
                "text": "{\"ruta\": \"src/http.rs\", \"contenido\": \"uno\\ndos\\ntres\\n"}});
        match parsear(&extraer_respuesta_local(&v, true, &lista).unwrap().texto).unwrap() {
            Decision::Herramienta { nombre, argumentos } => {
                assert_eq!(nombre, RESPUESTA_CORTADA);
                assert_eq!(argumentos["herramienta"], "escribir_archivo");
                assert_eq!(argumentos["ruta"], "src/http.rs");
                assert_eq!(argumentos["lineas"], 3);
            }
            otro => panic!("esperado respuesta cortada, recibido {otro:?}"),
        }
    }

    #[test]
    fn repara_argumentos_rotos_encola_lecturas_y_descarta_efectos() {
        let lista = vec![
            HerramientaNativa {
                nombre: "leer_archivo".into(),
                descripcion: String::new(),
                parametros: json!({"type":"object","properties":{"ruta":{"type":"string"}}}),
            },
            HerramientaNativa {
                nombre: "bash".into(),
                descripcion: String::new(),
                parametros: json!({"type":"object","properties":{"comando":{"type":"string"}}}),
            },
        ];
        let v = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "read_file", "arguments": "{\"ruta\": \"config.toml\"}<|call|>"}},
            {"function": {"name": "leer_archivo", "arguments": "{\"ruta\": \"b.txt\"}"}},
            {"function": {"name": "leer_archivo", "arguments": "{\"ruta\": \"b.txt\"}"}},
            {"function": {"name": "bash", "arguments": "{\"comando\": \"ls; wc -l b.txt\"}"}}
        ]}}]});
        let Extraida {
            texto: raw,
            aviso,
            en_cola,
            ..
        } = extraer_respuesta_local(&v, true, &lista).unwrap();
        // La lectura repetida se ejecuta una sola vez; bash espera a que el modelo vea los resultados.
        assert!(
            matches!(&en_cola[..], [Decision::Herramienta { nombre, argumentos }]
            if nombre == "leer_archivo" && argumentos["ruta"] == "b.txt")
        );
        match parsear(&raw).unwrap() {
            Decision::Herramienta { nombre, argumentos } => {
                assert_eq!(nombre, "leer_archivo");
                assert_eq!(argumentos, json!({"ruta": "config.toml"}));
            }
            otro => panic!("esperado Herramienta, recibido {otro:?}"),
        }
        let aviso = aviso.unwrap();
        assert!(aviso.contains("se usó leer_archivo"), "{aviso}");
        assert!(
            aviso.contains(r#"1 lecturas adicionales en cola: leer_archivo {"ruta":"b.txt"}"#),
            "{aviso}"
        );
        assert!(
            aviso.contains(
                r#"1 llamadas adicionales descartadas: bash {"comando":"ls; wc -l b.txt"}"#
            ),
            "{aviso}"
        );

        let limpio = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "finalizar", "arguments": "{\"respuesta\": \"9412\"}"}}
        ]}}]});
        let e = extraer_respuesta_local(&limpio, true, &lista).unwrap();
        let (raw, aviso) = (e.texto, e.aviso);
        assert!(aviso.is_none() && e.en_cola.is_empty());
        assert!(
            matches!(parsear(&raw).unwrap(), Decision::Finalizar { respuesta } if respuesta == "9412")
        );
    }

    #[test]
    fn encola_multiples_ediciones_mismo_archivo_y_un_bash_final() {
        let lista = vec![
            HerramientaNativa {
                nombre: "editar_archivo".into(),
                descripcion: String::new(),
                parametros: json!({"type":"object","properties":{"ruta":{"type":"string"},"texto_viejo":{"type":"string"},"texto_nuevo":{"type":"string"}}}),
            },
            HerramientaNativa {
                nombre: "bash".into(),
                descripcion: String::new(),
                parametros: json!({"type":"object","properties":{"comando":{"type":"string"}}}),
            },
        ];
        // (a) 3 editar_archivo sobre el mismo src/main.rs: las 2 adicionales entran a en_cola.
        let v = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "editar_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"texto_viejo\":\"a\",\"texto_nuevo\":\"b\"}"}},
            {"function": {"name": "editar_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"texto_viejo\":\"b\",\"texto_nuevo\":\"c\"}"}},
            {"function": {"name": "editar_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"texto_viejo\":\"c\",\"texto_nuevo\":\"d\"}"}},
            {"function": {"name": "editar_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"texto_viejo\":\"d\",\"texto_nuevo\":\"e\"}"}}
        ]}}]});
        let e = extraer_respuesta_local(&v, true, &lista).unwrap();
        assert_eq!(
            e.en_cola.len(),
            3,
            "las 3 ediciones adicionales al mismo archivo deben encolarse"
        );
        assert!(
            e.aviso.is_none() || !e.aviso.as_deref().unwrap().contains(LLAMADAS_DESCARTADAS),
            "{:?}",
            e.aviso
        );

        // (b) 2 escribir_archivo sobre el mismo src/main.rs: la 2.ª se descarta.
        let lista_esc = vec![HerramientaNativa {
            nombre: "escribir_archivo".into(),
            descripcion: String::new(),
            parametros: json!({"type":"object","properties":{"ruta":{"type":"string"},"contenido":{"type":"string"}}}),
        }];
        let v = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "escribir_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"contenido\":\"uno\"}"}},
            {"function": {"name": "escribir_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"contenido\":\"dos\"}"}}
        ]}}]});
        let e = extraer_respuesta_local(&v, true, &lista_esc).unwrap();
        assert!(
            e.en_cola.is_empty(),
            "la segunda sobrescritura completa del mismo archivo se descarta"
        );
        let aviso = e.aviso.unwrap();
        assert!(
            aviso.contains(LLAMADAS_DESCARTADAS) && aviso.contains("src/main.rs"),
            "{aviso}"
        );

        // (c) editar_archivo + bash: el bash entra a en_cola; un 2.º bash se descarta.
        let v = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "editar_archivo", "arguments": "{\"ruta\":\"a.rs\",\"texto_viejo\":\"a\",\"texto_nuevo\":\"b\"}"}},
            {"function": {"name": "bash", "arguments": "{\"comando\":\"cargo test\"}"}},
            {"function": {"name": "bash", "arguments": "{\"comando\":\"cargo check\"}"}}
        ]}}]});
        let e = extraer_respuesta_local(&v, true, &lista).unwrap();
        // La primera llamada (`editar_archivo`) es la cabeza; en_cola lleva solo el bash final.
        assert_eq!(e.en_cola.len(), 1, "un bash final en cola tras la edición");
        assert!(matches!(&e.en_cola[0], Decision::Herramienta { nombre, .. } if nombre == "bash"));
        let aviso = e.aviso.unwrap();
        assert!(
            aviso.contains(LLAMADAS_DESCARTADAS) && aviso.contains("cargo check"),
            "{aviso}"
        );
    }

    #[test]
    fn encola_escrituras_en_archivos_distintos_y_descarta_conflictos_o_bash() {
        let lista = vec![
            HerramientaNativa {
                nombre: "escribir_archivo".into(),
                descripcion: String::new(),
                parametros: json!({"type":"object","properties":{"ruta":{"type":"string"},"contenido":{"type":"string"}}}),
            },
            HerramientaNativa {
                nombre: "editar_archivo".into(),
                descripcion: String::new(),
                parametros: json!({"type":"object","properties":{"ruta":{"type":"string"},"texto_viejo":{"type":"string"},"texto_nuevo":{"type":"string"}}}),
            },
            HerramientaNativa {
                nombre: "bash".into(),
                descripcion: String::new(),
                parametros: json!({"type":"object","properties":{"comando":{"type":"string"}}}),
            },
        ];
        let v = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "escribir_archivo", "arguments": "{\"ruta\":\"Cargo.toml\",\"contenido\":\"[package]\"}"}},
            {"function": {"name": "escribir_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"contenido\":\"fn main(){}\"}"}},
            {"function": {"name": "editar_archivo", "arguments": "{\"ruta\":\"src/lib.rs\",\"texto_viejo\":\"a\",\"texto_nuevo\":\"b\"}"}},
            {"function": {"name": "escribir_archivo", "arguments": "{\"ruta\":\"src/main.rs\",\"contenido\":\"duplicado\"}"}},
            {"function": {"name": "bash", "arguments": "{\"comando\":\"cargo test\"}"}}
        ]}}]});
        let e = extraer_respuesta_local(&v, true, &lista).unwrap();
        // Con el lote de escrituras, el `bash` final también se encola (cambio 2026-12-09):
        // en_cola = src/main.rs, src/lib.rs y `cargo test`.
        assert_eq!(
            e.en_cola.len(),
            3,
            "debe encolar src/main.rs, src/lib.rs y el bash final"
        );
        assert_eq!(e.orden_argumentos, vec!["ruta", "contenido"]);
        assert_eq!(e.orden_argumentos_cola[0], vec!["ruta", "contenido"]);
        assert_eq!(
            e.orden_argumentos_cola[1],
            vec!["ruta", "texto_viejo", "texto_nuevo"]
        );
        assert_eq!(e.orden_argumentos_cola[2], vec!["comando"]);
        let aviso = e.aviso.unwrap();
        assert!(aviso.contains(LLAMADAS_ESCRITURA_EN_COLA), "{aviso}");
        assert!(
            aviso.contains("src/main.rs") && aviso.contains("src/lib.rs"),
            "{aviso}"
        );
        // Lo descartado es la segunda sobrescritura de src/main.rs, no el bash.
        assert!(aviso.contains(LLAMADAS_DESCARTADAS), "{aviso}");
        assert!(aviso.contains("duplicado"), "{aviso}");
    }

    #[test]
    fn mensajes_openai_agrupa_lotes_preserva_razonamiento_y_orden_de_argumentos() {
        assert_eq!(
            orden_claves_json(
                r#"{"ruta": "a.py", "nested": {"z": 1, "a": 2}, "contenido": "x\"y"}"#
            ),
            vec!["ruta", "nested", "contenido"]
        );
        let conv = ConversacionNativa {
            sistema: Some("sys".into()),
            herramientas: Vec::new(),
            pasos: vec![
                PasoHerramienta {
                    id: 10,
                    nombre: "escribir_archivo".into(),
                    argumentos: json!({"contenido": "def a(): pass", "ruta": "a.py"}),
                    resultado: "creado: a.py".into(),
                    lote_id: Some(9),
                    razonamiento: Some("Voy a escribir a.py y b.py en un lote.".into()),
                    texto_asistente: None,
                    aviso_previo: None,
                    orden_argumentos: vec!["ruta".into(), "contenido".into()],
                },
                PasoHerramienta {
                    id: 11,
                    nombre: "escribir_archivo".into(),
                    argumentos: json!({"contenido": "def b(): pass", "ruta": "b.py"}),
                    resultado: "creado: b.py".into(),
                    lote_id: Some(9),
                    razonamiento: Some("Voy a escribir a.py y b.py en un lote.".into()),
                    texto_asistente: None,
                    aviso_previo: None,
                    orden_argumentos: vec!["ruta".into(), "contenido".into()],
                },
                PasoHerramienta {
                    id: 13,
                    nombre: "bash".into(),
                    argumentos: json!({"comando": "python3 -m unittest"}),
                    resultado: "OK".into(),
                    lote_id: Some(12),
                    razonamiento: None,
                    texto_asistente: None,
                    aviso_previo: None,
                    orden_argumentos: vec!["comando".into()],
                },
            ],
            aviso_final: None,
            latente: PerfilLatente::default(),
            escape_bucle: None,
            esfuerzo_usuario: None,
            tope_adaptativo: None,
            cerrar: false,
        };
        let msgs = mensajes_openai("objetivo", &conv);
        // system + user + assistant(lote 9: 2 tool_calls) + tool(10) + tool(11) + assistant(lote 12: 1 tool_call) + tool(13)
        assert_eq!(msgs.len(), 7, "{msgs:?}");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(
            msgs[2]["reasoning_content"],
            "Voy a escribir a.py y b.py en un lote."
        );
        let calls = msgs[2]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2, "ambos archivos van en un solo assistant");
        assert_eq!(
            calls[0]["function"]["arguments"].as_str(),
            Some(r#"{"ruta":"a.py","contenido":"def a(): pass"}"#),
            "debe respetar orden ruta -> contenido"
        );
        assert_eq!(
            calls[1]["function"]["arguments"].as_str(),
            Some(r#"{"ruta":"b.py","contenido":"def b(): pass"}"#)
        );
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_ev_10");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["tool_call_id"], "call_ev_11");
        assert_eq!(msgs[5]["role"], "assistant");
        assert!(msgs[5].get("reasoning_content").is_none());
        assert_eq!(msgs[6]["role"], "tool");
        assert_eq!(msgs[6]["tool_call_id"], "call_ev_13");
    }

    #[test]
    fn mensajes_openai_inserta_aviso_previo_una_sola_vez_antes_del_assistant() {
        let conv = ConversacionNativa {
            sistema: None,
            herramientas: Vec::new(),
            pasos: vec![
                PasoHerramienta {
                    id: 20,
                    nombre: "bash".into(),
                    argumentos: json!({"comando": "cargo test"}),
                    resultado: "ok".into(),
                    lote_id: Some(9),
                    razonamiento: None,
                    texto_asistente: None,
                    aviso_previo: Some("Aviso X".into()),
                    orden_argumentos: vec!["comando".into()],
                },
                PasoHerramienta {
                    id: 21,
                    nombre: "bash".into(),
                    argumentos: json!({"comando": "cargo check"}),
                    resultado: "ok".into(),
                    lote_id: Some(9),
                    razonamiento: None,
                    texto_asistente: None,
                    aviso_previo: Some("Aviso X".into()),
                    orden_argumentos: vec!["comando".into()],
                },
            ],
            aviso_final: None,
            latente: PerfilLatente::default(),
            escape_bucle: None,
            esfuerzo_usuario: None,
            tope_adaptativo: None,
            cerrar: false,
        };
        let msgs = mensajes_openai("objetivo", &conv);
        // user(prompt) + user(aviso) + assistant(lote 9) + tool(20) + tool(21)
        assert_eq!(msgs.len(), 5, "{msgs:?}");
        assert_eq!(msgs[1], json!({"role": "user", "content": "Aviso X"}));
        assert_eq!(msgs[2]["role"], "assistant");
        let avisos = msgs
            .iter()
            .filter(|m| m["role"] == "user" && m["content"] == "Aviso X")
            .count();
        assert_eq!(avisos, 1, "el aviso se inserta una sola vez por lote");
        // El conteo con /v1/messages/count_tokens también lo lleva, en el `user` anterior y una vez.
        let a = mensajes_anthropic("objetivo", &conv);
        assert_eq!(a.len(), 3, "{a:?}");
        assert_eq!(
            a[0]["content"],
            json!([{"type": "text", "text": "objetivo"}, {"type": "text", "text": "Aviso X"}])
        );
        assert_eq!(a[1]["role"], "assistant");
    }

    #[test]
    fn texto_final_con_nativas_se_convierte_en_finalizar() {
        let v = json!({
            "choices": [{"message": {"content": "CEDRO-509"}}]
        });
        let raw = extraer_respuesta_local(&v, true, &[]).unwrap().texto;
        match parsear(&raw).unwrap() {
            Decision::Finalizar { respuesta } => assert_eq!(respuesta, "CEDRO-509"),
            otro => panic!("esperado Finalizar, recibido {otro:?}"),
        }
    }

    #[test]
    fn parsear_soporta_objeto_en_prosa_y_rechaza_ambiguos() {
        let d = parsear(r#"Voy a leer el archivo: {"name":"leer_archivo","args":{"ruta":"a.py"}}"#)
            .unwrap();
        match d {
            Decision::Herramienta { nombre, argumentos } => {
                assert_eq!(nombre, "leer_archivo");
                assert_eq!(argumentos["ruta"], "a.py");
            }
            otro => panic!("esperado Herramienta, recibido {otro:?}"),
        }
        assert!(
            parsear(
                r#"{"accion":"finalizar","respuesta":"a"} {"accion":"finalizar","respuesta":"b"}"#
            )
            .is_err()
        );
    }

    #[test]
    fn texto_razonamiento_recorta_y_descarta_vacio() {
        let v = |r: &str| json!({"choices":[{"message":{"reasoning_content": r}}]});
        assert_eq!(
            texto_razonamiento(&v("  pienso  ")).as_deref(),
            Some("pienso")
        );
        assert_eq!(texto_razonamiento(&v("   ")), None);
        assert_eq!(
            texto_razonamiento(&json!({"choices":[{"message":{"content":"x"}}]})),
            None
        );
        assert_eq!(
            texto_razonamiento(&json!({"choices":[{"message":{"reasoning":"vía reasoning"}}]}))
                .as_deref(),
            Some("vía reasoning")
        );
        // Recorte en límite de carácter (ñ = 2 bytes) sin pasar del tope.
        let largo = "ñ".repeat(MAX_RAZONAMIENTO_GUARDADO);
        let r = texto_razonamiento(&v(&largo)).unwrap();
        assert!(r.len() <= MAX_RAZONAMIENTO_GUARDADO && r.chars().all(|c| c == 'ñ'));
    }

    #[tokio::test]
    async fn sse_conserva_tokens_de_razonamiento_del_uso() -> Result<()> {
        // F2: PolyStrata manda `usage.completion_tokens_details.reasoning_tokens` en el último trozo SSE.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let t1 = json!({"choices":[{"index":0,"delta":{"reasoning_content":"pienso"}}]});
            let t2 = json!({"choices":[{"index":0,"delta":{"content":"hola"}}]});
            let t3 = json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":10,"completion_tokens":320,
                         "completion_tokens_details":{"reasoning_tokens":300}}});
            let body = format!("data: {t1}\n\ndata: {t2}\n\ndata: {t3}\n\ndata: [DONE]\n\n");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });
        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/"))
            .send()
            .await?;
        let v = leer_sse(resp, 1 << 20).await?;
        srv.await?;
        assert_eq!(entero(&v, "/usage/completion_tokens"), Some(320));
        assert_eq!(
            entero(&v, "/usage/completion_tokens_details/reasoning_tokens"),
            Some(300)
        );
        // El texto del razonamiento del streaming también llega (se guarda en la trayectoria).
        assert_eq!(texto_razonamiento(&v).as_deref(), Some("pienso"));
        Ok(())
    }

    /// En el turno de cierre el pedido nombra la herramienta, y lo que el modelo escribe en ella es su respuesta final.
    #[tokio::test]
    async fn en_el_turno_de_cierre_lo_que_llega_es_la_respuesta_final() -> Result<()> {
        let pedir = |cerrar: bool| async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let srv = tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let (mut recibido, mut buf) = (Vec::new(), vec![0u8; 65536]);
                let cuerpo = loop {
                    let n = sock.read(&mut buf).await.unwrap();
                    recibido.extend_from_slice(&buf[..n]);
                    let texto = String::from_utf8_lossy(&recibido).into_owned();
                    if let Some((_, c)) = texto.split_once("\r\n\r\n")
                        && let Ok(v) = serde_json::from_str::<Value>(c)
                    {
                        break v;
                    }
                };
                let t1 = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","type":"function",
                    "function":{"name":"continuar","arguments":"{\"hito\": \"Quedó listo: 3 pruebas pasan.\"}"}}]}}]});
                let t2 = json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
                let body = format!("data: {t1}\n\ndata: {t2}\n\ndata: [DONE]\n\n");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
                cuerpo
            });
            let motor = Motores.crear(&MotorConfig::Polystrata {
                url: format!("http://{addr}/v1"),
                modelo: "cierre".into(),
            })?;
            let continuar = HerramientaNativa {
                nombre: "continuar".into(),
                descripcion: String::new(),
                parametros: json!({"type": "object"}),
            };
            let nativa = ConversacionNativa {
                herramientas: vec![continuar],
                cerrar,
                ..Default::default()
            };
            let proyecto = PathBuf::from("/");
            let plazo = Duration::from_secs(5);
            let solicitud = Solicitud {
                prompt: "p",
                proyecto: &proyecto,
                razonamiento: 1,
                presupuesto: 64,
                plazo,
            };
            let r = motor
                .responder_con_herramientas(solicitud, Some(256), &nativa)
                .await?;
            Ok::<_, anyhow::Error>((srv.await?, serde_json::from_str::<Decision>(&r.texto)?))
        };
        let (pedido, decision) = pedir(true).await?;
        assert_eq!(pedido["tool_choice"]["function"]["name"], "continuar");
        assert!(
            matches!(decision, Decision::Finalizar { respuesta } if respuesta == "Quedó listo: 3 pruebas pasan.")
        );
        // En los demás turnos `continuar` sigue siendo lo que era: pausar.
        let (pedido, decision) = pedir(false).await?;
        assert!(
            pedido.get("tool_choice").is_none(),
            "{}",
            pedido["tool_choice"]
        );
        assert!(matches!(decision, Decision::Continuar { .. }));
        Ok(())
    }

    fn conversacion_con_razonamiento() -> ConversacionNativa {
        let paso = |id: i64, lote: i64, nombre: &str, argumentos: Value, resultado: &str| {
            PasoHerramienta {
                id,
                nombre: nombre.into(),
                argumentos,
                resultado: resultado.into(),
                lote_id: Some(lote),
                razonamiento: Some(
                    "Primero miro el archivo y después corrijo el préstamo de `self`.".into(),
                ),
                texto_asistente: (lote == 1).then(|| "Reviso los dos archivos.".into()),
                aviso_previo: (lote == 2).then(|| "Quedan 40 pasos.".into()),
                orden_argumentos: Vec::new(),
            }
        };
        let texto = "fn paso(&mut self) {\n    self.n += 1;\n}\n".repeat(40);
        ConversacionNativa {
            sistema: Some("Eres un agente que programa en Rust.".into()),
            herramientas: vec![HerramientaNativa {
                nombre: "leer_archivo".into(),
                descripcion: "Lee un archivo del proyecto.".into(),
                parametros: json!({"type": "object", "properties": {"ruta": {"type": "string"}}, "required": ["ruta"]}),
            }],
            pasos: vec![
                paso(1, 1, "leer_archivo", json!({"ruta": "src/a.rs"}), &texto),
                paso(2, 1, "leer_archivo", json!({"ruta": "src/b.rs"}), &texto),
                paso(
                    3,
                    2,
                    "bash",
                    json!({"comando": "cargo test"}),
                    "test result: ok. 3 passed",
                ),
            ],
            aviso_final: Some("Sigue con el próximo requisito.".into()),
            ..Default::default()
        }
    }

    #[test]
    fn la_cuenta_de_tokens_lleva_lo_mismo_que_el_pedido() {
        let nativa = conversacion_con_razonamiento();
        let pedido = json!(mensajes_openai("objetivo", &nativa)).to_string();
        let cuenta = json!(mensajes_anthropic("objetivo", &nativa)).to_string();
        for texto in [
            "Primero miro el archivo",
            "Reviso los dos archivos",
            "Quedan 40 pasos",
            "Sigue con el próximo requisito",
            "src/b.rs",
        ] {
            assert_eq!(
                pedido.matches(texto).count(),
                cuenta.matches(texto).count(),
                "{texto}"
            );
        }
        // Un lote es un solo mensaje, con su razonamiento una sola vez.
        assert_eq!(cuenta.matches("Primero miro el archivo").count(), 2);
    }

    /// Contrato con PolyStrata: `count_tokens` da lo mismo que el motor informa al responder. No necesita GPU:
    /// `python -m serve.server --engine mock --tokenizer <tokenizador del modelo> --port 8095` y
    /// `MOTOR_DE_PRUEBA=http://127.0.0.1:8095/v1 cargo test -- --ignored contrato_de_cuenta`.
    #[tokio::test]
    #[ignore = "necesita el motor de prueba de PolyStrata"]
    async fn contrato_de_cuenta_con_polystrata() -> Result<()> {
        let motor = Motores.crear(&MotorConfig::Polystrata {
            url: std::env::var("MOTOR_DE_PRUEBA")?,
            modelo: std::env::var("MODELO_DE_PRUEBA").unwrap_or_else(|_| "prueba".into()),
        })?;
        let plazo = Duration::from_secs(20);
        for esfuerzo in [None, Some("none"), Some("medium"), Some("high")] {
            for con_pasos in [false, true] {
                let mut nativa = conversacion_con_razonamiento();
                nativa.esfuerzo_usuario = esfuerzo.map(str::to_owned);
                if !con_pasos {
                    nativa.pasos.clear();
                }
                let entrada = Entrada {
                    prompt: "Corrige el proyecto.",
                    razonamiento: 2,
                    presupuesto: 1024,
                };
                let cuenta = motor.contar_herramientas(entrada, &nativa, plazo).await?;
                let solicitud = Solicitud {
                    prompt: "Corrige el proyecto.",
                    proyecto: Path::new("/"),
                    razonamiento: 2,
                    presupuesto: 1024,
                    plazo,
                };
                let r = motor
                    .responder_con_herramientas(solicitud, Some(512), &nativa)
                    .await?;
                assert_eq!(
                    cuenta, r.entrada,
                    "esfuerzo {esfuerzo:?}, con pasos: {con_pasos}"
                );
            }
        }
        Ok(())
    }

    /// Un motor de mentira que da estas respuestas, una por pedido, y devuelve los cuerpos que recibió.
    async fn motor_de_mentira(
        respuestas: Vec<(&'static str, Value)>,
    ) -> Result<(Box<dyn Motor>, tokio::task::JoinHandle<Vec<Value>>)> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let servidor = tokio::spawn(async move {
            let mut pedidos = Vec::new();
            for (estado, cuerpo) in respuestas {
                let (mut sock, _) = listener.accept().await.unwrap();
                let (mut recibido, mut buf) = (Vec::new(), vec![0u8; 65536]);
                pedidos.push(loop {
                    let n = sock.read(&mut buf).await.unwrap();
                    recibido.extend_from_slice(&buf[..n]);
                    let texto = String::from_utf8_lossy(&recibido).into_owned();
                    if let Some((_, c)) = texto.split_once("\r\n\r\n")
                        && let Ok(v) = serde_json::from_str::<Value>(c)
                    {
                        break v;
                    }
                });
                let cuerpo = cuerpo.to_string();
                let resp = format!(
                    "HTTP/1.1 {estado}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cuerpo}",
                    cuerpo.len()
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
            pedidos
        });
        let motor = Motores.crear(&MotorConfig::Polystrata {
            url: format!("http://{addr}/v1"),
            modelo: format!("mentira-{}", addr.port()),
        })?;
        Ok((motor, servidor))
    }

    fn solicitud_corta(proyecto: &Path) -> Solicitud<'_> {
        Solicitud {
            prompt: "p",
            proyecto,
            razonamiento: 1,
            presupuesto: 64,
            plazo: Duration::from_secs(5),
        }
    }

    #[tokio::test]
    async fn si_la_salida_no_cabe_repite_con_la_que_cabe() -> Result<()> {
        // Texto real de PolyStrata (server.py, `prepare`).
        let rechazo = json!({"error": {"message": "request exceeds the context window: prompt (21000 tokens) + max tokens \
            (12000) exceeds the context (32768); requests are never truncated. Send a smaller max_tokens (at most 11760 here), \
            or add \"fit_max_tokens\": true to the model's strata-<model>.json to shorten it to the room left (#545)"}});
        let bien = json!({"choices": [{"message": {"role": "assistant", "content": "listo"}, "finish_reason": "stop"}]});
        let (motor, servidor) =
            motor_de_mentira(vec![("400 Bad Request", rechazo.clone()), ("200 OK", bien)]).await?;
        let nativa = ConversacionNativa::default();
        motor
            .responder_con_herramientas(solicitud_corta(Path::new("/")), Some(12_000), &nativa)
            .await?;
        let pedidos = servidor.await?;
        assert_eq!(pedidos[0]["max_tokens"], 12_000);
        assert_eq!(pedidos[1]["max_tokens"], 11_760);

        // Se ajusta una sola vez, y si igual no pasa, el error dice por qué.
        let (motor, servidor) = motor_de_mentira(vec![
            ("400 Bad Request", rechazo.clone()),
            ("400 Bad Request", rechazo),
        ])
        .await?;
        let error = motor
            .responder_con_herramientas(solicitud_corta(Path::new("/")), Some(12_000), &nativa)
            .await
            .unwrap_err();
        assert_eq!(servidor.await?.len(), 2);
        assert!(
            error.to_string().contains("prompt (21000 tokens)"),
            "{error:#}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn otro_rechazo_no_se_repite_y_dice_el_motivo() -> Result<()> {
        let rechazo = json!({"error": {"message": "tools must be a list of tool objects"}});
        let (motor, servidor) = motor_de_mentira(vec![("400 Bad Request", rechazo)]).await?;
        let nativa = ConversacionNativa::default();
        let error = motor
            .responder_con_herramientas(solicitud_corta(Path::new("/")), Some(500), &nativa)
            .await
            .unwrap_err();
        assert_eq!(servidor.await?.len(), 1);
        assert_eq!(
            error.to_string(),
            "el motor rechazó el pedido: tools must be a list of tool objects"
        );
        // La causa HTTP sigue en la cadena: con ella se clasifican los errores del motor.
        assert!(error.chain().any(|e| e.is::<reqwest::Error>()));
        // Menos de 256 tokens no alcanzan para una respuesta: eso no se reintenta.
        assert_eq!(salida_que_cabe("max_tokens (at most 90 here)"), None);
        assert_eq!(salida_que_cabe("max_tokens (at most 900 here)"), Some(900));
        Ok(())
    }

    #[tokio::test]
    async fn sondeo_capacidades_detecta_latente_y_cachea_por_sesion() -> Result<()> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("GET /v1/models"), "{req}");
            let body = json!({
                "data": [{
                    "id": "caveling-2-mini",
                    "meta": {"n_ctx": 65536, "latent_harness": true}
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });
        let cfg = MotorConfig::Polystrata {
            url: format!("http://{addr}/v1"),
            modelo: "caveling-2-mini".into(),
        };
        let motor = Motores.crear(&cfg)?;
        let c1 = motor.sondear_capacidades(Duration::from_secs(2)).await?;
        assert!(c1.herramientas_nativas);
        assert!(c1.tope_razonamiento_por_paso);
        assert!(c1.soporta_latente);
        assert_eq!(c1.ventana_tokens, Some(65536));
        srv.await?;

        // Segunda llamada lee de caché sin abrir nueva conexión.
        let c2 = capacidades_de_config(&cfg);
        assert_eq!(c1, c2);

        // Un motor llama.cpp degrada tope por paso y control latente.
        let llama = capacidades_de_config(&MotorConfig::Local {
            url: format!("http://{addr}/v1"),
            modelo: "otro".into(),
        });
        assert!(!llama.herramientas_nativas);
        assert!(!llama.tope_razonamiento_por_paso);
        assert!(!llama.soporta_latente);
        assert!(llama.degradaciones().contains(&"sin_control_latente"));
        Ok(())
    }
}

#[cfg(test)]
mod pruebas_semilla {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn la_semilla_solo_va_en_modo_determinista() {
        assert_eq!(super::semilla_determinista(true), Some(1));
        assert_eq!(super::semilla_determinista(false), None);
    }

    #[tokio::test]
    async fn leer_sse_soporta_crlf_conserva_finish_reason_y_tool_calls_parciales()
    -> anyhow::Result<()> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let t1 = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"escribir_archivo","arguments":"{\"ruta\":\"src/a.rs\",\"contenido\":\"abc"}}]}}],"finish_reason":null});
            let t2 = json!({"choices":[{"index":0,"delta":{},"finish_reason":"length"}]});
            // Chunk final de usage con finish_reason=null (patrón llama.cpp/OpenAI): no debe pisar "length".
            let t3 = json!({"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":512}});
            let body = format!(
                "data: {t1}\r\n\r\ndata: {t2}\r\n\r\ndata: {t3}\r\n\r\ndata: [DONE]\r\n\r\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });
        let resp = reqwest::Client::new()
            .get(format!("http://{addr}/"))
            .send()
            .await?;
        let v = leer_sse(resp, 1 << 20).await?;
        srv.await?;
        assert_eq!(v["choices"][0]["finish_reason"].as_str(), Some("length"));
        assert!(v["choices"][0]["message"]["tool_calls"].is_array());
        assert_eq!(v["usage"]["completion_tokens"].as_u64(), Some(512));
        // `respuesta_cortada` reconoce el corte real en `tool_calls`.
        let detalle =
            respuesta_cortada(&v, &[]).expect("debe detectar tool_call parcial en length");
        assert!(
            detalle.texto.contains("escribir_archivo") && detalle.texto.contains("src/a.rs"),
            "{}",
            detalle.texto
        );
        Ok(())
    }

    #[test]
    fn respuesta_cortada_y_extraer_contenido_no_secuestran_prosa() -> anyhow::Result<()> {
        let catalogo = vec![
            HerramientaNativa {
                nombre: "leer_archivo".into(),
                descripcion: "lee".into(),
                parametros: json!({}),
            },
            HerramientaNativa {
                nombre: "buscar".into(),
                descripcion: "busca".into(),
                parametros: json!({}),
            },
            HerramientaNativa {
                nombre: "continuar".into(),
                descripcion: "continua".into(),
                parametros: json!({}),
            },
        ];
        // Prosa en español con palabras "continuar" o "buscar" sin sintaxis de llamada NO debe
        // atribuirse a la herramienta "buscar" ni "continuar" (debe quedar herramienta == "").
        let v_prosa = json!({
            "choices": [{
                "finish_reason": "length",
                "message": {"content": "Podemos continuar luego de buscar la explicación teórica en el texto."}
            }]
        });
        let cortada = respuesta_cortada(&v_prosa, &catalogo).expect("finish_reason=length");
        let dec_corte: serde_json::Value = serde_json::from_str(&cortada.texto)?;
        assert_eq!(dec_corte["argumentos"]["herramienta"].as_str(), Some(""));

        // En modo nativo, una respuesta de texto que cita un JSON con "name" que NO está en el catálogo
        // se devuelve como respuesta final, no como llamada de herramienta.
        let v_nativo = json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "Ejemplo de salida esperada:\n{\"name\": \"alice\", \"score\": 10}"}
            }]
        });
        let ext = extraer_respuesta_local(&v_nativo, true, &catalogo)
            .ok_or_else(|| anyhow::anyhow!("se esperaba respuesta extraída"))?;
        let dec: serde_json::Value = serde_json::from_str(&ext.texto)?;
        assert_eq!(dec["accion"].as_str(), Some("finalizar"));
        Ok(())
    }

    #[test]
    fn rescata_tool_call_xml_al_final_de_prosa_sin_secuestrar_citas_en_medio() -> anyhow::Result<()>
    {
        let catalogo = vec![
            HerramientaNativa {
                nombre: "bash".into(),
                descripcion: "shell".into(),
                parametros: json!({"type":"object","properties":{"comando":{"type":"string"}}}),
            },
            HerramientaNativa {
                nombre: "leer_archivo".into(),
                descripcion: "lee".into(),
                parametros: json!({"type":"object","properties":{"ruta":{"type":"string"},"desde":{"type":"integer"}}}),
            },
        ];
        // Reproducción exacta del evento 209 de mdlite_qwen4_35b-aa6-2.
        let v_xml = json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "Lo repito sin backticks:<tool_call>\n<function=bash>\n<parameter=comando>\ngrep -n 'pre\\|code\\|lenguaje' src/bloques.rs | head -30\n</parameter>\n</function>\n</tool_call>"
                }
            }]
        });
        let ext = extraer_respuesta_local(&v_xml, true, &catalogo)
            .ok_or_else(|| anyhow::anyhow!("debe rescatar XML tool_call"))?;
        let dec: serde_json::Value = serde_json::from_str(&ext.texto)?;
        assert_eq!(dec["accion"].as_str(), Some("herramienta"));
        assert_eq!(dec["nombre"].as_str(), Some("bash"));
        assert_eq!(
            dec["argumentos"]["comando"].as_str(),
            Some("grep -n 'pre\\|code\\|lenguaje' src/bloques.rs | head -30")
        );

        // Parámetro entero según esquema (`desde: 42`).
        let v_int = json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "<tool_call>\n<function=leer_archivo>\n<parameter=ruta>\nsrc/main.rs\n</parameter>\n<parameter=desde>\n42\n</parameter>\n</function>\n</tool_call>"
                }
            }]
        });
        let dec_int: serde_json::Value = serde_json::from_str(
            &extraer_respuesta_local(&v_int, true, &catalogo)
                .unwrap()
                .texto,
        )?;
        assert_eq!(dec_int["argumentos"]["ruta"].as_str(), Some("src/main.rs"));
        assert_eq!(dec_int["argumentos"]["desde"].as_i64(), Some(42));

        // Cita de `<tool_call>` en medio de una explicación final (con texto posterior) o herramienta inexistente -> finalizar.
        let v_medio = json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "El formato <tool_call><function=bash><parameter=comando>ls</parameter></function></tool_call> se documentó en README."
                }
            }]
        });
        let dec_m: serde_json::Value = serde_json::from_str(
            &extraer_respuesta_local(&v_medio, true, &catalogo)
                .unwrap()
                .texto,
        )?;
        assert_eq!(dec_m["accion"].as_str(), Some("finalizar"));

        let v_ajena = json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "<tool_call><function=herramienta_falsa><parameter=x>1</parameter></function></tool_call>"
                }
            }]
        });
        let dec_a: serde_json::Value = serde_json::from_str(
            &extraer_respuesta_local(&v_ajena, true, &catalogo)
                .unwrap()
                .texto,
        )?;
        assert_eq!(dec_a["accion"].as_str(), Some("finalizar"));
        Ok(())
    }

    #[test]
    fn tope_razonamiento_nativo_sin_guillotina_en_esfuerzo_bajo() {
        // Sin esfuerzo explícito (reasoning_effort = "low", como Pi): tope suave que no
        // guillotina depuración normal (<=1000 tok) ni R0, pero corta runaways de 6600 tok.
        assert_eq!(tope_razonamiento_nativo(false, 0, 64), Some(1024));
        assert_eq!(tope_razonamiento_nativo(false, 1, 512), Some(1024));
        assert_eq!(tope_razonamiento_nativo(false, 2, 512), Some(2560));
        assert_eq!(tope_razonamiento_nativo(false, 3, 1024), Some(3072));
        assert_eq!(tope_razonamiento_nativo(false, 3, 4096), Some(4096));
        // Con esfuerzo explícito: R0 -> 64; R1..R3 con tope > 0 -> tope; tope == 0 -> None.
        assert_eq!(tope_razonamiento_nativo(true, 0, 4096), Some(64));
        assert_eq!(tope_razonamiento_nativo(true, 1, 1024), Some(1024));
        assert_eq!(tope_razonamiento_nativo(true, 2, 1792), Some(1792));
        assert_eq!(tope_razonamiento_nativo(true, 3, 4096), Some(4096));
        assert_eq!(tope_razonamiento_nativo(true, 1, 0), None);
        assert_eq!(tope_razonamiento_nativo(true, 3, 0), None);
    }
}

#[cfg(test)]
mod pruebas_escape_bucle {
    #[test]
    fn temperatura_escape_bucle_sin_bloqueos_es_none() {
        assert_eq!(super::temperatura_escape_bucle(0), None);
    }

    #[test]
    fn temperatura_escape_bucle_escala_con_presence_penalty() {
        assert_eq!(super::temperatura_escape_bucle(1), Some((0.60, 138, 0.4)));
        assert_eq!(super::temperatura_escape_bucle(2), Some((0.80, 175, 0.8)));
        assert_eq!(super::temperatura_escape_bucle(3), Some((1.00, 212, 1.2)));
        assert_eq!(super::temperatura_escape_bucle(5), Some((1.00, 286, 1.2)));
    }
}

#[cfg(test)]
mod pruebas_ergonomia_modelos {
    use super::*;

    #[test]
    fn un_llama_cpp_con_plantilla_de_herramientas_usa_herramientas_nativas() {
        assert!(llama_cpp_con_herramientas(
            &json!({"capabilities": {"strata_native_tools": true}})
        ));
        assert!(llama_cpp_con_herramientas(
            &json!({"chat_template_caps": {"supports_tools": true, "supports_tool_calls": true}})
        ));
        // Sin `--jinja` o con una plantilla que no sabe llamar herramientas, sigue el contrato JSON en texto.
        assert!(!llama_cpp_con_herramientas(
            &json!({"chat_template_caps": {"supports_tool_calls": false}})
        ));
        assert!(!llama_cpp_con_herramientas(
            &json!({"default_generation_settings": {"n_ctx": 8192}})
        ));
    }

    fn catalogo_ergonomia() -> Vec<HerramientaNativa> {
        ["leer_archivo", "editar_archivo", "bash", "finalizar"]
            .iter()
            .map(|n| HerramientaNativa {
                nombre: (*n).into(),
                descripcion: String::new(),
                parametros: json!({"type": "object"}),
            })
            .collect()
    }

    fn respuesta_con(contenido: &str, fin: &str) -> Value {
        json!({"choices": [{"finish_reason": fin, "message": {"content": contenido}}]})
    }

    #[test]
    fn el_razonamiento_en_content_pasa_a_reasoning_y_no_termina_como_respuesta() {
        let cat = catalogo_ergonomia();
        // DeepSeek-R1 y QwQ: `<think>…</think>` completo al principio.
        let mut v = respuesta_con("<think>\nreviso el archivo\n</think>\n\nListo: 42.", "stop");
        normalizar_respuesta(&mut v, "", true, &cat);
        assert_eq!(texto_razonamiento(&v).as_deref(), Some("reviso el archivo"));
        match parsear(&extraer_respuesta_local(&v, true, &cat).unwrap().texto).unwrap() {
            Decision::Finalizar { respuesta } => assert_eq!(respuesta, "Listo: 42."),
            otro => panic!("{otro:?}"),
        }
        // Qwen3 con la plantilla que abre `<think>` en el prompt: solo llega el cierre.
        let mut v = respuesta_con("pienso un poco</think>Hecho.", "stop");
        crate::oop::dialecto::normalizar_pensamiento(&mut v);
        assert_eq!(
            v["choices"][0]["message"]["reasoning_content"],
            "pienso un poco"
        );
        assert_eq!(v["choices"][0]["message"]["content"], "Hecho.");
        // Si el servidor ya separó el razonamiento, se conserva y solo se limpia `content`.
        let mut v = respuesta_con("<think>copia</think>Hecho.", "stop");
        v["choices"][0]["message"]["reasoning_content"] = json!("original");
        crate::oop::dialecto::normalizar_pensamiento(&mut v);
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "original");
        assert_eq!(v["choices"][0]["message"]["content"], "Hecho.");
        // Sin cierre: cortado por el tope, todo era razonamiento; terminado normal, se deja como vino.
        let mut v = respuesta_con("<think>todavía pensando", "length");
        crate::oop::dialecto::normalizar_pensamiento(&mut v);
        assert_eq!(v["choices"][0]["message"]["content"], "");
        assert_eq!(
            v["choices"][0]["message"]["reasoning_content"],
            "todavía pensando"
        );
        let mut v = respuesta_con("<think>raro", "stop");
        crate::oop::dialecto::normalizar_pensamiento(&mut v);
        assert_eq!(v["choices"][0]["message"]["content"], "<think>raro");
        // Prosa normal, sin marcas: intacta.
        let mut v = respuesta_con("La etiqueta <think> abre el razonamiento.", "stop");
        let antes = v.clone();
        crate::oop::dialecto::normalizar_pensamiento(&mut v);
        assert_eq!(v, antes);
    }

    #[test]
    fn entiende_las_llamadas_en_texto_de_mistral_llama_y_granite() {
        let cat = catalogo_ergonomia();
        let casos = [
            // Mistral clásico y reciente.
            r#"[TOOL_CALLS][{"name": "leer_archivo", "arguments": {"ruta": "a.rs"}}]"#,
            r#"[TOOL_CALLS]leer_archivo[ARGS]{"ruta": "a.rs"}"#,
            // Llama 3.x: `parameters` en vez de `arguments`, con el fin de turno pegado.
            r#"<|python_tag|>{"name": "leer_archivo", "parameters": {"ruta": "a.rs"}}<|eom_id|>"#,
            r#"<function=leer_archivo>{"ruta": "a.rs"}</function>"#,
            // Granite.
            r#"<|tool_call|>[{"name": "leer_archivo", "arguments": {"ruta": "a.rs"}}]"#,
        ];
        for c in casos {
            let mut v = respuesta_con(c, "stop");
            normalizar_respuesta(&mut v, "", true, &cat);
            match parsear(&extraer_respuesta_local(&v, true, &cat).unwrap().texto).unwrap() {
                Decision::Herramienta { nombre, argumentos } => {
                    assert_eq!(nombre, "leer_archivo", "{c}");
                    assert_eq!(argumentos["ruta"], "a.rs", "{c}");
                }
                otro => panic!("{c}: {otro:?}"),
            }
        }
        // Varias llamadas: la primera se ejecuta y las lecturas siguientes quedan en cola, como con tool_calls nativas.
        let mut v = respuesta_con(
            r#"Primero miro los dos. [TOOL_CALLS][{"name":"leer_archivo","arguments":{"ruta":"a.rs"}},{"name":"leer_archivo","arguments":{"ruta":"b.rs"}}]"#,
            "stop",
        );
        normalizar_respuesta(&mut v, "", true, &cat);
        let e = extraer_respuesta_local(&v, true, &cat).unwrap();
        assert_eq!(e.en_cola.len(), 1);
        assert_eq!(e.texto_asistente.as_deref(), Some("Primero miro los dos."));
    }

    #[test]
    fn la_prosa_que_cita_un_formato_de_llamada_no_se_secuestra() {
        let cat = catalogo_ergonomia();
        for c in [
            // La marca no llega hasta el final del mensaje.
            r#"Llama usa <function=leer_archivo>{"ruta": "a.rs"}</function> para llamar herramientas."#,
            // Herramienta que no está en el catálogo.
            r#"[TOOL_CALLS][{"name": "borrar_todo", "arguments": {}}]"#,
            // Una de dos llamadas no es válida: no se ejecuta ninguna.
            r#"[TOOL_CALLS][{"name": "leer_archivo", "arguments": {"ruta": "a"}}, {"name": "x", "arguments": {}}]"#,
            // Código Python, no una llamada.
            "<|python_tag|>print('hola')",
        ] {
            let mut v = respuesta_con(c, "stop");
            normalizar_respuesta(&mut v, "", true, &cat);
            assert!(v["choices"][0]["message"]["tool_calls"].is_null(), "{c}");
            assert!(
                matches!(
                    parsear(&extraer_respuesta_local(&v, true, &cat).unwrap().texto).unwrap(),
                    Decision::Finalizar { .. }
                ),
                "{c}"
            );
        }
        // Sin herramientas nativas el texto sigue al contrato JSON de siempre, y `parameters` también vale ahí.
        assert!(matches!(
            parsear(r#"{"name": "leer_archivo", "parameters": {"ruta": "a.rs"}}"#).unwrap(),
            Decision::Herramienta { ref nombre, .. } if nombre == "leer_archivo"
        ));
    }

    #[test]
    fn un_lote_de_escrituras_con_path_en_ingles_no_se_descarta() {
        let cat = catalogo_ergonomia();
        let v = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "editar_archivo", "arguments": r#"{"file_path":"a.rs","old_string":"x","new_string":"y"}"#}},
            {"function": {"name": "editar_archivo", "arguments": r#"{"file_path":"b.rs","old_string":"x","new_string":"y"}"#}}
        ]}}]});
        let e = extraer_respuesta_local(&v, true, &cat).unwrap();
        assert_eq!(e.en_cola.len(), 1, "{:?}", e.aviso);
        assert!(
            matches!(&e.en_cola[0], Decision::Herramienta { argumentos, .. } if argumentos["ruta"] == "b.rs")
        );
    }

    #[test]
    fn una_edicion_repetida_identica_en_el_turno_se_aplica_una_vez() {
        let cat = catalogo_ergonomia();
        let edicion = r#"{"ruta":"a.rs","texto_viejo":"fn a()","texto_nuevo":"fn a() {}\nfn a()"}"#;
        let v = json!({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "editar_archivo", "arguments": edicion}},
            {"function": {"name": "editar_archivo", "arguments": edicion}},
            {"function": {"name": "editar_archivo", "arguments": r#"{"ruta":"a.rs","texto_viejo":"x","texto_nuevo":"y"}"#}},
            {"function": {"name": "editar_archivo", "arguments": r#"{"ruta":"a.rs","texto_viejo":"x","texto_nuevo":"y"}"#}}
        ]}}]});
        let e = extraer_respuesta_local(&v, true, &cat).unwrap();
        assert_eq!(e.en_cola.len(), 1, "{:?}", e.en_cola);
        assert!(
            matches!(&e.en_cola[0], Decision::Herramienta { argumentos, .. } if argumentos["texto_viejo"] == "x")
        );
    }
}

#[cfg(test)]
mod pruebas_otros_agentes {
    use super::*;

    fn cat() -> Vec<HerramientaNativa> {
        let p = |props: Value| json!({"type": "object", "properties": props});
        [
            ("leer_archivo", json!({"ruta": {"type": "string"}, "desde": {"type": "integer"}})),
            ("escribir_archivo", json!({"ruta": {"type": "string"}, "contenido": {"type": "string"}})),
            (
                "editar_archivo",
                json!({"ruta": {"type": "string"}, "texto_viejo": {"type": "string"}, "texto_nuevo": {"type": "string"}}),
            ),
            ("bash", json!({"comando": {"type": "string"}})),
            ("listar", json!({"ruta": {"type": "string"}})),
            ("buscar", json!({"patron": {"type": "string"}, "ruta": {"type": "string"}})),
        ]
        .into_iter()
        .map(|(n, props)| HerramientaNativa {
            nombre: n.into(),
            descripcion: String::new(),
            parametros: p(props),
        })
        .collect()
    }

    fn nativa(nombre: &str, args: &str) -> Value {
        json!({"choices": [{"finish_reason": "tool_calls", "message": {"content": null,
            "tool_calls": [{"type": "function", "function": {"name": nombre, "arguments": args}}]}}]})
    }

    fn texto(c: &str) -> Value {
        json!({"choices": [{"finish_reason": "stop", "message": {"content": c}}]})
    }

    /// La decisión que sale de la respuesta, con los argumentos ya reparados como hará el trabajador.
    fn decision(mut v: Value) -> (Decision, usize) {
        let c = cat();
        normalizar_respuesta(&mut v, "un-modelo-cualquiera", true, &c);
        let e = extraer_respuesta_local(&v, true, &c).unwrap();
        let d = match parsear(&e.texto).unwrap() {
            Decision::Herramienta { nombre, argumentos } => Decision::Herramienta {
                argumentos: crate::footguns::reparar_alias(&nombre, &argumentos)
                    .map_or(argumentos, |(a, _)| a),
                nombre,
            },
            otra => otra,
        };
        (d, e.en_cola.len())
    }

    fn herramienta(v: Value) -> (String, Value) {
        match decision(v).0 {
            Decision::Herramienta { nombre, argumentos } => (nombre, argumentos),
            otra => panic!("{otra:?}"),
        }
    }

    #[test]
    fn entiende_los_nombres_de_otros_agentes() {
        for (nombre, args, esperado, clave, valor) in [
            ("Bash", r#"{"command": "ls"}"#, "bash", "comando", "ls"),
            (
                "functions.bash",
                r#"{"comando": "ls"}"#,
                "bash",
                "comando",
                "ls",
            ),
            (
                "execute_bash",
                r#"{"command": "ls"}"#,
                "bash",
                "comando",
                "ls",
            ),
            (
                "run_shell_command",
                r#"{"command": "ls"}"#,
                "bash",
                "comando",
                "ls",
            ),
            (
                "Read",
                r#"{"file_path": "a.py"}"#,
                "leer_archivo",
                "ruta",
                "a.py",
            ),
            (
                "leer-archivo",
                r#"{"ruta": "a.py"}"#,
                "leer_archivo",
                "ruta",
                "a.py",
            ),
            (
                "Write",
                r#"{"file_path": "a.py", "content": "x"}"#,
                "escribir_archivo",
                "contenido",
                "x",
            ),
            (
                "Edit",
                r#"{"file_path": "a.py", "old_string": "a", "new_string": "b"}"#,
                "editar_archivo",
                "texto_viejo",
                "a",
            ),
            (
                "replace",
                r#"{"file_path": "a.py", "old_string": "a", "new_string": "b"}"#,
                "editar_archivo",
                "texto_nuevo",
                "b",
            ),
            (
                "Grep",
                r#"{"pattern": "foo", "path": "."}"#,
                "buscar",
                "patron",
                "foo",
            ),
            (
                "search_file_content",
                r#"{"pattern": "foo"}"#,
                "buscar",
                "patron",
                "foo",
            ),
            ("LS", r#"{"path": "src"}"#, "listar", "ruta", "src"),
            (
                "list_directory",
                r#"{"path": "src"}"#,
                "listar",
                "ruta",
                "src",
            ),
        ] {
            let (n, a) = herramienta(nativa(nombre, args));
            assert_eq!(
                (n.as_str(), &a[clave]),
                (esperado, &json!(valor)),
                "{nombre}"
            );
        }
        // Un nombre que no se parece a nada sigue sin ejecutarse como otra cosa.
        assert_eq!(
            herramienta(nativa("Glob", r#"{"pattern": "*.py"}"#)).0,
            "Glob"
        );
    }

    #[test]
    fn el_editor_todo_en_uno_se_hace_con_la_herramienta_que_corresponde() {
        let (n, a) = herramienta(nativa(
            "str_replace_editor",
            r#"{"command": "view", "path": "a.py", "view_range": [10, 19]}"#,
        ));
        assert_eq!(n, "leer_archivo");
        assert_eq!(a, json!({"ruta": "a.py", "desde": 10, "lineas": 10}));
        let (n, a) = herramienta(nativa(
            "str_replace_editor",
            r#"{"command": "create", "path": "a.py", "file_text": "x"}"#,
        ));
        assert_eq!(
            (n.as_str(), &a),
            (
                "escribir_archivo",
                &json!({"ruta": "a.py", "contenido": "x"})
            )
        );
        let (n, a) = herramienta(nativa(
            "str_replace_based_edit_tool",
            r#"{"command": "str_replace", "path": "a.py", "old_str": "a", "new_str": "b"}"#,
        ));
        assert_eq!(
            (n.as_str(), &a),
            (
                "editar_archivo",
                &json!({"ruta": "a.py", "texto_viejo": "a", "texto_nuevo": "b"})
            )
        );
        // Un comando que no sabe hacer queda como vino.
        assert_eq!(
            herramienta(nativa(
                "str_replace_editor",
                r#"{"command": "undo_edit", "path": "a.py"}"#
            ))
            .0,
            "str_replace_editor"
        );
    }

    #[test]
    fn cerrar_con_otro_nombre_o_con_answer_no_pierde_la_respuesta() {
        for (nombre, args) in [
            ("finalizar", r#"{"answer": "listo"}"#),
            ("finish", r#"{"answer": "listo"}"#),
            ("final_answer", r#"{"answer": "listo"}"#),
            ("attempt_completion", r#"{"result": "listo"}"#),
        ] {
            match decision(nativa(nombre, args)).0 {
                Decision::Finalizar { respuesta } => assert_eq!(respuesta, "listo", "{nombre}"),
                otra => panic!("{nombre}: {otra:?}"),
            }
        }
    }

    #[test]
    fn repara_argumentos_casi_json() {
        for args in [
            r#"{"comando": "ls",}"#,
            r#"{'comando': 'ls'}"#,
            "{\"comando\": \"ls\nwc -l a\"}",
        ] {
            assert!(
                herramienta(nativa("bash", args)).1["comando"]
                    .as_str()
                    .unwrap()
                    .starts_with("ls"),
                "{args}"
            );
        }
        let (_, a) = herramienta(nativa(
            "bash",
            r#"{"comando": ["grep", "-n", "a b", "x.py"]}"#,
        ));
        assert_eq!(a["comando"], "grep -n 'a b' x.py");
        let (_, a) = herramienta(nativa(
            "bash",
            r#"{"comando": ["bash", "-lc", "ls | wc -l"]}"#,
        ));
        assert_eq!(a["comando"], "ls | wc -l");
    }

    #[test]
    fn llamadas_en_texto_de_otros_formatos() {
        for c in [
            "Voy a listar.\n```json\n{\"name\": \"bash\", \"arguments\": {\"comando\": \"ls\"}}\n```",
            "```tool_code\nprint(default_api.bash(comando=\"ls\"))\n```",
            "<|channel|>analysis<|message|>miro<|end|><|start|>assistant<|channel|>commentary to=functions.bash <|constrain|>json<|message|>{\"comando\":\"ls\"}<|call|>",
            "<tool_call>{\"name\": \"bash\", \"arguments\": {\"comando\": \"ls\"}}</tool_call></s>",
            "<tool_call>{\"name\": \"bash\", \"arguments\": {\"comando\": \"ls\"}}</tool_call><end_of_turn>",
            r#"{"name": "Bash", "arguments": {"command": "ls"}}"#,
        ] {
            let (n, a) = herramienta(texto(c));
            assert_eq!((n.as_str(), &a["comando"]), ("bash", &json!("ls")), "{c}");
        }
        // Dos `<tool_call>` seguidos: se ejecuta el primero y el segundo queda en cola (antes se perdía el primero).
        let (d, cola) = decision(texto(
            "<tool_call>{\"name\": \"leer_archivo\", \"arguments\": {\"ruta\": \"a\"}}</tool_call>\n<tool_call>{\"name\": \"leer_archivo\", \"arguments\": {\"ruta\": \"b\"}}</tool_call>",
        ));
        match d {
            Decision::Herramienta { argumentos, .. } => assert_eq!(argumentos["ruta"], "a"),
            otra => panic!("{otra:?}"),
        }
        assert_eq!(cola, 1);
        // También en el XML de Qwen.
        let (d, cola) = decision(texto(
            "<tool_call><function=leer_archivo><parameter=ruta>a</parameter></function></tool_call><tool_call><function=leer_archivo><parameter=ruta>b</parameter></function></tool_call>",
        ));
        assert!(
            matches!(d, Decision::Herramienta { ref argumentos, .. } if argumentos["ruta"] == "a")
        );
        assert_eq!(cola, 1);
        // gpt-oss: el canal final es la respuesta y el de análisis, el razonamiento.
        let mut v = texto(
            "<|channel|>analysis<|message|>pienso<|end|><|start|>assistant<|channel|>final<|message|>Listo.<|return|>",
        );
        normalizar_respuesta(&mut v, "gpt-oss-20b", true, &cat());
        assert_eq!(v["choices"][0]["message"]["content"], "Listo.");
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "pienso");
    }

    #[test]
    fn no_convierte_en_llamada_lo_que_no_lo_es() {
        for c in [
            // Un bloque de código que no es una llamada, al final de la respuesta.
            "Así se usa:\n```json\n{\"nombre\": \"ana\", \"edad\": 3}\n```",
            // Una llamada a algo que no está en el catálogo.
            "```json\n{\"name\": \"enviar_correo\", \"arguments\": {}}\n```",
            // Un bloque en medio del texto, no al final.
            "```json\n{\"name\": \"bash\", \"arguments\": {\"comando\": \"ls\"}}\n```\nEso es lo que haría.",
            // Python que no es una llamada con argumentos con nombre.
            "```tool_code\nx = bash(\"ls\")\n```",
            "```python\nbash(comando=\"ls\")\n```",
        ] {
            assert!(
                matches!(decision(texto(c)).0, Decision::Finalizar { .. }),
                "{c}"
            );
        }
    }
}
