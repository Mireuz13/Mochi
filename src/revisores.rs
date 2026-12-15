//! Quién revisa un trabajo terminado (`revision.rs`). En modo **privado**, el de siempre si nadie dice otra cosa, nada sale del equipo:
//! revisa el modelo local y la última palabra es de la persona. En modo **normal**, que se elige, revisa un modelo por OpenRouter.

use crate::guardias::{ContextoCierre, FuturoLocal};
use crate::motor::{ConversacionNativa, FabricaMotores, Solicitud};
use crate::persistencia::Almacen;
use crate::tipos::{MotorConfig, Tarea, cortar};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::{process::Command, sync::Arc, sync::LazyLock, time::Duration};

/// Para una respuesta.
const PLAZO: Duration = Duration::from_secs(240);
const OPENROUTER: &str = "https://openrouter.ai/api/v1";
const RESPUESTA_MAX: usize = 1024 * 1024;
/// La versión gratis se satura a ratos (429): se insiste con estas esperas, dos minutos en total, antes de que revise el modelo
/// local. Con 48 s no alcanzaba en 5 de 37 pedidos, y el local deja pasar fallas que este encuentra (2026-12-14).
const ESPERAS_S: [u64; 5] = [8, 16, 24, 32, 40];
/// Respaldos `:free` esperan menos para no agotar `PLAZO_TOTAL_S` antes de caer al revisor local.
const ESPERAS_RESPALDO_S: [u64; 2] = [8, 16];
/// Lo más que puede durar una revisión: las esperas, los dos revisores y un margen. Si se pasa, se corta y la tarea cierra sin ella.
pub(crate) const PLAZO_TOTAL_S: i64 = 120 + 2 * PLAZO.as_secs() as i64 + 60;

pub(crate) trait Revisor {
    fn nombre(&self) -> String;
    /// Lo que respondió a `pedido`: su lista de fallas, o que no hay.
    fn revisar<'a>(&'a self, pedido: &'a str) -> FuturoLocal<'a, String>;
}

/// Los revisores que tocan a este proyecto, en el orden en que se intentan. El local va siempre: sirve cuando el otro no responde.
pub(crate) fn para(
    ctx: &ContextoCierre<'_>,
    fabrica: &Arc<dyn FabricaMotores>,
    pedido: &str,
) -> Result<Vec<Box<dyn Revisor>>> {
    let mut revisores: Vec<Box<dyn Revisor>> = Vec::new();
    if por_que_es_privado(ctx.db, ctx.tarea, &ctx.perfil.proyecto)?.is_none()
        && !trae_algo_reservado(pedido)
    {
        let ajustes = Ajustes::leer();
        match clave_openrouter() {
            Ok(clave) => {
                for (idx, modelo) in ajustes.modelos_externos().into_iter().enumerate() {
                    revisores.push(Box::new(PorOpenRouter {
                        url: OPENROUTER.into(),
                        modelo,
                        clave: clave.clone(),
                        es_respaldo: idx > 0,
                    }));
                }
            }
            Err(e) => eprintln!(
                "harness-vivo: sin clave de OpenRouter, revisa el modelo local: {}",
                cortar(&e.to_string(), 200)
            ),
        }
    }
    let motor = ctx
        .db
        .linaje(&ctx.perfil.id)?
        .iter()
        .find_map(|p| p.motor.clone())
        .unwrap_or(MotorConfig::Demo);
    revisores.push(Box::new(Local {
        fabrica: fabrica.clone(),
        motor,
        proyecto: ctx.perfil.proyecto.clone(),
    }));
    Ok(revisores)
}

/// Por qué lo de esta conversación se queda en el equipo, o `None` si puede salir. Con un pedido privado basta para que toda lo sea:
/// la revisión lleva también los pedidos anteriores, y los archivos pueden traer lo que se escribió en ellos.
pub(crate) fn por_que_es_privado(
    db: &Almacen,
    tarea: &Tarea,
    proyecto: &Path,
) -> Result<Option<&'static str>> {
    let (privados, sin_elegir) = db.modos_de_revision(tarea)?;
    let eligio_normal = privados + sin_elegir == 0;
    Ok(if privados > 0 {
        Some("conversación privada")
    } else if Ajustes::leer().puede_salir(proyecto, eligio_normal) {
        None
    } else if eligio_normal {
        Some("esta carpeta no sale nunca del equipo")
    } else {
        Some("modo privado")
    })
}

/// El mismo modelo que hizo el trabajo, sin la conversación.
struct Local {
    fabrica: Arc<dyn FabricaMotores>,
    motor: MotorConfig,
    proyecto: PathBuf,
}

impl Revisor for Local {
    fn nombre(&self) -> String {
        "local".into()
    }

    fn revisar<'a>(&'a self, pedido: &'a str) -> FuturoLocal<'a, String> {
        Box::pin(async move {
            let solicitud = Solicitud {
                prompt: pedido,
                proyecto: &self.proyecto,
                razonamiento: 3,
                presupuesto: 4096,
                plazo: PLAZO,
            };
            let sin_conversacion = ConversacionNativa {
                esfuerzo_usuario: Some("high".into()),
                ..Default::default()
            };
            let motor = self.fabrica.crear(&self.motor)?;
            Ok(motor
                .responder_con_herramientas(solicitud, Some(8192), &sin_conversacion)
                .await?
                .texto)
        })
    }
}

/// Un modelo por OpenRouter, solo por rutas que no guardan ni usan para entrenar lo que reciben. Si no hay ninguna, da error.
struct PorOpenRouter {
    url: String,
    modelo: String,
    clave: String,
    es_respaldo: bool,
}

impl PorOpenRouter {
    async fn pedir(&self, pedido: &str) -> Result<(reqwest::StatusCode, Vec<u8>)> {
        let resp = crate::motor::cliente_http_compartido()?
            .post(format!("{}/chat/completions", self.url))
            .bearer_auth(&self.clave)
            .timeout(PLAZO)
            .json(&self.cuerpo(pedido))
            .send()
            .await?;
        let estado = resp.status();
        Ok((
            estado,
            crate::motor::leer_http_acotado(resp, RESPUESTA_MAX).await?,
        ))
    }

    fn cuerpo(&self, pedido: &str) -> Value {
        json!({
            "model": self.modelo,
            "messages": [{"role": "user", "content": pedido}],
            "max_tokens": 40_000,
            "temperature": 0,
            "reasoning": {"effort": "high"},
            // Solo rutas que no guardan ni entrenan, y que no cobran.
            "provider": {"zdr": true, "data_collection": "deny", "max_price": {"prompt": 0, "completion": 0}},
        })
    }
}

impl Revisor for PorOpenRouter {
    fn nombre(&self) -> String {
        self.modelo.clone()
    }

    fn revisar<'a>(&'a self, pedido: &'a str) -> FuturoLocal<'a, String> {
        Box::pin(async move {
            let mut esperas = if self.es_respaldo {
                ESPERAS_RESPALDO_S.iter()
            } else {
                ESPERAS_S.iter()
            };
            loop {
                let (estado, datos) = self.pedir(pedido).await?;
                if estado == reqwest::StatusCode::TOO_MANY_REQUESTS
                    && let Some(s) = esperas.next()
                {
                    tokio::time::sleep(Duration::from_secs(*s)).await;
                    continue;
                }
                ensure!(
                    estado.is_success(),
                    "OpenRouter respondió {estado}: {}",
                    cortar(&String::from_utf8_lossy(&datos), 200)
                );
                let v: Value = serde_json::from_slice(&datos)?;
                let texto = v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or_default();
                ensure!(!texto.trim().is_empty(), "OpenRouter no devolvió texto");
                return Ok(texto.to_owned());
            }
        })
    }
}

/// `~/.config/harness-vivo/revision.json`. Sin el archivo, o si no se entiende, todo es privado.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Ajustes {
    modelo: String,
    /// Modelos `:free` adicionales con `zdr: true` y `max_price: 0` que se intentan si el principal responde 429.
    modelos_respaldo: Vec<String>,
    /// Lo que está dentro de estas carpetas puede revisarse afuera sin elegirlo cada vez.
    carpetas_normales: Vec<PathBuf>,
    /// Estas no salen nunca: ni eligiendo «normal», ni dentro de una carpeta normal, ni trabajando en una que las contenga.
    siempre_privadas: Vec<PathBuf>,
}

impl Ajustes {
    /// `HARNESS_VIVO_REVISION` apunta a otro archivo, para medir sin tocar los ajustes de la persona.
    fn leer() -> Self {
        let archivo = match std::env::var_os("HARNESS_VIVO_REVISION") {
            Some(ruta) => Ok(PathBuf::from(ruta)),
            None => carpeta_de_ajustes().map(|c| c.join("revision.json")),
        };
        archivo
            .and_then(|a| Ok(serde_json::from_slice(&std::fs::read(a)?)?))
            .unwrap_or_default()
    }

    fn puede_salir(&self, proyecto: &Path, eligio_normal: bool) -> bool {
        let real = |p: &Path| p.canonicalize().ok();
        let Some(proyecto) = real(proyecto) else {
            return false;
        };
        let normal = eligio_normal
            || self
                .carpetas_normales
                .iter()
                .filter_map(|c| real(c))
                .any(|c| proyecto.starts_with(c));
        let privada = self.siempre_privadas.iter().any(|c| {
            // Una carpeta privada que ya no existe se compara como está escrita.
            let c = real(c).unwrap_or_else(|| c.clone());
            proyecto.starts_with(&c) || c.starts_with(&proyecto)
        });
        // En OpenRouter no se gasta dinero: solo los modelos gratis (decisión de la persona, 2026-12-14).
        self.modelo.ends_with(":free") && normal && !privada
    }

    /// Modelo principal más hasta 2 respaldos `:free` únicos, en orden de preferencia.
    fn modelos_externos(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.modelo.ends_with(":free") {
            out.push(self.modelo.clone());
        }
        for respaldo in &self.modelos_respaldo {
            if out.len() >= 3 {
                break;
            }
            if respaldo.ends_with(":free") && !out.iter().any(|m| m == respaldo) {
                out.push(respaldo.clone());
            }
        }
        out
    }
}

fn carpeta_de_ajustes() -> Result<PathBuf> {
    Ok(PathBuf::from(std::env::var_os("HOME").context("falta HOME")?).join(".config/harness-vivo"))
}

/// La clave que guardó `scripts/guardar_clave_openrouter.sh`: cifrada, y solo este usuario en este equipo la abre.
fn clave_openrouter() -> Result<String> {
    let archivo = carpeta_de_ajustes()?.join("openrouter.cred");
    ensure!(archivo.is_file(), "no está guardada");
    let salida = Command::new("systemd-creds")
        .args(["--user", "decrypt", "--name=openrouter"])
        .arg(&archivo)
        .arg("-")
        .output()?;
    ensure!(salida.status.success(), "systemd-creds no pudo abrirla");
    Ok(String::from_utf8(salida.stdout)?.trim().to_owned())
}

/// ¿Va una clave, un token o un RUT en el texto? Entonces no sale, aunque el modo sea normal.
fn trae_algo_reservado(texto: &str) -> bool {
    static RUT: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b").unwrap());
    if texto.contains("PRIVATE KEY-----") || RUT.is_match(texto) {
        return true;
    }
    let es_de_clave = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_');
    texto.split(|c: char| !es_de_clave(c)).any(|palabra| {
        palabra.len() >= 20
            && palabra.chars().any(|c| c.is_ascii_digit())
            && [
                "sk-",
                "ghp_",
                "gho_",
                "github_pat_",
                "glpat-",
                "AKIA",
                "AIza",
                "xoxb-",
                "xoxp-",
                "hf_",
                "APP_USR-",
                "TEST-",
            ]
            .iter()
            .any(|p| palabra.starts_with(p))
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn todo_es_privado_salvo_las_carpetas_marcadas() {
        let base = tempfile::tempdir().unwrap();
        let carpeta = |n: &str| {
            let c = base.path().join(n);
            std::fs::create_dir_all(&c).unwrap();
            c
        };
        let (juego, clinica) = (carpeta("codigo/juego"), carpeta("codigo/clinica"));
        let ajustes = Ajustes {
            modelo: "m:free".into(),
            modelos_respaldo: vec![],
            carpetas_normales: vec![carpeta("codigo")],
            siempre_privadas: vec![clinica.clone()],
        };
        assert!(ajustes.puede_salir(&juego, false));
        // Ni la privada, ni lo que está dentro, ni la carpeta que la contiene.
        for eligio_normal in [false, true] {
            let sale = |c: &Path| ajustes.puede_salir(c, eligio_normal);
            assert!(
                !sale(&clinica)
                    && !sale(&carpeta("codigo/clinica/web"))
                    && !sale(&base.path().join("codigo"))
            );
        }
        // Ni lo que nadie marcó, ni lo que no existe, ni sin ajustes.
        assert!(
            !ajustes.puede_salir(&carpeta("otro"), false)
                && !ajustes.puede_salir(&base.path().join("codigo/nada"), true)
        );
        assert!(!Ajustes::default().puede_salir(&juego, true));
        // Lo que nadie marcó sí sale si la persona lo elige.
        assert!(ajustes.puede_salir(&carpeta("otro"), true));
        // Ni con un modelo que cobra.
        assert!(
            !Ajustes {
                modelo: "m".into(),
                ..ajustes
            }
            .puede_salir(&juego, true)
        );
    }

    #[test]
    fn un_texto_con_una_clave_o_un_rut_no_sale() {
        assert!(trae_algo_reservado(
            "CLAVE = \"sk-or-v1-0123456789abcdef0123\""
        ));
        assert!(trae_algo_reservado("-----BEGIN OPENSSH PRIVATE KEY-----"));
        assert!(!trae_algo_reservado(
            "el módulo sk-learn y el test TEST-largo-sin-numeros-aqui no son claves"
        ));
        assert!(
            trae_algo_reservado("paciente: 11.111.111-1")
                && trae_algo_reservado("rut=\"9999999-K\"")
        );
        assert!(!trae_algo_reservado(
            "el 2026-12-14, filas 100-200, v1.2.3-4 y 0.0.0.0:8080 no son un RUT"
        ));
    }

    /// Un solo pedido en privado vuelve privada toda la conversación; sin elegir nada, también lo es.
    #[test]
    fn la_conversacion_sale_solo_si_se_eligio_normal_en_todos_sus_pedidos() {
        let base = tempfile::tempdir().unwrap();
        let proyecto = base.path().join("p");
        std::fs::create_dir(&proyecto).unwrap();
        let db = Almacen::abrir(&base.path().join("estado.sqlite")).unwrap();
        db.crear_raiz("raiz", &proyecto, MotorConfig::Demo, 8192, true, false)
            .unwrap();
        let modos = |elegidos: &[Option<bool>]| {
            let s = db.crear_sesion("raiz", None).unwrap();
            let mut ultimo = (0, 0);
            for privado in elegidos {
                let ahora = crate::tipos::ahora();
                let t = db.encolar(&s.id, "x", 90, 1, ahora, ahora + 600).unwrap();
                if let Some(p) = privado {
                    db.registrar_evento_tarea(
                        &s.id,
                        &t.id,
                        "modo_revision",
                        &json!({"privado": p}).to_string(),
                    )
                    .unwrap();
                }
                ultimo = db.modos_de_revision(&t).unwrap();
            }
            ultimo
        };
        assert_eq!(modos(&[Some(false), Some(false)]), (0, 0));
        assert_eq!(modos(&[Some(true), Some(false)]), (1, 0));
        assert_eq!(modos(&[None, Some(false)]), (0, 1));
    }

    /// Un servidor de mentira que responde `respuesta` a un pedido y devuelve lo que recibió.
    fn servidor(respuesta: &'static str) -> (String, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        let oyente = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", oyente.local_addr().unwrap());
        let hilo = std::thread::spawn(move || {
            let (mut c, _) = oyente.accept().unwrap();
            let mut recibido = Vec::new();
            let mut trozo = [0; 4096];
            loop {
                let n = c.read(&mut trozo).unwrap();
                recibido.extend_from_slice(&trozo[..n]);
                let texto = String::from_utf8_lossy(&recibido).to_lowercase();
                let completo = texto
                    .split_once("\r\n\r\n")
                    .is_some_and(|(cabeceras, cuerpo)| {
                        let largo = cabeceras
                            .split("content-length: ")
                            .nth(1)
                            .and_then(|x| x.lines().next()?.trim().parse().ok());
                        cuerpo.len() >= largo.unwrap_or(0usize)
                    });
                if n == 0 || completo {
                    break;
                }
            }
            c.write_all(respuesta.as_bytes()).unwrap();
            String::from_utf8_lossy(&recibido).into_owned()
        });
        (url, hilo)
    }

    #[tokio::test]
    async fn pide_la_revision_por_http_y_un_rechazo_es_un_error() {
        let ok = "HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-length: 55\r\n\r\n{\"choices\":[{\"message\":{\"content\":\"1. a.rs:3 falla\"}}]}";
        let (url, hilo) = servidor(ok);
        let mut r = PorOpenRouter {
            url,
            modelo: "meta/muse-ember-1.1:free".into(),
            clave: "secreta".into(),
            es_respaldo: false,
        };
        assert_eq!(r.revisar("revisa esto").await.unwrap(), "1. a.rs:3 falla");
        let recibido = hilo.join().unwrap();
        assert!(
            recibido.starts_with("POST /chat/completions")
                && recibido
                    .to_lowercase()
                    .contains("authorization: bearer secreta")
        );
        assert!(
            recibido.contains("revisa esto") && recibido.contains("\"zdr\":true"),
            "{recibido}"
        );

        // Si lo rechazan: error, y entonces revisa el modelo local.
        let (url, hilo) = servidor(
            "HTTP/1.1 402 Payment Required\r\nconnection: close\r\ncontent-length: 9\r\n\r\nsin cupo!",
        );
        r.url = url;
        let error = r.revisar("revisa esto").await.unwrap_err().to_string();
        assert!(
            error.contains("402") && error.contains("sin cupo") && !error.contains("secreta"),
            "{error}"
        );
        hilo.join().unwrap();
    }

    #[test]
    fn el_pedido_exige_rutas_gratis_que_no_guardan_nada() {
        let r = PorOpenRouter {
            url: OPENROUTER.into(),
            modelo: "meta/muse-ember-1.1:free".into(),
            clave: "x".into(),
            es_respaldo: false,
        };
        let c = r.cuerpo("hola");
        assert_eq!(
            c["provider"],
            json!({"zdr": true, "data_collection": "deny", "max_price": {"prompt": 0, "completion": 0}})
        );
        assert!(
            !c.to_string().contains("\"x\""),
            "la clave va en la cabecera, no en el cuerpo"
        );
    }

    #[test]
    fn modelos_externos_filtra_pagados_duplicados_y_acota_respaldos() {
        let ajustes = Ajustes {
            modelo: "meta/muse-ember-1.1:free".into(),
            modelos_respaldo: vec![
                "meta/muse-ember-1.1:free".into(),
                "openai/gpt-5".into(),
                "z-ai/glm-5.3:free".into(),
                "z-ai/glm-5.3:free".into(),
                "perplexity/pplx-decider-v1.3:free".into(),
                "scaledown/toolcall:free".into(),
            ],
            ..Default::default()
        };
        assert_eq!(
            ajustes.modelos_externos(),
            vec![
                "meta/muse-ember-1.1:free".to_string(),
                "z-ai/glm-5.3:free".to_string(),
                "perplexity/pplx-decider-v1.3:free".to_string(),
            ]
        );
    }
}
