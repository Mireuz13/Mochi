use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

pub const MAX_BYTES: usize = 393_216;
pub const MAX_DEPTH: usize = 12;
pub const MAX_SALIDA: usize = 32_768;
/// Lo más largo que puede ser un pedido.
pub const MAX_OBJETIVO: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tipo", rename_all = "snake_case", deny_unknown_fields)]
pub enum MotorConfig {
    Demo,
    Codex { modelo: Option<String> },
    Claude { modelo: Option<String> },
    Local { url: String, modelo: String },
    Polystrata { url: String, modelo: String },
}

impl MotorConfig {
    /// Nombre con que se atribuye una tarea a un modelo: el `modelo` si hay uno, si no el tipo de motor.
    /// Es lo mismo que `json_extract(datos,'$.motor.modelo')` o `'$.motor.tipo'` sobre el perfil.
    pub fn etiqueta_modelo(&self) -> String {
        match self {
            Self::Local { modelo, .. } | Self::Polystrata { modelo, .. } => modelo.clone(),
            Self::Codex { modelo: Some(m) } | Self::Claude { modelo: Some(m) } => m.clone(),
            Self::Codex { modelo: None } => "codex".into(),
            Self::Claude { modelo: None } => "claude".into(),
            Self::Demo => "demo".into(),
        }
    }

    pub fn validar(&self) -> Result<()> {
        let modelo = match self {
            Self::Demo => return Ok(()),
            Self::Codex { modelo } | Self::Claude { modelo } => modelo.as_deref(),
            Self::Local { url, modelo } | Self::Polystrata { url, modelo } => {
                let url = reqwest::Url::parse(url)?;
                let loopback = url
                    .host_str()
                    .and_then(|h| h.trim_matches(['[', ']']).parse::<std::net::IpAddr>().ok())
                    .is_some_and(|host| host.is_loopback());
                ensure!(
                    matches!(url.scheme(), "http" | "https")
                        && loopback
                        && url.username().is_empty()
                        && url.password().is_none()
                        && url.query().is_none()
                        && url.fragment().is_none(),
                    "el motor local debe usar una URL loopback sin credenciales, query ni fragmento"
                );
                Some(modelo.as_str())
            }
        };
        if let Some(m) = modelo {
            ensure!(
                !m.is_empty()
                    && m.len() <= 200
                    && !m.starts_with('-')
                    && !m.chars().any(char::is_control),
                "modelo inválido"
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Perfil {
    pub id: String,
    pub padre: Option<String>,
    pub proyecto: PathBuf,
    pub motor: Option<MotorConfig>,
    pub contexto: Option<usize>,
    pub bash: bool,
    pub puede_hijos: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub especializacion: Option<Especializacion>,
    #[serde(default)]
    pub memoria_autonoma: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrucciones_rol: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct OpcionesPerfil {
    pub motor: Option<MotorConfig>,
    pub memoria_autonoma: bool,
    pub instrucciones_rol: Option<String>,
}

pub type RefCuaderno = (String, String, i64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Especializacion {
    CierreVerificable,
}

#[derive(Debug, Clone, Serialize)]
pub struct Sesion {
    pub id: String,
    pub perfil: String,
    pub padre: Option<String>,
    pub hasta: i64,
}

pub struct PresupuestoTarea {
    pub max_pasos: u32,
    pub reintentos: u32,
    pub disponible: i64,
    pub limite: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Tarea {
    pub id: String,
    pub sesion: String,
    pub objetivo: String,
    pub estado: String,
    pub paso: u32,
    pub max_pasos: u32,
    pub reintentos: u32,
    pub max_reintentos: u32,
    pub disponible: i64,
    pub limite: i64,
    pub pendiente: Option<String>,
    pub resultado: Option<String>,
    pub espera_hijo: Option<String>,
    pub espera_hasta: Option<i64>,
    pub control_pendiente: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Evento {
    pub id: i64,
    pub sesion: String,
    pub tarea: String,
    pub tipo: String,
    pub contenido: String,
    pub fecha: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "accion", rename_all = "snake_case", deny_unknown_fields)]
pub enum Decision {
    Finalizar {
        respuesta: String,
    },
    Continuar {
        hito: String,
        #[serde(default)]
        esperar_segundos: u32,
    },
    EsperarHijo {
        tarea: String,
        hito: String,
        #[serde(default)]
        max_espera_segundos: Option<u32>,
    },
    Herramienta {
        nombre: String,
        #[serde(default)]
        argumentos: Value,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct Recurso {
    pub perfil: String,
    pub tipo: String,
    pub clave: String,
    pub revision: i64,
    pub cuerpo: Option<String>,
    pub descripcion: String,
}

pub fn ahora() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

pub fn id_nuevo() -> String {
    Uuid::new_v4().simple().to_string()
}

pub fn nombre(s: &str) -> Result<()> {
    ensure!(
        !s.is_empty()
            && s.len() <= 72
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            && s != "."
            && s != "..",
        "identificador inválido: {s}"
    );
    Ok(())
}

pub fn cortar(s: &str, max: usize) -> &str {
    let mut limite = s.len().min(max);
    while !s.is_char_boundary(limite) {
        limite -= 1;
    }
    &s[..limite]
}

pub fn texto_valido(s: &str, max: usize, etiqueta: &str) -> Result<()> {
    ensure!(
        !s.trim().is_empty() && s.len() <= max,
        "{etiqueta} debe ocupar entre 1 y {max} bytes"
    );
    Ok(())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Criterio {
    pub exacta: Option<String>,
    pub contiene: Vec<String>,
    #[serde(default)]
    pub herramientas: Vec<String>,
    #[serde(default)]
    pub observaciones: Vec<String>,
    pub aprender: bool,
}

impl Criterio {
    pub fn validar(&self) -> Result<()> {
        ensure!(
            self.exacta.is_some()
                || !self.contiene.is_empty()
                || !self.herramientas.is_empty()
                || !self.observaciones.is_empty(),
            "define un criterio comprobable"
        );
        ensure!(
            self.contiene.len() <= 12,
            "usa como máximo 12 comprobaciones de texto"
        );
        for valor in self.contiene.iter().chain(self.exacta.iter()) {
            texto_valido(valor, 2048, "texto del criterio")?;
        }
        ensure!(
            self.herramientas.len() <= 12 && self.observaciones.len() <= 12,
            "usa como máximo 12 herramientas y 12 observaciones"
        );
        for herramienta in &self.herramientas {
            nombre(herramienta.strip_prefix("comando.").unwrap_or(herramienta))?;
        }
        for clave in &self.observaciones {
            nombre(clave)?;
        }
        Ok(())
    }

    pub fn acepta(&self, respuesta: &str) -> bool {
        self.exacta
            .as_ref()
            .is_none_or(|s| s.trim() == respuesta.trim())
            && self.contiene.iter().all(|t| respuesta.contains(t))
    }
}
