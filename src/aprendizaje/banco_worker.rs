use crate::{
    aprendizaje::SelloGguf,
    contexto::Politica,
    motor::{
        ArtefactoServido, Entrada, FabricaMotores, Futuro, Motor, RespuestaAcotada, Solicitud,
        Ventana,
    },
    persistencia::Almacen,
    tipos::{MAX_SALIDA, MotorConfig, ahora, texto_valido},
    trabajador::Trabajador,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path},
    sync::Arc,
    time::Duration,
};
use tokio::time::{Instant, sleep_until, timeout_at};

pub struct OpcionesBancoWorker<'a> {
    pub casos: &'a Path,
    pub politica: Politica,
}

pub(super) struct RenderizadorWorker {
    _temp: tempfile::TempDir,
    db: Almacen,
    politica: Politica,
}

impl RenderizadorWorker {
    pub(super) fn nuevo(contexto: usize, politica: Politica, motor: MotorConfig) -> Result<Self> {
        let temp = tempfile::tempdir()?;
        let proyecto = temp.path().join("proyecto");
        fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&temp.path().join("estado.sqlite"))?;
        db.crear_raiz("prueba", &proyecto, motor, contexto, false, false)?;
        db.derivar("prueba", "hija", true, false)?;
        Ok(Self {
            _temp: temp,
            db,
            politica,
        })
    }

    pub(super) fn prompt(&self, entrada: &str) -> Result<String> {
        let sesion = self.db.crear_sesion("hija", None)?;
        let t = ahora();
        let tarea = self
            .db
            .encolar(&sesion.id, entrada, pasos(), 0, t, t + 300)?;
        let contexto = crate::contexto::preparar(&self.db, &self.politica, &tarea)?;
        Ok(contexto.texto_completo())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Intercambio {
    entrada: String,
    respuesta: String,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TipoRecurso {
    Memoria,
    Skill,
}

impl TipoRecurso {
    fn nombre(self) -> &'static str {
        match self {
            Self::Memoria => "memoria",
            Self::Skill => "skill",
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recurso {
    tipo: TipoRecurso,
    clave: String,
    #[serde(default)]
    descripcion: String,
    cuerpo: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Caso {
    pub(super) entrada: String,
    exacta: Option<String>,
    #[serde(default)]
    contiene: Vec<String>,
    #[serde(default)]
    archivos: BTreeMap<String, String>,
    #[serde(default)]
    historial: Vec<Intercambio>,
    #[serde(default)]
    recursos: Vec<Recurso>,
    #[serde(default)]
    requiere_herramientas: BTreeSet<String>,
    #[serde(default)]
    evidencia: BTreeMap<String, String>,
    #[serde(default)]
    requiere_hito: bool,
    #[serde(default = "pasos")]
    pasos: u32,
    #[serde(default)]
    reintentos: u32,
    #[serde(default = "segundos")]
    segundos: u64,
}

fn pasos() -> u32 {
    8
}
fn segundos() -> u64 {
    180
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ResultadoCasoWorker {
    pub acierto: bool,
    pub estado: String,
    pub pasos: u32,
    pub hitos: usize,
    pub reaperturas: usize,
    pub herramientas: BTreeSet<String>,
    pub error_motor: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub criterios_incumplidos: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_entrada_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub motivo: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ComparacionWorker {
    pub huella: String,
    pub base: ResultadoCasoWorker,
    pub candidata: ResultadoCasoWorker,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EvidenciaWorker {
    pub huella_casos: String,
    pub casos: usize,
    pub aciertos_base: usize,
    pub aciertos_candidata: usize,
    pub regresiones: usize,
    pub detalle: Vec<ComparacionWorker>,
}

pub(super) struct Banco {
    pub(super) casos: Vec<Caso>,
    pub(super) huella: String,
}

impl Banco {
    pub(super) fn leer(ruta: &Path) -> Result<Self> {
        let meta = fs::metadata(ruta)?;
        ensure!(
            meta.is_file() && meta.len() <= 2_000_000,
            "archivo de casos del worker inválido"
        );
        let texto = fs::read_to_string(ruta)?;
        Self::desde(&texto)
    }

    pub(super) fn desde(texto: &str) -> Result<Self> {
        let mut casos = Vec::new();
        for (i, linea) in texto
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let caso: Caso = serde_json::from_str(linea)
                .with_context(|| format!("caso del worker en línea {}", i + 1))?;
            caso.validar()
                .with_context(|| format!("caso del worker en línea {}", i + 1))?;
            casos.push(caso);
        }
        ensure!(!casos.is_empty(), "el banco del worker no tiene casos");
        Ok(Self {
            casos,
            huella: hex::encode(Sha256::digest(texto.as_bytes())),
        })
    }
}

impl Caso {
    fn validar(&self) -> Result<()> {
        texto_valido(&self.entrada, 4096, "objetivo del caso")?;
        ensure!(
            self.exacta.is_some() || !self.contiene.is_empty(),
            "el caso necesita un verificador de respuesta"
        );
        for respuesta in self.exacta.iter().chain(&self.contiene) {
            texto_valido(respuesta, MAX_SALIDA, "texto esperado")?;
        }
        ensure!(
            (1..=50).contains(&self.pasos)
                && self.reintentos <= 5
                && (2..=3600).contains(&self.segundos),
            "presupuesto del caso fuera de rango"
        );
        ensure!(
            self.historial.len() <= 120 && self.archivos.len() <= 40 && self.recursos.len() <= 40,
            "demasiadas entradas de preparación"
        );
        let mut vistos = BTreeSet::new();
        for r in &self.recursos {
            crate::tipos::nombre(&r.clave)?;
            ensure!(
                r.descripcion.len() <= 1024,
                "descripción de recurso demasiado grande"
            );
            let max = match r.tipo {
                TipoRecurso::Memoria => 8192,
                TipoRecurso::Skill => 65_536,
            };
            texto_valido(&r.cuerpo, max, "cuerpo del recurso")?;
            ensure!(
                vistos.insert((r.tipo.nombre(), &r.clave)),
                "recurso duplicado"
            );
        }
        for h in &self.historial {
            texto_valido(&h.entrada, 4096, "entrada histórica")?;
            texto_valido(&h.respuesta, MAX_SALIDA, "respuesta histórica")?;
        }
        for (nombre, texto) in &self.archivos {
            let p = Path::new(nombre);
            ensure!(
                !nombre.is_empty()
                    && nombre.len() <= 240
                    && !nombre.contains('\0')
                    && p.components().all(|p| matches!(p, Component::Normal(_))),
                "las rutas de entrada deben ser relativas al proyecto"
            );
            ensure!(texto.len() <= 65_536, "archivo sintético demasiado grande");
        }
        for herramienta in self
            .requiere_herramientas
            .iter()
            .chain(self.evidencia.keys())
        {
            ensure!(
                matches!(
                    herramienta.as_str(),
                    "leer_archivo"
                        | "listar"
                        | "buscar"
                        | "leer_evento"
                        | "buscar_memoria"
                        | "leer_skill"
                        | "consultar_hecho"
                        | "cronologia_hecho"
                ),
                "herramienta fuera del banco de lectura: {herramienta}"
            );
        }
        for fragmento in self.evidencia.values() {
            texto_valido(fragmento, 4096, "fragmento de evidencia de herramienta")?;
        }
        Ok(())
    }

    pub(super) async fn ejecutar(
        &self,
        configuracion: &MotorConfig,
        motor: Arc<dyn Motor>,
        politica: &Politica,
        contexto: usize,
        plazo: Duration,
        sello: Option<SelloGguf>,
    ) -> Result<ResultadoCasoWorker> {
        let temp = tempfile::tempdir()?;
        let proyecto = temp.path().join("proyecto");
        fs::create_dir(&proyecto)?;
        for (nombre, texto) in &self.archivos {
            let ruta = proyecto.join(nombre);
            fs::create_dir_all(ruta.parent().unwrap())?;
            fs::write(ruta, texto)?;
        }
        let ruta = temp.path().join("estado.sqlite");
        let mut db = Almacen::abrir(&ruta)?;
        db.crear_raiz(
            "prueba",
            &proyecto,
            configuracion.clone(),
            contexto,
            false,
            false,
        )?;
        for r in &self.recursos {
            db.recurso(
                "prueba",
                r.tipo.nombre(),
                &r.clave,
                Some(&r.cuerpo),
                &r.descripcion,
            )?;
        }
        let raiz = db.crear_sesion("prueba", None)?;
        for dato in &self.historial {
            let t = ahora();
            let caso = db.encolar(&raiz.id, &dato.entrada, 1, 0, t, t + 120)?;
            let reserva = db
                .reclamar(ahora(), 20)?
                .context("falta el historial de prueba")?;
            ensure!(
                reserva.tarea.id == caso.id,
                "se reservó otra tarea al preparar el historial"
            );
            db.completar(&reserva, "respuesta", &dato.respuesta, true, 0)?;
        }
        db.derivar("prueba", "hija", true, false)?;
        let sesion = db.crear_sesion("hija", Some(&raiz.id))?;
        let segundos = Duration::from_secs(self.segundos);
        let fin = Instant::now() + segundos;
        let t = ahora();
        let tarea = db
            .encolar(
                &sesion.id,
                &self.entrada,
                self.pasos,
                self.reintentos,
                t,
                t + self.segundos as i64 + 1,
            )?
            .id;
        let worker = Trabajador::nuevo(
            Arc::new(MotorFijo(motor)),
            politica.clone(),
            plazo.min(segundos),
        )?
        .con_sello_de_evaluacion(sello);
        let mut reaperturas = 0;
        while Instant::now() < fin {
            let actual = db.tarea(&tarea)?;
            if matches!(
                actual.estado.as_str(),
                "completa" | "fallida" | "cancelada" | "pausada"
            ) {
                break;
            }
            match timeout_at(fin, worker.procesar_uno(&mut db)).await {
                Ok(Ok(Some(avance))) => {
                    ensure!(avance.id == tarea, "el banco ejecutó otra tarea");
                    drop(db);
                    db = Almacen::abrir(&ruta)?;
                    reaperturas += 1;
                }
                Ok(Ok(None)) => {
                    sleep_until((Instant::now() + Duration::from_millis(100)).min(fin)).await
                }
                Ok(Err(e)) => {
                    return Err(e).context("error de infraestructura en el banco del worker");
                }
                Err(_) => break,
            }
        }
        let tarea = db.tarea(&tarea)?;
        let hitos = db
            .recientes_tarea(&tarea.id, "hito", self.pasos as usize)?
            .len();
        let salidas = db
            .recientes_tarea(&tarea.id, "herramienta", self.pasos as usize)?
            .into_iter()
            .map(|e| serde_json::from_str::<Value>(&e.contenido))
            .collect::<serde_json::Result<Vec<_>>>()?;
        let herramientas = salidas
            .iter()
            .filter_map(|salida| salida["nombre"].as_str().map(str::to_owned))
            .collect::<BTreeSet<_>>();
        let evidencia = self.evidencia.iter().all(|(nombre, fragmento)| {
            salidas.iter().any(|s| {
                s["nombre"] == *nombre
                    && s["salida"]
                        .as_str()
                        .is_some_and(|texto| texto.contains(fragmento))
            })
        });
        let texto = tarea.resultado.as_deref().unwrap_or_default().trim();
        let completa = tarea.estado == "completa";
        let respuesta_correcta = completa
            && self.exacta.as_ref().is_none_or(|e| texto == e.trim())
            && self
                .contiene
                .iter()
                .all(|requisito| texto.contains(requisito));
        let criterios_incumplidos = [
            ("cierre", completa),
            ("respuesta", respuesta_correcta),
            (
                "herramientas",
                self.requiere_herramientas.is_subset(&herramientas),
            ),
            ("evidencia", evidencia),
            ("hito", !self.requiere_hito || hitos > 0),
        ]
        .into_iter()
        .filter(|(_, cumple)| !cumple)
        .map(|(nombre, _)| nombre.to_owned())
        .collect::<Vec<_>>();
        let acierto = criterios_incumplidos.is_empty();
        let max_entrada_tokens = db
            .recientes_tarea(&tarea.id, "decision", self.pasos as usize)?
            .into_iter()
            .filter_map(|e| {
                let decision: Value = serde_json::from_str(&e.contenido).ok()?;
                decision.pointer("/ajuste_modelo/entrada_tokens")?.as_u64()
            })
            .max();
        let errores_motor = db.recientes_tarea(&tarea.id, "error_motor", self.pasos as usize)?;
        ensure!(
            !errores_motor
                .iter()
                .any(|e| e.contenido.starts_with("verificación del GGUF:")),
            "el artefacto servido no se pudo comprobar durante la evaluación"
        );
        let error_motor = !errores_motor.is_empty();
        let estado = match tarea.estado.as_str() {
            "activa" | "en_cola" if Instant::now() >= fin => "plazo".into(),
            _ => tarea.estado,
        };
        let motivo = if completa {
            None
        } else if estado == "plazo" {
            Some("se agotó el plazo total del caso".into())
        } else {
            tarea
                .resultado
                .map(|r| crate::tipos::cortar(&r, 320).to_owned())
        };
        Ok(ResultadoCasoWorker {
            acierto,
            estado,
            pasos: tarea.paso,
            hitos,
            reaperturas,
            herramientas,
            error_motor,
            criterios_incumplidos,
            max_entrada_tokens,
            motivo,
        })
    }
}

#[derive(Clone)]
struct MotorFijo(Arc<dyn Motor>);

impl FabricaMotores for MotorFijo {
    fn crear(&self, _: &MotorConfig) -> Result<Box<dyn Motor>> {
        Ok(Box::new(self.clone()))
    }
}

impl Motor for MotorFijo {
    fn responder<'a>(&'a self, s: Solicitud<'a>) -> Futuro<'a, String> {
        self.0.responder(s)
    }
    fn ventana(&self, plazo: Duration) -> Futuro<'_, Option<Ventana>> {
        self.0.ventana(plazo)
    }
    fn artefacto_servido(&self, plazo: Duration) -> Futuro<'_, Option<ArtefactoServido>> {
        self.0.artefacto_servido(plazo)
    }
    fn contar<'a>(&'a self, entrada: Entrada<'a>, plazo: Duration) -> Futuro<'a, Option<u32>> {
        self.0.contar(entrada, plazo)
    }
    fn responder_acotado<'a>(
        &'a self,
        s: Solicitud<'a>,
        salida: u32,
    ) -> Futuro<'a, RespuestaAcotada> {
        self.0.responder_acotado(s, salida)
    }
}
