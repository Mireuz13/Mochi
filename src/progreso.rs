use crate::{persistencia::Almacen, tipos::Evento};
use anyhow::Result;
use serde::Serialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const MAX_INTENTOS_SIN_AVANCE: u8 = 2;
/// Máximo de consultas simultáneas en vuelo en `progreso::elegir` (L2: evita fuga de hilos huérfanos).
const MAX_RUTA_EN_VUELO: usize = 2;
static RUTA_EN_VUELO: AtomicUsize = AtomicUsize::new(0);

struct CupoRuta(&'static AtomicUsize);

impl CupoRuta {
    fn reservar(contador: &'static AtomicUsize) -> Option<Self> {
        let mut actual = contador.load(Ordering::Acquire);
        loop {
            if actual >= MAX_RUTA_EN_VUELO {
                return None;
            }
            match contador.compare_exchange_weak(
                actual,
                actual + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self(contador)),
                Err(nuevo) => actual = nuevo,
            }
        }
    }
}

impl Drop for CupoRuta {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Estado {
    Inicio,
    Avance,
    Error,
    SinEvidenciaNueva,
    BusquedaEstancada,
}

#[derive(Debug, Clone, Serialize)]
pub struct Progreso {
    pub estado: Estado,
    pub evento: Option<i64>,
    pub busqueda: Option<&'static str>,
    pub intentos_sin_avance: u8,
    pub intentos_bloqueados: u8,
    pub busquedas_bloqueadas: Vec<&'static str>,
    pub fuentes: Vec<i64>,
}

#[derive(Default)]
struct Racha {
    sin_avance: u8,
    bloqueos: u8,
    ultimo: i64,
    fuentes: Vec<i64>,
    textos: HashSet<String>,
}

impl Racha {
    fn anotar(&mut self, nombre: &str, id: i64, datos: &Value) -> bool {
        self.ultimo = id;
        if datos["motivo"] == "busqueda_estancada" {
            self.bloqueos += 1;
            return false;
        }
        // K3: quitar las notas `[harness] ... evento #<id>` antes de comparar o extraer fuentes,
        // para que GuardiaRepeticionSalida no haga única cada repetición y resetee `sin_avance`.
        let texto =
            crate::trabajador::sin_notas(datos["salida"].as_str().unwrap_or_default()).trim();
        let ids = fuentes_de_busqueda(datos, nombre, texto);
        let antes = self.fuentes.len();
        let nueva = if ids.is_empty() {
            !texto.is_empty() && texto != "(sin resultados)" && self.textos.insert(texto.to_owned())
        } else {
            for id in ids {
                if !self.fuentes.contains(&id) {
                    self.fuentes.push(id);
                }
            }
            self.fuentes.len() > antes
        };
        if !nueva {
            self.sin_avance += 1;
        }
        nueva
    }

    fn bloqueada(&self) -> bool {
        self.sin_avance >= MAX_INTENTOS_SIN_AVANCE || self.bloqueos > 0
    }
}

impl Progreso {
    pub(crate) fn cargar(db: &Almacen, tarea: &str) -> Result<Self> {
        let ultimo = db.ultimo_paso(tarea)?;
        let ultimo = ultimo.as_ref();
        let mut progreso = Self {
            estado: match ultimo.map(|e| e.tipo.as_str()) {
                None => Estado::Inicio,
                Some(tipo) if tipo.starts_with("fallo_") || tipo == "error_motor" => Estado::Error,
                Some(_) => Estado::Avance,
            },
            evento: ultimo.map(|e| e.id),
            busqueda: None,
            intentos_sin_avance: 0,
            intentos_bloqueados: 0,
            busquedas_bloqueadas: Vec::new(),
            fuentes: Vec::new(),
        };
        let revisar =
            progreso.estado == Estado::Error || ultimo.and_then(registro_busqueda).is_some();
        if !revisar {
            return Ok(progreso);
        }
        let mut rachas: BTreeMap<_, Racha> = BTreeMap::new();
        for e in db.secuencia_busquedas(tarea)? {
            let Some((nombre, datos)) = registro_busqueda(&e) else {
                continue;
            };
            if rachas
                .entry(nombre)
                .or_default()
                .anotar(nombre, e.id, &datos)
            {
                for racha in rachas.values_mut() {
                    racha.sin_avance = 0;
                    racha.bloqueos = 0;
                }
            }
        }
        progreso.busquedas_bloqueadas = rachas
            .iter()
            .filter(|(_, r)| r.bloqueada())
            .map(|(n, _)| *n)
            .collect();
        if let Some(r) = rachas.get("buscar_memoria") {
            progreso.fuentes = r.fuentes.iter().rev().take(4).copied().collect();
        }
        if let Some((nombre, r)) = rachas
            .iter()
            .filter(|(_, r)| r.sin_avance > 0 || r.bloqueada())
            .max_by_key(|(_, r)| (r.bloqueada(), r.ultimo))
        {
            progreso.busqueda = Some(nombre);
            progreso.intentos_sin_avance = r.sin_avance;
            progreso.intentos_bloqueados = r.bloqueos;
            if r.bloqueada() {
                progreso.estado = Estado::BusquedaEstancada;
            } else if progreso.estado != Estado::Error {
                progreso.estado = Estado::SinEvidenciaNueva;
            }
        }
        Ok(progreso)
    }

    pub(crate) fn bloquea(&self, nombre: &str) -> bool {
        self.busquedas_bloqueadas.contains(&nombre)
    }

    pub(crate) fn minimo_razonamiento(&self) -> u8 {
        match self.estado {
            Estado::BusquedaEstancada if self.intentos_bloqueados >= 2 => 3,
            Estado::BusquedaEstancada | Estado::Error => 2,
            Estado::SinEvidenciaNueva => 1,
            _ => 0,
        }
    }

    pub(crate) fn condicion_selector(&self) -> &'static str {
        match self.estado {
            Estado::Inicio => "inicio",
            Estado::Avance => "ok",
            Estado::Error => "error",
            Estado::SinEvidenciaNueva => "búsqueda sin evidencia nueva",
            Estado::BusquedaEstancada => "búsqueda estancada, cambiar de fuente",
        }
    }
}

fn registro_busqueda(e: &Evento) -> Option<(&'static str, Value)> {
    if !matches!(e.tipo.as_str(), "herramienta" | "fallo_herramienta") {
        return None;
    }
    let datos: Value = serde_json::from_str(&e.contenido).ok()?;
    if e.tipo == "fallo_herramienta" && datos["motivo"] != "busqueda_estancada" {
        return None;
    }
    match datos["nombre"].as_str()? {
        "buscar_memoria" => Some(("buscar_memoria", datos)),
        "buscar" => Some(("buscar", datos)),
        _ => None,
    }
}

fn fuentes_de_busqueda(datos: &Value, nombre: &str, salida: &str) -> Vec<i64> {
    if nombre != "buscar_memoria" {
        return Vec::new();
    }
    if let Some(ids) = datos["fuentes"].as_array() {
        return ids.iter().filter_map(Value::as_i64).collect();
    }
    // Compatibilidad con resultados anteriores a la lista estructurada de fuentes.
    salida
        .lines()
        .filter_map(|s| s.strip_prefix('#')?.split_once(" [")?.0.parse().ok())
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Ruta {
    Seguir,
    Reformular,
    VerificarFuente,
    VerificarCierre,
    InspeccionarProyecto,
    Replanificar,
}

#[derive(Debug, Serialize)]
pub struct Dictamen {
    pub ruta: Ruta,
    pub fuente: &'static str,
    pub motivo: Option<&'static str>,
    pub tiempo_ms: u128,
}

pub(crate) struct OpcionesRuta {
    #[cfg(feature = "laya")]
    pub objetivo: String,
    pub progreso: Progreso,
    pub fuentes_disponibles: Vec<String>,
    pub cierre_pendiente: Vec<String>,
}

impl OpcionesRuta {
    pub fn permite(&self, ruta: Ruta) -> bool {
        match ruta {
            Ruta::Seguir => {
                self.cierre_pendiente.is_empty()
                    && matches!(self.progreso.estado, Estado::Inicio | Estado::Avance)
            }
            Ruta::Reformular => self.progreso.estado == Estado::SinEvidenciaNueva,
            Ruta::VerificarFuente => !self.fuentes_disponibles.is_empty(),
            Ruta::VerificarCierre => !self.cierre_pendiente.is_empty(),
            Ruta::InspeccionarProyecto | Ruta::Replanificar => true,
        }
    }

    fn respaldo(&self) -> Ruta {
        if !self.cierre_pendiente.is_empty() {
            return Ruta::VerificarCierre;
        }
        match self.progreso.estado {
            Estado::Inicio | Estado::Avance => Ruta::Seguir,
            _ if self.permite(Ruta::VerificarFuente) => Ruta::VerificarFuente,
            Estado::Error => Ruta::Replanificar,
            _ => Ruta::InspeccionarProyecto,
        }
    }
}

pub(crate) trait SelectorRuta: Send + Sync {
    fn elegir(&self, opciones: &OpcionesRuta) -> Option<Ruta>;
}

pub(crate) fn elegir(
    selector: Option<Arc<dyn SelectorRuta>>,
    opciones: OpcionesRuta,
    plazo: Duration,
) -> Dictamen {
    elegir_con_cupo(selector, opciones, plazo, &RUTA_EN_VUELO)
}

fn elegir_con_cupo(
    selector: Option<Arc<dyn SelectorRuta>>,
    opciones: OpcionesRuta,
    plazo: Duration,
    en_vuelo: &'static AtomicUsize,
) -> Dictamen {
    let inicio = Instant::now();
    let respaldo = opciones.respaldo();
    let Some(selector) = selector.filter(|_| respaldo != Ruta::Seguir) else {
        return Dictamen {
            ruta: respaldo,
            fuente: "reglas",
            motivo: None,
            tiempo_ms: 0,
        };
    };
    let Some(cupo) = CupoRuta::reservar(en_vuelo) else {
        return Dictamen {
            ruta: respaldo,
            fuente: "reglas_respaldo",
            motivo: Some("ejecutor_ruta_saturado"),
            tiempo_ms: inicio.elapsed().as_millis(),
        };
    };
    let opciones = Arc::new(opciones);
    let datos = opciones.clone();
    let (tx, rx) = mpsc::sync_channel(1);
    let resultado = std::thread::Builder::new()
        .name("laya-ruta".into())
        .spawn(move || {
            let ruta = selector.elegir(&datos);
            // Antes de responder: quien recibe puede volver a preguntar enseguida y encontraba el cupo aún tomado.
            drop(cupo);
            let _ = tx.send(ruta);
        });
    let respuesta = resultado
        .map_err(|_| "selector_indisponible")
        .and_then(|_| {
            rx.recv_timeout(plazo.saturating_sub(inicio.elapsed()))
                .map_err(|_| "plazo_ruta_vencido")
        });
    let (ruta, fuente, motivo) = match respuesta {
        Ok(Some(_)) if inicio.elapsed() > plazo => {
            (respaldo, "reglas_respaldo", Some("plazo_ruta_vencido"))
        }
        Ok(Some(ruta)) if opciones.permite(ruta) => (ruta, "laya_onnx", None),
        Ok(Some(_)) => (respaldo, "reglas_respaldo", Some("ruta_no_disponible")),
        Ok(None) => (respaldo, "reglas_respaldo", Some("selector_sin_confianza")),
        Err(motivo) => (respaldo, "reglas_respaldo", Some(motivo)),
    };
    Dictamen {
        ruta,
        fuente,
        motivo,
        tiempo_ms: inicio.elapsed().as_millis(),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    struct SelectorFijo(Ruta);

    impl SelectorRuta for SelectorFijo {
        fn elegir(&self, _: &OpcionesRuta) -> Option<Ruta> {
            Some(self.0)
        }
    }

    #[test]
    fn preguntar_seguido_no_encuentra_el_cupo_tomado() {
        static EN_VUELO: AtomicUsize = AtomicUsize::new(0);
        for _ in 0..300 {
            let opciones = OpcionesRuta {
                #[cfg(feature = "laya")]
                objetivo: "x".into(),
                progreso: Progreso {
                    estado: Estado::BusquedaEstancada,
                    evento: Some(2),
                    busqueda: Some("buscar_memoria"),
                    intentos_sin_avance: 2,
                    intentos_bloqueados: 0,
                    busquedas_bloqueadas: vec!["buscar_memoria"],
                    fuentes: Vec::new(),
                },
                fuentes_disponibles: Vec::new(),
                cierre_pendiente: Vec::new(),
            };
            let d = elegir_con_cupo(
                Some(Arc::new(SelectorFijo(Ruta::Replanificar))),
                opciones,
                Duration::from_secs(5),
                &EN_VUELO,
            );
            assert_eq!(d.motivo, None);
            assert_eq!(EN_VUELO.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn el_clasificador_no_rehabilita_una_busqueda_ni_inventa_fuentes() {
        // Cupo propio: con el global, otra prueba en paralelo podía dejarlo lleno.
        static EN_VUELO: AtomicUsize = AtomicUsize::new(0);
        let elegir = |s: Option<Arc<dyn SelectorRuta>>, o: OpcionesRuta, p: Duration| {
            elegir_con_cupo(s, o, p, &EN_VUELO)
        };
        let opciones = || OpcionesRuta {
            #[cfg(feature = "laya")]
            objetivo: "Verifica el registro".into(),
            progreso: Progreso {
                estado: Estado::BusquedaEstancada,
                evento: Some(2),
                busqueda: Some("buscar_memoria"),
                intentos_sin_avance: 2,
                intentos_bloqueados: 0,
                busquedas_bloqueadas: vec!["buscar_memoria"],
                fuentes: Vec::new(),
            },
            fuentes_disponibles: Vec::new(),
            cierre_pendiente: Vec::new(),
        };
        for prohibida in [Ruta::VerificarFuente, Ruta::Reformular] {
            let resultado = elegir(
                Some(Arc::new(SelectorFijo(prohibida))),
                opciones(),
                Duration::from_secs(1),
            );
            assert_eq!(resultado.ruta, Ruta::InspeccionarProyecto);
            assert_eq!(resultado.motivo, Some("ruta_no_disponible"));
        }
        let seleccionada = elegir(
            Some(Arc::new(SelectorFijo(Ruta::Replanificar))),
            opciones(),
            Duration::from_secs(1),
        );
        assert_eq!(seleccionada.ruta, Ruta::Replanificar);
        assert_eq!(seleccionada.motivo, None);

        let mut cierre = opciones();
        cierre
            .cierre_pendiente
            .push("falta comprobar el acta".into());
        let verificada = elegir(
            Some(Arc::new(SelectorFijo(Ruta::Seguir))),
            cierre,
            Duration::from_secs(1),
        );
        assert_eq!(verificada.ruta, Ruta::VerificarCierre);
        assert_eq!(verificada.motivo, Some("ruta_no_disponible"));
    }

    #[test]
    fn k3_racha_ignora_notas_harness_con_id_unico_al_detectar_estancamiento() {
        let mut r = Racha::default();
        let d1 = serde_json::json!({
            "salida": "(sin resultados)\n\n[harness] Esta llamada repitió evento #10"
        });
        let d2 = serde_json::json!({
            "salida": "(sin resultados)\n\n[harness] Esta llamada repitió evento #11"
        });
        assert!(!r.anotar("buscar", 10, &d1));
        assert!(!r.anotar("buscar", 11, &d2));
        assert!(
            r.bloqueada(),
            "K3: notas [harness] con distinto #<id> no deben resetear el estancamiento"
        );
    }

    #[test]
    fn l2_elegir_acota_hilos_en_vuelo_ante_selector_bloqueado() {
        struct SelectorLento;
        impl SelectorRuta for SelectorLento {
            fn elegir(&self, _: &OpcionesRuta) -> Option<Ruta> {
                std::thread::sleep(Duration::from_millis(180));
                Some(Ruta::Replanificar)
            }
        }
        let mk = || OpcionesRuta {
            #[cfg(feature = "laya")]
            objetivo: "probar limite".into(),
            progreso: Progreso {
                estado: Estado::Error,
                evento: Some(1),
                busqueda: None,
                intentos_sin_avance: 0,
                intentos_bloqueados: 0,
                busquedas_bloqueadas: Vec::new(),
                fuentes: Vec::new(),
            },
            fuentes_disponibles: Vec::new(),
            cierre_pendiente: Vec::new(),
        };
        static EN_VUELO_PRUEBA: AtomicUsize = AtomicUsize::new(0);
        let sel: Arc<dyn SelectorRuta> = Arc::new(SelectorLento);
        // Ocupa los 2 cupos con consultas que vencen su plazo de 15 ms.
        let d1 = elegir_con_cupo(
            Some(sel.clone()),
            mk(),
            Duration::from_millis(15),
            &EN_VUELO_PRUEBA,
        );
        let d2 = elegir_con_cupo(
            Some(sel.clone()),
            mk(),
            Duration::from_millis(15),
            &EN_VUELO_PRUEBA,
        );
        assert_eq!(d1.motivo, Some("plazo_ruta_vencido"));
        assert_eq!(d2.motivo, Some("plazo_ruta_vencido"));
        // La 3.ª llamada inmediata debe degradar por saturación sin lanzar un 3.er hilo huérfano.
        let d3 = elegir_con_cupo(Some(sel), mk(), Duration::from_millis(15), &EN_VUELO_PRUEBA);
        assert_eq!(d3.fuente, "reglas_respaldo");
        assert_eq!(d3.motivo, Some("ejecutor_ruta_saturado"));
        // Esperar a que los 2 hilos liberen sus cupos RAII y verificar contador de vuelta en 0.
        std::thread::sleep(Duration::from_millis(220));
        assert_eq!(EN_VUELO_PRUEBA.load(Ordering::Acquire), 0);
    }
}
