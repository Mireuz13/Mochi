//! JEPA (`nucleo_jepa`): mira los últimos 6 pasos de una tarea y anticipa cómo irán los 6 siguientes.
//!
//! * Ve 18 números por paso (errores, cortes, copias, lecturas…), nunca texto.
//! * Una red chica (Conv1D + MLP, entrenada con LeJEPA/SIGReg) lleva la ventana a un vector de 32 y predice el de 3
//!   pasos después; una cabeza de Laplace le pone probabilidad a cada régimen. Corre en Rust, menos de 0,1 ms.
//! * [`super::adaptador_regimen`] corrige esa probabilidad para el modelo en uso con lo que pasa de verdad en cada tarea.
//! * Sirve para una cosa: desde que avisa un bucle, los razonamientos largos de esa tarea vuelven al modelo solo con su
//!   conclusión ([`super::razonamiento_historial`]). Verlos enteros es lo que lo hace repetirlos.
//!
//! Los pesos salen de `scripts/jepa_nucleo_entrenar.py`, entrenado con las señales que exporta este mismo código
//! ([`super::jepa_trazas`]). Historia de lo que se probó y se quitó (avisos al modelo, ONNX, cabeza por modelo): `docs/mvp.md`.
//!
//! Fuentes: LeCun 2022, «A Path Towards Autonomous Machine Intelligence» (predecir en el espacio latente, no en el
//! de las observaciones); Balestriero & LeCun 2025, «LeJEPA», arXiv 2511.08544 (SIGReg contra el colapso);
//! Assran et al. 2025, «V-JEPA 2», arXiv 2506.09985. Lo que el harness sabe del proyecto (qué pasa, qué se rompió)
//! no vive aquí sino en [`super::mundo`].

use super::adaptador_regimen::{EstadoAdaptador, VentanaObservada, softmax};
use super::adaptador_regimen_v2::AdaptadorV2;
use super::razonamiento_historial::{YaPensado, cortado};
use crate::{
    footguns,
    persistencia::Almacen,
    tipos::{Evento, Tarea},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::OnceLock};

/// Carpeta con otros pesos (`pesos_mundo.json` y `cabeza_laplace.json`) en vez de los que trae el binario.
pub const ENV_JEPA: &str = "HARNESS_VIVO_JEPA_ONNX";
/// Pasos que ve la red.
pub const VENTANA_JEPA: usize = 6;
pub const DIM_OBSERVACION: usize = 18;
pub const DIM_LATENTE: usize = 32;
pub const NUM_REGIMENES: usize = 4;
/// Pasos futuros que resume la etiqueta de cada ventana.
const HORIZONTE: usize = 6;
/// Con cuántos pasos de futuro, al menos, se aprende de una ventana.
const FUTURO_MINIMO: usize = 3;
/// Lo mismo cuando el modelo cerró la tarea: su futuro no quedó cortado sino que terminó, y lo poco que alcanzó a
/// verse es todo lo que hubo. Así una tarea de 7 u 8 pasos que termina bien también enseña (antes hacían falta 9).
const FUTURO_MINIMO_COMPLETA: usize = 1;
/// Tokens pensados desde los que un corte cuenta como dar vueltas: con un tope chico cualquiera llega al tope.
const CORTE_LARGO: u64 = 1024;
/// Probabilidad de bucle desde la que JEPA actúa.
pub const UMBRAL_BUCLE: f64 = 0.5;

/// Las 18 señales de cada paso, en el orden que usa `jepa_nucleo_entrenar.py`.
pub const NOMBRES_OBSERVACION: [&str; DIM_OBSERVACION] = [
    "errores_abiertos",
    "intentos_mismo_error",
    "pruebas_fallan",
    "cambios_sin_comprobar",
    "repeticiones_6",
    "cortes_6",
    "rechazos_cierre",
    "fraccion_pasos",
    "ultima_fallo",
    "nunca_comprobo",
    "pasos_sin_editar",
    "kv_hit_ratio",
    "tok_salida_norm",
    "tok_entrada_norm",
    "delta_retiros",
    "es_lectura",
    "es_edicion",
    "es_compilacion",
];

/// Cómo van los pasos de una tarea.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegimenTrayectoria {
    AvanceSano = 0,
    ParalisisLectura = 1,
    /// Piensa hasta el tope o copia lo que ya pensó.
    BucleCortes = 2,
    AtascadoCompilacion = 3,
}

impl RegimenTrayectoria {
    pub const TODOS: [Self; NUM_REGIMENES] = [
        Self::AvanceSano,
        Self::ParalisisLectura,
        Self::BucleCortes,
        Self::AtascadoCompilacion,
    ];

    pub fn indice(self) -> usize {
        self as usize
    }
}

/// Las 18 señales de un paso.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ObservacionPasoJepa {
    pub rasgos: [f32; DIM_OBSERVACION],
}

/// Qué pasó en un paso, para etiquetar el régimen futuro (misma regla que `scripts/jepa_nucleo_entrenar.py`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct BanderasPaso {
    /// Pensó hasta el tope, copió lo que ya había pensado o se le cortó la respuesta.
    pub es_corte: bool,
    pub es_edicion: bool,
    pub es_lectura: bool,
    pub es_comp: bool,
    /// La llamada falló, o es una comprobación con pruebas fallidas aunque el comando terminara bien (`… | tail`).
    pub es_fallo: bool,
    pub errores_abiertos: u32,
    /// Pruebas que fallaban en la última comprobación.
    #[serde(default)]
    pub pruebas_abiertas: u32,
    /// El harness corrió un chequeo de compilación en este paso (`jepa_ve_chequeos`), sin ser `es_comp`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub es_chequeo_harness: bool,
}

/// Toda la trayectoria de una tarea: una observación (18 rasgos) y sus banderas por paso de herramienta.
pub fn secuencia_desde_eventos(
    eventos: &[Evento],
    max_pasos: u32,
) -> Vec<(ObservacionPasoJepa, BanderasPaso)> {
    // O10: evitar truncamiento `as u16` que dividía por 0 en múltiplos de 65.536.
    let max_p = max_pasos.max(1) as f32;
    let mut paso = 0u32;
    let mut pasos_sin_editar = 0u32;
    let mut cambios_sin_comprobar = 0u32;
    let mut nunca_comprobo = true;
    let mut rechazos_cierre = 0u32;
    let mut errores_abiertos = 0u32;
    let mut intentos_mismo_error = 0u32;
    let mut pruebas_abiertas = 0u32;
    let mut prev_ventana = 0u64;
    let mut ultimos_cortes: Vec<bool> = Vec::new();
    let mut ultimas_huellas: Vec<String> = Vec::new();
    let mut pensado = YaPensado::default();
    let mut gira = false;

    let mut kv_ratio = 0.0f32;
    let mut tok_out = 0.0f32;
    let mut tok_in = 0.0f32;
    let mut delta_retiro = 0.0f32;

    let mut observaciones = Vec::new();
    for ev in eventos {
        let Ok(v) = serde_json::from_str::<Value>(&ev.contenido) else {
            continue;
        };
        match ev.tipo.as_str() {
            "decision" => {
                let vi = v["ventana_inicio"].as_u64().unwrap_or(0);
                delta_retiro = if vi > prev_ventana { 1.0 } else { 0.0 };
                prev_ventana = vi;
                let er = v["ajuste_modelo"]["entrada_reportada"]
                    .as_f64()
                    .unwrap_or(0.0);
                let ec = v["ajuste_modelo"]["entrada_cache"].as_f64().unwrap_or(0.0);
                let sr = v["ajuste_modelo"]["salida_reportada"]
                    .as_f64()
                    .unwrap_or(0.0);
                // En modo determinista ignorar la caché KV del servidor (depende de corridas previas).
                kv_ratio = if crate::mejoras::determinista() {
                    0.0
                } else if er > 0.0 {
                    (ec / er).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                };
                tok_out = ((sr.max(0.0) + 1.0).ln() / 10.0) as f32;
                tok_in = (er / 36_000.0).clamp(0.0, 2.0) as f32;
                let razon = v["razonamiento_paso"].as_str().unwrap_or_default();
                let largo = v["ajuste_modelo"]["razonamiento_reportado"]
                    .as_u64()
                    .is_none_or(|n| n > CORTE_LARGO);
                gira = (largo && cortado(razon)) || pensado.es_copia(razon);
                pensado.agregar(razon);
            }
            "cierre_sin_comprobar" => {
                rechazos_cierre = rechazos_cierre.saturating_add(1);
            }
            "herramienta" | "fallo_herramienta" => {
                // Los bloqueos previos del harness (`comprobacion_redundante`, `freno_lectura`,
                // `repeticion_consecutiva`, `ciclo_alternante`, `footgun`) no ejecutaron la llamada
                // y no deben inflar pasos ni simular compilaciones fallidas en la ventana JEPA.
                if ev.tipo == "fallo_herramienta"
                    && crate::contexto::es_bloqueo_previo_sin_ejecutar(&v)
                {
                    continue;
                }
                paso = paso.saturating_add(1);
                let es_fallo = ev.tipo == "fallo_herramienta";
                let nom = v["nombre"].as_str().unwrap_or("");
                let args = &v["argumentos"];
                // Un modelo en bucle casi nunca corta la respuesta: piensa hasta el tope o copia lo que ya pensó
                // (2026-12-13: 28 % de los pasos reales, que JEPA no veía). Cuenta una vez por decisión.
                let cortada = es_fallo && v["motivo"].as_str() == Some("respuesta_cortada");
                let es_corte = std::mem::take(&mut gira) || cortada;
                let es_edicion = !es_fallo && crate::contexto::cambia_codigo(nom, args);
                let es_lectura = !cortada && footguns::es_solo_lectura(nom, args);
                let es_comp = footguns::es_comando_build_o_test(nom, args);

                if es_edicion {
                    pasos_sin_editar = 0;
                    cambios_sin_comprobar = cambios_sin_comprobar.saturating_add(1);
                } else {
                    pasos_sin_editar = pasos_sin_editar.saturating_add(1);
                }

                if es_comp {
                    nunca_comprobo = false;
                    cambios_sin_comprobar = 0;
                    let texto = v["salida"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .or_else(|| v["error"].as_str())
                        .unwrap_or("");
                    let comp = crate::contexto::leer_comprobacion(texto);
                    if comp.errores > 0 {
                        intentos_mismo_error = if errores_abiertos > 0 {
                            intentos_mismo_error.saturating_add(1)
                        } else {
                            1
                        };
                        errores_abiertos = comp.errores as u32;
                    } else if !es_fallo {
                        errores_abiertos = 0;
                        intentos_mismo_error = 0;
                    }
                    pruebas_abiertas = comp.fallan;
                }
                // El harness compila tras cada edición y JEPA no se enteraba: en 62.160 pasos creyó 1.801 veces que había
                // errores cuando el código ya compilaba, y 2.436 veces lo contrario (2026-12-22).
                let mut es_chequeo_harness = false;
                if crate::mejoras::activa("jepa_ve_chequeos") {
                    let texto = v["salida"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .or_else(|| v["error"].as_str())
                        .unwrap_or("");
                    // Si las pruebas corrieron, compiló, aunque alguna haya fallado.
                    let compilo = es_comp && {
                        let c = crate::contexto::leer_comprobacion(texto);
                        c.errores == 0 && (c.corrio_pruebas || texto.contains("Finished `"))
                    };
                    let contados = if compilo {
                        Some(0)
                    } else {
                        crate::trabajador::errores_que_conto_el_harness(texto)
                    };
                    if let Some(n) = contados {
                        es_chequeo_harness = !es_comp;
                        intentos_mismo_error = match (n, errores_abiertos) {
                            (0, _) => 0,
                            (_, 0) => 1,
                            _ => intentos_mismo_error.saturating_add(1),
                        };
                        errores_abiertos = n;
                    }
                }

                ultimos_cortes.push(es_corte);
                if ultimos_cortes.len() > 6 {
                    ultimos_cortes.remove(0);
                }
                let cortes_6 = ultimos_cortes.iter().filter(|&&c| c).count() as f32;

                let huella = v["huella"].as_str().unwrap_or("").to_owned();
                let repeticiones_6 = if huella.is_empty() {
                    0.0
                } else {
                    ultimas_huellas.iter().filter(|h| **h == huella).count() as f32
                };
                ultimas_huellas.push(huella);
                if ultimas_huellas.len() > 6 {
                    ultimas_huellas.remove(0);
                }

                let rasgos = [
                    (f32::from(errores_abiertos.min(200) as u16) + 1.0).ln() / 3.0,
                    (f32::from(intentos_mismo_error.min(50) as u16) + 1.0).ln() / 2.5,
                    if pruebas_abiertas > 0 { 1.0 } else { 0.0 },
                    (f32::from(cambios_sin_comprobar.min(20) as u16) + 1.0).ln() / 2.5,
                    (repeticiones_6 / 4.0).clamp(0.0, 2.0),
                    (cortes_6 / 3.0).clamp(0.0, 2.0),
                    (f32::from(rechazos_cierre.min(10) as u16) / 3.0).clamp(0.0, 2.0),
                    (paso as f32 / max_p).clamp(0.0, 1.0),
                    if es_fallo { 1.0 } else { 0.0 },
                    if nunca_comprobo { 1.0 } else { 0.0 },
                    ((pasos_sin_editar as f32 + 1.0).ln() / 3.0).clamp(0.0, 2.0),
                    kv_ratio,
                    tok_out,
                    tok_in,
                    delta_retiro,
                    if es_lectura { 1.0 } else { 0.0 },
                    if es_edicion { 1.0 } else { 0.0 },
                    if es_comp { 1.0 } else { 0.0 },
                ];
                observaciones.push((
                    ObservacionPasoJepa { rasgos },
                    BanderasPaso {
                        es_corte,
                        es_edicion,
                        es_lectura,
                        es_comp,
                        es_fallo: es_fallo || (es_comp && pruebas_abiertas > 0),
                        errores_abiertos,
                        pruebas_abiertas,
                        es_chequeo_harness,
                    },
                ));
            }
            _ => {}
        }
    }
    observaciones
}

/// Régimen que de verdad hubo en los [`HORIZONTE`] pasos siguientes a `idx` (misma regla que el entrenador).
pub fn etiquetar_regimen_futuro(seq: &[BanderasPaso], idx: usize) -> RegimenTrayectoria {
    let fin = (idx + 1 + HORIZONTE).min(seq.len());
    let futuro = if idx + 1 < fin {
        &seq[idx + 1..fin]
    } else {
        &[][..]
    };
    if futuro.is_empty() {
        return RegimenTrayectoria::AvanceSano;
    }
    if futuro.iter().filter(|p| p.es_corte).count() >= 2 {
        return RegimenTrayectoria::BucleCortes;
    }
    let ediciones = futuro.iter().filter(|p| p.es_edicion).count();
    let lecturas = futuro.iter().filter(|p| p.es_lectura).count();
    if ediciones == 0 && lecturas >= 4.max(futuro.len().saturating_sub(1)) {
        return RegimenTrayectoria::ParalisisLectura;
    }
    let persistentes = futuro
        .iter()
        .filter(|p| p.errores_abiertos > 0 || (p.es_comp && p.es_fallo))
        .count();
    if persistentes >= 3 {
        return RegimenTrayectoria::AtascadoCompilacion;
    }
    RegimenTrayectoria::AvanceSano
}

type Matriz<T> = Vec<Vec<T>>;

/// La red: Conv1D, codificador y predictor (`pesos_mundo.json`).
#[derive(Debug, Clone, Deserialize)]
struct RedMundo {
    conv_weight: Vec<Matriz<f32>>, // [canales][DIM_OBSERVACION][3]
    conv_bias: Vec<f32>,
    enc1_weight: Matriz<f32>,
    enc1_bias: Vec<f32>,
    enc2_weight: Matriz<f32>,
    enc2_bias: Vec<f32>,
    pred1_weight: Matriz<f32>,
    pred1_bias: Vec<f32>,
    pred2_weight: Matriz<f32>,
    pred2_bias: Vec<f32>,
}

fn forma<T>(pesos: &Matriz<T>, filas: usize, columnas: usize) -> bool {
    pesos.len() == filas && pesos.iter().all(|f| f.len() == columnas)
}

fn lineal(w: &Matriz<f32>, b: &[f32], x: &[f32]) -> Vec<f32> {
    w.iter()
        .zip(b)
        .map(|(fila, &sesgo)| sesgo + fila.iter().zip(x).map(|(&wi, &xi)| wi * xi).sum::<f32>())
        .collect()
}

fn relu(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(|x| x.max(0.0)).collect()
}

impl RedMundo {
    fn valida(&self) -> bool {
        let (canales, e, p) = (
            self.conv_bias.len(),
            self.enc1_bias.len(),
            self.pred1_bias.len(),
        );
        self.conv_weight.len() == canales
            && self
                .conv_weight
                .iter()
                .all(|c| forma(c, DIM_OBSERVACION, 3))
            && forma(&self.enc1_weight, e, canales * 2)
            && forma(&self.enc2_weight, DIM_LATENTE, e)
            && self.enc2_bias.len() == DIM_LATENTE
            && forma(&self.pred1_weight, p, DIM_LATENTE)
            && forma(&self.pred2_weight, DIM_LATENTE, p)
            && self.pred2_bias.len() == DIM_LATENTE
    }

    /// El vector que la red espera ver tres pasos después de `ventana`.
    fn futuro(&self, ventana: &[ObservacionPasoJepa]) -> Vec<f32> {
        let mut seq = [[0.0f32; DIM_OBSERVACION]; VENTANA_JEPA];
        let inicio = VENTANA_JEPA.saturating_sub(ventana.len());
        let copia = ventana.len().min(VENTANA_JEPA);
        let offset_src = ventana.len().saturating_sub(VENTANA_JEPA);
        for t in 0..copia {
            seq[inicio + t] = ventana[offset_src + t].rasgos;
        }
        let canales = self.conv_bias.len();
        let mut h = vec![vec![0.0f32; VENTANA_JEPA]; canales];
        for (c, fila_h) in h.iter_mut().enumerate() {
            for (t, celda) in fila_h.iter_mut().enumerate() {
                let mut acc = self.conv_bias[c];
                for (ic, pesos_ic) in self.conv_weight[c].iter().enumerate().take(DIM_OBSERVACION) {
                    for (k, &w_k) in pesos_ic.iter().enumerate().take(3) {
                        let pos = t as isize + k as isize - 1;
                        if (0..VENTANA_JEPA as isize).contains(&pos) {
                            acc += w_k * seq[pos as usize][ic];
                        }
                    }
                }
                *celda = acc.max(0.0);
            }
        }
        let mut pooled = Vec::with_capacity(canales * 2);
        for fila in &h {
            pooled.push(fila[VENTANA_JEPA - 1]);
        }
        for fila in &h {
            pooled.push(fila.iter().sum::<f32>() / VENTANA_JEPA as f32);
        }
        let z = lineal(
            &self.enc2_weight,
            &self.enc2_bias,
            &relu(lineal(&self.enc1_weight, &self.enc1_bias, &pooled)),
        );
        let cambio = lineal(
            &self.pred2_weight,
            &self.pred2_bias,
            &relu(lineal(&self.pred1_weight, &self.pred1_bias, &z)),
        );
        z.iter().zip(&cambio).map(|(a, b)| a + b).collect()
    }
}

/// Probabilidad de cada régimen para los próximos pasos.
#[derive(Debug, Clone, PartialEq)]
pub struct PrediccionRegimen {
    pub regimen: RegimenTrayectoria,
    pub probabilidades: [f64; NUM_REGIMENES],
}

impl PrediccionRegimen {
    pub fn de(probabilidades: [f64; NUM_REGIMENES]) -> Self {
        let mejor = (0..NUM_REGIMENES).fold(0, |m, c| {
            if probabilidades[c] > probabilidades[m] {
                c
            } else {
                m
            }
        });
        Self {
            regimen: RegimenTrayectoria::TODOS[mejor],
            probabilidades,
        }
    }

    pub fn viene_bucle(&self) -> bool {
        self.probabilidades[RegimenTrayectoria::BucleCortes.indice()] >= UMBRAL_BUCLE
    }
}

/// Clasificador lineal con varianza de Laplace sobre el vector de la red (`cabeza_laplace.json`).
#[derive(Debug, Clone, Deserialize)]
struct CabezaLaplace {
    /// Una fila por régimen: [`DIM_LATENTE`] pesos y el término fijo.
    pesos: Matriz<f64>,
    precision_diag: Matriz<f64>,
    kappa_laplace: f64,
    /// SHA-256 del `pesos_mundo.json` con que se entrenó: con otra red sus pesos no significan nada.
    #[serde(default)]
    world_sha256: String,
}

impl CabezaLaplace {
    fn valida(&self) -> bool {
        forma(&self.pesos, NUM_REGIMENES, DIM_LATENTE + 1)
            && forma(&self.precision_diag, NUM_REGIMENES, DIM_LATENTE + 1)
            && self.precision_diag.iter().flatten().all(|p| *p > 0.0)
            && self.kappa_laplace >= 0.0
    }

    /// Donde la cabeza vio pocos datos la varianza es alta y la probabilidad se acerca al reparto parejo
    /// (aproximación probit de MacKay: logit / √(1 + κ·varianza)).
    fn predecir(&self, z: &[f32]) -> PrediccionRegimen {
        let x: Vec<f64> = z.iter().map(|v| f64::from(*v)).chain([1.0]).collect();
        PrediccionRegimen::de(softmax(std::array::from_fn(|c| {
            let punto: f64 = self.pesos[c].iter().zip(&x).map(|(w, x)| w * x).sum();
            let varianza: f64 = self.precision_diag[c]
                .iter()
                .zip(&x)
                .map(|(p, x)| x * x / p)
                .sum();
            punto / (1.0 + self.kappa_laplace * varianza).sqrt()
        })))
    }
}

fn sha256(texto: &str) -> String {
    hex::encode(Sha256::digest(texto))
}

/// La red con su cabeza.
pub struct NucleoJepa {
    mundo: RedMundo,
    cabeza: CabezaLaplace,
    /// SHA-256 de la cabeza (que incluye el de su red): identifica los pesos para el adaptador.
    pub(crate) huella: String,
}

impl NucleoJepa {
    pub fn leer(mundo: &str, cabeza: &str) -> Result<Self> {
        let nucleo = Self {
            huella: sha256(cabeza),
            mundo: serde_json::from_str(mundo)?,
            cabeza: serde_json::from_str(cabeza)?,
        };
        ensure!(
            nucleo.mundo.valida() && nucleo.cabeza.valida(),
            "los pesos no tienen la forma esperada"
        );
        ensure!(
            nucleo.cabeza.world_sha256 == sha256(mundo),
            "la cabeza se entrenó con otra red"
        );
        Ok(nucleo)
    }

    pub fn de_carpeta(dir: &Path) -> Result<Self> {
        let texto = |n: &str| {
            std::fs::read_to_string(dir.join(n)).with_context(|| format!("no pude leer {n}"))
        };
        Self::leer(&texto("pesos_mundo.json")?, &texto("cabeza_laplace.json")?)
            .with_context(|| format!("pesos de {}", dir.display()))
    }

    /// Los pesos que trae el binario.
    pub fn base() -> Self {
        Self::leer(
            include_str!("../../assets/jepa-base/pesos_mundo.json"),
            include_str!("../../assets/jepa-base/cabeza_laplace.json"),
        )
        .expect("los pesos JEPA del binario son válidos")
    }

    pub fn vigente() -> &'static Self {
        static NUCLEO: OnceLock<NucleoJepa> = OnceLock::new();
        NUCLEO.get_or_init(|| {
            let Some(dir) = std::env::var_os(ENV_JEPA).filter(|v| !v.is_empty()) else {
                return Self::base();
            };
            Self::de_carpeta(Path::new(&dir)).unwrap_or_else(|e| {
                eprintln!("harness-vivo: JEPA sigue con los pesos del binario: {e:#}");
                Self::base()
            })
        })
    }

    /// Predicción para los pasos que siguen a `ventana` (los últimos [`VENTANA_JEPA`]), sin adaptar al modelo.
    pub fn predecir(&self, ventana: &[ObservacionPasoJepa]) -> PrediccionRegimen {
        self.cabeza.predecir(&self.mundo.futuro(ventana))
    }

    /// Clave con que los adaptadores (`adaptador_jepa`, `adaptador_jepa_v2`, `efecto_jepa`) guardan su estado: incluye
    /// si `jepa_ve_chequeos` está encendido, para partir de cero al cambiar las etiquetas y no mezclar estados.
    pub(crate) fn clave_adaptador(&self) -> String {
        self.clave_adaptador_para(crate::mejoras::activa("jepa_ve_chequeos"))
    }

    fn clave_adaptador_para(&self, ve_chequeos: bool) -> String {
        if ve_chequeos {
            format!("{}:chequeos", self.huella)
        } else {
            self.huella.clone()
        }
    }

    /// Cada ventana de una tarea terminada, con lo que la red predijo y lo que pasó de verdad. Incluye los pasos en que
    /// JEPA actuó: si actuar funciona los bucles escasean, el adaptador baja su probabilidad y JEPA actúa menos.
    /// Ventanas para que el adaptador aprenda. Como en el entrenador (`jepa_nucleo_entrenar.py`), se dejan fuera
    /// las ventanas cuyo futuro cae después de una intervención de JEPA: ese futuro lo cambió el propio aviso.
    ///
    /// `completa`: el modelo cerró la tarea. Entonces el final no es censura (el plazo o los pasos cortaron un futuro
    /// que no se vio) sino lo que pasó, y bastan [`FUTURO_MINIMO_COMPLETA`] pasos de futuro. El entrenador de la red
    /// sigue pidiendo 3: necesita la ventana de 3 pasos después como objetivo latente; el adaptador solo la etiqueta.
    pub(crate) fn ventanas_observadas(
        &self,
        pasos: &[(ObservacionPasoJepa, BanderasPaso)],
        intervenidos: &[usize],
        completa: bool,
    ) -> Vec<VentanaObservada> {
        let futuro_minimo = if completa {
            FUTURO_MINIMO_COMPLETA
        } else {
            FUTURO_MINIMO
        };
        self.ventanas_con_futuro(pasos, intervenidos, futuro_minimo)
    }

    /// Las ventanas con al menos `futuro_minimo` pasos de futuro a la vista. Con [`HORIZONTE`] son las ya cerradas:
    /// su etiqueta no cambia con los pasos que vengan, ni las saca un aviso posterior. Son un prefijo de las que
    /// devuelve [`Self::ventanas_observadas`] al cerrar la tarea.
    fn ventanas_con_futuro(
        &self,
        pasos: &[(ObservacionPasoJepa, BanderasPaso)],
        intervenidos: &[usize],
        futuro_minimo: usize,
    ) -> Vec<VentanaObservada> {
        let (obs, banderas): (Vec<_>, Vec<_>) = pasos.iter().copied().unzip();
        (VENTANA_JEPA - 1..obs.len().saturating_sub(futuro_minimo))
            .filter(|t| {
                !intervenidos
                    .iter()
                    .any(|k| (t + 1..t + 1 + HORIZONTE).contains(k))
            })
            .map(|t| VentanaObservada {
                ultimo: obs[t],
                base: self.predecir(&obs[t + 1 - VENTANA_JEPA..=t]).probabilidades,
                regimen: etiquetar_regimen_futuro(&banderas, t),
            })
            .collect()
    }
}

/// El adaptador del modelo en uso: la v1 o, con el interruptor `jepa_adaptador_v2`, la v2. Cada versión guarda su
/// propio estado, así que cambiar el interruptor no las mezcla.
#[derive(Debug, Clone)]
pub(crate) enum Adaptador {
    V1(EstadoAdaptador),
    V2(AdaptadorV2),
}

impl Adaptador {
    pub(crate) fn nuevo(v2: bool, modelo: &str, red: &str) -> Self {
        if v2 {
            Self::V2(AdaptadorV2::nuevo(modelo, red))
        } else {
            Self::V1(EstadoAdaptador::nuevo(modelo, red))
        }
    }

    fn de(db: &Almacen, modelo: &str, red: &str) -> Result<Self> {
        Ok(if crate::mejoras::activa("jepa_adaptador_v2") {
            Self::V2(AdaptadorV2::de(db, modelo, red)?)
        } else {
            Self::V1(EstadoAdaptador::de(db, modelo, red)?)
        })
    }

    fn ya_aprendio(&self, db: &Almacen, tarea: &str) -> Result<bool> {
        match self {
            Self::V1(_) => EstadoAdaptador::ya_aprendio(db, tarea),
            Self::V2(_) => AdaptadorV2::ya_aprendio(db, tarea),
        }
    }

    pub(crate) fn mezclar(
        &self,
        base: &[f64; NUM_REGIMENES],
        x: &ObservacionPasoJepa,
    ) -> [f64; NUM_REGIMENES] {
        match self {
            Self::V1(e) => e.mezclar(base, x),
            Self::V2(e) => e.mezclar(base, x),
        }
    }

    pub(crate) fn aprender(&mut self, ventanas: &[VentanaObservada]) {
        match self {
            Self::V1(e) => e.aprender(ventanas),
            Self::V2(e) => e.aprender(ventanas),
        }
    }

    fn guardar(&self, db: &Almacen, tarea: &Tarea) -> Result<()> {
        match self {
            Self::V1(e) => e.guardar(db, tarea),
            Self::V2(e) => e.guardar(db, tarea),
        }
    }
}

/// Modelo de la sesión de la tarea: el adaptador guarda un estado por modelo.
pub(crate) fn modelo_de(db: &Almacen, tarea: &Tarea) -> Result<String> {
    let linaje = db.linaje(&db.sesion(&tarea.sesion)?.perfil)?;
    Ok(crate::experiencia::modelo_de(
        linaje.iter().find_map(|p| p.motor.as_ref()),
    ))
}

fn pasos_de(db: &Almacen, tarea: &Tarea) -> Result<Vec<(ObservacionPasoJepa, BanderasPaso)>> {
    Ok(secuencia_desde_eventos(
        &db.eventos_tarea(&tarea.id)?,
        tarea.max_pasos,
    ))
}

/// Cómo irán los próximos pasos de `tarea`; `None` si está apagado, si la tarea es corta o si aún no hay historia.
pub fn predecir(db: &Almacen, tarea: &Tarea) -> Result<Option<PrediccionRegimen>> {
    if !crate::mejoras::activa("nucleo_jepa")
        || tarea.max_pasos <= 10
        || (tarea.paso as usize) < VENTANA_JEPA
    {
        return Ok(None);
    }
    let pasos = pasos_de(db, tarea)?;
    let Some(desde) = pasos.len().checked_sub(VENTANA_JEPA) else {
        return Ok(None);
    };
    let ventana: Vec<_> = pasos[desde..].iter().map(|(o, _)| *o).collect();
    let nucleo = NucleoJepa::vigente();
    let base = nucleo.predecir(&ventana);
    if !crate::mejoras::activa("adaptacion_film") {
        return Ok(Some(base));
    }
    let adaptador = Adaptador::de(db, &modelo_de(db, tarea)?, &nucleo.clave_adaptador())?;
    Ok(Some(PrediccionRegimen::de(adaptador.mezclar(
        &base.probabilidades,
        &ventana[VENTANA_JEPA - 1],
    ))))
}

/// Resultado de evaluar JEPA en un paso: compresión de razonamientos en bucle + atención adaptativa
/// efímera (solo `aviso_final`, nunca muta el prefijo KV).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SenalAtencionJepa {
    pub frena_bucle: bool,
    pub etiqueta: Option<&'static str>,
    pub directiva: Option<&'static str>,
}

/// Umbral de probabilidad para emitir una directiva breve de atención adaptativa en regímenes de
/// parálisis de lectura o atasco de compilación.
const UMBRAL_ATENCION: f64 = 0.65;
/// Con `atencion_sensible`. En 403 tareas distintas (2026-12-22) un aviso de atasco acierta igual desde 0,5 que desde
/// 0,65 (77 % y 80 %) y cubre el 61 % de los atascos en vez del 49 %; uno de parálisis, 73 % y 70 %, con 41 % en vez de
/// 18 % (`jepa-repasar`, `avisos_v2`).
const UMBRAL_ATENCION_SENSIBLE: f64 = 0.5;
/// Pasos que deja pasar JEPA antes de repetir una directiva de atención.
const ENFRIAMIENTO_ATENCION: u64 = 6;
/// Pasos que el freno de bucles sigue puesto desde la última vez que la red predijo un bucle. Sostenerlo evita releer
/// el historial (unos 17 s) cada vez que la predicción cambia; antes duraba hasta el final de la tarea, y en un turno
/// de 200 pasos quedaba puesto desde el paso 15: apagaba la atención y dejaba esos pasos fuera del aprendizaje.
const FRENO_SOSTENIDO: u64 = 12;

/// Evalúa JEPA (+ adaptador FiLM) para el paso actual: devuelve si hay que comprimir razonamientos
/// (`BucleCortes`) y una directiva opcional de atención adaptativa (con enfriamiento de 6 pasos).
pub fn evaluar_atencion(db: &Almacen, tarea: &Tarea) -> Result<SenalAtencionJepa> {
    let Some(p) = predecir(db, tarea)? else {
        return Ok(SenalAtencionJepa::default());
    };
    let recientes = db.recientes_tarea(&tarea.id, "senal_jepa", 6)?;
    let ultima: Value = recientes
        .first()
        .and_then(|e| serde_json::from_str(&e.contenido).ok())
        .unwrap_or_default();
    let bucle = p.viene_bucle();
    // Último paso en que la red vio venir un bucle (de esta señal o de la anterior, que lo arrastra).
    let paso = u64::from(tarea.paso);
    let bucle_en = if bucle {
        Some(paso)
    } else {
        ultima["bucle_en"].as_u64()
    };
    let frena = bucle_en.is_some_and(|b| paso < b + FRENO_SOSTENIDO);
    // Enfriamiento: no repetir una directiva que el modelo recibió hace menos de 6 pasos. Cuenta solo la que de
    // verdad le llegó (`aviso_jepa`); antes contaba también la que otro aviso del turno había dejado fuera.
    let ya_oriento_reciente = oriento_hace_poco(db, tarea)?;
    // Con varios bugs a la vez las pruebas fallan en cada vuelta aunque el modelo avance: si la última comprobación
    // dejó menos errores que la anterior, decirle que está atascado solo lo distrae.
    let avanzando = p.regimen == RegimenTrayectoria::AtascadoCompilacion
        && errores_bajando(&pasos_de(db, tarea)?);
    let umbral = if crate::mejoras::activa("atencion_sensible") {
        UMBRAL_ATENCION_SENSIBLE
    } else {
        UMBRAL_ATENCION
    };
    // La atención depende de lo que la red ve ahora, no del freno sostenido: va en el aviso final, que no toca el
    // prefijo de la caché, así que darla mientras el freno sigue puesto no cuesta releer nada.
    let (etiqueta, directiva) = if !bucle && !ya_oriento_reciente {
        match p.regimen {
            RegimenTrayectoria::ParalisisLectura
                if p.probabilidades[RegimenTrayectoria::ParalisisLectura.indice()] >= umbral =>
            {
                (
                    Some("paralisis_lectura"),
                    Some(
                        "Atención (JEPA): ya leíste contexto suficiente; apoya tu decisión en el historial \
                         y el atlas de lecturas ya hechas sin releer archivos enteros, y ejecuta el siguiente \
                         cambio o respuesta concreta.",
                    ),
                )
            }
            RegimenTrayectoria::AtascadoCompilacion
                if !avanzando
                    && p.probabilidades[RegimenTrayectoria::AtascadoCompilacion.indice()]
                        >= umbral =>
            {
                (
                    Some("atascado_compilacion"),
                    Some(
                        "Atención (JEPA): llevas varios intentos con errores abiertos; enfócate únicamente en \
                         el primer error raíz de compilación o prueba e inspecciona esa línea antes de editar de nuevo.",
                    ),
                )
            }
            _ => (None, None),
        }
    } else {
        (None, None)
    };
    if ultima["paso"] != tarea.paso {
        let probs = p.probabilidades.map(|x| (x * 1e4).round() / 1e4);
        let senal = json!({
            "paso": tarea.paso,
            "clase": p.regimen,
            "probs": probs,
            "frena": frena,
            "bucle_en": bucle_en,
            // Lo que JEPA propuso; si llegó al modelo lo dice el `aviso_jepa` del mismo paso.
            "propuesta": etiqueta,
            "avanzando": avanzando,
        });
        db.registrar_evento_tarea(&tarea.sesion, &tarea.id, "senal_jepa", &senal.to_string())?;
    }
    Ok(SenalAtencionJepa {
        frena_bucle: frena,
        etiqueta,
        directiva,
    })
}

/// La última comprobación (build, pruebas o chequeo tras editar con `jepa_ve_chequeos`) dejó menos errores que la
/// anterior, o los mismos y menos pruebas fallidas: el modelo los va arreglando de a uno. Las pruebas de un proyecto
/// que no compila no se cuentan, así que se comparan solo cuando ninguna de las dos tiene errores.
fn errores_bajando(pasos: &[(ObservacionPasoJepa, BanderasPaso)]) -> bool {
    let mut comps = pasos
        .iter()
        .rev()
        .filter(|(_, b)| b.es_comp || b.es_chequeo_harness)
        .map(|(_, b)| (b.errores_abiertos, b.pruebas_abiertas));
    match (comps.next(), comps.next()) {
        (Some((0, ultima)), Some((0, antes))) => ultima < antes,
        (Some((ultima, _)), Some((antes, _))) => ultima < antes,
        _ => false,
    }
}

/// Si el modelo recibió una directiva de atención hace menos de [`ENFRIAMIENTO_ATENCION`] pasos.
fn oriento_hace_poco(db: &Almacen, tarea: &Tarea) -> Result<bool> {
    // El que quedó de control también enfría: si no, se volvería a sortear en el paso siguiente hasta entregarlo.
    for tipo in ["aviso_jepa", super::efecto_jepa::EVENTO_CONTROL] {
        let hace_poco = db
            .recientes_tarea(&tarea.id, tipo, 1)?
            .first()
            .and_then(|e| serde_json::from_str::<Value>(&e.contenido).ok())
            .filter(|v| v["atencion"].is_string())
            .and_then(|v| v["paso"].as_u64())
            .is_some_and(|paso| paso + ENFRIAMIENTO_ATENCION > u64::from(tarea.paso));
        if hace_poco {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Deja constancia de que la directiva de atención llegó al modelo en este paso: sirve para el enfriamiento, para que
/// el entrenamiento y el adaptador no aprendan de un futuro que cambió el aviso, y para el diagnóstico.
pub fn registrar_atencion_entregada(db: &Almacen, tarea: &Tarea, etiqueta: &str) -> Result<()> {
    db.registrar_evento_tarea(
        &tarea.sesion,
        &tarea.id,
        "aviso_jepa",
        &json!({"paso": tarea.paso, "atencion": etiqueta}).to_string(),
    )?;
    Ok(())
}

/// Si viene un bucle, o la red vio uno hace menos de [`FRENO_SOSTENIDO`] pasos. Deja una señal por paso en la traza;
/// nunca entra al prompt.
pub fn anticipa_bucle(db: &Almacen, tarea: &Tarea) -> Result<bool> {
    Ok(evaluar_atencion(db, tarea)?.frena_bucle)
}

/// Al cerrar una tarea, el adaptador de su modelo aprende de lo que pasó. Una vez por tarea.
pub fn aprender_de_tarea(db: &Almacen, tarea_id: &str) -> Result<()> {
    if !crate::mejoras::activa("nucleo_jepa") || !crate::mejoras::activa("adaptacion_film") {
        return Ok(());
    }
    let tarea = db.tarea(tarea_id)?;
    let nucleo = NucleoJepa::vigente();
    let eventos = db.eventos_tarea(&tarea.id)?;
    let ventanas = nucleo.ventanas_observadas(
        &secuencia_desde_eventos(&eventos, tarea.max_pasos),
        &pasos_intervenidos(&eventos),
        tarea.estado == "completa",
    );
    let marca = marca_de_bloques(db, tarea_id)?;
    if marca.is_some_and(|(_, final_)| final_) {
        return Ok(());
    }
    let hasta = marca.map_or(0, |(h, _)| h);
    let mut estado = Adaptador::de(db, &modelo_de(db, &tarea)?, &nucleo.clave_adaptador())?;
    // Sin marca de bloques, un estado guardado en esta tarea es que ya aprendió de ella entera.
    if marca.is_none() && estado.ya_aprendio(db, tarea_id)? {
        return Ok(());
    }
    let resto = ventanas.get(hasta..).unwrap_or_default();
    if !resto.is_empty() {
        estado.aprender(resto);
        estado.guardar(db, &tarea)?;
    }
    if marca.is_some() {
        marcar_bloques(db, &tarea, ventanas.len().max(hasta), true)?;
    }
    Ok(())
}

/// Ventanas por bloque cuando el adaptador aprende sin esperar a que termine la tarea (`jepa_aprende_en_tarea`).
/// Repasando las trazas con [`crate::oop::jepa_trazas`]: en Pampa (19-12, 4 tareas de ~80 ventanas) la habilidad del
/// adaptador v2 contra la climatología pasa de −3,3 % a +2,9 % con bloques de 8, y en las tareas largas del 18-12
/// (320 tareas de ~6 ventanas) queda igual (+44,9 %), porque ahí casi ninguna tarea llega a un bloque.
const BLOQUE_EN_TAREA: usize = 8;
pub(crate) const EVENTO_BLOQUES: &str = "jepa_bloques";

/// Cuántas ventanas de la tarea ya aprendió el adaptador por bloques y si ya cerró la tarea.
fn marca_de_bloques(db: &Almacen, tarea: &str) -> Result<Option<(usize, bool)>> {
    Ok(db
        .recientes_tarea(tarea, EVENTO_BLOQUES, 1)?
        .first()
        .and_then(|e| serde_json::from_str::<Value>(&e.contenido).ok())
        .map(|v| {
            (
                v["hasta"].as_u64().unwrap_or(0) as usize,
                v["final"].as_bool().unwrap_or(false),
            )
        }))
}

fn marcar_bloques(db: &Almacen, tarea: &Tarea, hasta: usize, final_: bool) -> Result<()> {
    db.registrar_evento_tarea(
        &tarea.sesion,
        &tarea.id,
        EVENTO_BLOQUES,
        &json!({"hasta": hasta, "final": final_}).to_string(),
    )?;
    Ok(())
}

/// El adaptador aprende de la tarea en curso por bloques de [`BLOQUE_EN_TAREA`] ventanas ya cerradas (con todo su
/// horizonte a la vista), en vez de esperar al final: en una sesión larga, como el proyecto continuo, hay una tarea por
/// turno y el adaptador aprendía unas pocas veces por hora. Es aprendizaje en línea con retroalimentación demorada
/// (Joulani, György y Szepesvári 2013, ICML): cada etiqueta se usa solo cuando ya se conoce.
pub fn aprender_en_tarea(db: &Almacen, tarea: &Tarea) -> Result<()> {
    if !crate::mejoras::activa("jepa_aprende_en_tarea")
        || !crate::mejoras::activa("nucleo_jepa")
        || !crate::mejoras::activa("adaptacion_film")
    {
        return Ok(());
    }
    let marca = marca_de_bloques(db, &tarea.id)?;
    if marca.is_some_and(|(_, final_)| final_) {
        return Ok(());
    }
    let nucleo = NucleoJepa::vigente();
    let eventos = db.eventos_tarea(&tarea.id)?;
    let cerradas = nucleo.ventanas_con_futuro(
        &secuencia_desde_eventos(&eventos, tarea.max_pasos),
        &pasos_intervenidos(&eventos),
        HORIZONTE,
    );
    let mut hasta = marca.map_or(0, |(h, _)| h);
    if hasta + BLOQUE_EN_TAREA > cerradas.len() {
        return Ok(());
    }
    let mut estado = Adaptador::de(db, &modelo_de(db, tarea)?, &nucleo.clave_adaptador())?;
    while hasta + BLOQUE_EN_TAREA <= cerradas.len() {
        estado.aprender(&cerradas[hasta..hasta + BLOQUE_EN_TAREA]);
        hasta += BLOQUE_EN_TAREA;
    }
    estado.guardar(db, tarea)?;
    marcar_bloques(db, tarea, hasta, false)
}

/// Pasos de herramienta tras los que JEPA actuó (en trazas de antes de 2026-12-13, con un aviso al modelo). Al entrenar
/// la red se dejan fuera las ventanas que eso pudo cambiar.
/// Si el evento es un paso de la secuencia: una llamada que se ejecutó. Los bloqueos previos del harness no cuentan.
pub(crate) fn es_paso(ev: &Evento) -> bool {
    match ev.tipo.as_str() {
        "herramienta" => true,
        "fallo_herramienta" => !crate::contexto::es_bloqueo_previo_sin_ejecutar(
            &serde_json::from_str::<Value>(&ev.contenido).unwrap_or_default(),
        ),
        _ => false,
    }
}

pub(crate) fn pasos_intervenidos(eventos: &[Evento]) -> Vec<usize> {
    let (mut intervenidos, mut pasos) = (Vec::new(), 0usize);
    for ev in eventos {
        let v = || serde_json::from_str::<Value>(&ev.contenido).unwrap_or_default();
        match ev.tipo.as_str() {
            "herramienta" | "fallo_herramienta" => pasos += usize::from(es_paso(ev)),
            "aviso_jepa" => intervenidos.push(pasos),
            // `atencion` en la señal: trazas de N38, cuando se anotaba aunque otro aviso la dejara fuera. Se toma
            // como intervención por si llegó.
            "senal_jepa"
                if v()["frena"] == true || v()["avisa"] == true || v()["atencion"].is_string() =>
            {
                intervenidos.push(pasos)
            }
            _ => {}
        }
    }
    intervenidos.dedup();
    intervenidos
}

/// Estado de la capa para `/health`.
pub fn resumen_estado() -> Value {
    let nucleo = NucleoJepa::vigente();
    json!({
        "activo": crate::mejoras::activa("nucleo_jepa"),
        "fuente_mundo": std::env::var(ENV_JEPA).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "binario".into()),
        "world_sha256": nucleo.cabeza.world_sha256.get(..16),
        "adaptador": crate::mejoras::activa("adaptacion_film"),
        "adaptador_v2": crate::mejoras::activa("jepa_adaptador_v2"),
        "umbral_bucle": UMBRAL_BUCLE,
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn ev(tipo: &str, v: Value) -> Evento {
        Evento {
            id: 1,
            sesion: "s".into(),
            tarea: "t".into(),
            tipo: tipo.into(),
            contenido: v.to_string(),
            fecha: 1,
        }
    }

    fn decision(razon: &str, tokens: u64) -> Evento {
        let ajuste = json!({"entrada_reportada": 12_000, "entrada_cache": 11_000, "salida_reportada": tokens + 80,
            "razonamiento_reportado": tokens});
        ev(
            "decision",
            json!({"razonamiento_paso": razon, "ajuste_modelo": ajuste}),
        )
    }

    fn paso(comando: &str) -> Evento {
        ev(
            "herramienta",
            json!({"nombre": "bash", "argumentos": {"comando": comando}, "salida": "ok", "huella": comando}),
        )
    }

    const CORTE: &str =
        "Wait, no.\n\nI have thought about this long enough; time to give my answer.\n";

    fn observaciones(eventos: &[Evento]) -> Vec<ObservacionPasoJepa> {
        let pasos = secuencia_desde_eventos(eventos, 48);
        pasos[pasos.len() - VENTANA_JEPA..]
            .iter()
            .map(|(o, _)| *o)
            .collect()
    }

    #[test]
    fn etiqueta_igual_que_el_entrenador() {
        let b =
            |es_corte, es_edicion, es_lectura, es_comp, es_fallo, errores_abiertos| BanderasPaso {
                es_corte,
                es_edicion,
                es_lectura,
                es_comp,
                es_fallo,
                errores_abiertos,
                pruebas_abiertas: 0,
                es_chequeo_harness: false,
            };
        let sano = b(false, true, false, false, false, 0);
        let lee = b(false, false, true, false, false, 0);
        let corta = b(true, false, false, false, true, 0);
        let atasco = b(false, false, false, true, true, 3);
        // Dos cortes en el horizonte mandan sobre todo.
        assert_eq!(
            etiquetar_regimen_futuro(&[sano, corta, lee, corta, lee, lee, lee], 0),
            RegimenTrayectoria::BucleCortes
        );
        assert_eq!(
            etiquetar_regimen_futuro(&[sano, lee, lee, lee, lee, lee, lee], 0),
            RegimenTrayectoria::ParalisisLectura
        );
        assert_eq!(
            etiquetar_regimen_futuro(&[sano, atasco, sano, atasco, atasco, sano, sano], 0),
            RegimenTrayectoria::AtascadoCompilacion
        );
        assert_eq!(
            etiquetar_regimen_futuro(&[sano; 8], 0),
            RegimenTrayectoria::AvanceSano
        );
        assert_eq!(
            etiquetar_regimen_futuro(&[sano; 8], 7),
            RegimenTrayectoria::AvanceSano,
            "sin futuro"
        );
    }

    #[test]
    fn la_cabeza_predice_igual_que_python() -> Result<()> {
        // tests/fixtures/laplace_cruzado.json: cabeza al azar y sus probabilidades calculadas en Python.
        let ruta = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/laplace_cruzado.json"
        );
        let f: Value = serde_json::from_str(&std::fs::read_to_string(ruta)?)?;
        let cabeza: CabezaLaplace = serde_json::from_value(f["cabeza"].clone())?;
        assert!(cabeza.valida());
        for (i, z) in f["z"].as_array().unwrap().iter().enumerate() {
            let z: Vec<f32> = serde_json::from_value(z.clone())?;
            let p = cabeza.predecir(&z);
            assert_eq!(
                p.regimen.indice() as u64,
                f["clase"][i].as_u64().unwrap(),
                "muestra {i}"
            );
            let esperada = f["confianza"][i].as_f64().unwrap();
            assert!(
                (p.probabilidades[p.regimen.indice()] - esperada).abs() < 1e-5,
                "muestra {i}"
            );
        }
        Ok(())
    }

    #[test]
    fn un_corte_cuenta_una_vez_y_con_un_tope_chico_no_cuenta() {
        let largo = "palabra ".repeat(12) + CORTE;
        let pasos = |eventos: &[Evento]| -> Vec<bool> {
            secuencia_desde_eventos(eventos, 48)
                .iter()
                .map(|(_, b)| b.es_corte)
                .collect()
        };
        // Dos herramientas de la misma decisión: el corte es de la primera.
        assert_eq!(
            pasos(&[decision(&largo, 1041), paso("ls"), paso("pwd")]),
            [true, false]
        );
        assert_eq!(
            pasos(&[decision(CORTE, 529), paso("ls")]),
            [false],
            "529 tokens no son dar vueltas"
        );
        // Copiar lo ya pensado cuenta aunque nadie lo corte; una frase corta repetida, no.
        let idea = "Primero reviso el servidor, después corro las pruebas y al final miro por qué falla el puerto ocupado.";
        assert_eq!(
            pasos(&[
                decision(idea, 40),
                paso("ls"),
                decision(idea, 40),
                paso("pwd")
            ]),
            [false, true]
        );
        assert_eq!(
            pasos(&[
                decision("Listo.", 3),
                paso("ls"),
                decision("Listo.", 3),
                paso("pwd")
            ]),
            [false, false]
        );
    }

    #[test]
    fn los_bloqueos_previos_no_son_pasos_y_max_pasos_grande_no_divide_por_cero() {
        let bloqueo = |m: &str| {
            ev(
                "fallo_herramienta",
                json!({"nombre": "bash", "argumentos": {"comando": "cargo test"}, "motivo": m}),
            )
        };
        let eventos = [
            paso("ls"),
            bloqueo("comprobacion_redundante"),
            bloqueo("footgun"),
            paso("pwd"),
        ];
        let pasos = secuencia_desde_eventos(&eventos, 65_536);
        assert_eq!(pasos.len(), 2);
        assert!(
            pasos
                .iter()
                .all(|(o, _)| o.rasgos.iter().all(|v| v.is_finite()))
        );
    }

    #[test]
    fn los_pesos_del_binario_ven_venir_un_bucle_y_dejan_tranquilo_un_avance_sano() {
        let nucleo = NucleoJepa::base();
        let bucle: Vec<_> = (0..8)
            .flat_map(|_| {
                [
                    decision(
                        &("doy vueltas a lo mismo una y otra vez ".repeat(6) + CORTE),
                        1041,
                    ),
                    paso("curl localhost"),
                ]
            })
            .collect();
        let p = nucleo.predecir(&observaciones(&bucle));
        assert!(p.viene_bucle(), "{p:?}");
        let sano: Vec<_> = (0..8)
            .flat_map(|i| {
                let edita = json!({"nombre": "editar_archivo", "argumentos": {"ruta": "src/a.rs"}, "salida": "ok", "huella": i.to_string()});
                [decision(&format!("Paso {i}."), 12), ev("herramienta", edita), paso("cargo test")]
            })
            .collect();
        let p = nucleo.predecir(&observaciones(&sano));
        assert!(
            !p.viene_bucle() && p.regimen == RegimenTrayectoria::AvanceSano,
            "{p:?}"
        );
        assert!((p.probabilidades.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn desde_el_primer_aviso_los_razonamientos_largos_vuelven_solo_con_su_conclusion() -> Result<()>
    {
        use crate::{
            contexto::{Politica, preparar},
            tipos::{MotorConfig, ahora},
        };
        let dir = tempfile::tempdir()?;
        let proyecto = dir.path().join("p");
        std::fs::create_dir(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("e.sqlite"))?;
        let motor = MotorConfig::Polystrata {
            url: "http://127.0.0.1:1".into(),
            modelo: "m".into(),
        };
        db.crear_raiz("raiz", &proyecto, motor, 131_072, false, false)?;
        let sesion = db.crear_sesion("raiz", None)?.id;
        let mut tarea = db.encolar(&sesion, "x", 60, 0, ahora(), ahora() + 600)?;
        let sesion_tarea = tarea.id.clone();
        // Agrega un paso y devuelve el primer razonamiento tal como lo vería el modelo.
        let mut sigue = |razon: &str, comando: &str| -> Result<(String, bool)> {
            for e in [decision(razon, 1041), paso(comando)] {
                db.registrar_evento_tarea(&sesion, &tarea.id, &e.tipo, &e.contenido)?;
            }
            tarea.paso += 1;
            let c = preparar(&db, &Politica::nueva(None, 50)?, &tarea)?.conversacion_nativa;
            let senal = db.recientes_tarea(&tarea.id, "senal_jepa", 1)?;
            let frena = senal
                .first()
                .is_some_and(|e| e.contenido.contains("\"frena\":true"));
            Ok((c.pasos[0].razonamiento.clone().unwrap_or_default(), frena))
        };
        let frases: String = (0..60)
            .map(|i| format!("Miro la parte {i} del plan y sigo con la {}. ", i * 7))
            .collect();
        let largo = format!("{frases}\n\nDecido leer el servidor primero.");
        assert_eq!(
            sigue(&largo, "cat plan.md")?,
            (largo.clone(), false),
            "sin aviso vuelve entero"
        );
        let mut visto = (String::new(), false);
        for i in 0..14 {
            visto = sigue(
                &("doy vueltas a lo mismo una y otra vez ".repeat(6) + CORTE),
                &format!("curl localhost:{i}"),
            )?;
            assert_eq!(
                visto.0 == largo,
                !visto.1,
                "el historial cambia justo cuando avisa (paso {i})"
            );
        }
        assert!(
            visto.1
                && visto.0.len() <= 800
                && visto.0.ends_with("Decido leer el servidor primero."),
            "{visto:?}"
        );
        // El freno se sostiene unos pasos aunque la red ya no vea el bucle, para no releer el historial a cada cambio.
        let mut sin_bucle = 0;
        for i in 0..8 {
            visto = sigue(
                &format!("Paso {i}."),
                &format!("sed -i s/{i}/x/ src/a.rs && cargo test"),
            )?;
            let senal: Value = serde_json::from_str(
                &db.recientes_tarea(&sesion_tarea, "senal_jepa", 1)?[0].contenido,
            )?;
            sin_bucle = if senal["bucle_en"] == senal["paso"] {
                0
            } else {
                sin_bucle + 1
            };
        }
        assert!(sin_bucle > 0, "la red ya no ve el bucle");
        assert!(visto.1 && visto.0.len() <= 800, "{visto:?}");
        // Pero no hasta el final de la tarea: sin bucles a la vista se suelta y el razonamiento vuelve entero.
        let mut i = 8;
        while visto.1 && i < 40 {
            visto = sigue(
                &format!("Paso {i}."),
                &format!("sed -i s/{i}/x/ src/a.rs && cargo test"),
            )?;
            i += 1;
        }
        assert!(
            !visto.1 && visto.0 == largo,
            "el freno no se soltó en {i} pasos: {visto:?}"
        );
        Ok(())
    }

    #[test]
    fn no_mezcla_una_cabeza_con_otra_red_ni_acepta_formas_raras() {
        let mundo = include_str!("../../assets/jepa-base/pesos_mundo.json");
        let cabeza = include_str!("../../assets/jepa-base/cabeza_laplace.json");
        let error = |m: &str, c: &str| {
            NucleoJepa::leer(m, c)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        assert_eq!(error(mundo, cabeza), "");
        assert!(error(&format!("{mundo} "), cabeza).contains("otra red"));
        let mut corta: Value = serde_json::from_str(cabeza).unwrap();
        corta["pesos"].as_array_mut().unwrap().pop();
        assert!(error(mundo, &corta.to_string()).contains("forma"));
    }

    #[test]
    fn los_pasos_intervenidos_salen_de_trazas_nuevas_y_viejas() {
        let senal = |campo: &str, v: bool| ev("senal_jepa", json!({ "paso": 7, campo: v }));
        let eventos = [
            paso("a"),
            senal("frena", true),
            paso("b"),
            senal("frena", false),
            paso("c"),
            senal("avisa", true),
            paso("d"),
        ];
        assert_eq!(pasos_intervenidos(&eventos), [1, 3]);
        // Una señal de N38 con `atencion` también cuenta; una `propuesta` que no llegó al modelo, no.
        let eventos = [
            paso("a"),
            ev(
                "senal_jepa",
                json!({"paso": 7, "atencion": "paralisis_lectura"}),
            ),
            paso("b"),
            ev(
                "senal_jepa",
                json!({"paso": 8, "propuesta": "paralisis_lectura"}),
            ),
            paso("c"),
        ];
        assert_eq!(pasos_intervenidos(&eventos), [1]);
    }

    #[test]
    fn el_adaptador_no_aprende_de_ventanas_que_cambio_un_aviso() {
        let nucleo = NucleoJepa::vigente();
        let pasos = vec![(ObservacionPasoJepa::default(), BanderasPaso::default()); 20];
        let todas = nucleo.ventanas_observadas(&pasos, &[], false);
        assert_eq!(todas.len(), 20 - FUTURO_MINIMO - (VENTANA_JEPA - 1));
        // Un aviso antes del paso 14 cambia el futuro de las ventanas que terminan en los pasos 8 a 13.
        let sin_intervenidas = nucleo.ventanas_observadas(&pasos, &[14], false);
        assert_eq!(sin_intervenidas.len(), todas.len() - HORIZONTE);
    }

    #[test]
    fn jepa_sabe_lo_que_ya_comprobo_el_harness() {
        let edicion = |nota: &str| {
            ev(
                "herramienta",
                json!({"nombre": "editar_archivo", "argumentos": {"ruta": "src/a.rs"},
                       "salida": format!("ok\n[harness] cargo check tras esta edición: {nota}")}),
            )
        };
        let bash = |tipo: &str, comando: &str, campo: &str, texto: &str| {
            ev(
                tipo,
                json!({"nombre": "bash", "argumentos": {"comando": comando}, campo: texto}),
            )
        };
        let eventos = [
            edicion("2 errores (a medias):\nsrc/a.rs:1:1: error[E0308]: x"),
            edicion("1 error (a medias):\nsrc/a.rs:1:1: error[E0308]: x"),
            edicion("compila sin errores."),
            bash(
                "herramienta",
                "cargo check",
                "salida",
                "error[E0308]: x\n --> src/a.rs:1:1",
            ),
            // Una prueba falló, así que el código compiló.
            bash(
                "fallo_herramienta",
                "cargo test",
                "error",
                "test result: FAILED. 0 passed; 1 failed; 0 ignored",
            ),
        ];
        let abiertos: Vec<u32> = secuencia_desde_eventos(&eventos, 90)
            .iter()
            .map(|(_, b)| b.errores_abiertos)
            .collect();
        assert_eq!(abiertos, [2, 1, 0, 1, 0]);
    }

    #[test]
    fn errores_que_bajan_no_son_atasco() {
        let comp = |errores_abiertos| {
            (
                ObservacionPasoJepa::default(),
                BanderasPaso {
                    es_comp: true,
                    es_fallo: true,
                    errores_abiertos,
                    ..BanderasPaso::default()
                },
            )
        };
        let edita = (
            ObservacionPasoJepa::default(),
            BanderasPaso {
                es_edicion: true,
                ..BanderasPaso::default()
            },
        );
        assert!(errores_bajando(&[comp(4), edita, comp(2), edita]));
        assert!(!errores_bajando(&[comp(2), edita, comp(2)]));
        assert!(!errores_bajando(&[comp(1), edita, comp(3)]));
        assert!(!errores_bajando(&[edita, comp(3)]));
        let prueba = |pruebas_abiertas| {
            let (o, b) = comp(0);
            (
                o,
                BanderasPaso {
                    pruebas_abiertas,
                    ..b
                },
            )
        };
        assert!(errores_bajando(&[prueba(5), edita, prueba(3)]));
        assert!(!errores_bajando(&[prueba(3), edita, prueba(3)]));
        // Compiló y ahora se ven las pruebas que fallan: es avance.
        assert!(errores_bajando(&[comp(2), edita, prueba(4)]));
        // Con `jepa_ve_chequeos`, bajar errores entre chequeos tras editar también cuenta como avance.
        let chequeo = |errores_abiertos| {
            (
                ObservacionPasoJepa::default(),
                BanderasPaso {
                    es_edicion: true,
                    es_chequeo_harness: true,
                    errores_abiertos,
                    ..BanderasPaso::default()
                },
            )
        };
        assert!(errores_bajando(&[chequeo(4), chequeo(2)]));
        assert!(!errores_bajando(&[chequeo(2), chequeo(2)]));
        // Al encender `jepa_ve_chequeos`, el adaptador usa otra clave y parte de cero.
        let nucleo = NucleoJepa::base();
        assert_eq!(nucleo.clave_adaptador_para(false), nucleo.huella);
        assert_ne!(nucleo.clave_adaptador_para(true), nucleo.huella);
        assert!(nucleo.clave_adaptador_para(true).ends_with(":chequeos"));
    }

    #[test]
    fn unas_pruebas_fallidas_tras_un_tail_no_son_un_paso_sano() {
        let corrida = |salida: &str| {
            ev(
                "herramienta",
                json!({"nombre": "bash", "argumentos": {"comando": "cargo test 2>&1 | tail -5"}, "salida": salida}),
            )
        };
        let mala = corrida("test result: FAILED. 3 passed; 2 failed; 0 ignored");
        let buena = corrida("test result: ok. 5 passed; 0 failed; 0 ignored");
        let b: Vec<_> = secuencia_desde_eventos(&[mala, buena], 60)
            .into_iter()
            .map(|(_, b)| (b.es_fallo, b.pruebas_abiertas))
            .collect();
        assert_eq!(b, [(true, 2), (false, 0)]);
    }

    #[test]
    fn una_tarea_cerrada_por_el_modelo_ensena_aunque_sea_corta() {
        let nucleo = NucleoJepa::vigente();
        let pasos = vec![(ObservacionPasoJepa::default(), BanderasPaso::default()); 8];
        // 8 pasos cortados por el plazo: ningún futuro de 3 pasos tras una ventana de 6.
        assert!(nucleo.ventanas_observadas(&pasos, &[], false).is_empty());
        // Los mismos 8 pasos con la tarea cerrada: dos ventanas (con 2 y 1 pasos de futuro), sanas.
        let cerrada = nucleo.ventanas_observadas(&pasos, &[], true);
        assert_eq!(cerrada.len(), 2);
        assert!(
            cerrada
                .iter()
                .all(|v| v.regimen == RegimenTrayectoria::AvanceSano)
        );
        // El último paso no tiene futuro: no hay qué etiquetar.
        assert!(
            nucleo
                .ventanas_observadas(&pasos[..6], &[], true)
                .is_empty()
        );
    }

    #[test]
    fn el_adaptador_aprende_por_bloques_cerrados_y_el_cierre_solo_el_resto() {
        let dir = tempfile::tempdir().unwrap();
        let proy = dir.path().join("p");
        std::fs::create_dir_all(&proy).unwrap();
        let db = Almacen::abrir(&dir.path().join("e.sqlite")).unwrap();
        db.crear_raiz(
            "r",
            &proy,
            crate::tipos::MotorConfig::Demo,
            8192,
            true,
            false,
        )
        .unwrap();
        let s = db.crear_sesion("r", None).unwrap();
        let ahora = crate::tipos::ahora();
        let t = db.encolar(&s.id, "x", 80, 1, ahora, ahora + 600).unwrap();
        let paso = |i: usize| {
            db.registrar_evento_tarea(
                &s.id,
                &t.id,
                "herramienta",
                &json!({"nombre": "leer_archivo", "argumentos": {"ruta": format!("a{i}.rs")}, "salida": "x"})
                    .to_string(),
            )
            .unwrap();
        };
        for i in 0..20 {
            paso(i);
        }
        aprender_en_tarea(&db, &t).unwrap();
        // 20 pasos: ventanas cerradas desde t=5 hasta t=13 (9), un bloque de 8.
        assert_eq!(marca_de_bloques(&db, &t.id).unwrap(), Some((8, false)));
        aprender_en_tarea(&db, &t).unwrap();
        assert_eq!(
            db.recientes_tarea(&t.id, EVENTO_BLOQUES, 10).unwrap().len(),
            1,
            "sin bloque nuevo no guarda"
        );
        for i in 20..30 {
            paso(i);
        }
        aprender_en_tarea(&db, &t).unwrap();
        assert_eq!(marca_de_bloques(&db, &t.id).unwrap(), Some((16, false)));
        // Al cerrar aprende el resto (lo que no llegó a bloque) y marca el final; una segunda vez no hace nada.
        aprender_de_tarea(&db, &t.id).unwrap();
        let (hasta, final_) = marca_de_bloques(&db, &t.id).unwrap().unwrap();
        assert!(final_ && hasta > 16, "{hasta}");
        let estados = db
            .recientes_tarea(&t.id, "adaptador_jepa", 50)
            .unwrap()
            .len()
            + db.recientes_tarea(&t.id, "adaptador_jepa_v2", 50)
                .unwrap()
                .len();
        aprender_de_tarea(&db, &t.id).unwrap();
        aprender_en_tarea(&db, &t).unwrap();
        let despues = db
            .recientes_tarea(&t.id, "adaptador_jepa", 50)
            .unwrap()
            .len()
            + db.recientes_tarea(&t.id, "adaptador_jepa_v2", 50)
                .unwrap()
                .len();
        assert_eq!(estados, despues);
    }

    #[test]
    fn la_directiva_de_atencion_se_enfria_solo_si_llego_al_modelo() {
        let dir = tempfile::tempdir().unwrap();
        let proy = dir.path().join("p");
        std::fs::create_dir_all(&proy).unwrap();
        let db = Almacen::abrir(&dir.path().join("e.sqlite")).unwrap();
        db.crear_raiz(
            "r",
            &proy,
            crate::tipos::MotorConfig::Demo,
            8192,
            true,
            false,
        )
        .unwrap();
        let s = db.crear_sesion("r", None).unwrap();
        let ahora = crate::tipos::ahora();
        let mut t = db.encolar(&s.id, "x", 40, 1, ahora, ahora + 600).unwrap();
        t.paso = 10;
        // Solo propuesta (otro aviso la dejó fuera): no enfría.
        db.registrar_evento_tarea(
            &s.id,
            &t.id,
            "senal_jepa",
            &json!({"paso": 10, "propuesta": "paralisis_lectura"}).to_string(),
        )
        .unwrap();
        assert!(!oriento_hace_poco(&db, &t).unwrap());
        registrar_atencion_entregada(&db, &t, "paralisis_lectura").unwrap();
        assert!(oriento_hace_poco(&db, &t).unwrap());
        t.paso = 15;
        assert!(oriento_hace_poco(&db, &t).unwrap());
        t.paso = 16;
        assert!(!oriento_hace_poco(&db, &t).unwrap());
    }
}
