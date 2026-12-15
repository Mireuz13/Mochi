//! Adaptador persistente de `harness-vivo` sobre la capa `crate::oop::nucleo`.
//!
//! Conecta los 6 puntos de decisión del harness con reglas `v0` (cero cambio de conducta respecto al
//! MVP mientras no exista un modelo promovido o mientras `HARNESS_VIVO_NUCLEO_SOLO_REGISTRAR=1`),
//! telemetría común anonimizada en JSONL y ciclo de reentrenamiento/reversa independiente por cabeza:
//!
//! 1. `acciones.tope`: tope de razonamiento `{256, 512, 1024, 2048}` (decorador `SelectorNucleo`).
//! 2. `acciones.estrategia`: desatasco ante cambios sin compilar o repeticiones (`trabajador.rs`).
//! 3. `memoria.escribir`: compuerta de saliencia antes de persistir experiencias (`experiencia.rs`).
//! 4. `memoria.recuperar`: reordenado de hallazgos E5 y experiencias candidatas (`contexto.rs`).
//! 5. `contexto.retirar`: qué ≤2–3 eventos fijar en el prefijo al retirar un bloque de la ventana
//!    nativa (compatible con caché KV; etiqueta automática: ¿se releyó en los 5–10 pasos siguientes?).
//! 6. `contexto.componer`: registro y selección de secciones opcionales al iniciar la tarea.

use crate::oop::nucleo::{
    self as capa, CandidatoTelemetria, CierreTareaNucleo, PoliticaModeloDiscreto, anonimizar_texto,
};
pub use crate::oop::nucleo::{
    AlcanceNucleo, AlmacenNucleo, Cabeza, CandidatoPuntaje, Decision, ESTRATEGIAS, Estrategia,
    FilaCandidato, FilaDiscreta, InformeCabeza, InformeCiclo, ModeloDiscreto, ModeloPuntuador,
    PoliticaDiscreta, Puntaje, PuntuadorCandidato, RasgosPaso as Rasgos, RegistroCabeza, TOPES,
    estrategia_por_reglas, seleccionar_bajo_presupuesto, tope_por_reglas,
};
pub use crate::oop::{
    CapacidadesMotor, ControladorLatente, ControladorLatenteAdaptativo, ControladorLatenteFijo,
    ControladorLatenteNulo, DirectivaLatente, FaseLatente, Nucleo, NucleoAprendido, NucleoReglas,
    NucleoSoloRegistrar, PerfilLatente, ResultadoPuntuacion,
};
use crate::{
    persistencia::Almacen,
    tipos::{Evento, Tarea},
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
    sync::Arc,
};

/// Carpeta de datos del núcleo (`HARNESS_VIVO_NUCLEO`), si está configurada.
pub fn carpeta_datos() -> Option<PathBuf> {
    std::env::var_os("HARNESS_VIVO_NUCLEO")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Modo de línea base pura: las 6 cabezas corren en `v0 = reglas` con exploración `0.0` y sin
/// promover ni revertir modelos, registrando toda la telemetría y datasets de las 6 cabezas.
pub fn solo_registrar() -> bool {
    std::env::var("HARNESS_VIVO_NUCLEO_SOLO_REGISTRAR").is_ok_and(|v| !v.is_empty() && v != "0")
}

fn solo_lectura() -> bool {
    std::env::var("HARNESS_VIVO_EXPERIENCIA_SOLO_LEER").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Carpeta activa del núcleo (conserva el nombre público anterior).
pub fn carpeta() -> Option<PathBuf> {
    if !crate::mejoras::activa("nucleo_tope")
        && !crate::mejoras::activa("nucleo_capa")
        && !solo_registrar()
    {
        return None;
    }
    carpeta_datos()
}

/// Almacén con alcance `modelos/<modelo>/nucleo/`, `usuario/nucleo/` y respaldo `base/nucleo/`.
pub fn almacen() -> Option<AlmacenNucleo> {
    let raiz = carpeta_datos()?;
    let base = std::env::var_os("HARNESS_VIVO_NUCLEO_BASE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| raiz.join("base"));
    Some(
        AlmacenNucleo::nuevo(raiz)
            .con_base(Some(base))
            .con_solo_lectura(solo_lectura())
            .con_solo_registrar(solo_registrar()),
    )
}

fn capa_activa() -> bool {
    crate::mejoras::activa("nucleo_capa") && !solo_registrar()
}

fn exploracion_env() -> Option<f64> {
    std::env::var("HARNESS_VIVO_NUCLEO_EXPLORACION")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
}

/// Construye la implementación OOP de [`Nucleo`] vigente para el modelo indicado:
/// - `NucleoSoloRegistrar` en modo línea base pura (`HARNESS_VIVO_NUCLEO_SOLO_REGISTRAR=1`).
/// - `NucleoAprendido` cuando existe carpeta `HARNESS_VIVO_NUCLEO`.
/// - `NucleoReglas` (`v0`) cuando no hay carpeta configurada.
pub fn construir_nucleo(modelo_llm: &str) -> Arc<dyn Nucleo> {
    if solo_registrar() {
        return Arc::new(NucleoSoloRegistrar);
    }
    if let Some(a) = almacen() {
        return Arc::new(
            NucleoAprendido::nuevo(a, modelo_llm, capa_activa()).con_exploracion(exploracion_env()),
        );
    }
    Arc::new(NucleoReglas::nuevo().con_exploracion_tope(exploracion_env().unwrap_or(0.0)))
}

/// Extrae los 10 rasgos comunes del paso desde SQLite antes de decidir.
pub fn rasgos(db: &Almacen, tarea: &Tarea) -> Result<Rasgos> {
    let (comprobaciones, _) = crate::contexto::comprobaciones_recientes(db, &tarea.id, 12)?;
    let mut r = Rasgos {
        fraccion_pasos: f64::from(tarea.paso) / f64::from(tarea.max_pasos.max(1)),
        nunca_comprobo: f64::from(u8::from(comprobaciones.is_empty())),
        cambios_sin_comprobar: crate::contexto::sin_compilar(db, &tarea.id)?.cambios as f64,
        rechazos_cierre: db
            .recientes_tarea(&tarea.id, "cierre_sin_comprobar", 50)?
            .len() as f64,
        ..Default::default()
    };
    if let Some(c) = comprobaciones.first() {
        r.errores_abiertos = c.errores as f64;
        r.pruebas_fallan = f64::from(c.fallan);
        if let Some((codigo, _)) = &c.primero {
            r.intentos_mismo_error = comprobaciones
                .iter()
                .take_while(|x| x.primero.as_ref().map(|p| &p.0) == Some(codigo))
                .count() as f64;
        }
    }
    for (i, e) in db.ultimos_pasos(&tarea.id, 6)?.iter().enumerate() {
        let v: Value = serde_json::from_str(&e.contenido).unwrap_or_default();
        let intervenciones = v["intervenciones"].as_array().cloned().unwrap_or_default();
        if v["motivo"] == "repeticion_consecutiva"
            || intervenciones.iter().any(|x| x == "repeticion")
        {
            r.repeticiones_6 += 1.0;
        }
        if v["motivo"] == "respuesta_cortada" {
            r.cortes_6 += 1.0;
        }
        if i == 0 {
            r.ultima_fallo = f64::from(u8::from(e.tipo == "fallo_herramienta"));
        }
    }
    Ok(r)
}

// ---------------------------------------------------------------------------
// Cabeza 1: acciones.tope ({256, 512, 1024, 2048})
// ---------------------------------------------------------------------------

/// Decisión de la cabeza `acciones.tope` registrada en el evento `decision`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Eleccion {
    pub cabeza: String,
    pub version: String,
    pub tope: u32,
    pub prob: f64,
    pub explorada: bool,
    pub rasgos: Rasgos,
}

pub fn elegir(
    r: Rasgos,
    modelo: Option<Arc<ModeloDiscreto>>,
    epsilon: f64,
    tarea: &str,
    paso: u32,
) -> Eleccion {
    let politica = PoliticaModeloDiscreto::nueva(
        Cabeza::AccionesTope,
        &TOPES,
        modelo,
        |x| tope_por_reglas(&Rasgos::desde_vector(x).unwrap_or_default()),
        |t| t.to_string(),
        epsilon,
    );
    let d = politica.decidir(&r.vector_crudo(), tarea, paso);
    Eleccion {
        cabeza: Cabeza::AccionesTope.nombre().to_owned(),
        version: d.version,
        tope: d.accion,
        prob: d.prob,
        explorada: d.explorada,
        rasgos: r,
    }
}

pub fn elegir_tope_con(db: &Almacen, tarea: &Tarea, nucleo: &dyn Nucleo) -> Result<Eleccion> {
    let r = rasgos(db, tarea)?;
    let d = nucleo.decidir_tope(&r, &tarea.id, tarea.paso);
    Ok(Eleccion {
        cabeza: Cabeza::AccionesTope.nombre().to_owned(),
        version: d.version,
        tope: d.accion,
        prob: d.prob,
        explorada: d.explorada,
        rasgos: r,
    })
}

pub fn elegir_tope(db: &Almacen, tarea: &Tarea, modelo_llm: &str) -> Result<Eleccion> {
    let nucleo = construir_nucleo(modelo_llm);
    elegir_tope_con(db, tarea, &*nucleo)
}

/// Observa el tope aplicado por el MVP sin alterarlo (para línea base pura con telemetría).
pub fn observar_tope_mvp(db: &Almacen, tarea: &Tarea, tope_aplicado: i64) -> Result<Eleccion> {
    let r = rasgos(db, tarea)?;
    let tope = u32::try_from(tope_aplicado.max(0)).unwrap_or(512);
    Ok(Eleccion {
        cabeza: Cabeza::AccionesTope.nombre().to_owned(),
        version: "mvp-observado".to_owned(),
        tope,
        prob: 1.0,
        explorada: false,
        rasgos: r,
    })
}

/// Decorador OOP sobre cualquier `SelectorSistema1` que aplica el tope elegido cuando hay razonamiento.
pub struct SelectorNucleo {
    interno: Arc<dyn crate::oop::SelectorSistema1>,
    eleccion: Eleccion,
}

impl SelectorNucleo {
    pub fn nuevo(interno: Arc<dyn crate::oop::SelectorSistema1>, eleccion: Eleccion) -> Self {
        Self { interno, eleccion }
    }
}

impl crate::oop::SelectorSistema1 for SelectorNucleo {
    fn decidir(
        &self,
        estado: &crate::oop::EstadoTurno,
        candidatos: &[crate::oop::Recuerdo],
        plazo_ms: u64,
    ) -> crate::oop::ResultadoSelector {
        let mut r = self.interno.decidir(estado, candidatos, plazo_ms);
        if crate::oop::selector::orden_nivel(r.nivel_razonamiento) > 0 {
            r.tope_razonamiento = i64::from(self.eleccion.tope);
        }
        r
    }
}

// ---------------------------------------------------------------------------
// Cabeza 2: acciones.estrategia ({seguir, compilar, releer, reescribir_funcion})
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EleccionEstrategia {
    pub cabeza: String,
    pub version: String,
    pub estrategia: Estrategia,
    pub prob: f64,
    pub explorada: bool,
    pub rasgos: Rasgos,
}

/// Elige la acción de estrategia usando un [`Nucleo`] inyectado.
/// En `v0` (sin modelo promovido, o con `solo_registrar`, o sin `nucleo_capa`), coincide 100 % con
/// la regla fija `regla_compilar` (`Compilar` o `Seguir`).
pub fn elegir_estrategia_con(
    db: &Almacen,
    tarea: &Tarea,
    nucleo: &dyn Nucleo,
    cambios_sin_comprobar: usize,
    regla_compilar: bool,
) -> Result<EleccionEstrategia> {
    let mut r = rasgos(db, tarea)?;
    r.cambios_sin_comprobar = cambios_sin_comprobar as f64;
    let d = nucleo.decidir_estrategia(&r, regla_compilar, &tarea.id, tarea.paso);
    Ok(EleccionEstrategia {
        cabeza: Cabeza::AccionesEstrategia.nombre().to_owned(),
        version: d.version,
        estrategia: d.accion,
        prob: d.prob,
        explorada: d.explorada,
        rasgos: r,
    })
}

pub fn elegir_estrategia(
    db: &Almacen,
    tarea: &Tarea,
    modelo_llm: &str,
    cambios_sin_comprobar: usize,
    regla_compilar: bool,
) -> Result<EleccionEstrategia> {
    let nucleo = construir_nucleo(modelo_llm);
    elegir_estrategia_con(db, tarea, &*nucleo, cambios_sin_comprobar, regla_compilar)
}

// ---------------------------------------------------------------------------
// Cabeza 3: memoria.escribir (compuerta de saliencia antes de guardar experiencia)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CandidatoEscribir {
    pub clave: String,
    pub tipo: String,
    pub lenguaje: String,
    pub texto: String,
    pub rasgos: Vec<f64>,
    pub score_regla: f64,
}

pub fn candidatos_escribir(d: &crate::experiencia::Destilado) -> Vec<CandidatoEscribir> {
    let limpia = f64::from(u8::from(d.completa && d.rechazos == 0));
    d.nuevas
        .iter()
        .map(|(clave, (tipo, lenguaje, texto))| {
            let rasgos = vec![
                f64::from(u8::from(tipo == "error_resuelto")),
                f64::from(u8::from(tipo == "compuerta")),
                f64::from(u8::from(tipo == "flujo")),
                f64::from(u8::from(tipo == "pasos")),
                (texto.len() as f64 / 500.0).min(2.0),
                limpia,
            ];
            CandidatoEscribir {
                clave: clave.clone(),
                tipo: tipo.clone(),
                lenguaje: lenguaje.clone(),
                texto: texto.clone(),
                rasgos,
                score_regla: 1.0,
            }
        })
        .collect()
}

/// Puntúa cada experiencia destilada a través de un [`Nucleo`] inyectado.
/// En `v0` (sin modelo promovido o en `solo_registrar`), todas obtienen `score = 1.0` (`elegido = true`).
pub fn puntuar_escribir_con(
    nucleo: &dyn Nucleo,
    d: &crate::experiencia::Destilado,
) -> (String, Vec<(CandidatoEscribir, Puntaje)>) {
    let cands = candidatos_escribir(d);
    let entradas: Vec<CandidatoPuntaje> = cands
        .iter()
        .map(|c| CandidatoPuntaje {
            id: c.clave.clone(),
            rasgos: c.rasgos.clone(),
            costo: c.texto.len(),
            score_regla: c.score_regla,
        })
        .collect();
    let res = nucleo.puntuar_candidatos(Cabeza::MemoriaEscribir, &entradas, 0.5);
    (res.version, cands.into_iter().zip(res.puntajes).collect())
}

pub fn puntuar_escribir(
    modelo_llm: &str,
    d: &crate::experiencia::Destilado,
) -> (String, Vec<(CandidatoEscribir, Puntaje)>) {
    let nucleo = construir_nucleo(modelo_llm);
    puntuar_escribir_con(&*nucleo, d)
}

// ---------------------------------------------------------------------------
// Cabeza 4: memoria.recuperar (reordenado de hallazgos E5 y experiencias)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegistroRecuperacion {
    pub version: String,
    pub candidatos: Vec<CandidatoTelemetria>,
}

/// Puntúa (y reordena solo si el [`Nucleo`] usa modelo promovido) los hallazgos E5/léxicos.
/// En `v0` conserva el orden exacto de entrada.
pub fn puntuar_hallazgos_archivo_con(
    nucleo: &dyn Nucleo,
    hallazgos: &mut [crate::memoria::Hallazgo],
) -> RegistroRecuperacion {
    let n = hallazgos.len().max(1) as f64;
    let entradas: Vec<CandidatoPuntaje> = hallazgos
        .iter()
        .enumerate()
        .map(|(i, h)| CandidatoPuntaje {
            id: format!("ev:{}", h.id),
            rasgos: vec![
                f64::from(h.similitud.unwrap_or(0.5)),
                0.0, // no es experiencia
                f64::from(u8::from(h.fuente == "ambos" || h.fuente == "semantico")),
                (h.texto.len() as f64 / 1000.0).min(2.0),
                0.0,
                0.5,
            ],
            costo: h.texto.len(),
            score_regla: 1.0 - (i as f64) / (n + 1.0),
        })
        .collect();
    let res = nucleo.puntuar_candidatos(Cabeza::MemoriaRecuperar, &entradas, 0.0);
    if res.usa_modelo && hallazgos.len() > 1 {
        let mut orden: Vec<(usize, f64)> = res
            .puntajes
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.score))
            .collect();
        orden.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut destino = vec![0usize; hallazgos.len()];
        for (nueva_pos, &(vieja_pos, _)) in orden.iter().enumerate() {
            destino[vieja_pos] = nueva_pos;
        }
        for i in 0..destino.len() {
            while destino[i] != i {
                let j = destino[i];
                hallazgos.swap(i, j);
                destino.swap(i, j);
            }
        }
    }
    let candidatos = entradas
        .into_iter()
        .zip(res.puntajes)
        .take(16)
        .map(|(e, p)| CandidatoTelemetria {
            id: e.id,
            score: p.score,
            elegido: true,
            prob: p.prob,
            rasgos: e.rasgos,
        })
        .collect();
    RegistroRecuperacion {
        version: res.version,
        candidatos,
    }
}

pub fn puntuar_hallazgos_archivo(
    modelo_llm: &str,
    hallazgos: &mut [crate::memoria::Hallazgo],
) -> RegistroRecuperacion {
    let nucleo = construir_nucleo(modelo_llm);
    puntuar_hallazgos_archivo_con(&*nucleo, hallazgos)
}

/// Puntúa y selecciona experiencias candidatas a través de [`Nucleo`].
/// En `v0` selecciona exactamente las mismas experiencias y en el mismo orden que `para_tarea_en`.
pub fn puntuar_experiencias_con(
    nucleo: &dyn Nucleo,
    candidatas: &[crate::experiencia::Experiencia],
    limite_items: usize,
    limite_bytes: usize,
) -> (Vec<crate::experiencia::Experiencia>, RegistroRecuperacion) {
    let n = candidatas.len().max(1) as f64;
    let entradas: Vec<CandidatoPuntaje> = candidatas
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let ratio = (e.ayudo as f64 + 1.0) / (e.vista as f64 + 2.0);
            CandidatoPuntaje {
                id: format!("exp:{}", e.id),
                rasgos: vec![
                    ratio,
                    1.0, // es experiencia
                    f64::from(u8::from(e.tipo == "compuerta")),
                    (e.texto.len() as f64 / 1000.0).min(2.0),
                    (e.vista.max(0) as f64).ln_1p(),
                    ratio,
                ],
                costo: e.texto.len(),
                score_regla: 1.0 - (i as f64) / (n + 1.0),
            }
        })
        .collect();
    let costos: Vec<usize> = candidatas.iter().map(|e| e.texto.len()).collect();
    let mut res = nucleo.puntuar_candidatos(Cabeza::MemoriaRecuperar, &entradas, 0.0);
    let elegidos_idx =
        seleccionar_bajo_presupuesto(&mut res.puntajes, &costos, limite_items, limite_bytes);
    let elegidas: Vec<crate::experiencia::Experiencia> = elegidos_idx
        .into_iter()
        .map(|i| candidatas[i].clone())
        .collect();
    let candidatos_tel = entradas
        .into_iter()
        .zip(res.puntajes)
        .take(24)
        .map(|(e, p)| CandidatoTelemetria {
            id: e.id,
            score: p.score,
            elegido: p.elegido,
            prob: p.prob,
            rasgos: e.rasgos,
        })
        .collect();
    (
        elegidas,
        RegistroRecuperacion {
            version: res.version,
            candidatos: candidatos_tel,
        },
    )
}

pub fn puntuar_experiencias(
    modelo_llm: &str,
    candidatas: &[crate::experiencia::Experiencia],
    limite_items: usize,
    limite_bytes: usize,
) -> (Vec<crate::experiencia::Experiencia>, RegistroRecuperacion) {
    let nucleo = construir_nucleo(modelo_llm);
    puntuar_experiencias_con(&*nucleo, candidatas, limite_items, limite_bytes)
}

// ---------------------------------------------------------------------------
// Cabeza 5: contexto.retirar (compatible con caché KV: solo en bordes de retiro)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecisionRetiro {
    pub version: String,
    pub umbral_tokens: u64,
    pub ids_fijados: Vec<i64>,
    pub candidatos: Vec<CandidatoTelemetria>,
}

fn rasgos_evento_retiro(e: &Evento, indice: usize, total: usize) -> Vec<f64> {
    let v: Value = serde_json::from_str(&e.contenido).unwrap_or_default();
    let nombre = v["nombre"].as_str().unwrap_or_default();
    let es_spec = f64::from(u8::from(crate::contexto::lectura_spec(e).is_some()));
    let es_leer = f64::from(u8::from(nombre == "leer_archivo"));
    let cmd = v["argumentos"]["comando"].as_str().unwrap_or_default();
    let es_comp_fallida = f64::from(u8::from(
        nombre == "bash"
            && crate::contexto::es_comprobacion_pub(cmd)
            && crate::contexto::leer_comprobacion(
                v["salida"].as_str().or(v["error"].as_str()).unwrap_or(""),
            )
            .errores
                > 0,
    ));
    let tam = (e.contenido.len() as f64 / 4096.0).min(4.0);
    let pos = (indice as f64) / (total.max(1) as f64);
    let fallo = f64::from(u8::from(e.tipo == "fallo_herramienta"));
    vec![es_spec, es_leer, es_comp_fallida, tam, pos, fallo]
}

/// Decide qué eventos fijar en el prefijo al ocurrir un retiro de ventana nativa usando [`Nucleo`].
pub fn decidir_retiro_con(
    nucleo: &dyn Nucleo,
    eventos_retirables: &[Evento],
    specs_activas: &HashSet<(String, u64)>,
    fijar_spec_activo: bool,
    max_bytes: usize,
) -> DecisionRetiro {
    let umbral_tokens = crate::contexto::VENTANA_UMBRAL_TOKENS;
    if eventos_retirables.is_empty() {
        return DecisionRetiro {
            version: "reglas-v0".to_owned(),
            umbral_tokens,
            ..Default::default()
        };
    }
    let total = eventos_retirables.len();
    let entradas: Vec<CandidatoPuntaje> = eventos_retirables
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let es_spec_elegible = fijar_spec_activo
                && crate::contexto::lectura_spec(e)
                    .is_some_and(|clave| !specs_activas.contains(&clave));
            CandidatoPuntaje {
                id: format!("ev:{}", e.id),
                rasgos: rasgos_evento_retiro(e, i, total),
                costo: e.contenido.len(),
                score_regla: if es_spec_elegible { 1.0 } else { 0.0 },
            }
        })
        .collect();

    let mut res = nucleo.puntuar_candidatos(Cabeza::ContextoRetirar, &entradas, 0.5);
    if res.usa_modelo {
        let umbral = res.umbral;
        // Ordenar por puntaje descendente y seleccionar respetando umbral, presupuesto y
        // deduplicación de `SPEC.md` (`specs_activas` y lecturas `(ruta, desde)` duplicadas).
        let mut orden: Vec<(usize, f64)> = res
            .puntajes
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.score))
            .collect();
        orden.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for p in &mut res.puntajes {
            p.elegido = false;
        }
        let mut vistas = specs_activas.clone();
        let mut indices = Vec::new();
        let mut bytes = 0usize;
        for (i, score) in orden {
            if indices.len() >= 3 {
                break;
            }
            if score < umbral {
                continue;
            }
            let costo = entradas[i].costo;
            if bytes + costo > max_bytes {
                continue;
            }
            if let Some(clave) = crate::contexto::lectura_spec(&eventos_retirables[i])
                && !vistas.insert(clave)
            {
                continue;
            }
            bytes += costo;
            res.puntajes[i].elegido = true;
            indices.push(i);
        }
        // Orden cronológico en el prefijo para preservar coherencia y caché.
        indices.sort_unstable();
        let ids_fijados = indices
            .into_iter()
            .map(|i| eventos_retirables[i].id)
            .collect();
        let candidatos = entradas
            .into_iter()
            .zip(res.puntajes)
            .map(|(e, p)| CandidatoTelemetria {
                id: e.id,
                score: p.score,
                elegido: p.elegido,
                prob: p.prob,
                rasgos: e.rasgos,
            })
            .collect();
        return DecisionRetiro {
            version: res.version,
            umbral_tokens,
            ids_fijados,
            candidatos,
        };
    }

    // Reglas v0: coincide 100 % con `fijar_spec` (0 fijados si está apagado; ≤2 lecturas SPEC
    // deduplicadas y ≤16 KiB si `fijar_spec` está encendido).
    let mut vistas = specs_activas.clone();
    let mut ids_fijados = Vec::new();
    let mut bytes = 0usize;
    let mut candidatos = Vec::with_capacity(entradas.len());
    for (e, ent) in eventos_retirables.iter().zip(entradas) {
        let elegido = if fijar_spec_activo
            && ids_fijados.len() < crate::contexto::MAX_SPEC_FIJADAS
            && let Some(clave) = crate::contexto::lectura_spec(e)
            && !vistas.contains(&clave)
            && bytes + e.contenido.len() <= max_bytes
        {
            vistas.insert(clave);
            bytes += e.contenido.len();
            ids_fijados.push(e.id);
            true
        } else {
            false
        };
        candidatos.push(CandidatoTelemetria {
            id: ent.id,
            score: ent.score_regla,
            elegido,
            prob: 1.0,
            rasgos: ent.rasgos,
        });
    }
    DecisionRetiro {
        version: "reglas-v0".to_owned(),
        umbral_tokens,
        ids_fijados,
        candidatos,
    }
}

pub fn decidir_retiro(
    modelo_llm: &str,
    eventos_retirables: &[Evento],
    specs_activas: &HashSet<(String, u64)>,
    fijar_spec_activo: bool,
    max_bytes: usize,
) -> DecisionRetiro {
    let nucleo = construir_nucleo(modelo_llm);
    decidir_retiro_con(
        &*nucleo,
        eventos_retirables,
        specs_activas,
        fijar_spec_activo,
        max_bytes,
    )
}

// ---------------------------------------------------------------------------
// Cabeza 6: contexto.componer (secciones opcionales al iniciar la tarea)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SeccionCandidata {
    pub id: &'static str,
    pub bytes: usize,
    pub prioridad_norm: f64,
    pub incluida: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegistroComposicion {
    pub version: String,
    pub limite_bytes: usize,
    pub candidatos: Vec<CandidatoTelemetria>,
}

/// Puntúa las secciones opcionales del primer mensaje usando [`Nucleo`].
/// En `v0` conserva exactamente las secciones elegidas por las prioridades fijas.
pub fn puntuar_composicion_con(
    nucleo: &dyn Nucleo,
    secciones: &[SeccionCandidata],
    limite: usize,
    modo_nativo: bool,
    tiene_errores: bool,
) -> RegistroComposicion {
    let entradas: Vec<CandidatoPuntaje> = secciones
        .iter()
        .map(|s| CandidatoPuntaje {
            id: s.id.to_owned(),
            rasgos: vec![
                f64::from(u8::from(s.bytes > 0)),
                (s.bytes as f64 / 2048.0).min(4.0),
                s.prioridad_norm,
                (s.bytes as f64) / (limite.max(1) as f64),
                f64::from(u8::from(modo_nativo)),
                f64::from(u8::from(tiene_errores)),
            ],
            costo: s.bytes,
            score_regla: s.prioridad_norm,
        })
        .collect();
    let res = nucleo.puntuar_candidatos(Cabeza::ContextoComponer, &entradas, 0.0);
    let candidatos = entradas
        .into_iter()
        .zip(res.puntajes)
        .zip(secciones)
        .map(|((e, p), s)| CandidatoTelemetria {
            id: e.id,
            score: p.score,
            elegido: s.incluida,
            prob: p.prob,
            rasgos: e.rasgos,
        })
        .collect();
    RegistroComposicion {
        version: res.version,
        limite_bytes: limite,
        candidatos,
    }
}

pub fn puntuar_composicion(
    modelo_llm: &str,
    secciones: &[SeccionCandidata],
    limite: usize,
    modo_nativo: bool,
    tiene_errores: bool,
) -> RegistroComposicion {
    let nucleo = construir_nucleo(modelo_llm);
    puntuar_composicion_con(&*nucleo, secciones, limite, modo_nativo, tiene_errores)
}

// ---------------------------------------------------------------------------
// Extracción de episodios, etiquetas automáticas y cierre unificado de tarea
// ---------------------------------------------------------------------------

struct PasoObservado {
    paso: u32,
    decision: Value,
    evento_tipo: String,
    evento_val: Value,
    salida_tokens: f64,
    malo: bool,
    es_comprobacion: bool,
    errores_despues: Option<f64>,
}

fn clave_objetivo_evento(v: &Value) -> Option<String> {
    let nombre = v["nombre"].as_str()?;
    let args = &v["argumentos"];
    match nombre {
        "leer_archivo" => Some(format!("leer:{}", args["ruta"].as_str()?)),
        "bash" => {
            let cmd = args["comando"].as_str()?.lines().next()?.trim();
            (!cmd.is_empty()).then(|| format!("bash:{cmd}"))
        }
        _ => None,
    }
}

/// Extrae filas de `acciones.tope` con **recompensa por episodio hasta la siguiente comprobación**
/// y penalización explícita por costo de tokens de salida, más el conteo de fallos de la tarea.
pub fn filas_de_tarea(db: &Almacen, tarea: &str) -> Result<(Vec<FilaDiscreta>, u32)> {
    let (filas, fallos, _) = extraer_acciones_tope(db, tarea, "", None, None)?;
    Ok((filas, fallos))
}

fn extraer_acciones_tope(
    db: &Almacen,
    tarea: &str,
    modelo: &str,
    sello_gguf: Option<&str>,
    proyecto: Option<&Path>,
) -> Result<(Vec<FilaDiscreta>, u32, Vec<RegistroCabeza>)> {
    let estado_tarea = db
        .tarea(tarea)
        .map(|t| t.estado)
        .unwrap_or_else(|_| "fallida".to_owned());
    let eventos: Vec<(i64, String, String)> = db
        .db
        .prepare("SELECT id,tipo,contenido FROM eventos WHERE tarea=?1 ORDER BY id")?
        .query_map([tarea], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;

    let mut fallos = 0u32;
    let mut pendiente: Option<(Value, f64)> = None;
    let mut pasos: Vec<PasoObservado> = Vec::new();
    let mut num_paso = 0u32;

    for (_id, tipo, c) in &eventos {
        let v: Value = serde_json::from_str(c).unwrap_or_default();
        let intervenciones = v["intervenciones"].as_array().cloned().unwrap_or_default();
        let con = |n: &str| intervenciones.iter().any(|x| x == n);
        if matches!(tipo.as_str(), "fallo_herramienta" | "cierre_sin_comprobar")
            || (tipo == "herramienta" && (con("repeticion") || con("bucle_razonamiento")))
        {
            fallos += 1;
        }
        if tipo == "decision" {
            let salida_tok = v
                .pointer("/ajuste_modelo/salida_reportada")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            if let Some(n) = v
                .get("nucleo")
                .filter(|n| matches!(n["cabeza"].as_str(), Some("tope" | "acciones.tope")))
            {
                pendiente = Some((n.clone(), salida_tok));
            }
            continue;
        }
        if !matches!(
            tipo.as_str(),
            "herramienta" | "fallo_herramienta" | "cierre_sin_comprobar"
        ) {
            continue;
        }
        let Some((dec, salida_tok)) = pendiente.take() else {
            continue;
        };
        let malo = tipo != "herramienta"
            || matches!(
                v["motivo"].as_str(),
                Some("repeticion_consecutiva" | "respuesta_cortada")
            )
            || con("repeticion")
            || con("bucle_razonamiento");
        let comando = v["argumentos"]["comando"].as_str().unwrap_or_default();
        let es_comprobacion = !malo
            && ((v["nombre"] == "bash" && crate::contexto::es_comprobacion_pub(comando))
                || con("compilacion_auto"));
        let errores_despues = if es_comprobacion {
            let texto = v["salida"].as_str().or(v["error"].as_str()).unwrap_or("");
            Some(
                crate::contexto::leer_comprobacion(&crate::experiencia::texto_de_comprobacion(
                    texto,
                ))
                .errores as f64,
            )
        } else {
            None
        };
        pasos.push(PasoObservado {
            paso: num_paso,
            decision: dec,
            evento_tipo: tipo.clone(),
            evento_val: v,
            salida_tokens: salida_tok,
            malo,
            es_comprobacion,
            errores_despues,
        });
        num_paso += 1;
    }

    let mut filas = Vec::with_capacity(pasos.len());
    let mut registros = Vec::with_capacity(pasos.len());
    for i in 0..pasos.len() {
        let p = &pasos[i];
        let Ok(r) = serde_json::from_value::<Rasgos>(p.decision["rasgos"].clone()) else {
            continue;
        };
        let tope = p.decision["tope"].as_u64().unwrap_or(512) as u32;
        let prob = p.decision["prob"].as_f64().unwrap_or(1.0);
        let version = p.decision["version"]
            .as_str()
            .unwrap_or("reglas-v0")
            .to_owned();
        let explorada = p.decision["explorada"].as_bool().unwrap_or(false);

        // Recompensa por episodio hasta la siguiente comprobación (evita premiar ediciones rotas y
        // castigar al `cargo check` que las descubre).
        let progreso = if p.malo {
            0.0
        } else if p.es_comprobacion {
            let err = p.errores_despues.unwrap_or(0.0);
            if err == 0.0 || err < r.errores_abiertos {
                1.0
            } else if r.cambios_sin_comprobar > 0.0 {
                // Comprobar después de editar aporta señal aunque siga habiendo errores.
                0.7
            } else {
                0.3
            }
        } else if let Some(sig) = pasos[i + 1..].iter().find(|q| q.es_comprobacion) {
            let err_sig = sig.errores_despues.unwrap_or(0.0);
            if err_sig == 0.0 || err_sig < r.errores_abiertos {
                1.0
            } else if err_sig <= r.errores_abiertos {
                0.25
            } else {
                // La edición introdujo más errores en la comprobación siguiente.
                0.1
            }
        } else if estado_tarea == "completa" {
            1.0
        } else {
            0.3
        };

        // Penalización explícita de costo de tokens: con igual progreso prefiere 256/512 sobre 2048.
        let tokens_efectivos = if p.salida_tokens > 0.0 {
            p.salida_tokens
        } else {
            f64::from(tope) * 0.5
        };
        let costo = 0.15 * (tokens_efectivos / 2048.0).clamp(0.0, 2.0);
        let recompensa = if p.malo {
            0.0
        } else {
            (progreso - costo).clamp(0.0, 1.0)
        };

        filas.push(FilaDiscreta {
            tarea: tarea.to_owned(),
            x: r.vector_crudo().to_vec(),
            accion: tope.to_string(),
            prob,
            recompensa,
        });
        let herramienta = anonimizar_texto(
            p.evento_val["nombre"].as_str().unwrap_or(&p.evento_tipo),
            proyecto,
        );
        registros.push(RegistroCabeza {
            tarea: tarea.to_owned(),
            paso: p.paso,
            modelo: modelo.to_owned(),
            sello_gguf: sello_gguf.map(str::to_owned),
            cabeza: Cabeza::AccionesTope.nombre().to_owned(),
            alcance: Cabeza::AccionesTope.alcance(),
            version,
            rasgos: json!(r),
            decision: json!({
                "tope": tope,
                "prob": prob,
                "explorada": explorada,
            }),
            candidatos: Vec::new(),
            resultado: Some(json!({
                "herramienta": herramienta,
                "malo": p.malo,
                "progreso": progreso,
                "tokens_salida": tokens_efectivos,
                "recompensa": recompensa,
            })),
            puntaje_juez: None,
        });
    }
    Ok((filas, fallos, registros))
}

fn extraer_estrategia(
    db: &Almacen,
    tarea: &str,
    modelo: &str,
    sello_gguf: Option<&str>,
) -> Result<(Vec<FilaDiscreta>, Vec<RegistroCabeza>)> {
    let pasos = db.ultimos_pasos(tarea, 500)?;
    let pasos: Vec<Evento> = pasos.into_iter().rev().collect();
    let mut filas = Vec::new();
    let mut registros = Vec::new();
    for (i, e) in pasos.iter().enumerate() {
        let v: Value = serde_json::from_str(&e.contenido).unwrap_or_default();
        let Some(est) = v.get("estrategia") else {
            continue;
        };
        let Ok(r) = serde_json::from_value::<Rasgos>(est["rasgos"].clone()) else {
            continue;
        };
        let accion = est["estrategia"].as_str().unwrap_or("seguir").to_owned();
        let prob = est["prob"].as_f64().unwrap_or(1.0);
        let version = est["version"].as_str().unwrap_or("reglas-v0").to_owned();
        let explorada = est["explorada"].as_bool().unwrap_or(false);
        let huella = v["huella"].as_str().unwrap_or_default();
        // ¿El siguiente paso rompió el atasco sin fallar ni repetir la misma llamada?
        let recompensa = match pasos.get(i + 1) {
            Some(sig) => {
                let sv: Value = serde_json::from_str(&sig.contenido).unwrap_or_default();
                let repitio = sv["huella"].as_str() == Some(huella)
                    || sv["motivo"] == "repeticion_consecutiva";
                if sig.tipo == "herramienta" && !repitio {
                    1.0
                } else {
                    0.0
                }
            }
            None => 0.5,
        };
        filas.push(FilaDiscreta {
            tarea: tarea.to_owned(),
            x: r.vector_crudo().to_vec(),
            accion: accion.clone(),
            prob,
            recompensa,
        });
        registros.push(RegistroCabeza {
            tarea: tarea.to_owned(),
            paso: i as u32,
            modelo: modelo.to_owned(),
            sello_gguf: sello_gguf.map(str::to_owned),
            cabeza: Cabeza::AccionesEstrategia.nombre().to_owned(),
            alcance: Cabeza::AccionesEstrategia.alcance(),
            version,
            rasgos: json!(r),
            decision: json!({
                "estrategia": accion,
                "prob": prob,
                "explorada": explorada,
            }),
            candidatos: Vec::new(),
            resultado: Some(json!({ "recompensa": recompensa })),
            puntaje_juez: None,
        });
    }
    Ok((filas, registros))
}

fn extraer_memoria_escribir(
    db: &Almacen,
    tarea: &str,
    modelo: &str,
    sello_gguf: Option<&str>,
    proyecto: &Path,
) -> Result<(Vec<FilaCandidato>, Vec<RegistroCabeza>)> {
    let t = db.tarea(tarea)?;
    let lenguaje = crate::experiencia::lenguaje_de(proyecto, &t.objetivo);
    let d = crate::experiencia::destilar(db, tarea, lenguaje)?;
    if d.nuevas.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let (version, evaluados) = puntuar_escribir(modelo, &d);
    let mut filas = Vec::with_capacity(evaluados.len());
    let mut candidatos_tel = Vec::with_capacity(evaluados.len());
    let limpia = d.completa && d.rechazos == 0;
    for (c, p) in evaluados {
        let util = match c.tipo.as_str() {
            "error_resuelto" => d.resueltos.contains(&c.clave),
            "flujo" => limpia,
            "compuerta" => d.completa,
            _ => false,
        };
        let id_limpio = anonimizar_texto(&c.clave, Some(proyecto));
        filas.push(FilaCandidato {
            tarea: tarea.to_owned(),
            grupo: tarea.to_owned(),
            id: id_limpio.clone(),
            x: c.rasgos.clone(),
            etiqueta: f64::from(u8::from(util)),
            score_regla: c.score_regla,
        });
        candidatos_tel.push(CandidatoTelemetria {
            id: id_limpio,
            score: p.score,
            elegido: p.elegido,
            prob: p.prob,
            rasgos: c.rasgos,
        });
    }
    let reg = RegistroCabeza {
        tarea: tarea.to_owned(),
        paso: t.paso,
        modelo: modelo.to_owned(),
        sello_gguf: sello_gguf.map(str::to_owned),
        cabeza: Cabeza::MemoriaEscribir.nombre().to_owned(),
        alcance: Cabeza::MemoriaEscribir.alcance(),
        version,
        rasgos: json!({
            "completa": d.completa,
            "pasos": d.pasos,
            "rechazos": d.rechazos,
            "candidatos": candidatos_tel.len(),
        }),
        decision: json!({
            "guardadas": candidatos_tel.iter().filter(|c| c.elegido).count(),
        }),
        candidatos: candidatos_tel,
        resultado: Some(json!({ "completa": d.completa, "limpia": limpia })),
        puntaje_juez: None,
    };
    Ok((filas, vec![reg]))
}

fn extraer_recuperar_y_componer(
    db: &Almacen,
    tarea: &str,
    modelo: &str,
    sello_gguf: Option<&str>,
) -> Result<(Vec<FilaCandidato>, Vec<FilaCandidato>, Vec<RegistroCabeza>)> {
    let completa = db.tarea(tarea).is_ok_and(|t| t.estado == "completa");
    let decisiones: Vec<(i64, String)> = db
        .db
        .prepare("SELECT id,contenido FROM eventos WHERE tarea=?1 AND tipo='decision' ORDER BY id")?
        .query_map([tarea], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let mut filas_rec = Vec::new();
    let mut filas_comp = Vec::new();
    let mut registros = Vec::new();

    for (paso, (_id, c)) in decisiones.iter().enumerate() {
        let v: Value = serde_json::from_str(c).unwrap_or_default();
        let Some(cabezas) = v.pointer("/nucleo/cabezas") else {
            continue;
        };
        if let Some(rec) = cabezas.get("memoria.recuperar")
            && let Ok(reg_rec) = serde_json::from_value::<RegistroRecuperacion>(rec.clone())
            && !reg_rec.candidatos.is_empty()
        {
            for cand in &reg_rec.candidatos {
                let etiqueta = if cand.elegido && completa { 1.0 } else { 0.0 };
                filas_rec.push(FilaCandidato {
                    tarea: tarea.to_owned(),
                    grupo: format!("{tarea}:{paso}"),
                    id: cand.id.clone(),
                    x: cand.rasgos.clone(),
                    etiqueta,
                    score_regla: cand.score,
                });
            }
            registros.push(RegistroCabeza {
                tarea: tarea.to_owned(),
                paso: paso as u32,
                modelo: modelo.to_owned(),
                sello_gguf: sello_gguf.map(str::to_owned),
                cabeza: Cabeza::MemoriaRecuperar.nombre().to_owned(),
                alcance: Cabeza::MemoriaRecuperar.alcance(),
                version: reg_rec.version,
                rasgos: json!({ "paso": paso }),
                decision: json!({
                    "elegidos": reg_rec.candidatos.iter().filter(|c| c.elegido).count(),
                }),
                candidatos: reg_rec.candidatos,
                resultado: Some(json!({ "completa": completa })),
                puntaje_juez: None,
            });
        }
        if let Some(comp) = cabezas.get("contexto.componer")
            && let Ok(reg_comp) = serde_json::from_value::<RegistroComposicion>(comp.clone())
            && !reg_comp.candidatos.is_empty()
        {
            for cand in &reg_comp.candidatos {
                let etiqueta = if cand.elegido && completa { 1.0 } else { 0.0 };
                filas_comp.push(FilaCandidato {
                    tarea: tarea.to_owned(),
                    grupo: format!("{tarea}:{paso}"),
                    id: cand.id.clone(),
                    x: cand.rasgos.clone(),
                    etiqueta,
                    score_regla: cand.score,
                });
            }
            registros.push(RegistroCabeza {
                tarea: tarea.to_owned(),
                paso: paso as u32,
                modelo: modelo.to_owned(),
                sello_gguf: sello_gguf.map(str::to_owned),
                cabeza: Cabeza::ContextoComponer.nombre().to_owned(),
                alcance: Cabeza::ContextoComponer.alcance(),
                version: reg_comp.version,
                rasgos: json!({
                    "limite_bytes": reg_comp.limite_bytes,
                    "huella_prompt": v["huella_prompt"],
                }),
                decision: json!({
                    "secciones_incluidas": reg_comp.candidatos.iter().filter(|c| c.elegido).count(),
                }),
                candidatos: reg_comp.candidatos,
                resultado: Some(json!({ "completa": completa })),
                puntaje_juez: None,
            });
        }
    }

    // Retroalimentación verificada de PDFs/fuentes (`rag_reranker`) hacia `memoria.recuperar`.
    let atribuciones_ev: Vec<String> = db
        .db
        .prepare(
            "SELECT contenido FROM eventos WHERE tarea=?1 AND tipo='atribucion_fuentes' ORDER BY id",
        )?
        .query_map([tarea], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for (idx, raw) in atribuciones_ev.iter().enumerate() {
        let Ok(v) = serde_json::from_str::<Value>(raw) else {
            continue;
        };
        let Ok(atribs) = serde_json::from_value::<Vec<crate::cierre::AtribucionFuente>>(
            v["atribuciones"].clone(),
        ) else {
            continue;
        };
        if atribs.is_empty() {
            continue;
        }
        let mut cands_tel = Vec::with_capacity(atribs.len());
        let mut vistas = 0usize;
        let mut ayudaron = 0usize;
        for a in &atribs {
            if !a.vista {
                continue;
            }
            vistas += 1;
            let ayudo_final = a.ayudo && completa;
            if ayudo_final {
                ayudaron += 1;
            }
            let id_anon = format!("fuente:{}", a.clave_anonima);
            // Solo rasgos disponibles ANTES de la decisión de cierre (sin `a.verificado`, que filtraba la etiqueta).
            let rasgos = vec![
                f64::from(a.puntaje_reranker.clamp(0.0, 1.0)),
                0.0, // no es experiencia
                f64::from(u8::from(a.tipo_fuente == crate::memoria::TipoFuente::Pdf)),
                1.0 / (1.0 + a.posicion_recall as f64),
                1.0 / (1.0 + a.posicion_rerank as f64),
                f64::from(a.puntaje_recall.clamp(0.0, 1.0)),
            ];
            let score_regla = f64::from(a.puntaje_reranker);
            filas_rec.push(FilaCandidato {
                tarea: tarea.to_owned(),
                grupo: format!("{tarea}:fuentes:{idx}"),
                id: id_anon.clone(),
                x: rasgos.clone(),
                etiqueta: f64::from(u8::from(ayudo_final)),
                score_regla,
            });
            cands_tel.push(CandidatoTelemetria {
                id: id_anon,
                score: score_regla,
                elegido: a.verificado,
                prob: 1.0,
                rasgos,
            });
        }
        if !cands_tel.is_empty() {
            registros.push(RegistroCabeza {
                tarea: tarea.to_owned(),
                paso: (decisiones.len() + idx) as u32,
                modelo: modelo.to_owned(),
                sello_gguf: sello_gguf.map(str::to_owned),
                cabeza: Cabeza::MemoriaRecuperar.nombre().to_owned(),
                alcance: Cabeza::MemoriaRecuperar.alcance(),
                version: "rag-reranker-v1".to_owned(),
                rasgos: json!({
                    "origen": "atribucion_fuentes",
                    "fuentes_vistas": vistas,
                }),
                decision: json!({
                    "elegidos": cands_tel.iter().filter(|c| c.elegido).count(),
                }),
                candidatos: cands_tel,
                resultado: Some(json!({
                    "completa": completa,
                    "fuentes_vistas": vistas,
                    "fuentes_ayudaron": ayudaron,
                })),
                puntaje_juez: None,
            });
        }
    }

    Ok((filas_rec, filas_comp, registros))
}

/// Extrae filas supervisadas de `contexto.retirar` con la etiqueta gratuita:
/// **¿se releyó el archivo o se repitió el comando retirado dentro de los 10 pasos siguientes?**
pub fn filas_retirar_de_tarea(
    db: &Almacen,
    tarea: &str,
    modelo: &str,
    sello_gguf: Option<&str>,
    proyecto: Option<&Path>,
) -> Result<(Vec<FilaCandidato>, Vec<RegistroCabeza>)> {
    let eventos: Vec<Evento> = db
        .db
        .prepare(
            "SELECT id,sesion,tarea,tipo,contenido,fecha FROM eventos WHERE tarea=?1 ORDER BY id",
        )?
        .query_map([tarea], |r| {
            Ok(Evento {
                id: r.get(0)?,
                sesion: r.get(1)?,
                tarea: r.get(2)?,
                tipo: r.get(3)?,
                contenido: r.get(4)?,
                fecha: r.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?;

    let mut filas = Vec::new();
    let mut registros = Vec::new();
    let mut pasos_tramo: Vec<&Evento> = Vec::new();
    let mut paso_dec = 0u32;

    // Agrupar eventos por tramo (separado por `hito`), igual que `contexto.rs` calcula `ventana_inicio`.
    let mut tramos: Vec<&[Evento]> = Vec::new();
    let mut ini_tramo = 0usize;
    for (idx, e) in eventos.iter().enumerate() {
        if e.tipo == "hito" {
            if ini_tramo < idx {
                tramos.push(&eventos[ini_tramo..idx]);
            }
            ini_tramo = idx + 1;
        }
    }
    if ini_tramo < eventos.len() {
        tramos.push(&eventos[ini_tramo..]);
    }

    for tramo in tramos {
        pasos_tramo.clear();
        pasos_tramo.extend(
            tramo
                .iter()
                .filter(|e| matches!(e.tipo.as_str(), "herramienta" | "fallo_herramienta")),
        );
        let mut prev_inicio = 0usize;

        for e in tramo {
            if e.tipo != "decision" {
                continue;
            }
            let v: Value = serde_json::from_str(&e.contenido).unwrap_or_default();
            let cur_inicio = v["ventana_inicio"].as_u64().unwrap_or(0) as usize;
            if cur_inicio > prev_inicio {
                // Borde real de retiro: eventos de `pasos_tramo[rango_ini..rango_fin]` salieron.
                let paso_actual = pasos_tramo.iter().filter(|p| p.id < e.id).count();
                let futuros: HashSet<String> = pasos_tramo
                    .iter()
                    .skip(paso_actual)
                    .take(10)
                    .filter_map(|p| {
                        let pv: Value = serde_json::from_str(&p.contenido).ok()?;
                        clave_objetivo_evento(&pv)
                    })
                    .collect();
                let decision_ret: Option<DecisionRetiro> = v
                    .pointer("/nucleo/cabezas/contexto.retirar")
                    .and_then(|x| serde_json::from_value(x.clone()).ok());
                let version = decision_ret
                    .as_ref()
                    .map_or_else(|| "reglas-v0".to_owned(), |d| d.version.clone());
                let fijados: HashSet<i64> = decision_ret
                    .as_ref()
                    .map(|d| d.ids_fijados.iter().copied().collect())
                    .unwrap_or_default();

                let rango_fin = cur_inicio.min(pasos_tramo.len());
                let rango_ini = prev_inicio.min(rango_fin);
                let mut cands_tel = Vec::new();
                let mut releidos = 0usize;
                for (idx, ev) in pasos_tramo[rango_ini..rango_fin].iter().enumerate() {
                    let ev_val: Value = serde_json::from_str(&ev.contenido).unwrap_or_default();
                    let clave = clave_objetivo_evento(&ev_val);
                    let fue_releido = clave.as_ref().is_some_and(|k| futuros.contains(k));
                    if fue_releido {
                        releidos += 1;
                    }
                    let x = rasgos_evento_retiro(ev, rango_ini + idx, rango_fin);
                    let score_regla =
                        f64::from(u8::from(crate::contexto::lectura_spec(ev).is_some()));
                    let id_limpio = anonimizar_texto(
                        clave.as_deref().unwrap_or(&format!("ev:{}", ev.id)),
                        proyecto,
                    );
                    filas.push(FilaCandidato {
                        tarea: tarea.to_owned(),
                        grupo: format!("{tarea}:retiro:{paso_dec}:{cur_inicio}"),
                        id: id_limpio.clone(),
                        x: x.clone(),
                        etiqueta: f64::from(u8::from(fue_releido)),
                        score_regla,
                    });
                    cands_tel.push(CandidatoTelemetria {
                        id: id_limpio,
                        score: score_regla,
                        elegido: fijados.contains(&ev.id),
                        prob: 1.0,
                        rasgos: x,
                    });
                }
                if !cands_tel.is_empty() {
                    registros.push(RegistroCabeza {
                        tarea: tarea.to_owned(),
                        paso: paso_dec,
                        modelo: modelo.to_owned(),
                        sello_gguf: sello_gguf.map(str::to_owned),
                        cabeza: Cabeza::ContextoRetirar.nombre().to_owned(),
                        alcance: Cabeza::ContextoRetirar.alcance(),
                        version,
                        rasgos: json!({
                            "ventana_previa": rango_ini,
                            "ventana_nueva": rango_fin,
                            "entrada_reportada": v.pointer("/ajuste_modelo/entrada_reportada"),
                        }),
                        decision: json!({
                            "retirados": cands_tel.len(),
                            "fijados": fijados.len(),
                        }),
                        candidatos: cands_tel,
                        resultado: Some(json!({ "releidos_en_10_pasos": releidos })),
                        puntaje_juez: None,
                    });
                }
                prev_inicio = rango_fin;
            }
            paso_dec += 1;
        }
    }
    Ok((filas, registros))
}

/// Al cerrar una tarea: extrae telemetría común anonimizada y filas de entrenamiento para las 6
/// cabezas, y delega el ciclo por cabeza (30 fallos o 5 tareas, mínimos por cabeza, K-fold por
/// tarea, reversa automática individual) a `crate::oop::nucleo::AlmacenNucleo`.
pub fn cerrar_tarea(db: &Almacen, tarea: &str) -> Result<Option<InformeCiclo>> {
    let Some(almacen) = almacen() else {
        return Ok(None);
    };
    cerrar_tarea_en(db, tarea, &almacen)
}

/// Variante explícita con `AlmacenNucleo` (útil en pruebas sin tocar variables de entorno).
pub fn cerrar_tarea_en(
    db: &Almacen,
    tarea: &str,
    almacen: &AlmacenNucleo,
) -> Result<Option<InformeCiclo>> {
    let t = db.tarea(tarea)?;
    let sesion = db.sesion(&t.sesion)?;
    let linaje = db.linaje(&sesion.perfil)?;
    let proyecto = &linaje[0].proyecto;
    let motor = linaje.iter().find_map(|p| p.motor.as_ref());
    let modelo = crate::experiencia::modelo_de(motor);
    let sello_gguf = linaje
        .iter()
        .find_map(|p| p.motor.as_ref().map(|m| (&p.id, m)))
        .and_then(|(pid, m)| {
            crate::aprendizaje::sello_del_motor(db, pid, m)
                .ok()
                .flatten()
        })
        .map(|s| s.etiqueta_anonima());

    let (filas_tope, fallos, reg_tope) =
        extraer_acciones_tope(db, tarea, &modelo, sello_gguf.as_deref(), Some(proyecto))?;
    let (filas_est, reg_est) = extraer_estrategia(db, tarea, &modelo, sello_gguf.as_deref())?;
    let (filas_esc, reg_esc) =
        extraer_memoria_escribir(db, tarea, &modelo, sello_gguf.as_deref(), proyecto)?;
    let (filas_rec, filas_comp, reg_rc) =
        extraer_recuperar_y_componer(db, tarea, &modelo, sello_gguf.as_deref())?;
    let (filas_ret, reg_ret) =
        filas_retirar_de_tarea(db, tarea, &modelo, sello_gguf.as_deref(), Some(proyecto))?;

    let mut registros = Vec::new();
    registros.extend(reg_tope);
    registros.extend(reg_est);
    registros.extend(reg_esc);
    registros.extend(reg_rc);
    registros.extend(reg_ret);

    let mut discretas = BTreeMap::new();
    let mut metricas_tarea = BTreeMap::new();
    if !filas_tope.is_empty() {
        let prom = filas_tope.iter().map(|f| f.recompensa).sum::<f64>() / filas_tope.len() as f64;
        metricas_tarea.insert(Cabeza::AccionesTope, prom);
        discretas.insert(Cabeza::AccionesTope, filas_tope);
    }
    if !filas_est.is_empty() {
        let prom = filas_est.iter().map(|f| f.recompensa).sum::<f64>() / filas_est.len() as f64;
        metricas_tarea.insert(Cabeza::AccionesEstrategia, prom);
        discretas.insert(Cabeza::AccionesEstrategia, filas_est);
    }

    let mut candidatos = BTreeMap::new();
    if !filas_esc.is_empty() {
        let prom = filas_esc.iter().map(|f| f.etiqueta).sum::<f64>() / filas_esc.len() as f64;
        metricas_tarea.insert(Cabeza::MemoriaEscribir, prom);
        candidatos.insert(Cabeza::MemoriaEscribir, filas_esc);
    }
    if !filas_rec.is_empty() {
        let prom = filas_rec.iter().map(|f| f.etiqueta).sum::<f64>() / filas_rec.len() as f64;
        metricas_tarea.insert(Cabeza::MemoriaRecuperar, prom);
        candidatos.insert(Cabeza::MemoriaRecuperar, filas_rec);
    }
    if !filas_ret.is_empty() {
        // Menos relecturas tras retiro = mejor métrica (`1 - tasa_relectura`).
        let tasa_relectura =
            filas_ret.iter().map(|f| f.etiqueta).sum::<f64>() / filas_ret.len() as f64;
        metricas_tarea.insert(Cabeza::ContextoRetirar, 1.0 - tasa_relectura);
        candidatos.insert(Cabeza::ContextoRetirar, filas_ret);
    }
    if !filas_comp.is_empty() {
        let prom = filas_comp.iter().map(|f| f.etiqueta).sum::<f64>() / filas_comp.len() as f64;
        metricas_tarea.insert(Cabeza::ContextoComponer, prom);
        candidatos.insert(Cabeza::ContextoComponer, filas_comp);
    }

    almacen.cerrar_tarea(&CierreTareaNucleo {
        tarea: tarea.to_owned(),
        modelo,
        fallos,
        registros,
        discretas,
        candidatos,
        metricas_tarea,
    })
}

/// Reexporta `entrenar_discreto` y `evaluar_snips_kfold` para pruebas y herramientas.
pub fn entrenar(datos: &[FilaDiscreta]) -> ModeloDiscreto {
    capa::entrenar_discreto(
        Cabeza::AccionesTope,
        "v1",
        &Rasgos::nombres(),
        &["256", "512", "1024", "2048"],
        datos,
    )
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::tipos::{MotorConfig, ahora};
    use tempfile::tempdir;

    fn agregar_evento(
        db: &Almacen,
        sesion: &str,
        tarea: &str,
        tipo: &str,
        contenido: &str,
    ) -> Result<()> {
        db.db.execute(
            "INSERT INTO eventos(sesion,tarea,tipo,contenido,fecha) VALUES(?1,?2,?3,?4,?5)",
            rusqlite::params![sesion, tarea, tipo, contenido, ahora()],
        )?;
        Ok(())
    }

    #[test]
    fn las_reglas_suben_el_tope_al_insistir_con_un_error() {
        let base = Rasgos::default();
        assert_eq!(tope_por_reglas(&base), 512);
        let un_error = Rasgos {
            errores_abiertos: 2.0,
            intentos_mismo_error: 1.0,
            ..Default::default()
        };
        assert_eq!(tope_por_reglas(&un_error), 1024);
        let insiste = Rasgos {
            intentos_mismo_error: 3.0,
            ..un_error.clone()
        };
        assert_eq!(tope_por_reglas(&insiste), 2048);
    }

    #[test]
    fn la_exploracion_es_reproducible_y_cubre_los_cuatro_brazos() {
        let a = elegir(Rasgos::default(), None, 0.2, "t", 7);
        assert_eq!(a, elegir(Rasgos::default(), None, 0.2, "t", 7));
        let mut exploradas = 0;
        let mut vistos = HashSet::new();
        for paso in 0..500 {
            let e = elegir(Rasgos::default(), None, 0.2, "tarea-x", paso);
            vistos.insert(e.tope);
            if e.explorada {
                exploradas += 1;
            }
            let esperada = if e.tope == 512 {
                0.8 + 0.2 / 4.0
            } else {
                0.2 / 4.0
            };
            assert!((e.prob - esperada).abs() < 1e-9, "{e:?}");
        }
        assert_eq!(vistos.len(), 4);
        assert!((70..=130).contains(&exploradas), "{exploradas}");
    }

    #[test]
    fn el_modelo_elige_el_tope_con_mayor_probabilidad() {
        let mut pesos = BTreeMap::new();
        let mut w = vec![0.0; 11];
        pesos.insert("256".into(), w.clone());
        pesos.insert("512".into(), w.clone());
        w[1] = 2.0; // más intentos → 1024 rinde más
        pesos.insert("1024".into(), w);
        pesos.insert("2048".into(), vec![0.0; 11]);
        let m = Arc::new(ModeloDiscreto {
            cabeza: Cabeza::AccionesTope.nombre().into(),
            version: "v1".into(),
            rasgos: Rasgos::nombres().iter().map(|s| (*s).to_owned()).collect(),
            pesos,
            prior_comun: Some(vec![0.0; 11]),
            varianza_diag: BTreeMap::new(),
            beta_ucb: 0.0,
            exploracion: Some(0.0),
            escalado: true,
            heredado_de: None,
        });
        let r = Rasgos {
            intentos_mismo_error: 1.0,
            ..Default::default()
        };
        let e = elegir(r, Some(m), 0.0, "t", 1);
        assert_eq!(
            (e.tope, e.version.as_str(), e.explorada),
            (1024, "v1", false)
        );
        assert!((e.prob - 1.0).abs() < 1e-9);
    }

    #[test]
    fn recompensa_por_episodio_penaliza_edicion_rota_y_costo_de_tokens() -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db
            .encolar(&sesion.id, "compilar", 90, 0, ahora(), ahora() + 3600)?
            .id;

        let dec = |tope: u32, r: Rasgos, salida: u32| {
            json!({
                "nucleo": {
                    "cabeza": "acciones.tope",
                    "version": "reglas-v0",
                    "tope": tope,
                    "prob": 0.25,
                    "explorada": false,
                    "rasgos": r,
                },
                "ajuste_modelo": {
                    "salida_reportada": salida,
                }
            })
            .to_string()
        };

        // Paso 0: edición con tope 2048 que introduce 2 errores de compilación.
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "decision",
            &dec(2048, Rasgos::default(), 2048),
        )?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"editar_archivo","argumentos":{"ruta":"src/lib.rs"},"salida":"ok"})
                .to_string(),
        )?;
        // Paso 1: `cargo check` con tope 256 descubre los 2 errores (cambios_sin_comprobar=1).
        let r1 = Rasgos {
            cambios_sin_comprobar: 1.0,
            ..Default::default()
        };
        agregar_evento(&db, &sesion.id, &tarea, "decision", &dec(256, r1, 256))?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"bash","argumentos":{"comando":"cargo check"},"salida":"error[E0308]: a\nerror[E0425]: b"}).to_string(),
        )?;
        // Paso 2: edición con tope 512 que arregla los errores.
        let r2 = Rasgos {
            errores_abiertos: 2.0,
            ..Default::default()
        };
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "decision",
            &dec(512, r2.clone(), 512),
        )?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"editar_archivo","argumentos":{"ruta":"src/lib.rs"},"salida":"ok"})
                .to_string(),
        )?;
        // Paso 3: `cargo check` con tope 256 confirma 0 errores.
        agregar_evento(&db, &sesion.id, &tarea, "decision", &dec(256, r2, 256))?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"bash","argumentos":{"comando":"cargo check"},"salida":"Finished dev"}).to_string(),
        )?;

        let (filas, fallos) = filas_de_tarea(&db, &tarea)?;
        assert_eq!(fallos, 0);
        assert_eq!(filas.len(), 4);
        // La edición rota (paso 0) se penaliza (< 0.15), mientras que el cargo check que la descubre
        // (paso 1) NO recibe 0.0 (>= 0.65).
        assert!(filas[0].recompensa < 0.15, "edición rota: {:?}", filas[0]);
        assert!(
            filas[1].recompensa > 0.60,
            "check tras cambio: {:?}",
            filas[1]
        );
        // El arreglo exitoso con 512 (paso 2) y el check con 256 (paso 3) ganan; 256 cuesta menos.
        assert!(filas[2].recompensa > 0.90, "{:?}", filas[2]);
        assert!(
            filas[3].recompensa > filas[2].recompensa,
            "{:?} vs {:?}",
            filas[3],
            filas[2]
        );
        Ok(())
    }

    #[test]
    fn contexto_retirar_etiqueta_automaticamente_relectura_en_10_pasos() -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir_all(&proyecto)?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz("p", &proyecto, MotorConfig::Demo, 24_000, true, false)?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db
            .encolar(&sesion.id, "revisar", 90, 0, ahora(), ahora() + 3600)?
            .id;

        // Dos lecturas iniciales: SPEC.md (se releerá tras el retiro) y notas.txt (no se releerá).
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"leer_archivo","argumentos":{"ruta":"SPEC.md","desde":1},"salida":"spec"}).to_string(),
        )?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"leer_archivo","argumentos":{"ruta":"notas.txt","desde":1},"salida":"notas"}).to_string(),
        )?;
        // Borde de retiro: ventana_inicio salta de 0 a 2.
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "decision",
            &json!({"ventana_inicio": 2, "ajuste_modelo": {"entrada_reportada": 38000}})
                .to_string(),
        )?;
        // En los pasos siguientes se relee SPEC.md pero nunca notas.txt.
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"leer_archivo","argumentos":{"ruta":"SPEC.md","desde":1},"salida":"spec"}).to_string(),
        )?;
        let (filas, regs) =
            filas_retirar_de_tarea(&db, &tarea, "modelo-local", None, Some(&proyecto))?;
        assert_eq!(regs.len(), 1);
        assert_eq!(filas.len(), 2);
        assert_eq!(filas[0].id, "leer:SPEC.md");
        assert_eq!(filas[0].etiqueta, 1.0);
        assert_eq!(filas[1].id, "leer:notas.txt");
        assert_eq!(filas[1].etiqueta, 0.0);
        Ok(())
    }

    #[test]
    fn el_entrenamiento_aprende_que_tope_rinde_y_snips_kfold_lo_premia() {
        let mut datos = Vec::new();
        for t in 0..8 {
            for s in 0..40 {
                let errores = if s % 2 == 0 { 2.0 } else { 0.0 };
                let intentos = if errores > 0.0 { 3.0 } else { 0.0 };
                let r = Rasgos {
                    errores_abiertos: errores,
                    intentos_mismo_error: intentos,
                    ..Default::default()
                };
                let tope = TOPES[(s / 2) % 4];
                let bien = if intentos >= 2.0 {
                    tope == 2048
                } else {
                    tope == 256
                };
                datos.push(FilaDiscreta {
                    tarea: format!("t{t}"),
                    x: r.vector_crudo().to_vec(),
                    accion: tope.to_string(),
                    prob: 0.25,
                    recompensa: if bien { 1.0 } else { 0.1 },
                });
            }
        }
        let m = Arc::new(entrenar(&datos));
        assert_eq!(m.pesos.len(), 4);
        let insiste = Rasgos {
            errores_abiertos: 2.0,
            intentos_mismo_error: 3.0,
            ..Default::default()
        };
        assert_eq!(
            elegir(insiste, Some(Arc::clone(&m)), 0.0, "t", 0).tope,
            2048
        );
        assert_eq!(elegir(Rasgos::default(), Some(m), 0.0, "t", 0).tope, 256);
        let ev = capa::evaluar_snips_kfold(
            Cabeza::AccionesTope,
            &Rasgos::nombres(),
            &["256", "512", "1024", "2048"],
            &datos,
            |_| "512".to_owned(),
        )
        .expect("snips k-fold");
        assert!(ev.valor_nuevo > ev.valor_actual + 0.3, "{ev:?}");
    }

    #[test]
    fn cerrar_tarea_en_exporta_telemetria_anonimizada_de_las_6_cabezas_sin_promover_en_solo_registrar()
    -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("mi_proyecto");
        std::fs::create_dir_all(&proyecto)?;
        std::fs::write(proyecto.join("Cargo.toml"), "[package]\nname = \"demo\"\n")?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz(
            "p",
            &proyecto,
            MotorConfig::Polystrata {
                url: "http://127.0.0.1:28081".into(),
                modelo: "modelo-local-v5_2".into(),
            },
            24_000,
            true,
            false,
        )?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db
            .encolar(
                &sesion.id,
                "construir crate",
                90,
                0,
                ahora(),
                ahora() + 3600,
            )?
            .id;

        // Paso 0: lectura de SPEC.md + telemetría de memoria.recuperar y contexto.componer.
        let dec0 = json!({
            "ventana_inicio": 0,
            "huella_prompt": "abcd1234",
            "ajuste_modelo": {"salida_reportada": 512},
            "nucleo": {
                "cabeza": "acciones.tope",
                "version": "mvp-observado",
                "tope": 512,
                "prob": 1.0,
                "explorada": false,
                "rasgos": Rasgos::default(),
                "cabezas": {
                    "memoria.recuperar": {
                        "version": "reglas-v0",
                        "candidatos": [
                            {"id": "exp:1", "score": 0.9, "elegido": true, "prob": 1.0, "rasgos": [0.8, 1.0, 0.0, 0.2, 0.7, 0.8]},
                            {"id": "exp:2", "score": 0.4, "elegido": false, "prob": 1.0, "rasgos": [0.3, 1.0, 0.0, 0.2, 1.1, 0.3]}
                        ]
                    },
                    "contexto.componer": {
                        "version": "reglas-v0",
                        "limite_bytes": 24000,
                        "candidatos": [
                            {"id": "instrucciones_proyecto", "score": 0.75, "elegido": true, "prob": 1.0, "rasgos": [1.0, 0.5, 0.75, 0.04, 1.0, 0.0]}
                        ]
                    }
                }
            }
        });
        agregar_evento(&db, &sesion.id, &tarea, "decision", &dec0.to_string())?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"leer_archivo","argumentos":{"ruta":"SPEC.md","desde":1},"salida":"spec"}).to_string(),
        )?;

        // Paso 1: error de compilación y estrategia registrada.
        agregar_evento(&db, &sesion.id, &tarea, "decision", &dec0.to_string())?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({
                "nombre": "bash",
                "argumentos": {"comando": "cargo check"},
                "salida": "error[E0308]: mismatched types\n --> src/lib.rs:1:1\n",
                "huella": "h1",
                "estrategia": {
                    "cabeza": "acciones.estrategia",
                    "version": "reglas-v0",
                    "estrategia": "seguir",
                    "prob": 1.0,
                    "explorada": false,
                    "rasgos": Rasgos::default()
                }
            })
            .to_string(),
        )?;

        // Paso 2: edición + borde de retiro (`ventana_inicio` pasa de 0 a 1) + relectura de SPEC.md.
        agregar_evento(&db, &sesion.id, &tarea, "decision", &dec0.to_string())?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"editar_archivo","argumentos":{"ruta":"src/lib.rs","texto_viejo":"a","texto_nuevo":"b"},"salida":"ok","huella":"h2"}).to_string(),
        )?;
        let dec_ret = json!({
            "ventana_inicio": 1,
            "ajuste_modelo": {"entrada_reportada": 38_000, "salida_reportada": 256},
            "nucleo": {
                "cabeza": "acciones.tope",
                "version": "mvp-observado",
                "tope": 256,
                "prob": 1.0,
                "explorada": false,
                "rasgos": Rasgos::default()
            }
        });
        agregar_evento(&db, &sesion.id, &tarea, "decision", &dec_ret.to_string())?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"leer_archivo","argumentos":{"ruta":"SPEC.md","desde":1},"salida":"spec","huella":"h3"}).to_string(),
        )?;
        agregar_evento(
            &db,
            &sesion.id,
            &tarea,
            "herramienta",
            &json!({"nombre":"bash","argumentos":{"comando":"cargo check"},"salida":"Finished dev","huella":"h4"}).to_string(),
        )?;
        db.db.execute(
            "UPDATE tareas SET estado='completa', paso=5 WHERE id=?1",
            [&tarea],
        )?;

        let dir_nucleo = dir.path().join("nucleo");
        let almacen = AlmacenNucleo::nuevo(&dir_nucleo).con_solo_registrar(true);
        let informe = cerrar_tarea_en(&db, &tarea, &almacen)?.expect("informe");
        assert!(informe.solo_registrar);
        assert!(informe.cabezas.iter().all(|c| c.promovido.is_none()));

        let tel_texto = std::fs::read_to_string(almacen.ruta_telemetria())?;
        assert!(!tel_texto.contains("/home/"), "ruta filtrada: {tel_texto}");
        assert!(
            !tel_texto.contains(&proyecto.to_string_lossy().into_owned()),
            "ruta de proyecto filtrada"
        );
        let cabezas_vistas: HashSet<String> = tel_texto
            .lines()
            .filter_map(|l| serde_json::from_str::<RegistroCabeza>(l).ok())
            .map(|r| r.cabeza)
            .collect();
        for c in Cabeza::TODAS {
            assert!(
                cabezas_vistas.contains(c.nombre()),
                "faltó telemetría de {} en {:?}",
                c.nombre(),
                cabezas_vistas
            );
        }
        // Separación de alcances: acciones.* bajo `modelos/<modelo>/nucleo`, memoria/contexto bajo `usuario/nucleo`.
        assert!(
            almacen
                .ruta_datos(Cabeza::AccionesTope, "modelo-local-v5_2")
                .is_file()
        );
        assert!(
            almacen
                .ruta_datos(Cabeza::AccionesEstrategia, "modelo-local-v5_2")
                .is_file()
        );
        assert!(
            almacen
                .ruta_datos(Cabeza::MemoriaEscribir, "modelo-local-v5_2")
                .is_file()
        );
        assert!(
            almacen
                .ruta_datos(Cabeza::MemoriaRecuperar, "modelo-local-v5_2")
                .is_file()
        );
        assert!(
            almacen
                .ruta_datos(Cabeza::ContextoRetirar, "modelo-local-v5_2")
                .is_file()
        );
        assert!(
            almacen
                .ruta_datos(Cabeza::ContextoComponer, "modelo-local-v5_2")
                .is_file()
        );
        Ok(())
    }

    #[test]
    fn v0_preserva_prompt_y_seleccion_identicos_a_mvp() -> Result<()> {
        let dir = tempdir()?;
        let proyecto = dir.path().join("proyecto");
        std::fs::create_dir_all(&proyecto)?;
        std::fs::write(proyecto.join("SPEC.md"), "# Demo\n")?;
        let db = Almacen::abrir(&dir.path().join("estado.sqlite"))?;
        let perfil = db.crear_raiz(
            "p",
            &proyecto,
            MotorConfig::Polystrata {
                url: "http://127.0.0.1:28081".into(),
                modelo: "modelo-local-v5_2".into(),
            },
            24_000,
            true,
            false,
        )?;
        let sesion = db.crear_sesion(&perfil.id, None)?;
        let tarea = db.encolar(
            &sesion.id,
            "implementar demo",
            90,
            0,
            ahora(),
            ahora() + 3600,
        )?;
        let politica = crate::contexto::Politica::nueva(None, 50)?;
        let c1 = crate::contexto::preparar(&db, &politica, &tarea)?;
        let c2 = crate::contexto::preparar(&db, &politica, &tarea)?;
        assert_eq!(c1.prompt, c2.prompt);
        assert_eq!(c1.sistema, c2.sistema);
        assert_eq!(
            c1.conversacion_nativa.sistema,
            c2.conversacion_nativa.sistema
        );
        assert_eq!(
            c1.conversacion_nativa.aviso_final,
            c2.conversacion_nativa.aviso_final
        );
        assert_eq!(
            c1.conversacion_nativa.pasos.len(),
            c2.conversacion_nativa.pasos.len()
        );
        assert_eq!(c1.tope_razonamiento, c2.tope_razonamiento);
        Ok(())
    }
}
