//! Orquestador `HarnessOop`, herramientas y guardias polimórficas integradas con Laya V1.
//!
//! Endurecido frente a los 6 invariantes de fusión con Laya V1:
//! 1. Aislamiento por proyecto y ámbito en memoria.
//! 2. Re-verificación viva anti-TOCTOU (`memoria.sigue_vigente`) tras decidir el selector.
//! 3. Control real del plazo de 50 ms con ejecutor acotado (`recv_timeout` + `Duration` exacto).
//! 4. `RegistroHerramientas` libera el `Mutex` antes de invocar la herramienta (sin deadlock).
//! 5. Validación estricta de confianza finita en `[0.0, 1.0]` (rechaza `NaN`, `±inf`, `> 1.0`).
//! 6. Contexto multipaso completo (`consulta`, `accion_actual`, `historial_pasos`) en `EstadoTurno`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use crate::oop::memoria::{Ambito, Memoria};
use crate::oop::modelo::Modelo;
use crate::oop::razonamiento::NivelRazon;
use crate::oop::selector::{EstadoTurno, ResultadoSelector, SelectorSistema1, orden_nivel};

/// Máximo de consultas simultáneas en vuelo al selector de Sistema 1 por instancia de `HarnessOop`.
const MAX_CONSULTAS_EN_VUELO: usize = 2;

/// Trait polimórfico de herramienta extensible.
pub trait Herramienta: Send + Sync {
    fn nombre(&self) -> &str;
    fn ejecutar(&self, entrada: &str) -> String;
}

/// Registro thread-safe de herramientas polimórficas.
/// Almacena `Arc<dyn Herramienta>` y libera el mutex antes de invocar `ejecutar`, evitando
/// deadlocks por re-entrada y bloqueos cuando una herramienta tarda.
pub struct RegistroHerramientas {
    herramientas: Mutex<HashMap<String, Arc<dyn Herramienta>>>,
}

impl RegistroHerramientas {
    pub fn nuevo() -> Self {
        Self {
            herramientas: Mutex::new(HashMap::new()),
        }
    }

    pub fn registrar(&self, herramienta: Arc<dyn Herramienta>) {
        let mut h = self.herramientas.lock().unwrap();
        h.insert(herramienta.nombre().to_string(), herramienta);
    }

    pub fn ejecutar(&self, nombre: &str, entrada: &str) -> Option<String> {
        // Clona el Arc bajo el lock y libera el mutex antes de ejecutar la herramienta.
        let tool = {
            let h = self.herramientas.lock().unwrap();
            h.get(nombre).cloned()
        };
        tool.map(|t| t.ejecutar(entrada))
    }

    pub fn nombres(&self) -> Vec<String> {
        let h = self.herramientas.lock().unwrap();
        let mut ks: Vec<String> = h.keys().cloned().collect();
        ks.sort();
        ks
    }
}

impl Default for RegistroHerramientas {
    fn default() -> Self {
        Self::nuevo()
    }
}

/// Trait polimórfico de guardia de ejecución.
pub trait Guardia: Send + Sync {
    fn permitir(&self, paso: &str, historial: &[String]) -> bool;
}

/// Bloquea pasos cuyo texto contenga alguno de los vetos registrados.
pub struct GuardiaVetos {
    pub vetos: Vec<String>,
}

impl GuardiaVetos {
    pub fn nuevo(vetos: Vec<String>) -> Self {
        Self { vetos }
    }
}

impl Guardia for GuardiaVetos {
    fn permitir(&self, paso: &str, _historial: &[String]) -> bool {
        !self.vetos.iter().any(|v| paso.contains(v))
    }
}

/// Bloquea repetición idéntica de pasos ya ejecutados en el turno.
pub struct GuardiaRepeticion;

impl Guardia for GuardiaRepeticion {
    fn permitir(&self, paso: &str, historial: &[String]) -> bool {
        !historial.iter().any(|h| h == paso)
    }
}

/// Contexto de entrada de un turno al `HarnessOop`.
#[derive(Debug, Clone)]
pub struct TurnoOop {
    pub consulta: String,
    pub accion_actual: Option<String>,
    pub proyecto: Option<String>,
    pub paso: u32,
    pub ultimo: String,
    pub escalamiento: u8,
    pub esfuerzo_usuario: Option<String>,
    pub historial: Vec<String>,
}

impl TurnoOop {
    pub fn nuevo(consulta: impl Into<String>, proyecto: Option<String>, paso: u32) -> Self {
        Self {
            consulta: consulta.into(),
            accion_actual: None,
            proyecto,
            paso,
            ultimo: "ninguno".into(),
            escalamiento: 0,
            esfuerzo_usuario: None,
            historial: Vec::new(),
        }
    }
}

/// Resultado validado en Rust tras consultar a `Memoria` + `SelectorSistema1`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultadoTurnoOop {
    pub nivel_razonamiento: NivelRazon,
    pub tope_razonamiento: i64,
    pub recuerdo_inyectado: Option<(String, u32)>,
    pub recuerdo_texto: Option<String>,
    pub candidatos_evaluados: usize,
    pub confianza: f32,
    pub degradado: bool,
    pub motivo_degradacion: Option<&'static str>,
    pub tiempo_ms: u128,
}

/// Guardia RAII para devolver el cupo del ejecutor acotado cuando termina el hilo del selector.
struct CupoEjecutor(Arc<AtomicUsize>);

impl Drop for CupoEjecutor {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Orquestador OOP del harness: compone `Modelo`, `Memoria` y `SelectorSistema1`
/// vía trait objects (`Arc<dyn ...>`) y re-valida cada propuesta en Rust dentro de `plazo_ms`.
pub struct HarnessOop {
    modelo: Arc<dyn Modelo>,
    memoria: Arc<dyn Memoria>,
    selector: Arc<dyn SelectorSistema1>,
    umbral_confianza: f32,
    plazo_ms: u64,
    en_vuelo: Arc<AtomicUsize>,
    max_en_vuelo: usize,
}

impl HarnessOop {
    pub fn nuevo(
        modelo: Arc<dyn Modelo>,
        memoria: Arc<dyn Memoria>,
        selector: Arc<dyn SelectorSistema1>,
        umbral_confianza: f32,
        plazo_ms: u64,
    ) -> Self {
        let umbral = if umbral_confianza.is_finite() {
            umbral_confianza.clamp(0.0, 1.0)
        } else {
            1.0
        };
        Self {
            modelo,
            memoria,
            selector,
            umbral_confianza: umbral,
            plazo_ms,
            en_vuelo: Arc::new(AtomicUsize::new(0)),
            max_en_vuelo: MAX_CONSULTAS_EN_VUELO,
        }
    }

    pub fn modelo(&self) -> &dyn Modelo {
        self.modelo.as_ref()
    }

    fn intentar_reservar_cupo(&self) -> Option<CupoEjecutor> {
        let mut actual = self.en_vuelo.load(Ordering::Acquire);
        loop {
            if actual >= self.max_en_vuelo {
                return None;
            }
            match self.en_vuelo.compare_exchange_weak(
                actual,
                actual + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(CupoEjecutor(Arc::clone(&self.en_vuelo))),
                Err(nuevo) => actual = nuevo,
            }
        }
    }

    /// Invoca `SelectorSistema1::decidir` en un hilo acotado por `max_en_vuelo` y corta la espera
    /// exactamente al vencer `restante` (`recv_timeout`), sin dejar el turno colgado.
    fn consultar_selector_acotado(
        &self,
        estado: EstadoTurno,
        candidatos: Vec<crate::oop::memoria::Recuerdo>,
        restante: Duration,
    ) -> Result<ResultadoSelector, &'static str> {
        if restante.is_zero() {
            return Err("plazo_vencido");
        }
        let Some(cupo) = self.intentar_reservar_cupo() else {
            return Err("ejecutor_saturado");
        };
        let selector = Arc::clone(&self.selector);
        let plazo_ms = self.plazo_ms;
        let (tx, rx) = mpsc::sync_channel(1);
        let spawn = std::thread::Builder::new()
            .name("sistema1-oop".into())
            .spawn(move || {
                let _cupo = cupo;
                let res = selector.decidir(&estado, &candidatos, plazo_ms);
                let _ = tx.try_send(res);
            });
        if spawn.is_err() {
            return Err("error_ejecutor");
        }
        match rx.recv_timeout(restante) {
            Ok(propuesta) => Ok(propuesta),
            Err(mpsc::RecvTimeoutError::Timeout) => Err("plazo_vencido"),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err("selector_desconectado"),
        }
    }

    fn degradado_con(
        motivo: &'static str,
        candidatos_evaluados: usize,
        tiempo_ms: u128,
    ) -> ResultadoTurnoOop {
        ResultadoTurnoOop {
            nivel_razonamiento: NivelRazon::R0Mecanico,
            tope_razonamiento: 24,
            recuerdo_inyectado: None,
            recuerdo_texto: None,
            candidatos_evaluados,
            confianza: 0.0,
            degradado: true,
            motivo_degradacion: Some(motivo),
            tiempo_ms,
        }
    }

    /// Ejecuta la decisión de Sistema 1 para el turno y re-valida estrictamente en Rust:
    /// - Espera real acotada a `Duration::from_millis(plazo_ms)` (sin truncamiento de `as_millis()`).
    /// - Confianza finita dentro de `[0.0, 1.0]` y `>= umbral_confianza`.
    /// - Límite de razonamiento del modelo.
    /// - Re-verificación viva en `Memoria::sigue_vigente` (anti-TOCTOU) e identidad del candidato.
    pub fn ejecutar_turno(&self, turno: &TurnoOop) -> ResultadoTurnoOop {
        let inicio = Instant::now();
        let limite = Duration::from_millis(self.plazo_ms);

        let consulta_busqueda = turno
            .accion_actual
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&turno.consulta);
        let candidatos = self.memoria.candidatos_autorizados(
            Ambito::Turno,
            turno.proyecto.as_deref(),
            consulta_busqueda,
            2,
        );
        let candidatos_evaluados = candidatos.len();

        let estado = EstadoTurno {
            consulta: turno.consulta.clone(),
            accion_actual: turno.accion_actual.clone(),
            historial_pasos: turno.historial.clone(),
            proyecto: turno.proyecto.clone(),
            paso: turno.paso,
            ultimo: turno.ultimo.clone(),
            escalamiento: turno.escalamiento,
            esfuerzo_usuario: turno.esfuerzo_usuario.clone(),
        };

        let restante = limite.saturating_sub(inicio.elapsed());
        let propuesta = match self.consultar_selector_acotado(estado, candidatos.clone(), restante)
        {
            Ok(p) => p,
            Err(motivo) => {
                return Self::degradado_con(
                    motivo,
                    candidatos_evaluados,
                    inicio.elapsed().as_millis(),
                );
            }
        };

        let transcurrido = inicio.elapsed();
        let tiempo_ms = transcurrido.as_millis();

        // Comparación exacta con `Duration` (evita que 50.9 ms pase como 50 ms).
        if transcurrido > limite {
            return Self::degradado_con("plazo_vencido", candidatos_evaluados, tiempo_ms);
        }

        let nivel = propuesta.nivel_razonamiento;
        let tope = propuesta.tope_razonamiento;
        let confianza = propuesta.confianza;

        if orden_nivel(nivel) > self.modelo.nivel_razonamiento_max() {
            return Self::degradado_con(
                "razonamiento_excede_modelo",
                candidatos_evaluados,
                tiempo_ms,
            );
        }

        // Validación estricta contra NaN, ±inf y valores fuera de [0.0, 1.0].
        if !confianza.is_finite() || !(0.0..=1.0).contains(&confianza) {
            return Self::degradado_con(
                "confianza_invalida_o_baja",
                candidatos_evaluados,
                tiempo_ms,
            );
        }
        // O11: si la confianza es finita pero está por debajo de `umbral_confianza`:
        // - si había un recuerdo propuesto con puntaje positivo (`confianza > 0.0`, p. ej. `SelectorAdaptativo`
        //   con relevancia 0.40 < umbral 0.55), descartamos SOLO el recuerdo sin degradar el razonamiento a R0;
        // - si no había recuerdo o el selector se abstuvo explícitamente (`confianza == 0.0`), degradamos completo.
        let mut propuesta_recuerdo = propuesta.recuerdo.clone();
        if confianza < self.umbral_confianza {
            if propuesta_recuerdo.is_some() && confianza > 0.0 {
                propuesta_recuerdo = None;
            } else {
                return Self::degradado_con(
                    "confianza_invalida_o_baja",
                    candidatos_evaluados,
                    tiempo_ms,
                );
            }
        }

        let mut recuerdo_inyectado = None;
        let mut recuerdo_texto = None;
        if let Some((clave, revision)) = &propuesta_recuerdo {
            let autorizado_en_candidatos = candidatos.iter().find(|r| {
                r.clave == *clave
                    && r.revision == *revision
                    && r.autorizado_para(Ambito::Turno, turno.proyecto.as_deref())
            });
            // Re-verificación viva anti-TOCTOU contra la memoria real (O11: incluyendo ámbito y contenido exactos).
            let sigue_vigente = autorizado_en_candidatos.is_some_and(|rec| {
                self.memoria
                    .vigente_exacto(rec, Ambito::Turno, turno.proyecto.as_deref())
            });
            match (autorizado_en_candidatos, sigue_vigente) {
                (Some(rec), true) => {
                    recuerdo_inyectado = Some((rec.clave.clone(), rec.revision));
                    recuerdo_texto = Some(rec.contenido.clone());
                }
                _ => {
                    return Self::degradado_con(
                        "recuerdo_no_autorizado",
                        candidatos_evaluados,
                        tiempo_ms,
                    );
                }
            }
        }

        ResultadoTurnoOop {
            nivel_razonamiento: nivel,
            tope_razonamiento: tope,
            recuerdo_inyectado,
            recuerdo_texto,
            candidatos_evaluados,
            confianza,
            degradado: false,
            motivo_degradacion: None,
            tiempo_ms,
        }
    }

    /// Devuelve un bloque compacto listo para el prompt del sistema con a lo sumo 1 recuerdo
    /// autorizado y validado (o cadena vacía si hubo abstención o degradación).
    pub fn formatear_memoria_seleccionada(&self, turno: &TurnoOop) -> (String, ResultadoTurnoOop) {
        let res = self.ejecutar_turno(turno);
        let bloque = match (&res.recuerdo_inyectado, &res.recuerdo_texto) {
            (Some((clave, rev)), Some(texto)) => format!(
                "Memoria heredada relevante (verificada [{clave}@r{rev}]; verifica lo que pueda haber cambiado):\n- {texto}"
            ),
            _ => String::new(),
        };
        (bloque, res)
    }

    /// Ejecuta una secuencia multi-paso aplicando guardias polimórficas y propagando al selector
    /// tanto la consulta original como la `accion_actual` y el `historial` de pasos previos.
    pub fn ejecutar_multi_paso(
        &self,
        turno: &TurnoOop,
        guardias: &[Box<dyn Guardia>],
        pasos: &[String],
    ) -> Vec<ResultadoTurnoOop> {
        let mut historial = turno.historial.clone();
        let mut resultados = Vec::new();
        for (i, paso) in pasos.iter().enumerate() {
            let permitido = guardias.iter().all(|g| g.permitir(paso, &historial));
            if !permitido {
                resultados.push(Self::degradado_con("bloqueado_por_guardia", 0, 0));
                continue;
            }
            let mut sub = turno.clone();
            sub.accion_actual = Some(paso.clone());
            sub.paso = turno.paso + (i as u32);
            sub.historial = historial.clone();
            resultados.push(self.ejecutar_turno(&sub));
            historial.push(paso.clone());
        }
        resultados
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oop::memoria::{MemoriaHeredada, Recuerdo};
    use crate::oop::modelo::{ModeloLocalStrata, ModeloSimulado};
    use crate::oop::selector::{SelectorAdaptativo, SelectorLayaSimulado, SelectorReglas};

    struct HerramientaEco;
    impl Herramienta for HerramientaEco {
        fn nombre(&self) -> &str {
            "eco"
        }
        fn ejecutar(&self, entrada: &str) -> String {
            entrada.to_string()
        }
    }

    /// Herramienta reentrante que vuelve a consultar el mismo `RegistroHerramientas` durante `ejecutar`.
    struct HerramientaReentrante {
        registro: Arc<RegistroHerramientas>,
    }
    impl Herramienta for HerramientaReentrante {
        fn nombre(&self) -> &str {
            "reentrante"
        }
        fn ejecutar(&self, entrada: &str) -> String {
            let sub = self.registro.ejecutar("eco", entrada).unwrap_or_default();
            format!("re:{sub}:n={}", self.registro.nombres().len())
        }
    }

    /// Selector que retira la revisión de la memoria MIENTRAS decide (simula carrera TOCTOU).
    struct SelectorRetiraEnVuelo {
        memoria: Arc<MemoriaHeredada>,
    }
    impl SelectorSistema1 for SelectorRetiraEnVuelo {
        fn decidir(
            &self,
            _estado: &EstadoTurno,
            candidatos: &[Recuerdo],
            _plazo_ms: u64,
        ) -> ResultadoSelector {
            let elegido = candidatos.first().map(|r| {
                self.memoria.retirar(&r.clave, r.revision);
                (r.clave.clone(), r.revision)
            });
            ResultadoSelector::nuevo(NivelRazon::R2Analitico, 48, elegido, 0.95)
        }
    }

    type RegistroCaptura = (String, Option<String>, Vec<String>);

    /// Selector espía que registra la consulta original, acción actual e historial recibido en cada paso.
    struct SelectorEspia {
        capturas: Arc<Mutex<Vec<RegistroCaptura>>>,
    }
    impl SelectorSistema1 for SelectorEspia {
        fn decidir(
            &self,
            estado: &EstadoTurno,
            _candidatos: &[Recuerdo],
            _plazo_ms: u64,
        ) -> ResultadoSelector {
            self.capturas.lock().unwrap().push((
                estado.consulta.clone(),
                estado.accion_actual.clone(),
                estado.historial_pasos.clone(),
            ));
            ResultadoSelector::nuevo(NivelRazon::R1Tactico, 48, None, 0.9)
        }
    }

    #[test]
    fn intercambio_de_modelo_valida_limite_razonamiento() {
        let mem = Arc::new(MemoriaHeredada::nueva());
        let sel = Arc::new(SelectorReglas::nuevo(NivelRazon::R3Maximo, 0.9));

        let h_local = HarnessOop::nuevo(
            Arc::new(ModeloLocalStrata::nuevo("modelo-local-v4", 65_536, 3)),
            mem.clone(),
            sel.clone(),
            0.5,
            50,
        );
        let r_local = h_local.ejecutar_turno(&TurnoOop::nuevo("diseña bd", None, 1));
        assert!(!r_local.degradado);
        assert_eq!(r_local.nivel_razonamiento, NivelRazon::R3Maximo);

        let h_sim = HarnessOop::nuevo(
            Arc::new(ModeloSimulado::nuevo("modelo-ligero", 4096, 1)),
            mem,
            sel,
            0.5,
            50,
        );
        let r_sim = h_sim.ejecutar_turno(&TurnoOop::nuevo("diseña bd", None, 1));
        assert!(r_sim.degradado);
        assert_eq!(r_sim.motivo_degradacion, Some("razonamiento_excede_modelo"));
        assert_eq!(r_sim.nivel_razonamiento, NivelRazon::R0Mecanico);
    }

    #[test]
    fn herencia_100_notas_mantiene_prompt_compacto() {
        let mem = Arc::new(MemoriaHeredada::nueva());
        for i in 0..100 {
            mem.insertar(Recuerdo::nuevo(
                format!("nota-{i}"),
                1,
                true,
                if i % 2 == 0 {
                    Ambito::Global
                } else {
                    Ambito::Proyecto
                },
                format!("Procedimiento de respaldo numero {i}"),
                if i % 2 == 0 {
                    None
                } else {
                    Some("clinica".into())
                },
            ));
        }
        mem.insertar(Recuerdo::nuevo(
            "agenda-regla",
            3,
            true,
            Ambito::Proyecto,
            "Presencial viernes 14:00-20:00, Fonasa 20.000 CLP",
            Some("clinica".into()),
        ));

        let harness = HarnessOop::nuevo(
            Arc::new(ModeloLocalStrata::desde_calibracion(
                "modelo-local-v4",
                65_536,
            )),
            mem,
            Arc::new(SelectorAdaptativo::default()),
            0.35,
            50,
        );
        let (bloque, res) = harness.formatear_memoria_seleccionada(&TurnoOop::nuevo(
            "Verifica horarios presencial viernes Fonasa",
            Some("clinica".into()),
            1,
        ));
        assert!(!res.degradado);
        assert!(res.candidatos_evaluados <= 2);
        assert_eq!(res.recuerdo_inyectado, Some(("agenda-regla".into(), 3)));
        assert!(bloque.contains("agenda-regla@r3"));
        assert!(bloque.len() < 300);
    }

    #[test]
    fn rechaza_recuerdo_de_otro_proyecto_y_revision_retirada_incluso_en_carrera_toctou() {
        let mem = Arc::new(MemoriaHeredada::nueva());
        mem.insertar(Recuerdo::nuevo(
            "secreto-ajeno",
            1,
            true,
            Ambito::Proyecto,
            "token secreto proyecto B",
            Some("proy-b".into()),
        ));
        mem.insertar(Recuerdo::nuevo(
            "rev-en-vuelo",
            1,
            true,
            Ambito::Proyecto,
            "dato revocable proyecto A",
            Some("proy-a".into()),
        ));

        // 1. Proyecto ajeno nunca puede ser inyectado.
        let sel_ajeno = Arc::new(
            SelectorLayaSimulado::nuevo(NivelRazon::R2Analitico, 0.95, 0.5)
                .con_recuerdo_forzado("secreto-ajeno", 1),
        );
        let h1 = HarnessOop::nuevo(
            Arc::new(ModeloSimulado::nuevo("sim", 8192, 3)),
            mem.clone(),
            sel_ajeno,
            0.5,
            50,
        );
        let r1 = h1.ejecutar_turno(&TurnoOop::nuevo("token secreto", Some("proy-a".into()), 1));
        assert!(r1.degradado);
        assert_eq!(r1.motivo_degradacion, Some("recuerdo_no_autorizado"));
        assert_eq!(r1.candidatos_evaluados, 0);
        assert!(r1.recuerdo_inyectado.is_none());

        // 2. TOCTOU: la revisión es retirada mientras decide el selector → debe rechazarse en vivo.
        let sel_toctou = Arc::new(SelectorRetiraEnVuelo {
            memoria: mem.clone(),
        });
        let h2 = HarnessOop::nuevo(
            Arc::new(ModeloSimulado::nuevo("sim", 8192, 3)),
            mem,
            sel_toctou,
            0.5,
            50,
        );
        let r2 = h2.ejecutar_turno(&TurnoOop::nuevo("dato revocable", Some("proy-a".into()), 1));
        assert!(r2.degradado);
        assert_eq!(r2.motivo_degradacion, Some("recuerdo_no_autorizado"));
        assert!(r2.recuerdo_inyectado.is_none());
    }

    #[test]
    fn timeout_laya_corta_espera_real_en_50ms_sin_bloquear_el_turno() {
        let mem = Arc::new(MemoriaHeredada::nueva());
        mem.insertar(Recuerdo::nuevo(
            "k1",
            1,
            true,
            Ambito::Global,
            "dato util",
            None,
        ));
        // El selector dormiría 500 ms si no estuviera acotado; el harness debe volver cerca de 50 ms.
        let sel = Arc::new(
            SelectorLayaSimulado::nuevo(NivelRazon::R2Analitico, 0.9, 0.5).con_demora_ms(500),
        );
        let h = HarnessOop::nuevo(
            Arc::new(ModeloSimulado::nuevo("sim", 8192, 3)),
            mem,
            sel,
            0.5,
            50,
        );
        let t0 = Instant::now();
        let res = h.ejecutar_turno(&TurnoOop::nuevo("dato util", None, 1));
        let real = t0.elapsed();
        assert!(res.degradado);
        assert_eq!(res.motivo_degradacion, Some("plazo_vencido"));
        assert!(res.recuerdo_inyectado.is_none());
        assert_eq!(res.nivel_razonamiento, NivelRazon::R0Mecanico);
        assert!(
            real < Duration::from_millis(200),
            "el turno no debe esperar los 500 ms del selector bloqueado (tardó {real:?})"
        );
    }

    #[test]
    fn rechaza_confianza_nan_infinita_y_fuera_de_rango() {
        let mem = Arc::new(MemoriaHeredada::nueva());
        for conf in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.01] {
            let sel = Arc::new(SelectorReglas::nuevo(NivelRazon::R2Analitico, conf));
            let h = HarnessOop::nuevo(
                Arc::new(ModeloSimulado::nuevo("sim", 8192, 3)),
                mem.clone(),
                sel,
                0.5,
                50,
            );
            let res = h.ejecutar_turno(&TurnoOop::nuevo("consulta", None, 1));
            assert!(res.degradado, "confianza {conf:?} debía degradar");
            assert_eq!(res.motivo_degradacion, Some("confianza_invalida_o_baja"));
        }
    }

    #[test]
    fn registro_herramientas_permite_reentrada_sin_deadlock() {
        let reg = Arc::new(RegistroHerramientas::nuevo());
        reg.registrar(Arc::new(HerramientaEco));
        reg.registrar(Arc::new(HerramientaReentrante {
            registro: Arc::clone(&reg),
        }));
        assert_eq!(
            reg.ejecutar("reentrante", "hola"),
            Some("re:hola:n=2".into())
        );
    }

    #[test]
    fn multi_paso_propaga_consulta_original_accion_actual_e_historial_al_selector() {
        let capturas = Arc::new(Mutex::new(Vec::new()));
        let sel = Arc::new(SelectorEspia {
            capturas: Arc::clone(&capturas),
        });
        let h = HarnessOop::nuevo(
            Arc::new(ModeloLocalStrata::desde_calibracion(
                "modelo-local-v4",
                65_536,
            )),
            Arc::new(MemoriaHeredada::nueva()),
            sel,
            0.35,
            50,
        );
        let guardias: Vec<Box<dyn Guardia>> = vec![
            Box::new(GuardiaVetos::nuevo(vec!["rm -rf".into()])),
            Box::new(GuardiaRepeticion),
        ];
        let pasos = vec![
            "lee notas.md".into(),
            "lee notas.md".into(),
            "ejecuta rm -rf /tmp/x".into(),
            "diseña base de datos con migraciones".into(),
        ];
        let res = h.ejecutar_multi_paso(
            &TurnoOop::nuevo("objetivo general del turno", Some("repo".into()), 1),
            &guardias,
            &pasos,
        );
        assert_eq!(res.len(), 4);
        assert!(!res[0].degradado);
        assert!(res[1].degradado && res[1].motivo_degradacion == Some("bloqueado_por_guardia"));
        assert!(res[2].degradado && res[2].motivo_degradacion == Some("bloqueado_por_guardia"));
        assert!(!res[3].degradado);

        let log = capturas.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].0, "objetivo general del turno");
        assert_eq!(log[0].1.as_deref(), Some("lee notas.md"));
        assert!(log[0].2.is_empty());

        assert_eq!(log[1].0, "objetivo general del turno");
        assert_eq!(
            log[1].1.as_deref(),
            Some("diseña base de datos con migraciones")
        );
        assert_eq!(log[1].2, vec!["lee notas.md".to_string()]);
    }
}
